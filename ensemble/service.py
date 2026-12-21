"""The Qt-free core the GUI runs on, and that a phone server (``--serve``) can run on headless.

Three parts, each announcing what happens through an ``Events`` listener list (plain dicts,
``{"type": ..., ...}``, delivered on the thread that caused them):

- ``JobRunner`` owns the ``Engine`` and runs queued generate / refine jobs one at a time on the
  thread that calls ``run()``. The GUI's ``Worker`` is a thin QThread adapter that re-emits the
  events as Qt signals.
- ``Library`` is the **only writer** of the trash, characters, LoRA packs and the config file
  (one lock), so changes from the window and from a phone take the same path. The GUI updates its
  views from its events, not from its own calls.
- ``ImageIndex`` lists every image in the output folder and the characters' output folders by a
  root-tagged id (``out/<name>``, ``char/<character id>/<name>``), with the metadata a phone needs,
  and numbers every add / remove with a change counter (the sync cursor).

``job_from_request`` builds a job from a JSON request (what a phone sends) the same way the window
builds one from its form.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Tuple

from . import characters, lorapacks
from .characters import Character, Outfit
from .engine import Engine, WorkflowError
from .lorapacks import Pack
from .metadata import is_refined
from .pipeline import copy_workflow, inherit, load_source, save_images, stamp
from .settings import (DEFAULT_IMG2IMG_WORKFLOW, DEFAULT_TXT2IMG_WORKFLOW, PROJECT_DIR, Settings, effective_settings,
                       missing_models, populate, resolve_names, update_config)
from .trash import Entry, Trash
from .workflow import get_loras, load_workflow

MAX_SEED = 2**32 - 1
MAX_COUNT = 100  # images per generate job (the window's stepper allows the same)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ensemble"
INDEX_CACHE = CACHE_DIR / "library.json"

# Settings fields the Generate form edits (and saves to the config file); also the only fields a
# job request may override.
FORM_FIELDS = ("diffusion_model", "vae", "text_encoder", "loras", "disabled_loras", "width", "height", "steps", "cfg",
               "sampler", "scheduler", "upscale_by", "upscale_model", "denoise", "ref_steps")

Event = Dict[str, Any]
Listener = Callable[[Event], None]


class Events:
    """A listener list. ``emit`` calls every listener on the calling thread; one that raises is
    logged and doesn't stop the others."""

    def __init__(self) -> None:
        self._listeners: List[Listener] = []
        self._lock = threading.Lock()

    def subscribe(self, fn: Listener) -> Callable[[], None]:
        """Add ``fn``; returns a function that removes it again."""
        with self._lock:
            self._listeners.append(fn)

        def unsubscribe() -> None:
            with self._lock:
                if fn in self._listeners:
                    self._listeners.remove(fn)
        return unsubscribe

    def emit(self, type_: str, **data: Any) -> None:
        ev = {"type": type_, **data}
        with self._lock:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(ev)
            except Exception:
                logging.exception("listener for %s failed", type_)


def strip_template(prompt: str, template: Optional[str]) -> Tuple[str, bool]:
    """Undo ``apply_template``: (prompt without the template, whether it was there)."""
    t = (template or "").strip()
    if t and prompt.endswith(t):
        return prompt[:-len(t)].rstrip().rstrip(",").rstrip(), True
    return prompt, False


def base_pass_values(img) -> dict:
    """Size, steps and CFG of a txt2img image, from its A1111 text. Empty for img2img
    results (they carry ``Denoising strength``), whose values describe the refine pass."""
    text = (getattr(img, "info", {}) or {}).get("parameters")
    if not isinstance(text, str) or "Denoising strength:" in text:
        return {}
    line = text.strip().split("\n")[-1]
    out: dict = {}
    if m := re.search(r"(?:^|, )Size: (\d+)x(\d+)", line):
        out["size"] = (int(m.group(1)), int(m.group(2)))
    if m := re.search(r"(?:^|, )Steps: (\d+)", line):
        out["steps"] = int(m.group(1))
    if m := re.search(r"(?:^|, )CFG scale: ([\d.]+)", line):
        out["cfg"] = float(m.group(1))
    return out


def loaded_settings(src, raw: Settings, get_character: Callable[[str], Optional[Character]],
                    models: Optional[List[str]]) -> Optional[dict]:
    """What "Load settings" puts into the Generate form from ``src`` (a ``pipeline.Source``), or
    None when the image has no generation info: the scene prompt and negative with the template
    and the character's own parts taken out, whether the template was used, the character and
    outfit, seed, the model (matched against ``models``, the installed ones; None skips the
    check), the LoRA chain without the character's LoRAs, and for txt2img images size / steps /
    CFG. ``outfit_missing`` / ``model_missing`` name what the image used that's gone now."""
    if src.positive is None:
        return None
    from .pipeline import find_installed
    tmpl = raw.pos_template
    prompt, templated = strip_template(src.positive, tmpl)
    loras = src.loras
    char = get_character(src.character) if src.character else None
    outfit = char.outfit(src.outfit) if char and src.outfit else None
    if char is not None:
        prompt, loras = characters.strip_character(prompt, loras, char, outfit)
    neg = src.negative or ""
    if char is not None:
        neg = characters.strip_negative(neg, char, outfit)
    out = {"prompt": prompt,
           "negative": "" if templated and neg == (raw.neg_template or "").strip() else neg,
           "use_template": templated or not tmpl,
           "character": char.id if char else None,
           "outfit": outfit.id if outfit else None,
           "outfit_missing": src.outfit if char is not None and src.outfit and outfit is None else None,
           "seed": src.seed, "model": None, "model_missing": None,
           "loras": [list(l) for l in loras] if loras is not None else None}
    if src.model:
        found = src.model[1] if models is None else find_installed(src.model[1], models)
        out["model" if found else "model_missing"] = found or src.model[1]
    extra = base_pass_values(src.image)
    if extra.get("size"):
        out["width"], out["height"] = extra["size"]
    for k in ("steps", "cfg"):
        if extra.get(k) is not None:
            out[k] = extra[k]
    return out


def read_params(path: Path) -> Tuple[str, str, str]:
    """The image's A1111 ``parameters`` text, character id and outfit id ("" if none). PIL
    reads only the header here."""
    return read_header(path)[:3]  # type: ignore[return-value]


def read_header(path: Path) -> Tuple[str, str, str, int, int]:
    """``read_params`` plus the image's width and height (0, 0 if it can't be read)."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            info = im.info
            values = [info.get(k) for k in ("parameters", characters.PNG_KEY, characters.OUTFIT_KEY)]
            w, h = im.size
    except OSError:
        return "", "", "", 0, 0
    return (*(v if isinstance(v, str) else "" for v in values), w, h)  # type: ignore[return-value]


# ====================================================================== jobs
@dataclass
class GenerateJob:
    """txt2img ``count`` images with consecutive seeds, each optionally upscaled."""
    settings: Settings  # form values, names not resolved yet
    prompt: str
    negative: Optional[str]
    seed: int
    count: int
    use_template: bool
    upscale: bool
    out_dir: Path
    character: Optional[Character] = None
    outfit: Optional[Outfit] = None
    id: str = ""              # a uuid, set by JobRunner.submit
    source: str = "desktop"   # "desktop", or the name of the device that sent it


@dataclass
class RefineJob:
    """Upscale + refine an existing image. Its stored prompt, negative and seed are used
    (else the form's), and with ``use_image_models`` its model and LoRAs as well."""
    path: Path
    settings: Settings
    prompt: str
    negative: Optional[str]
    seed: int
    use_template: bool
    use_image_models: bool
    out_dir: Path
    id: str = ""
    source: str = "desktop"


Job = Any  # GenerateJob | RefineJob


class Cancelled(Exception):
    pass


def describe_job(job: Job) -> Tuple[str, str]:
    """(title, detail) for a queue list: "2 × txt2img + upscale · Nyx (Casual)", "seeds 5–6 · 832×1216"."""
    if isinstance(job, RefineJob):
        return "Upscale / refine", job.path.name
    title = (f"{job.count} × txt2img" if job.count > 1 else "txt2img") + (" + upscale" if job.upscale else "")
    if job.character:
        title += f" · {job.character.name}" + (f" ({job.outfit.name})" if job.outfit else "")
    last = (job.seed + job.count - 1) % (MAX_SEED + 1)
    seeds = f"seeds {job.seed}–{last}" if job.count > 1 else f"seed {job.seed}"
    s = job.settings
    return title, f"{seeds} · {s.width}×{s.height}" if s.width and s.height else seeds


_UNLOAD = object()  # what _next returns when unload_models() was asked


class JobRunner:
    """Owns the Engine. ``run()`` (on a thread of its own) starts ComfyUI, then runs queued jobs
    until ``stop()``. Every other method may be called from any thread.

    Events: ``ready`` (lists), ``start_failed`` (message), ``lists_refreshed`` (lists, {} on failure),
    ``state`` (busy, waiting), ``job_queued`` (job), ``jobs_dropped`` (jobs: cancelled before they
    started), ``job_started`` (job), ``status`` (text), ``progress`` (value, max; max 0 = busy),
    ``image_saved`` (path, image: PIL, job), ``warning`` (message, job or None), ``error`` (message,
    details, job or None), ``job_finished`` (job, outcome: done / cancelled / failed, message),
    ``models_unloaded`` (ok, message: after ``unload_models``).
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.events = Events()
        # Queue changes are announced while this (reentrant) lock is held, so job_queued, job_started,
        # jobs_dropped, job_finished and state reach listeners in the order they happened, whichever
        # thread caused them. Listeners must be quick (they hand off to their own thread or loop).
        self._cond = threading.Condition(threading.RLock())
        self.state = "idle"        # idle (run() not called yet), starting, ready, failed
        self.error = ""            # why it failed to start
        self.ready_lists: dict = {}  # the name lists, once ready (refreshed by refresh_lists)
        self._pending: Deque[Job] = collections.deque()
        self._seq: Dict[str, int] = {}     # job id -> submit order (cancel-all drops everything below a mark)
        self._next_seq = 1
        self._cancel_below = 0
        self._cancelled: set = set()       # ids cancelled one by one
        self._current: Optional[Job] = None
        self._stopping = False
        self._unload = False               # unload_models() asked: done once no job is running
        self._unload_note = ""             # what models_unloaded's message adds (why it was unloaded)
        self._label = ""
        self._node = ""

    # ---------------------------------------------------------- any thread
    def submit(self, job: Job) -> str:
        """Queue ``job``; gives it a uuid unless it has an id already. Returns the id."""
        with self._cond:
            if not job.id:
                job.id = uuid.uuid4().hex
            self._seq[job.id] = self._next_seq
            self._next_seq += 1
            self._pending.append(job)
            self._cond.notify()
            self.events.emit("job_queued", job=job)
            self.events.emit("state", busy=self._current is not None, waiting=len(self._pending))
        return job.id

    def cancel(self) -> None:
        """Cancel the running job and everything queued."""
        with self._cond:
            self._cancel_below = self._next_seq
            dropped = list(self._pending)
            self._pending.clear()
            for j in dropped:
                self._seq.pop(j.id, None)
            running = self._current is not None
            if dropped:
                self.events.emit("jobs_dropped", jobs=dropped)
            self.events.emit("state", busy=running, waiting=0)
        if running:
            self.engine.interrupt()  # only once started: interrupt() imports ComfyUI

    def cancel_job(self, job_id: str) -> bool:
        """Cancel one job, queued or running. False if there is no such job."""
        with self._cond:
            if self._current is not None and self._current.id == job_id:
                self._cancelled.add(job_id)
                running = True
            else:
                job = next((j for j in self._pending if j.id == job_id), None)
                if job is None:
                    return False
                self._pending.remove(job)
                self._seq.pop(job.id, None)
                running = False
                self.events.emit("jobs_dropped", jobs=[job])
                self.events.emit("state", busy=self._current is not None, waiting=len(self._pending))
        if running:
            self.engine.interrupt()
        return True

    def jobs(self) -> List[Tuple[Job, bool]]:
        """(job, running) for the running job and every queued one, in order."""
        with self._cond:
            out = [(self._current, True)] if self._current is not None else []
            return out + [(j, False) for j in self._pending]

    def unload_models(self, note: str = "") -> None:
        """Free the image models from VRAM and RAM. Runs on the runner thread as soon as no job is
        running (after the current one, before the next); the next job loads them again. Emits
        ``models_unloaded``; ``note`` (why) goes on the end of its message."""
        with self._cond:
            self._unload = True
            self._unload_note = note
            self._cond.notify()

    def make_room(self, timeout: float = 600.0) -> bool:
        """For the chat model when it didn't fit in GPU memory: unload the image model and wait until
        that's done (after the running job, if there is one). False if no image model was loaded, or
        it didn't happen within ``timeout``. Blocks: call it from the chat worker, not the window."""
        if self.state != "ready" or not self.engine.models_loaded():
            return False
        done, ok = threading.Event(), []

        def on(ev: Event) -> None:
            if ev["type"] == "models_unloaded":
                ok.append(ev["ok"])
                done.set()
        unsubscribe = self.events.subscribe(on)
        try:
            self.unload_models("to make room for the chat model")
            end = time.monotonic() + timeout
            while not done.wait(0.5):
                if self._stopping or time.monotonic() > end:
                    return False
            return ok[0]
        finally:
            unsubscribe()

    def stop(self) -> None:
        self.cancel()
        with self._cond:
            self._stopping = True
            self._cond.notify()

    def refresh_lists(self) -> None:
        """Rescan the model folders on a short-lived thread (the runner may be busy with a job)
        and emit ``lists_refreshed``."""
        def scan() -> None:
            try:
                self.engine.rescan()
                self.ready_lists = self.lists()
                self.events.emit("lists_refreshed", lists=self.ready_lists)
            except Exception as ex:
                logging.exception("rescanning the model folders failed")
                self.events.emit("error", message=f"Could not refresh the model lists: {type(ex).__name__}: {ex}",
                                 details="", job=None)
                self.events.emit("lists_refreshed", lists={})
        threading.Thread(target=scan, name="rescan-models", daemon=True).start()

    def lists(self) -> dict:
        """Name lists: models, loras, vaes, text_encoders, upscalers, samplers, schedulers."""
        e = self.engine
        return {
            "models": e.list_models("diffusion_models"), "loras": e.list_models("loras"),
            "vaes": e.list_models("vae"), "text_encoders": e.list_models("text_encoders"),
            "upscalers": e.list_models("upscale_models"),
            "samplers": e.samplers(), "schedulers": e.schedulers(),
        }

    # ---------------------------------------------------------- runner thread
    def _next(self) -> Optional[Job]:
        with self._cond:
            while not self._pending and not self._stopping and not self._unload:
                self._cond.wait()
            if self._stopping:
                return None
            if self._unload:
                self._unload = False
                return _UNLOAD
            job = self._pending.popleft()
            if self._is_cancelled(job):
                return job  # skipped by the caller
            self._current = job
            self.events.emit("job_started", job=job)
            self.events.emit("state", busy=True, waiting=len(self._pending))
            return job

    def _is_cancelled(self, job: Job) -> bool:
        return self._seq.get(job.id, 0) < self._cancel_below or job.id in self._cancelled

    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            self.state = "starting"
            self.events.emit("status", text="Starting ComfyUI…")
            self.engine.start()
            self.ready_lists = self.lists()
            self.state = "ready"
            self.events.emit("ready", lists=self.ready_lists)
            self.events.emit("status", text=f"ComfyUI ready · started in {time.perf_counter() - t0:.1f} s")
        except Exception as ex:
            logging.exception("ComfyUI failed to start")
            self.state, self.error = "failed", f"{type(ex).__name__}: {ex}"
            self.events.emit("start_failed", message=self.error)
            return
        try:
            while True:
                job = self._next()
                if job is None:
                    break
                if job is _UNLOAD:
                    self._unload_models()
                    continue
                if self._current is not job:
                    self._forget(job)
                    continue
                t0 = time.perf_counter()
                outcome, message = "failed", "Failed"
                try:
                    n = self._run_generate(job) if isinstance(job, GenerateJob) else self._run_refine(job)
                    outcome = "done"
                    message = f"Done: {n} image{'s' if n != 1 else ''} in {time.perf_counter() - t0:.1f} s"
                except Cancelled:
                    outcome, message = "cancelled", "Cancelled"
                except WorkflowError as ex:
                    if self._is_cancelled(job):
                        outcome, message = "cancelled", "Cancelled"
                    else:
                        msg = str(ex)
                        self.events.emit("error", message=msg.split("\n", 1)[0], details=msg, job=job)
                except Exception as ex:
                    logging.exception("job failed")
                    self.events.emit("error", message=f"{type(ex).__name__}: {ex}", details="", job=job)
                finally:
                    with self._cond:
                        self._current = None
                        self._forget(job)
                        self.events.emit("job_finished", job=job, outcome=outcome, message=message)
                        self.events.emit("progress", value=0, max=1)
                        self.events.emit("state", busy=False, waiting=len(self._pending))
        finally:
            self.engine.shutdown()

    def _unload_models(self) -> None:
        try:
            self.engine.unload_models()
        except Exception as ex:
            logging.exception("unloading the models failed")
            msg = f"Could not unload the image model: {type(ex).__name__}: {ex}"
            self.events.emit("models_unloaded", ok=False, message=msg)
            return
        note, self._unload_note = self._unload_note, ""
        self.events.emit("models_unloaded", ok=True, message=f"Image model unloaded {note}".strip())

    def _forget(self, job: Job) -> None:
        with self._cond:
            self._seq.pop(job.id, None)
            self._cancelled.discard(job.id)

    def _check(self, job: Job) -> None:
        if self._is_cancelled(job):
            raise Cancelled()

    def _generate(self, job: Job, wf: dict, label: str, images: Optional[dict] = None):
        self._check(job)
        self._label, self._node = label, ""
        self.events.emit("status", text=label)
        self.events.emit("progress", value=0, max=0)
        missing = missing_models(wf)
        if missing:
            raise WorkflowError("; ".join(missing))
        return self.engine.generate(wf, progress=self._progress_cb(wf), images=images)

    def _progress_cb(self, wf: dict) -> Callable[[dict], None]:
        def cb(ev: dict) -> None:
            if ev["event"] == "executing" and ev.get("node"):
                node = wf.get(str(ev["node"]), {})
                self._node = node.get("_meta", {}).get("title") or node.get("class_type", "")
                self.events.emit("status", text=f"{self._label} · {self._node}")
                self.events.emit("progress", value=0, max=0)
            elif ev["event"] == "progress":
                self.events.emit("progress", value=int(ev["value"]), max=int(ev["max"]))
                self.events.emit("status", text=f"{self._label} · {self._node} {ev['value']}/{ev['max']}")
        return cb

    def _emit_saved(self, job: Job, paths: List[Path], images: list) -> None:
        for path, img in zip(paths, images):
            self.events.emit("image_saved", path=path, image=img, job=job)

    def _run_generate(self, job: GenerateJob) -> int:
        base = load_workflow(job.settings.workflow or DEFAULT_TXT2IMG_WORKFLOW)
        s, prompt, negative = characters.compose(job.settings, job.character, job.prompt, job.negative,
                                                 get_loras(base), job.outfit)
        s = resolve_names(s, self.engine.list_models)
        i2i = load_workflow(s.img2img_workflow or DEFAULT_IMG2IMG_WORKFLOW) if job.upscale else None
        text = characters.png_text(job.character, job.outfit)
        n = 0
        for i in range(job.count):
            seed = (job.seed + i) % (MAX_SEED + 1)
            label = f"Image {i + 1}/{job.count}" if job.count > 1 else "Generating"
            wf = populate(copy_workflow(base), s, prompt, negative, seed, use_template=job.use_template)
            result = self._generate(job, wf, f"{label} (seed {seed})")
            paths = save_images(result.images, result.workflow, job.out_dir, f"{stamp()}_{seed}", text=text)
            self._emit_saved(job, paths, result.images)
            n += len(paths)
            for path, img in zip(paths, result.images) if i2i else ():
                wf2 = populate(copy_workflow(i2i), s, prompt, negative, seed, image_name=path.name,
                               image_size=img.size, use_template=job.use_template)
                up = self._generate(job, wf2, f"{label} · upscale", images={path.name: img})
                saved = save_images(up.images, up.workflow, job.out_dir, f"{path.stem}_up", img.size, text)
                self._emit_saved(job, saved, up.images)
                n += len(saved)
        return n

    def _run_refine(self, job: RefineJob) -> int:
        src = load_source(job.path)
        s = resolve_names(job.settings, self.engine.list_models)
        s = inherit(s, src, keep_model=not job.use_image_models, keep_loras=not job.use_image_models,
                    list_files=self.engine.list_models,
                    warn=lambda m: self.events.emit("warning", message=m, job=job))
        if src.positive is not None:
            prompt, negative, use_template = src.positive, src.negative, False
        else:
            self.events.emit("warning", message=f"{job.path.name}: no prompt stored in the image; using the form's",
                             job=job)
            prompt, negative, use_template = job.prompt, job.negative, job.use_template
        seed = src.seed if src.seed is not None else job.seed
        wf = populate(load_workflow(s.img2img_workflow or DEFAULT_IMG2IMG_WORKFLOW), s, prompt, negative, seed,
                      image_name=job.path.name, image_size=src.image.size, use_template=use_template)
        result = self._generate(job, wf, f"Refining {job.path.name}", images={job.path.name: src.image})
        paths = save_images(result.images, result.workflow, job.out_dir, f"{stamp()}_{seed}_{job.path.stem}_up",
                            src.image.size, src.text())
        self._emit_saved(job, paths, result.images)
        return len(paths)


# ====================================================================== library (the writer)
def _sha256_files(*paths: Optional[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(b"\0")
        if p is not None:
            try:
                h.update(Path(p).read_bytes())
            except OSError:
                pass
    return h.hexdigest()


def character_rev(c: Character) -> str:
    """The character's revision: sha256 of its character.toml and its cover file (whatever
    ``cover_path()`` resolves to). Any edit, here, on a phone or by hand, changes it."""
    return _sha256_files(c.path, c.cover_path())


class Conflict(Exception):
    """A write that expected another revision. ``current``: the character as it is now (None if gone)."""

    def __init__(self, current: Optional[Character]) -> None:
        super().__init__("changed meanwhile")
        self.current = current


def default_out_dir(settings: Settings) -> Path:
    return Path(settings.output_dir).expanduser() if settings.output_dir else PROJECT_DIR / "output"


class Library:
    """The only writer of the trash, characters, LoRA packs and the config file. ``settings``
    gives the current config values (the window passes its own copy; headless, the file's) and
    ``out_dir`` the output folder.

    Events: ``images_trashed`` (moved: [(path it had, trash Entry)]), ``images_restored``
    (restored: [(Entry, path it went to)]), ``trash_deleted`` (entries), ``character_saved``
    (character, created), ``character_deleted`` (character), ``pack_saved`` (pack, created),
    ``pack_deleted`` (pack), ``config_changed`` (changes, text). Each carries ``source``.
    """

    def __init__(self, config_file: Path, settings: Callable[[], Settings],
                 out_dir: Optional[Callable[[], Path]] = None, trash: Optional[Trash] = None) -> None:
        self.config_file = Path(config_file)
        self.settings = settings
        self.out_dir = out_dir or (lambda: default_out_dir(self.settings()))
        self.trash = trash or Trash()
        self.events = Events()
        self._lock = threading.RLock()

    def characters_dir(self) -> Path:
        return characters.characters_dir(self.settings())

    def packs_dir(self) -> Path:
        return lorapacks.packs_dir(self.settings())

    # ------------------------------------------------------------------ images and trash
    def trash_images(self, paths: Iterable[Path], source: str = "desktop") -> List[Tuple[Path, Entry]]:
        """Move images to the trash (``Trash.move_in``: OSError if none could be moved)."""
        with self._lock:
            moved = self.trash.move_in([Path(p) for p in paths])
        if moved:
            self.events.emit("images_trashed", moved=moved, source=source)
        return moved

    def restore(self, entries: List[Entry], fallback: Optional[Path] = None,
                source: str = "desktop") -> List[Tuple[Entry, Path]]:
        """Put images back where they came from (``fallback``, default the output folder, if unknown)."""
        with self._lock:
            restored = self.trash.restore(entries, Path(fallback) if fallback else self.out_dir())
        if restored:
            self.events.emit("images_restored", restored=restored, source=source)
        return restored

    def delete_forever(self, entries: List[Entry], source: str = "desktop") -> List[Entry]:
        with self._lock:
            gone = self.trash.delete(entries)
        if gone:
            self.events.emit("trash_deleted", entries=gone, source=source)
        return gone

    def empty_trash(self, older_than: Optional[float] = None, source: str = "desktop",
                    kind: Optional[str] = None) -> List[Entry]:
        """Delete everything (only ``kind``: trash.IMAGE or trash.CHAT) for good."""
        with self._lock:
            gone = self.trash.empty(older_than, kind)
        if gone:
            self.events.emit("trash_deleted", entries=gone, source=source)
        return gone

    # ------------------------------------------------------------------ characters
    def _current(self, folder: Path, cid: str) -> Optional[Character]:
        p = folder / cid / characters.FILE
        try:
            return characters.load(p) if p.is_file() else None
        except (OSError, ValueError):
            return None

    def _check_rev(self, folder: Path, cid: str, if_rev: Optional[str]) -> None:
        if if_rev is None:
            return
        current = self._current(folder, cid)
        if current is None or character_rev(current) != if_rev:
            raise Conflict(current)

    def save_character(self, char: Character, folder: Optional[Path] = None, cover_source: Optional[Path] = None,
                       remove_cover: bool = False, source: str = "desktop", if_rev: Optional[str] = None) -> Character:
        """Write ``char`` (a new id from its name if it has none), with a new cover copied from
        ``cover_source``, or its stored cover removed. Returns it as saved. With ``if_rev``, only if
        the character on disk still has that revision (else ``Conflict``)."""
        folder = Path(folder) if folder else self.characters_dir()
        with self._lock:
            if char.id:
                self._check_rev(folder, char.id, if_rev)
            created = not char.id
            if created:
                char = dataclasses.replace(char, id=characters.new_id(folder, char.name))
            if cover_source:
                char = characters.set_cover(char, Path(cover_source), folder)
            elif remove_cover:
                old = folder / char.id / characters.FILE
                if old.is_file():
                    characters.remove_cover(characters.load(old))
                char = dataclasses.replace(char, cover=None)
            char = characters.save(char, folder)
        self.events.emit("character_saved", character=char, created=created, source=source)
        return char

    def set_cover(self, char: Character, image: Path, folder: Optional[Path] = None,
                  source: str = "desktop") -> Character:
        return self.save_character(char, folder, cover_source=image, source=source)

    def delete_character(self, char: Character, source: str = "desktop", if_rev: Optional[str] = None) -> None:
        """Remove its file and stored cover; the images made with it are kept. With ``if_rev``, only
        if it still has that revision (else ``Conflict``)."""
        with self._lock:
            if char.path is not None:
                self._check_rev(char.path.parent.parent, char.id, if_rev)
            characters.delete(char)
        self.events.emit("character_deleted", character=char, source=source)

    # ------------------------------------------------------------------ LoRA packs
    def save_pack(self, pack: Pack, folder: Optional[Path] = None, source: str = "desktop") -> Pack:
        with self._lock:
            created = not pack.id
            pack = lorapacks.save(pack, Path(folder) if folder else self.packs_dir())
        self.events.emit("pack_saved", pack=pack, created=created, source=source)
        return pack

    def delete_pack(self, pack: Pack, source: str = "desktop") -> None:
        with self._lock:
            lorapacks.delete(pack)
        self.events.emit("pack_deleted", pack=pack, source=source)

    # ------------------------------------------------------------------ config
    def update_config(self, changes: Dict[str, Any], source: str = "desktop") -> str:
        """Write ``changes`` (Settings fields) into the config file in place; returns its new text."""
        with self._lock:
            text = update_config(self.config_file, changes)
        self.events.emit("config_changed", changes=dict(changes), text=text, source=source)
        return text


# ====================================================================== image index
class CursorExpired(Exception):
    """The cursor is from another server run, or older than the change log keeps: list everything."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ImageIndex:
    """Every image in the output folder and in each character's output folder (deleted characters'
    included, as the window shows them), keyed by a root-tagged id. Metadata is cached by
    (path, size, mtime) in ``cache_file``, so a rescan only stats files.

    Every add and remove gets the next number of a change counter; ``cursor`` is ``<run>.<number>``,
    where the run id changes each time the index is created, so a cursor from an earlier run is
    refused (``CursorExpired``) instead of misread. ``changes(cursor)`` lists what changed since.

    Feed it with ``attach(library_events, runner_events)`` and call ``scan()`` for changes made
    elsewhere (CLI, file manager). Events: ``image_added`` (entry, seq), ``image_removed`` (id, sha256, seq).
    """

    def __init__(self, library: Library, cache_file: Path = INDEX_CACHE, log_size: int = 10000) -> None:
        self.library = library
        self.cache_file = Path(cache_file)
        self.events = Events()
        self.run = uuid.uuid4().hex[:8]
        self._lock = threading.RLock()
        self._entries: Dict[str, dict] = {}   # id -> entry
        self._paths: Dict[str, str] = {}      # id -> absolute path
        self._log: Deque[dict] = collections.deque(maxlen=log_size)
        self._seq = 0
        self._cache: Dict[str, dict] = {}
        self._cache_loaded = False
        self._cache_dirty = False
        self._scanned = False

    # ------------------------------------------------------------------ ids
    def roots(self) -> List[Tuple[str, Path]]:
        """(id prefix, folder) for the output folder and each character output folder that exists.
        A folder reachable both ways counts once, as the output folder."""
        out: List[Tuple[str, Path]] = []
        seen = set()
        cands = [("out", self.library.out_dir())]
        cands += [(f"char/{d.parent.name}", d) for d in characters.output_dirs(self.library.characters_dir())]
        for prefix, d in cands:
            try:
                key = d.resolve()
            except OSError:
                continue
            if key not in seen and d.is_dir():
                seen.add(key)
                out.append((prefix, d))
        return out

    def image_id(self, path: Path) -> Optional[str]:
        """The id of the image at ``path``, or None if it isn't in one of the roots."""
        try:
            p = Path(path).resolve()
        except OSError:
            return None
        for prefix, d in self.roots():
            try:
                rel = p.relative_to(d.resolve())
            except ValueError:
                continue
            if len(rel.parts) == 1:  # the folders are listed flat, as the window does
                return f"{prefix}/{rel.as_posix()}"
        return None

    def image_path(self, image_id: str) -> Optional[Path]:
        """The file for ``image_id`` if the id is well formed and it exists inside its root.
        Never trusts the id: no ``..``, no absolute parts, must resolve inside the root."""
        if not isinstance(image_id, str) or "\\" in image_id or "\x00" in image_id:
            return None
        parts = image_id.split("/")
        if parts[0] == "out" and len(parts) == 2:
            root, name = self.library.out_dir(), parts[1]
        elif parts[0] == "char" and len(parts) == 3:
            cid, name = parts[1], parts[2]
            if not cid or cid != Path(cid).name or cid.startswith("."):
                return None
            root = self.library.characters_dir() / cid / characters.OUTPUT
        else:
            return None
        if not name or name != Path(name).name or name.startswith(".") or \
                Path(name).suffix.lower() not in IMAGE_SUFFIXES:
            return None
        try:
            p = (root / name).resolve()
            p.relative_to(root.resolve())
        except (OSError, ValueError):
            return None
        return p if p.is_file() else None

    # ------------------------------------------------------------------ reading
    @property
    def cursor(self) -> str:
        with self._lock:
            return f"{self.run}.{self._seq}"

    def listing(self) -> List[dict]:
        """Every entry, newest first (scans first if it hasn't yet)."""
        with self._lock:
            if not self._scanned:
                self.scan()
            return sorted(self._entries.values(), key=lambda e: e["mtime"], reverse=True)

    def snapshot(self) -> Tuple[List[dict], str]:
        """``listing()`` and the cursor it is current at, taken together (scans first if needed)."""
        with self._lock:
            return self.listing(), self.cursor

    def changes(self, cursor: str, limit: int = 500) -> Tuple[List[dict], str, bool]:
        """Changes after ``cursor``: ([{seq, op: add|remove, id, entry|sha256}], next cursor, more?).
        Raises ``CursorExpired`` for a cursor of another run, or older than the kept log."""
        run, _, num = str(cursor).partition(".")
        if run != self.run or not num.isdigit():
            raise CursorExpired(cursor)
        since = int(num)
        with self._lock:
            if since > self._seq:
                raise CursorExpired(cursor)
            oldest = self._log[0]["seq"] if self._log else self._seq + 1
            if since + 1 < oldest and since < self._seq:
                raise CursorExpired(cursor)
            out = [c for c in self._log if c["seq"] > since][:max(1, limit)]
            last = out[-1]["seq"] if out else since
            return [dict(c) for c in out], f"{self.run}.{last}", last < self._seq

    def get(self, image_id: str) -> Optional[dict]:
        with self._lock:
            e = self._entries.get(image_id)
            return dict(e) if e else None

    # ------------------------------------------------------------------ updating
    def attach(self, library_events: Events, runner_events: Optional[Events] = None) -> None:
        library_events.subscribe(self._on_library)
        if runner_events is not None:
            runner_events.subscribe(self._on_runner)

    def _on_library(self, ev: Event) -> None:
        if ev["type"] == "images_trashed":
            for path, _entry in ev["moved"]:
                self.remove_path(path)
        elif ev["type"] == "images_restored":
            for _entry, path in ev["restored"]:
                self.add_path(path)

    def _on_runner(self, ev: Event) -> None:
        if ev["type"] == "image_saved":
            self.add_path(ev["path"])

    def scan(self) -> int:
        """Bring the index in line with the folders: logs an add for each new or changed file and
        a remove for each one gone. Returns the number of changes."""
        with self._lock:
            self._load_cache()
            found: Dict[str, Path] = {}
            for prefix, d in self.roots():
                try:
                    files = [p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
                except OSError:
                    continue
                for p in files:
                    found[f"{prefix}/{p.name}"] = p
            n = 0
            for iid in [i for i in self._entries if i not in found]:
                self._remove(iid)
                n += 1
            for iid, p in found.items():
                old = self._entries.get(iid)
                entry = self._entry(iid, p, old)
                if entry is None:
                    continue
                if old is None or old["sha256"] != entry["sha256"] or old["mtime"] != entry["mtime"]:
                    if old is not None:
                        self._remove(iid)
                    self._add(iid, p, entry)
                    n += 1
            self._scanned = True
            self._save_cache()
            return n

    def add_path(self, path: Path) -> Optional[dict]:
        """Index one new or changed image. Ignored until the first ``scan()``, which finds it anyway."""
        with self._lock:
            if not self._scanned:
                return None
            iid = self.image_id(Path(path))
            if iid is None:
                return None
            entry = self._entry(iid, Path(path), None)
            if entry is None:
                return None
            if iid in self._entries:
                self._remove(iid)
            self._add(iid, Path(path), entry)
            self._save_cache()
            return entry

    def remove_path(self, path: Path) -> None:
        with self._lock:
            p = os.path.realpath(path)
            iid = next((i for i, q in self._paths.items() if q == p), None)
            if iid is not None:
                self._remove(iid)

    def _add(self, iid: str, path: Path, entry: dict) -> None:
        self._entries[iid] = entry
        self._paths[iid] = os.path.realpath(path)
        self._seq += 1
        self._log.append({"seq": self._seq, "op": "add", "id": iid, "entry": entry})
        self.events.emit("image_added", entry=entry, seq=self._seq)

    def _remove(self, iid: str) -> None:
        entry = self._entries.pop(iid)
        self._paths.pop(iid, None)
        self._seq += 1
        self._log.append({"seq": self._seq, "op": "remove", "id": iid, "sha256": entry["sha256"]})
        self.events.emit("image_removed", id=iid, sha256=entry["sha256"], seq=self._seq)

    def _entry(self, iid: str, path: Path, old: Optional[dict]) -> Optional[dict]:
        """The entry for ``path`` from the cache when its size and mtime match, else read."""
        try:
            st = path.stat()
        except OSError:
            return None
        key = os.path.realpath(path)
        cached = self._cache.get(key)
        if cached and cached.get("size") == st.st_size and cached.get("mtime") == st.st_mtime:
            meta = cached
        else:
            try:
                sha = _sha256(path)
            except OSError:
                return None
            params, char, outfit, w, h = read_header(path)
            meta = {"size": st.st_size, "mtime": st.st_mtime, "sha256": sha, "params": params,
                    "character": char, "outfit": outfit, "width": w, "height": h}
            self._cache[key] = meta
            self._cache_dirty = True
        params = meta["params"]
        return {"id": iid, "character": meta["character"] or None, "outfit": meta["outfit"] or None,
                "size": meta["size"], "mtime": meta["mtime"], "sha256": meta["sha256"],
                "width": meta.get("width", 0), "height": meta.get("height", 0), "params": params,
                "refined": "Denoising strength:" in params or is_refined(str(path), {}),
                "loras": "<lora:" in params}

    def _load_cache(self) -> None:
        if self._cache_loaded:
            return
        self._cache_loaded = True
        try:
            data = json.loads(self.cache_file.read_text())
        except (OSError, ValueError):
            return
        if isinstance(data, dict):
            self._cache = {k: v for k, v in data.items() if isinstance(v, dict)}

    def _save_cache(self) -> None:
        live = set(self._paths.values())
        if len(self._cache) != len(live) or not live.issuperset(self._cache):
            self._cache = {k: v for k, v in self._cache.items() if k in live}
            self._cache_dirty = True
        if not self._cache_dirty:
            return
        self._cache_dirty = False
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_file.with_name(f".{self.cache_file.name}.tmp")
            tmp.write_text(json.dumps(self._cache))
            os.replace(tmp, self.cache_file)
        except OSError:
            logging.warning("could not write the image index cache %s", self.cache_file)


# ====================================================================== job requests
class RequestError(ValueError):
    """A request from a client that can't be carried out; the message says why (safe to show the sender)."""


class JobRequestError(RequestError):
    """A job request that can't be run."""


_INT_FIELDS = {"width": (64, 8192), "height": (64, 8192), "steps": (1, 1000), "ref_steps": (1, 1000)}
_FLOAT_FIELDS = {"cfg": (0.0, 100.0), "ref_cfg": (0.0, 100.0), "upscale_by": (0.1, 8.0), "denoise": (0.0, 1.0)}
_NAME_FIELDS = ("diffusion_model", "checkpoint", "vae", "text_encoder", "sampler", "scheduler", "ref_sampler",
                "ref_scheduler", "upscale_model")
_TEXT_FIELDS = ("pos_template", "neg_template")
# Config fields a phone may see and change: never paths or the engine section.
CONFIG_FIELDS = ("pos_template", "neg_template", "diffusion_model", "checkpoint", "loras", "disabled_loras", "vae",
                 "text_encoder", "width", "height", "steps", "cfg", "sampler", "scheduler", "ref_steps", "ref_cfg",
                 "ref_sampler", "ref_scheduler", "denoise", "upscale_by", "upscale_model")
MAX_TEXT = 20000  # characters in one text field


def _clean_text(v: Any, what: str, multiline: bool, err=RequestError) -> str:
    """``v`` as text: no control characters (newlines only where ``multiline``), at most ``MAX_TEXT`` long."""
    if not isinstance(v, str):
        raise err(f"{what} must be text")
    if len(v) > MAX_TEXT:
        raise err(f"{what} is too long")
    bad = [ch for ch in v if (ord(ch) < 32 and not (multiline and ch in "\n\t")) or ord(ch) == 127]
    if bad:
        raise err(f"{what} has control characters" + ("" if multiline else " (or a line break)"))
    return v


def _number(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise JobRequestError(f"{what} must be a number")
    return float(v)


def _lora_name(v: Any, err=JobRequestError) -> str:
    """A LoRA name as config / TOML chains can hold it: one line, no comma, not starting with "!"."""
    if not isinstance(v, str) or not v.strip():
        raise err("a LoRA name must be text")
    name = _clean_text(v.strip(), "a LoRA name", multiline=False, err=err)
    if "," in name or name.startswith("!"):
        raise err(f"LoRA name {name!r} can't contain a comma or start with !")
    return name


def _lora_list(v: Any, what: str, err=JobRequestError) -> List[Tuple[str, float]]:
    if not isinstance(v, list):
        raise err(f"{what} must be a list of [name, strength]")
    out = []
    for x in v:
        if not (isinstance(x, list) and len(x) == 2):
            raise err(f"{what} must be a list of [name, strength]")
        out.append((_lora_name(x[0], err), _number(x[1], "a LoRA strength")))
    return out


def _disabled_list(v: Any, what: str, err=JobRequestError) -> List[Tuple[int, str, float]]:
    if not isinstance(v, list):
        raise err(f"{what} must be a list of [position, name, strength]")
    out = []
    for x in v:
        if not (isinstance(x, list) and len(x) == 3):
            raise err(f"{what} must be a list of [position, name, strength]")
        pos = _number(x[0], "a LoRA position")
        if pos != int(pos) or pos < 0:
            raise err("a LoRA position must be a whole number, 0 or more")
        out.append((int(pos), _lora_name(x[1], err), _number(x[2], "a LoRA strength")))
    return out


def _overrides(raw: Any, fields: Tuple[str, ...] = FORM_FIELDS, what: str = "settings",
               err=JobRequestError, allow_unset: bool = False) -> Dict[str, Any]:
    """Validated Settings values from a client's object, ``fields`` only. With ``allow_unset``,
    null unsets a field (the workflow's value applies)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise err(f"{what} must be an object")
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        if k not in fields:
            raise err(f"{what}.{k} can't be set here")
        if v is None and allow_unset:
            out[k] = None
        elif k in _TEXT_FIELDS:
            out[k] = _clean_text(v, k, multiline=True, err=err)
        elif k in _INT_FIELDS:
            lo, hi = _INT_FIELDS[k]
            n = _number(v, k)
            if n != int(n) or not lo <= n <= hi:
                raise JobRequestError(f"{k} must be a whole number from {lo} to {hi}")
            out[k] = int(n)
        elif k in _FLOAT_FIELDS:
            lo, hi = _FLOAT_FIELDS[k]
            n = _number(v, k)
            if not lo <= n <= hi:
                raise JobRequestError(f"{k} must be from {lo:g} to {hi:g}")
            out[k] = n
        elif k in _NAME_FIELDS:
            if v is not None and (not isinstance(v, str) or not v.strip()):
                raise err(f"{k} must be a name")
            out[k] = _clean_text(v, k, multiline=False, err=err) if v is not None else None
        elif k == "loras":
            out[k] = _lora_list(v, "loras", err)
        elif k == "disabled_loras":
            out[k] = (_disabled_list(v, "disabled_loras", err) or None) if v is not None else None
    return out


def config_changes(raw: Any) -> Dict[str, Any]:
    """Validated config changes from a client (``CONFIG_FIELDS`` only; null unsets a field)."""
    changes = _overrides(raw, CONFIG_FIELDS, "config", RequestError, allow_unset=True)
    if not changes:
        raise RequestError("no changes")
    return changes


_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def _opt_text(d: dict, key: str, what: str, multiline: bool = True) -> str:
    v = d.get(key, "")
    return "" if v is None else _clean_text(v, f"{what}.{key}", multiline)


def _chain_fields(d: dict, what: str) -> Tuple[List[Tuple[str, float]], List[Tuple[int, str, float]]]:
    loras = _lora_list(d.get("loras") or [], f"{what}.loras", RequestError)
    disabled = _disabled_list(d.get("disabled_loras") or [], f"{what}.disabled_loras", RequestError)
    return loras, disabled


def character_from_json(data: Any, cid: str = "", existing: Optional[Character] = None
                        ) -> Tuple[Character, Dict[str, str]]:
    """A Character from a client's JSON (``server.character_json`` shape, without rev / has_cover),
    for id ``cid`` ("" = new). Outfits with no id get one (``new_outfit_id``); a client may tag
    them with ``client_id`` and gets back {client_id: id}. The cover and path come from ``existing``.
    Raises ``RequestError``."""
    if not isinstance(data, dict):
        raise RequestError("a character must be an object")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise RequestError("a character needs a name")
    name = _clean_text(name.strip(), "name", multiline=False)
    tags = data.get("tags") or []
    if not isinstance(tags, list):
        raise RequestError("tags must be a list of text")
    tags = [_clean_text(t, "a tag", multiline=False).strip() for t in tags]
    loras, disabled = _chain_fields(data, "character")
    raw_outfits = data.get("outfits") or []
    if not isinstance(raw_outfits, list):
        raise RequestError("outfits must be a list")
    outfits: List[Outfit] = []
    mapping: Dict[str, str] = {}
    pending: List[Tuple[int, dict]] = []
    for i, o in enumerate(raw_outfits):
        if not isinstance(o, dict):
            raise RequestError("each outfit must be an object")
        oname = o.get("name")
        if not isinstance(oname, str) or not oname.strip():
            raise RequestError("each outfit needs a name")
        ol, od = _chain_fields(o, f"outfit {oname!r}")
        outfit = Outfit(id=o.get("id") or "", name=_clean_text(oname.strip(), "outfit name", multiline=False),
                        prompt=_opt_text(o, "prompt", "outfit"), negative=_opt_text(o, "negative", "outfit"),
                        loras=ol, disabled_loras=od)
        if outfit.id:
            known = {x.id for x in existing.outfits} if existing else set()
            if not isinstance(outfit.id, str) or outfit.id == characters.NO_OUTFIT or \
                    not (_ID.fullmatch(outfit.id) or outfit.id in known):
                raise RequestError(f"bad outfit id {outfit.id!r}")
        else:
            pending.append((i, o))
        outfits.append(outfit)
    ids = [o.id for o in outfits if o.id]
    if len(ids) != len(set(ids)):
        raise RequestError("two outfits have the same id")
    for i, o in pending:  # after the given ids are known, so new ones don't clash with them
        new = characters.new_outfit_id([x for x in outfits if x.id], outfits[i].name)
        outfits[i] = dataclasses.replace(outfits[i], id=new)
        client = o.get("client_id")
        if isinstance(client, str) and client:
            mapping[client] = new
    default = data.get("default_outfit")
    if default is not None and (not isinstance(default, str) or default not in {o.id for o in outfits} | set(mapping)):
        raise RequestError(f"default_outfit {default!r} isn't one of its outfits")
    default = mapping.get(default, default) if default else None
    char = Character(id=cid, name=name, prompt=_opt_text(data, "prompt", "character"),
                     negative=_opt_text(data, "negative", "character"), loras=loras, disabled_loras=disabled,
                     description=_opt_text(data, "description", "character"), tags=[t for t in tags if t],
                     notes=_opt_text(data, "notes", "character"), outfits=outfits, default_outfit=default,
                     cover=existing.cover if existing else None, path=existing.path if existing else None)
    return char, mapping


def pack_from_json(data: Any, pid: str = "") -> Pack:
    """A LoRA pack from a client's JSON ({name, description, chain: [[name, strength, enabled]]})."""
    if not isinstance(data, dict):
        raise RequestError("a pack must be an object")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise RequestError("a pack needs a name")
    chain_raw = data.get("chain") or []
    if not isinstance(chain_raw, list):
        raise RequestError("chain must be a list of [name, strength, enabled]")
    chain = []
    for x in chain_raw:
        if not (isinstance(x, list) and len(x) == 3 and isinstance(x[2], bool)):
            raise RequestError("chain must be a list of [name, strength, enabled]")
        chain.append((_lora_name(x[0], RequestError), _number(x[1], "a LoRA strength"), x[2]))
    return Pack(id=pid, name=_clean_text(name.strip(), "name", multiline=False),
                description=_opt_text(data, "description", "pack", multiline=False), chain=chain)


def _text(req: dict, key: str) -> Optional[str]:
    v = req.get(key)
    if v is None:
        return None
    if not isinstance(v, str):
        raise JobRequestError(f"{key} must be text")
    return v.strip() or None


def _flag(req: dict, key: str, default: bool) -> bool:
    v = req.get(key, default)
    if not isinstance(v, bool):
        raise JobRequestError(f"{key} must be true or false")
    return v


def _seed(req: dict) -> int:
    v = req.get("seed")
    if v is None:
        return random.randint(0, MAX_SEED)
    n = _number(v, "seed")
    if n != int(n) or not 0 <= n <= MAX_SEED:
        raise JobRequestError(f"seed must be a whole number from 0 to {MAX_SEED}")
    return int(n)


def job_from_request(req: Any, library: Library, index: ImageIndex, source: str) -> Job:
    """A GenerateJob or RefineJob from a request (see notes: ``{"kind": "generate"|"refine", ...}``),
    built as the window builds one from its form: the config's settings with every form field
    filled in, plus the request's overrides. The character and outfit are looked up by id and the
    output folder is always the server's choice. Raises ``JobRequestError``."""
    if not isinstance(req, dict):
        raise JobRequestError("the request must be an object")
    kind = req.get("kind")
    if kind not in ("generate", "refine"):
        raise JobRequestError('kind must be "generate" or "refine"')
    use_template = _flag(req, "use_template", True)
    s = effective_settings(library.settings())
    if not use_template:
        s = dataclasses.replace(s, pos_template=None, neg_template=None)
    s = dataclasses.replace(s, **_overrides(req.get("settings")))
    prompt, negative, seed = _text(req, "prompt") or "", _text(req, "negative"), _seed(req)
    folder = library.characters_dir()

    if kind == "refine":
        image = req.get("image")
        path = index.image_path(image) if isinstance(image, str) else None
        if path is None:
            raise JobRequestError(f"no image {image!r}")
        cid = read_params(path)[1]
        out_dir = characters.output_dir(folder, cid or None) or library.out_dir()
        return RefineJob(path, s, prompt, negative, seed, use_template, _flag(req, "use_image_models", False),
                         out_dir, source=source)

    count = req.get("count", 1)
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_COUNT:
        raise JobRequestError(f"count must be a whole number from 1 to {MAX_COUNT}")
    char: Optional[Character] = None
    outfit: Optional[Outfit] = None
    cid = req.get("character")
    if cid is not None:
        if not isinstance(cid, str) or characters.output_dir(folder, cid) is None:
            raise JobRequestError(f"no character {cid!r}")
        try:
            char = characters.load(folder / cid / characters.FILE)
        except (OSError, ValueError) as e:
            raise JobRequestError(f"character {cid!r} can't be read: {e}") from None
        oid = req.get("outfit")
        if oid is None:
            outfit = char.default()
        elif oid == characters.NO_OUTFIT:
            outfit = None
        else:
            outfit = char.outfit(oid) if isinstance(oid, str) else None
            if outfit is None:
                raise JobRequestError(f"{char.name} has no outfit {oid!r}")
    elif req.get("outfit") not in (None, characters.NO_OUTFIT):
        raise JobRequestError("an outfit needs a character")
    out_dir = (char.output_dir() if char else None) or library.out_dir()
    return GenerateJob(s, prompt, negative, seed, count, use_template, _flag(req, "upscale", False), out_dir,
                       char, outfit, source=source)
