"""PySide6 GUI: a character studio around the CLI's generation pipeline.

The ``Engine`` lives on a worker thread for the life of the window, so models stay
loaded between generations. Jobs are queued; Cancel interrupts the running one
through ``Engine.interrupt()`` and drops the queue. Each job is built the same way
as in generate.py: settings -> ``characters.compose`` -> ``resolve_names`` ->
``populate`` -> ``Engine.generate`` -> ``pipeline.save_images``.

The config file is the form's storage: the form shows its values (a value it leaves
unset shows the workflow's), and every change is written back into it in place
(``settings.update_config``), like the Discord bot's slash commands do. So the CLI
and the bot use what the GUI shows, and edits made elsewhere show up here (the file
is watched). The prompt, negative, seed mode and active character are the window's
own (QSettings).

Layout: an icon rail switches between Generate (settings | viewer with a filmstrip |
details and queue), Characters (``gui_characters``), Gallery (searchable grid |
details), Settings (``gui_settings``) and Recently deleted (``gui_trash``). Clicking a
character opens the Gallery page scoped to it (its images, Refined first). The look lives
in ``theme`` and ``widgets``.

Deleting an image (its hover button in the Gallery, or Delete on the selected ones) moves
it to the trash folder (``trash``); the Recently deleted page restores it or deletes it for good.

Images are saved to the output folder, or a character's own ``output`` folder for images
made with one; the history (filmstrip and gallery) shows all of those folders.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import queue
import random
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import (QFileSystemWatcher, QItemSelectionModel, QModelIndex, QRectF, QRegularExpression,
                            QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal)
from PySide6.QtGui import (QAction, QDesktopServices, QFont, QGuiApplication, QImage, QImageReader, QKeySequence,
                           QPainter, QPainterPath, QPixmap, QRegularExpressionValidator, QStandardItem,
                           QStandardItemModel)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListView,
                               QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QScrollArea, QSizePolicy, QSpinBox,
                               QSplitter, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from . import characters, lorapacks, theme
from .characters import Character, Outfit
from .engine import Engine, WorkflowError, find_comfy_dir
from .gui_lorapacks import PackMenu
from .gui_characters import CharactersPage, CoverRole, draw_cover, load_cover, placeholder_cover
from .gui_settings import DEFAULT_PATHS, SettingsPage
from .gui_trash import TrashPage
from .pipeline import copy_workflow, find_installed, inherit, load_source, save_images, stamp
from .settings import (DEFAULT_IMG2IMG_WORKFLOW, DEFAULT_TXT2IMG_WORKFLOW, PROJECT_DIR, Settings, config_path,
                       effective_settings, load_settings, merge_chain, missing_models, populate, resolve_names,
                       split_chain, update_config)
from .widgets import (ZOOM_PRESETS, BadgeRole, Card, CharacterRole, OutfitRole, DetailsPanel, ElidedLabel, HistoryFilter,
                      ImageCanvas, Lightbox, LoraChain, ParamsRole, PathRole, ProgressCard, SeedRole, Stepper, Switch,
                      ThumbDelegate, ThumbGrid, ThumbRole, button, display_name, field, icon_button, is_refined,
                      item_badges, item_characters, item_outfit, label, no_buttons, parse_parameters, section_label, set_tone, synced_slider, vline, zoom_text)
from .trash import Trash
from .workflow import get_loras, load_workflow

APP_NAME = "anima-generator"
PAGE_GENERATE, PAGE_CHARACTERS, PAGE_GALLERY, PAGE_SETTINGS, PAGE_TRASH = range(5)
# Settings fields the Generate form edits (and saves to the config file).
FORM_FIELDS = ("diffusion_model", "vae", "text_encoder", "loras", "disabled_loras", "width", "height", "steps", "cfg", "sampler", "scheduler",
               "upscale_by", "upscale_model", "denoise", "ref_steps")
NEEDS_LISTS = ("diffusion_model", "vae", "text_encoder", "loras", "disabled_loras", "sampler", "scheduler", "upscale_model")  # combos, filled on ready
THUMB = 256          # size thumbnails are loaded at (short side; sharp up to the gallery's top zoom)
HISTORY_LIMIT = 300  # newest images loaded from each folder at startup
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
MAX_SEED = 2**32 - 1
ASPECTS = (("1:1", 1024, 1024), ("7:9", 896, 1152), ("2:3", 832, 1216), ("16:9", 1344, 768))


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
    slots: List[Tuple[Character, Optional[Outfit]]] = dc_field(default_factory=list)  # characters, in order
    id: int = 0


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
    id: int = 0


class _Cancelled(Exception):
    pass


class Worker(QThread):
    """Owns the Engine. Starts ComfyUI, then runs queued jobs until ``stop()``."""

    ready = Signal(dict)            # name lists: models, loras, vaes, text_encoders, upscalers, samplers, schedulers
    lists_refreshed = Signal(dict)  # the same, after refresh_lists() ({} if the rescan failed)
    start_failed = Signal(str)
    state = Signal(bool, int)       # busy, jobs waiting
    job_started = Signal(int)       # job id
    status = Signal(str)
    progress = Signal(int, int)     # value, max (max 0: busy indicator)
    image_ready = Signal(str, QImage)
    warning = Signal(str)
    error = Signal(str, str)        # message, details
    job_finished = Signal(str)

    def __init__(self, comfy_dir: Optional[str], verbose: bool = False, fast_disk: bool = False) -> None:
        super().__init__()
        self.engine = Engine(comfy_dir, verbose=verbose, fast_disk=fast_disk)
        self._queue: "queue.Queue" = queue.Queue()
        self._next_id = 1
        self._cancel_below = 0   # jobs with an id below this are cancelled
        self._current: Optional[int] = None
        self._label = ""
        self._node = ""

    # ---------------------------------------------------------- GUI thread
    def submit(self, job) -> None:
        job.id = self._next_id
        self._next_id += 1
        self._queue.put(job)
        self.state.emit(self._current is not None, self._queue.qsize())

    def cancel(self) -> None:
        """Cancel the running job and everything queued."""
        self._cancel_below = self._next_id
        self._drain()
        if self._current is not None:
            self.engine.interrupt()  # only once started: interrupt() imports ComfyUI
        self.state.emit(self._current is not None, 0)

    def stop(self) -> None:
        self.cancel()
        self._queue.put(None)

    def refresh_lists(self) -> None:
        """Rescan the model folders on a short-lived thread (the worker may be busy with a job)
        and emit ``lists_refreshed``."""
        def scan() -> None:
            try:
                self.engine.rescan()
                self.lists_refreshed.emit(self._lists())
            except Exception as ex:
                logging.exception("rescanning the model folders failed")
                self.error.emit(f"Could not refresh the model lists: {type(ex).__name__}: {ex}", "")
                self.lists_refreshed.emit({})
        threading.Thread(target=scan, name="rescan-models", daemon=True).start()

    def _lists(self) -> dict:
        e = self.engine
        return {
            "models": e.list_models("diffusion_models"), "loras": e.list_models("loras"),
            "vaes": e.list_models("vae"), "text_encoders": e.list_models("text_encoders"),
            "upscalers": e.list_models("upscale_models"),
            "samplers": e.samplers(), "schedulers": e.schedulers(),
        }

    def _drain(self) -> None:
        try:
            while True:
                if self._queue.get_nowait() is None:
                    self._queue.put(None)
                    return
        except queue.Empty:
            pass

    # ---------------------------------------------------------- worker thread
    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            self.status.emit("Starting ComfyUI…")
            self.engine.start()
            self.ready.emit(self._lists())
            self.status.emit(f"ComfyUI ready · started in {time.perf_counter() - t0:.1f} s")
        except Exception as ex:
            logging.exception("ComfyUI failed to start")
            self.start_failed.emit(f"{type(ex).__name__}: {ex}")
            return
        try:
            while True:
                job = self._queue.get()
                if job is None:
                    break
                if job.id < self._cancel_below:
                    continue
                self._current = job.id
                self.job_started.emit(job.id)
                self.state.emit(True, self._queue.qsize())
                t0 = time.perf_counter()
                try:
                    n = self._run_generate(job) if isinstance(job, GenerateJob) else self._run_refine(job)
                    self.job_finished.emit(f"Done: {n} image{'s' if n != 1 else ''} in "
                                           f"{time.perf_counter() - t0:.1f} s")
                except _Cancelled:
                    self.job_finished.emit("Cancelled")
                except WorkflowError as ex:
                    if job.id < self._cancel_below:
                        self.job_finished.emit("Cancelled")
                    else:
                        msg = str(ex)
                        self.error.emit(msg.split("\n", 1)[0], msg)
                        self.job_finished.emit("Failed")
                except Exception as ex:
                    logging.exception("job failed")
                    self.error.emit(f"{type(ex).__name__}: {ex}", "")
                    self.job_finished.emit("Failed")
                finally:
                    self._current = None
                    self.progress.emit(0, 1)
                    self.state.emit(False, self._queue.qsize())
        finally:
            self.engine.shutdown()

    def _check(self, job) -> None:
        if job.id < self._cancel_below:
            raise _Cancelled()

    def _generate(self, job, wf: dict, label: str, images: Optional[dict] = None):
        self._check(job)
        self._label, self._node = label, ""
        self.status.emit(label)
        self.progress.emit(0, 0)
        missing = missing_models(wf)
        if missing:
            raise WorkflowError("; ".join(missing))
        return self.engine.generate(wf, progress=self._progress_cb(wf), images=images)

    def _progress_cb(self, wf: dict) -> Callable[[dict], None]:
        def cb(ev: dict) -> None:
            if ev["event"] == "executing" and ev.get("node"):
                node = wf.get(str(ev["node"]), {})
                self._node = node.get("_meta", {}).get("title") or node.get("class_type", "")
                self.status.emit(f"{self._label} · {self._node}")
                self.progress.emit(0, 0)
            elif ev["event"] == "progress":
                self.progress.emit(int(ev["value"]), int(ev["max"]))
                self.status.emit(f"{self._label} · {self._node} {ev['value']}/{ev['max']}")
        return cb

    def _emit_saved(self, paths: List[Path], images: list) -> None:
        for path, img in zip(paths, images):
            self.image_ready.emit(str(path), pil_to_qimage(img))

    def _run_generate(self, job: GenerateJob) -> int:
        base = load_workflow(job.settings.workflow or DEFAULT_TXT2IMG_WORKFLOW)
        s, prompt, negative = characters.compose_group(job.settings, job.slots, job.prompt, job.negative,
                                                       get_loras(base), characters.group_lora_scale(job.settings),
                                                       characters.group_layout(job.settings))
        s = resolve_names(s, self.engine.list_models)
        i2i = load_workflow(s.img2img_workflow or DEFAULT_IMG2IMG_WORKFLOW) if job.upscale else None
        text = characters.group_png_text(job.slots)
        n = 0
        for i in range(job.count):
            seed = (job.seed + i) % (MAX_SEED + 1)
            label = f"Image {i + 1}/{job.count}" if job.count > 1 else "Generating"
            wf = populate(copy_workflow(base), s, prompt, negative, seed, use_template=job.use_template)
            result = self._generate(job, wf, f"{label} (seed {seed})")
            paths = save_images(result.images, result.workflow, job.out_dir, f"{stamp()}_{seed}", text=text)
            self._emit_saved(paths, result.images)
            n += len(paths)
            for path, img in zip(paths, result.images) if i2i else ():
                wf2 = populate(copy_workflow(i2i), s, prompt, negative, seed, image_name=path.name,
                               image_size=img.size, use_template=job.use_template)
                up = self._generate(job, wf2, f"{label} · upscale", images={path.name: img})
                saved = save_images(up.images, up.workflow, job.out_dir, f"{path.stem}_up", img.size, text)
                self._emit_saved(saved, up.images)
                n += len(saved)
        return n

    def _run_refine(self, job: RefineJob) -> int:
        src = load_source(job.path)
        s = resolve_names(job.settings, self.engine.list_models)
        s = inherit(s, src, keep_model=not job.use_image_models, keep_loras=not job.use_image_models,
                    list_files=self.engine.list_models, warn=self.warning.emit)
        if src.positive is not None:
            prompt, negative, use_template = src.positive, src.negative, False
        else:
            self.warning.emit(f"{job.path.name}: no prompt stored in the image; using the form's")
            prompt, negative, use_template = job.prompt, job.negative, job.use_template
        seed = src.seed if src.seed is not None else job.seed
        wf = populate(load_workflow(s.img2img_workflow or DEFAULT_IMG2IMG_WORKFLOW), s, prompt, negative, seed,
                      image_name=job.path.name, image_size=src.image.size, use_template=use_template)
        result = self._generate(job, wf, f"Refining {job.path.name}", images={job.path.name: src.image})
        paths = save_images(result.images, result.workflow, job.out_dir, f"{stamp()}_{seed}_{job.path.stem}_up",
                            src.image.size, src.text())
        self._emit_saved(paths, result.images)
        return len(paths)


def pil_to_qimage(img) -> QImage:
    img = img.convert("RGB")
    data = img.tobytes()
    return QImage(data, img.width, img.height, 3 * img.width, QImage.Format.Format_RGB888).copy()


class ThumbLoader(QThread):
    """Loads history thumbnails (and their stored parameters and character) off the GUI thread."""

    loaded = Signal(str, QImage, str, object)

    def __init__(self, paths: List[Path]) -> None:
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        for p in self.paths:
            if self.isInterruptionRequested():
                return
            image, (params, slots) = load_thumbnail(p)
            self.loaded.emit(str(p), image, params, slots)


def read_params(path: Path) -> tuple:
    """The image's A1111 ``parameters`` text ("" if none) and its characters as (character id,
    outfit id or None) pairs, in order (``characters.read_group_text``). PIL reads only the
    header here; ``QImageReader.text`` would turn the newlines into spaces."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            info = dict(im.info)
    except OSError:
        return "", ()
    params = info.get("parameters")
    return params if isinstance(params, str) else "", tuple(characters.read_group_text(info))


def load_thumbnail(path: Path):
    info = read_params(path)
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid():
        reader.setScaledSize(size.scaled(THUMB, THUMB, Qt.AspectRatioMode.KeepAspectRatioByExpanding))
    return reader.read(), info


# ====================================================================== window
class _Resizing(QWidget):
    """A plain widget that reports its width when resized."""

    def __init__(self, on_resize: Callable[[int], None]) -> None:
        super().__init__()
        self._on_resize = on_resize

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._on_resize(event.size().width())


class MainWindow(QMainWindow):
    def __init__(self, config: Optional[str], comfy_dir: Optional[str], verbose: bool,
                 fast_disk: bool = False) -> None:
        super().__init__()
        self.setWindowTitle("Anima Generator")
        self.setAcceptDrops(True)
        self.qs = QSettings(APP_NAME, APP_NAME)
        self.config_arg = config
        self.config_error: Optional[str] = None
        try:
            self.config_file = config_path(config)
        except FileNotFoundError as e:
            self.config_file, self.config_error = Path(config).expanduser(), str(e)
        self.raw = Settings()          # the config file's values
        self.cfg = Settings()          # the same, with every form field filled in (see effective_settings)
        self.snapshot: Dict[str, object] = {}  # form field -> value as last read or written
        self.pending: Dict[str, object] = {}   # changes waiting to be written
        self._last_text: Optional[str] = None  # the file as we last read or wrote it
        self._loading = False
        self._read_config(report=False)
        self._chars: List[Optional[Character]] = [None, None]  # the prompt card's character slots
        self._outfits: List[Optional[Outfit]] = [None, None]   # ... and their outfits (None: base prompt alone)
        self.gallery_char: Optional[str] = None  # the Gallery page shows only this character's images
        self.gallery_outfit: Optional[str] = None  # ... and of those only this outfit's (NO_OUTFIT: none)
        self.ready = False
        self.busy = False
        self.queued = 0
        self.lists: Dict[str, List[str]] = {}
        self.items: Dict[str, QStandardItem] = {}  # path -> history item
        self.loaders: List[ThumbLoader] = []
        self.jobs: List[dict] = []                 # queue tab: {id, title, sub, running}
        self.current_path: Optional[str] = None
        self.fs_view: Optional[ImageCanvas] = None  # the fullscreen viewer while open
        self._syncing = False

        self.history = QStandardItemModel(self)
        self.proxy = HistoryFilter(self)
        self.proxy.setSourceModel(self.history)

        self._save_timer = QTimer(self, singleShot=True, interval=400)
        self._save_timer.timeout.connect(self._write_config)
        self.watcher = QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(lambda _p: QTimer.singleShot(150, self._config_changed_on_disk))
        self.watcher.directoryChanged.connect(lambda _p: QTimer.singleShot(150, self._config_changed_on_disk))
        self._watch()

        self._build_actions()
        self._build_ui()
        self._apply_to_form()
        self._connect_autosave()
        self._restore()
        self._scan_history()
        self.trash_page.reload()
        self.characters_page.set_folder(characters.characters_dir(self.raw))
        self._set_character(self.qs.value("character", "") or None, quiet=True)
        self._set_character(self.qs.value("character2", "") or None, quiet=True, slot=1)

        self.worker = Worker(find_comfy_dir(comfy_dir, self.raw.comfy_dir), verbose,
                             fast_disk or bool(self.raw.fast_disk))
        w = self.worker
        w.ready.connect(self._on_ready)
        w.lists_refreshed.connect(self._on_lists_refreshed)
        w.start_failed.connect(self._on_start_failed)
        w.state.connect(self._on_state)
        w.job_started.connect(self._on_job_started)
        w.status.connect(self._on_status)
        w.progress.connect(self.progress_card.set_progress)
        w.image_ready.connect(self._on_image)
        w.warning.connect(lambda m: self.statusBar().showMessage(m, 10000))
        w.error.connect(self._on_error)
        w.job_finished.connect(lambda m: self.statusBar().showMessage(m, 6000))
        w.start()
        if self.config_error:
            QTimer.singleShot(0, lambda: QMessageBox.warning(
                self, "Config file", f"{self.config_error}\n\nUsing the workflow's settings. Changes won't be "
                                     "saved until the file is fixed."))

    # ------------------------------------------------------------------ config file
    def _read_config(self, report: bool = True) -> bool:
        """(Re)load the config file into raw / cfg. False (and the old values kept) if it can't be read."""
        try:
            raw = load_settings(str(self.config_file)) if self.config_file.is_file() else Settings()
        except (FileNotFoundError, ValueError) as e:
            self.config_error = str(e)
            if report:
                self.statusBar().showMessage(f"Config not reloaded: {e}", 10000)
            return False
        if self.config_file.is_file() or not self.config_arg:
            self.config_error = None
        try:
            self._last_text = self.config_file.read_text()
        except OSError:
            self._last_text = None
        self.raw = raw
        self.cfg = effective_settings(raw)
        self.snapshot = {f: getattr(self.cfg, f) for f in FORM_FIELDS}
        legacy = self.qs.value("out_dir", "")  # the output folder used to be a window setting
        self.out_dir = Path(raw.output_dir or legacy or PROJECT_DIR / "output")
        return True

    def _watch(self) -> None:
        """Watch the config file (and its folder, since writes replace the file)."""
        for p in self.watcher.files() + self.watcher.directories():
            self.watcher.removePath(p)
        if self.config_file.is_file():
            self.watcher.addPath(str(self.config_file))
        if self.config_file.parent.is_dir():
            self.watcher.addPath(str(self.config_file.parent))

    def _config_changed_on_disk(self) -> None:
        try:
            text = self.config_file.read_text() if self.config_file.is_file() else None
        except OSError:
            return
        self._watch()
        if text == self._last_text:
            return  # our own write, or a folder change that didn't touch the file
        old_chars, old_out = characters.characters_dir(self.raw), self.out_dir
        if not self._read_config():
            self.settings_page.set_saved("error", self.config_error or "")
            return
        self._apply_to_form()
        new_chars = characters.characters_dir(self.raw) != old_chars
        if new_chars:
            self.characters_page.set_folder(characters.characters_dir(self.raw))
        if self.out_dir != old_out or new_chars:
            self._output_dir_changed()
        self.statusBar().showMessage(f"Reloaded {self.config_file.name}: it was changed outside the app", 6000)

    def _form_values(self) -> Dict[str, object]:
        loras, disabled = split_chain(self.loras.full_chain())
        v = {"diffusion_model": self.model.currentData(), "vae": self.vae.currentData(),
             "text_encoder": self.text_encoder.currentData(),
             "loras": loras, "disabled_loras": disabled or None, "width": self.width_.value(), "height": self.height_.value(),
             "steps": self.steps.value(), "cfg": self.cfg_spin.value(), "sampler": self.sampler.currentData(),
             "scheduler": self.scheduler.currentData(), "upscale_by": self.upscale_by.value(),
             "upscale_model": self.upscale_model.currentData(), "denoise": self.denoise.value(),
             "ref_steps": self.ref_steps.value()}
        if not self.ready:  # the combos are empty until ComfyUI has listed the files
            for k in NEEDS_LISTS:
                v.pop(k)
        return v

    def _form_changed(self, *_args) -> None:
        if self._loading:
            return
        changes = {k: v for k, v in self._form_values().items() if v != self.snapshot.get(k)}
        if changes:
            self.snapshot.update(changes)
            self._queue_write(changes)

    def _queue_write(self, changes: Dict[str, object]) -> None:
        """Apply ``changes`` (Settings fields) now and write them to the config file shortly."""
        self.raw = dataclasses.replace(self.raw, **changes)
        self.cfg = dataclasses.replace(self.cfg, **changes)
        self.pending.update(changes)
        self.settings_page.set_saved("saving")
        self._save_timer.start()

    def _write_config(self) -> None:
        if not self.pending:
            return
        if self.config_error:
            self.settings_page.set_saved("error", self.config_error)
            self.config_label.setText(f"Not saved: {self.config_file.name} has errors")
            return
        changes, self.pending = self.pending, {}
        try:
            self._last_text = update_config(self.config_file, changes)
        except OSError as e:
            self.pending = {**changes, **self.pending}
            self.settings_page.set_saved("error", str(e))
            self.statusBar().showMessage(f"Couldn't save {self.config_file}: {e}", 10000)
            return
        self._watch()
        self.settings_page.set_saved("saved", f"Saved to {self.config_file}")
        self.config_label.setText(f"Saved to {self.config_file.name}")

    def _settings_page_changed(self, changes: Dict[str, object]) -> None:
        old_chars = characters.characters_dir(self.raw)
        self._queue_write(changes)
        if "pos_template" in changes or "neg_template" in changes:
            self._update_template_hint()
        if "output_dir" in changes:
            self.out_dir = Path(changes["output_dir"] or PROJECT_DIR / "output")
            if not Path(self.out_dir).is_absolute():
                self.out_dir = self.config_file.parent / self.out_dir
            self._output_dir_changed()
        if "characters_dir" in changes:
            d = changes["characters_dir"]
            if d and not Path(d).is_absolute():
                self.raw = dataclasses.replace(self.raw, characters_dir=str(self.config_file.parent / d))
            if characters.characters_dir(self.raw) != old_chars:
                self.characters_page.set_folder(characters.characters_dir(self.raw))
                self._output_dir_changed()
        if "lora_packs_dir" in changes:
            d = changes["lora_packs_dir"]
            if d and not Path(d).is_absolute():
                self.raw = dataclasses.replace(self.raw, lora_packs_dir=str(self.config_file.parent / d))
            self.packs.restore()
        if "workflow" in changes or "img2img_workflow" in changes:
            self.statusBar().showMessage("Workflow changed: new jobs use it", 5000)

    def _connect_autosave(self) -> None:
        for w in (self.model, self.vae, self.text_encoder, self.sampler, self.scheduler, self.upscale_model):
            w.currentIndexChanged.connect(self._form_changed)
        for w in (self.width_, self.height_, self.steps, self.cfg_spin, self.upscale_by, self.denoise,
                  self.ref_steps):
            w.valueChanged.connect(self._form_changed)
        self.loras.changed.connect(self._form_changed)

    # ------------------------------------------------------------------ actions & menu
    def _build_actions(self) -> None:
        def act(text: str, fn, keys=()) -> QAction:
            a = QAction(text, self)
            a.setShortcuts([QKeySequence(k) for k in keys])
            a.triggered.connect(fn)
            self.addAction(a)
            return a

        open_folder = lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out_dir)))  # noqa: E731
        self.app_menu = QMenu(self)
        self.app_menu.addAction(act("Open image…", self.open_image, [QKeySequence.StandardKey.Open]))
        self.app_menu.addAction(act("Open output folder", open_folder))
        self.app_menu.addAction(act("Change output folder…", self.choose_out_dir))
        self.app_menu.addSeparator()
        self.app_menu.addAction(act("Quit", self.close, [QKeySequence.StandardKey.Quit]))
        act("Generate", self.generate, ["Ctrl+Return", "Ctrl+Enter"])
        act("Cancel", self.cancel, ["Escape"])
        act("Show Generate", lambda: self._show_page(PAGE_GENERATE), ["Ctrl+1"])
        act("Show Characters", lambda: self._show_page(PAGE_CHARACTERS), ["Ctrl+2"])
        act("Show Gallery", lambda: self._show_page(PAGE_GALLERY), ["Ctrl+3"])
        act("Show Settings", lambda: self._show_page(PAGE_SETTINGS), ["Ctrl+,"])
        act("Show Recently deleted", lambda: self._show_page(PAGE_TRASH), ["Ctrl+4"])
        act("Fullscreen", self._toggle_fullscreen, ["F11"])
        act("Save image as…", self._save_as, [QKeySequence.StandardKey.SaveAs])

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_generate_page())
        self.characters_page = CharactersPage(self.history, lambda: self.current_path)
        self.characters_page.generate_with.connect(self._generate_with)
        self.characters_page.generate_outfit.connect(self._generate_with)
        self.characters_page.open_gallery.connect(self.open_character_gallery)
        self.characters_page.open_image.connect(self._open_in_viewer)
        self.characters_page.status.connect(lambda m: self.statusBar().showMessage(m, 6000))
        self.characters_page.changed.connect(self._characters_changed)
        self.pages.addWidget(self.characters_page)
        self.pages.addWidget(self._build_gallery_page())
        self.settings_page = SettingsPage()
        self.settings_page.changed.connect(self._settings_page_changed)
        self.settings_page.open_config.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.config_file))))
        self.pages.addWidget(self.settings_page)
        self.trash_page = TrashPage(Trash(), self._load_thumbs, lambda: self.out_dir)
        self.trash_page.restored.connect(self._restored_from_trash)
        self.trash_page.status.connect(lambda m: self.statusBar().showMessage(m, 6000))
        self.pages.addWidget(self.trash_page)
        h.addWidget(self._build_rail())
        h.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self._build_status_bar()
        self._build_lightbox()
        self.resize(1440, 900)

        for w in (self.generate_btn, self.model, self.vae, self.text_encoder, self.sampler, self.scheduler,
                  self.upscale_model, self.loras):
            w.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self._update_image_actions()
        self._update_gallery_header()

    def _build_rail(self) -> QFrame:
        rail = QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(64)
        v = QVBoxLayout(rail)
        v.setContentsMargins(10, 14, 10, 14)
        v.setSpacing(6)
        logo = QLabel("A")
        logo.setObjectName("logo")
        logo.setFixedSize(36, 36)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo.setFont(theme.font(19, QFont.Weight.Bold, heading=True))
        logo.setToolTip("Anima Generator")
        v.addWidget(logo, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addSpacing(18)

        def rail_button(name: str, tip: str) -> QToolButton:
            b = QToolButton()
            b.setIcon(theme.icon(name, theme.TEXT3, on=theme.ACCENT_TEXT, size=20))
            b.setIconSize(QSize(20, 20))
            b.setFixedSize(44, 44)
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            v.addWidget(b, 0, Qt.AlignmentFlag.AlignHCenter)
            return b

        self.nav = QButtonGroup(self)
        for i, name, tip in ((PAGE_GENERATE, "sparkles", "Generate (Ctrl+1)"),
                             (PAGE_CHARACTERS, "user", "Characters (Ctrl+2)"),
                             (PAGE_GALLERY, "grid", "Gallery (Ctrl+3)")):
            b = rail_button(name, tip)
            b.setCheckable(True)
            self.nav.addButton(b, i)
        v.addStretch(1)
        b = rail_button("trash", "Recently deleted (Ctrl+4)")
        b.setCheckable(True)
        self.nav.addButton(b, PAGE_TRASH)
        b = rail_button("sliders", "Settings (Ctrl+,)")
        b.setCheckable(True)
        self.nav.addButton(b, PAGE_SETTINGS)
        self.nav.button(PAGE_GENERATE).setChecked(True)
        self.nav.idClicked.connect(self._show_page)
        menu_btn = rail_button("menu", "Menu")
        menu_btn.setMenu(self.app_menu)
        menu_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        return rail

    def _show_page(self, i: int) -> None:
        self.lightbox.close_box()
        if i == PAGE_GALLERY:
            self._set_gallery_character(None)
        elif i == PAGE_TRASH:
            self.trash_page.refresh_ages()
        self.pages.setCurrentIndex(i)
        self.nav.button(i).setChecked(True)
        if i == PAGE_GALLERY and self.current_path:
            self._set_current(self.current_path)  # scroll the grid to it

    def open_character_gallery(self, cid: str) -> None:
        """The Gallery page with only ``cid``'s images, on the Refined tab."""
        if self.characters_page.get(cid) is None:
            return
        self.char_filters.button(HistoryFilter.REFINED).setChecked(True)
        self._set_gallery_character(cid)
        self.pages.setCurrentIndex(PAGE_GALLERY)
        self.nav.button(PAGE_CHARACTERS).setChecked(True)  # it belongs to the Characters page
        cur = self.items.get(self.current_path) if self.current_path else None
        if cur is not None and self.proxy.mapFromSource(cur.index()).isValid():
            self._set_current(self.current_path)
        elif self.proxy.rowCount():
            self._set_current(self.proxy.index(0, 0).data(PathRole))

    def _set_gallery_character(self, cid: Optional[str]) -> None:
        """Scope the Gallery page to a character (None: every image)."""
        if cid != self.gallery_char:
            self.gallery_char = cid
            self.search.clear()
            self.gallery_outfit = None
            self.proxy.set_outfit(None)
            self.proxy.set_character(cid)
            self.proxy.set_mode((self.char_filters if cid else self.filters).checkedId())
            for view in self.findChildren(ThumbGrid):  # group badges read "with <other>" here
                if isinstance(view.itemDelegate(), ThumbDelegate):
                    view.itemDelegate().focus = cid
        self._update_gallery_header()

    def _update_gallery_header(self) -> None:
        c = self.characters_page.get(self.gallery_char)
        for w in (self.g_back, self.g_avatar, self.g_gen_btn, self.g_edit_btn, *self.char_filters.buttons()):
            w.setVisible(c is not None)
        for w in (self.g_open_btn, *self.filters.buttons()):
            w.setVisible(c is None)
        self.gallery_title.setText(c.name if c else "Gallery")
        self._build_outfit_chips(c)
        if c is not None:
            w, h = self.g_avatar.width(), self.g_avatar.height()
            self.g_avatar.setPixmap(self._avatar(c, w, h, 8))
            self.g_gen_btn.setText(f"Generate with {c.name}" if len(c.name) <= 14 else "Generate with")
        self._update_counts()
        self._update_gallery_empty()

    def _update_gallery_empty(self) -> None:
        empty = self.proxy.rowCount() == 0
        self.gallery.setVisible(not empty)
        self.gallery_empty.setVisible(empty)
        if not empty:
            return
        c = self.characters_page.get(self.gallery_char)
        mode = self.proxy.mode
        outfit = c.outfit(self.gallery_outfit) if c else None
        if self.search.text().strip():
            text = "No images match the search."
        elif c is not None and self.gallery_outfit:
            what = f"in {outfit.name}" if outfit else "with no outfit"
            kind = "refined images" if mode == HistoryFilter.REFINED else "txt2img images" \
                if mode == HistoryFilter.TXT2IMG else "images"
            text = f"No {kind} of {c.name} {what} yet."
        elif c is None:
            text = "No images yet." if self.history.rowCount() == 0 else "No images match this filter."
        elif mode == HistoryFilter.REFINED and any(
                c.id in item_characters(self.history.index(r, 0)) for r in range(self.history.rowCount())):
            text = (f"No refined images of {c.name} yet.\n\nUpscale one from the txt2img tab, or turn on "
                    "Upscale when generating.")
        else:
            text = f"No images of {c.name} yet.\n\nImages generated with {c.name} show up here."
        self.gallery_empty.setText(text)

    def _build_outfit_chips(self, c: Optional[Character]) -> None:
        """Outfit filter chips for character gallery ``c`` (hidden unless it has outfits). Rebuilt
        only when the character or its outfits change, so the chosen chip survives other updates."""
        key = (c.id, tuple((o.id, o.name) for o in c.outfits)) if c is not None and c.outfits else None
        self.outfit_chips_box.setVisible(key is not None)
        if key == self._outfit_chip_key:
            return
        self._outfit_chip_key = key
        for b in self.outfit_filters.buttons():
            self.outfit_filters.removeButton(b)
            b.deleteLater()
        while self.outfit_chips.count():
            self.outfit_chips.takeAt(0)
        if key is None:
            if self.gallery_outfit is not None:
                self._set_gallery_outfit(None)
            return
        if self.gallery_outfit not in (None, characters.NO_OUTFIT) and c.outfit(self.gallery_outfit) is None:
            self._set_gallery_outfit(None)  # that outfit was removed
        icon = QLabel()
        icon.setPixmap(theme.pixmap("shirt", theme.TEXT3, 16))
        icon.setToolTip("Filter by outfit")
        self.outfit_chips.addWidget(icon)
        for oid, text in [("", "All outfits"), *((o.id, o.name) for o in c.outfits),
                          (characters.NO_OUTFIT, "No outfit")]:
            b = button(text, variant="chip")
            b.setCheckable(True)
            b.setProperty("oid", oid)
            b.setChecked(oid == (self.gallery_outfit or ""))
            if oid == characters.NO_OUTFIT:
                b.setToolTip("Images made with no outfit, or before outfits")
            self.outfit_filters.addButton(b)
            self.outfit_chips.addWidget(b)
        self.outfit_chips.addStretch(1)

    def _set_gallery_outfit(self, oid: Optional[str]) -> None:
        self.gallery_outfit = oid
        self.proxy.set_outfit(oid)
        self._update_counts()
        self._update_gallery_empty()

    def _generate_from_gallery(self) -> None:
        """"Generate with" on a character gallery: that character, in the outfit filtered on (if any)."""
        cid = self.gallery_char
        if not cid:
            return
        self._generate_with(cid, self.gallery_outfit)

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        sb.setSizeGripEnabled(False)
        self.engine_label = QLabel()
        self.engine_label.setFont(theme.font(11))
        sb.addWidget(self.engine_label)
        self.dir_label = ElidedLabel("", Qt.TextElideMode.ElideMiddle)
        self.dir_label.setFont(theme.font(11, mono=True))
        self.dir_label.setMaximumWidth(460)
        self.count_label = label("", 11)
        sb.addPermanentWidget(self.dir_label)
        sb.addPermanentWidget(self.count_label)
        self._set_engine("Starting ComfyUI…", theme.AMBER)
        self._update_counts()

    def _set_engine(self, text: str, color: str) -> None:
        self.engine_label.setText(f"<span style='color:{color}'>●</span>&nbsp; {text}")

    # ---------------------------------------------------------- generate page
    def _build_generate_page(self) -> QWidget:
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self._build_settings_panel())
        self.split.addWidget(self._build_viewer())
        self.split.addWidget(self._build_side_panel())
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.split.setStretchFactor(2, 0)
        self.split.setSizes([370, 760, 310])
        return self.split

    def _build_settings_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setMinimumWidth(320)
        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(18, 16, 12, 12)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label("Generate", 20, weight=QFont.Weight.DemiBold, heading=True))
        self.config_label = label(f"Saved to {self.config_file.name}", 11, "muted")
        self.config_label.setToolTip(f"Settings below are saved to {self.config_file} as you change them. "
                                     "The CLI and the Discord bot read the same file.")
        titles.addWidget(self.config_label)
        header.addLayout(titles, 1)
        v.addLayout(header)

        form = QWidget()
        form.setObjectName("form")
        f = QVBoxLayout(form)
        f.setContentsMargins(14, 0, 14, 14)
        f.setSpacing(12)
        f.addWidget(self._prompt_card())
        f.addWidget(self._model_card())
        self.loras = LoraChain()
        self.packs = PackMenu(self.loras, lambda: lorapacks.packs_dir(self.raw), self.qs,
                              lambda msg: self.statusBar().showMessage(msg, 6000))
        f.addWidget(self.loras)
        f.addWidget(self._image_card())
        f.addWidget(self._sampling_card())
        f.addWidget(self._upscale_card())
        f.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(form)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        v.addWidget(scroll, 1)

        footer = QFrame()
        footer.setObjectName("panelFooter")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(14, 14, 14, 14)
        fl.setSpacing(8)
        self.generate_btn = button("Generate", "sparkles", "primary", icon_color=theme.ON_ACCENT)
        self.generate_btn.setIconSize(QSize(18, 18))
        self.generate_btn.setFont(theme.font(15, QFont.Weight.Bold, heading=True))
        self.generate_btn.setFixedHeight(48)
        self.generate_btn.setToolTip("Ctrl+Enter. Jobs queue up while one is running.")
        self.generate_btn.clicked.connect(self.generate)
        stepper = Stepper(1, 100)
        self.count = stepper.spin
        self.count.setToolTip("Images to generate, with consecutive seeds")
        fl.addWidget(self.generate_btn, 1)
        fl.addWidget(stepper)
        v.addWidget(footer)
        return panel

    def _prompt_card(self) -> Card:
        card = Card("Character")
        self.char_card = card
        self.slot_ui = [_CharSlot(self, 0), _CharSlot(self, 1)]
        a, b = self.slot_ui
        card.lay.addWidget(a.picker)
        card.lay.addWidget(a.outfit_row)

        # slot B: a second character in the same image (characters.compose_group)
        self.swap_row = QWidget()
        sr = QHBoxLayout(self.swap_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.setSpacing(8)
        swap = button("Swap", "swap")
        swap.setFixedHeight(26)
        swap.setToolTip("Swap the two characters (the first one comes first in the prompt)")
        swap.clicked.connect(self._swap_characters)
        for w in (_hline(), swap, _hline()):
            sr.addWidget(w, 1 if w is not swap else 0)
        self.swap_row.hide()
        card.lay.addWidget(self.swap_row)
        card.lay.addWidget(b.picker)
        card.lay.addWidget(b.outfit_row)
        b.picker.hide()
        self.add_char_btn = button("Add character", "plus")
        self.add_char_btn.setFixedHeight(30)
        self.add_char_btn.setToolTip("Put a second character in the same image")
        self.add_char_menu = QMenu(self.add_char_btn)
        self.add_char_menu.aboutToShow.connect(lambda: self._fill_character_menu(1, self.add_char_menu))
        self.add_char_btn.setMenu(self.add_char_menu)
        self.add_char_btn.setStyleSheet("QPushButton::menu-indicator { image: none; width: 0; }")
        self.add_char_btn.hide()
        card.lay.addWidget(self.add_char_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.group_hint = label("", 11, "muted", wrap=True)
        self.group_hint.hide()
        card.lay.addWidget(self.group_hint)

        self.use_template = Switch("Templates")
        head = QHBoxLayout()
        self.prompt_title = section_label("Prompt")
        head.addWidget(self.prompt_title)
        head.addStretch(1)
        head.addWidget(self.use_template)
        card.lay.addSpacing(4)
        card.lay.addLayout(head)
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("1girl, silver hair, night city, rain")
        self.prompt.setFixedHeight(108)
        self.prompt.setAccessibleName("Prompt")
        card.lay.addWidget(self.prompt)

        self.template_hint = QFrame()
        self.template_hint.setObjectName("templateHint")
        th = QHBoxLayout(self.template_hint)
        th.setContentsMargins(10, 8, 10, 8)
        th.setSpacing(8)
        plus = QLabel()
        plus.setPixmap(theme.pixmap("plus", theme.ACCENT_TEXT, 14, 2))
        plus.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.template_text = label("", 12, "secondary", wrap=True)
        th.addWidget(plus)
        th.addWidget(self.template_text, 1)
        card.lay.addWidget(self.template_hint)
        self.use_template.toggled.connect(lambda _on: self._update_template_hint())

        neg_label = section_label("Negative prompt")
        card.lay.addSpacing(2)
        card.lay.addWidget(neg_label)
        self.negative = QPlainTextEdit()
        self.negative.setPlaceholderText("Empty: the config's negative template (else the workflow's)")
        self.negative.setFixedHeight(64)
        self.negative.setAccessibleName("Negative prompt")
        card.lay.addWidget(self.negative)
        return card

    def _model_card(self) -> Card:
        self.refresh_btn = icon_button("refresh", "Rescan the model folders (models, VAEs, text encoders, "
                                       "LoRAs, upscalers)", size=26, icon_size=15)
        self.refresh_btn.setEnabled(False)
        self.refresh_btn.clicked.connect(self._refresh_lists)
        card = Card("Model", self.refresh_btn)
        self.model = self._combo()
        self.vae = self._combo()
        self.text_encoder = self._combo()
        card.lay.addWidget(field("Diffusion model", self.model))
        card.lay.addWidget(field("VAE", self.vae))
        card.lay.addWidget(field("Text encoder", self.text_encoder))
        return card

    def _image_card(self) -> Card:
        self.size_label = label("", 11, "muted", mono=True)
        card = Card("Image", self.size_label)
        presets = QGridLayout()
        presets.setSpacing(6)
        self.aspects = QButtonGroup(self)
        self.aspects.setExclusive(False)
        for i, (name, w, h) in enumerate(ASPECTS):
            b = QToolButton()
            b.setProperty("variant", "aspect")
            b.setCheckable(True)
            b.setText(name)
            b.setIcon(theme.aspect_icon(w, h))
            b.setIconSize(QSize(20, 20))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setFixedHeight(54)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.setToolTip(f"{w} × {h}")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, w=w, h=h: self._set_size(w, h))
            self.aspects.addButton(b, i)
            presets.addWidget(b, 0, i)
        card.lay.addLayout(presets)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.width_ = self._spin(64, 4096, 16)
        self.height_ = self._spin(64, 4096, 16)
        swap = icon_button("swap", "Swap width and height", outlined=True, icon_size=16)
        swap.clicked.connect(self._swap_size)
        row.addWidget(field("Width", self.width_), 1)
        row.addWidget(swap, 0, Qt.AlignmentFlag.AlignBottom)
        row.addWidget(field("Height", self.height_), 1)
        card.lay.addLayout(row)
        self.width_.valueChanged.connect(self._size_changed)
        self.height_.valueChanged.connect(self._size_changed)
        return card

    def _sampling_card(self) -> Card:
        card = Card("Sampling")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self.steps = self._spin(1, 200, 1)
        self.cfg_spin = self._dspin(0.0, 30.0, 0.5, 1)
        self.sampler = self._combo(mono=True)
        self.scheduler = self._combo(mono=True)
        grid.addWidget(field("Steps", self.steps), 0, 0)
        grid.addWidget(field("CFG", self.cfg_spin), 0, 1)
        grid.addWidget(field("Sampler", self.sampler), 1, 0)
        grid.addWidget(field("Scheduler", self.scheduler), 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        card.lay.addLayout(grid)

        self.random_seed = Switch("Random")
        self.random_seed.setToolTip("A new random seed for each Generate")
        seed_row = QWidget()
        sr = QHBoxLayout(seed_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.setSpacing(8)
        self.seed = QLineEdit()
        self.seed.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{0,10}")))
        self.seed.setPlaceholderText("seed")
        self.seed.setFont(theme.font(13, mono=True))
        self.random_seed.toggled.connect(self._seed_mode)
        dice = icon_button("dice", "Roll a seed and keep it", outlined=True)
        dice.clicked.connect(self._roll_seed)
        sr.addWidget(self.seed, 1)
        sr.addWidget(dice)
        card.lay.addWidget(field("Seed", seed_row, self.random_seed))
        return card

    def _upscale_card(self) -> Card:
        self.upscale = Switch("Each new image")
        self.upscale.setToolTip("After generating, run the img2img workflow on each result too (both are saved)")
        card = Card("Upscale & refine", self.upscale)
        grid = QGridLayout()
        grid.setSpacing(10)
        self.upscale_by = self._dspin(1.0, 4.0, 0.05, 2)
        self.upscale_by.setSuffix("×")
        self.upscale_by.setToolTip("Net scale factor. 1 refines at the same size without the upscale model.")
        self.ref_steps = self._spin(1, 200, 1)
        grid.addWidget(field("Scale", self.upscale_by), 0, 0)
        grid.addWidget(field("Refine steps", self.ref_steps), 0, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        card.lay.addLayout(grid)
        self.upscale_model = self._combo(mono=True)
        card.lay.addWidget(field("Upscale model", self.upscale_model))

        self.denoise = self._dspin(0.0, 1.0, 0.05, 2)
        self.denoise.setFixedWidth(64)
        self.denoise.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        den_row = QWidget()
        dr = QHBoxLayout(den_row)
        dr.setContentsMargins(0, 0, 0, 0)
        dr.setSpacing(10)
        slider = synced_slider(self.denoise, 0.0, 1.0)
        slider.setAccessibleName("Denoise")
        dr.addWidget(slider, 1)
        dr.addWidget(self.denoise)
        card.lay.addWidget(field("Denoise", den_row))

        self.use_image_models = QCheckBox("Refine with the image's own model and LoRAs")
        self.use_image_models.setFont(theme.font(12))
        self.use_image_models.setToolTip("When refining an existing image, use the model and LoRAs stored in it "
                                         "instead of the ones above")
        card.lay.addWidget(self.use_image_models)
        return card

    def _build_viewer(self) -> QWidget:
        col = _Resizing(self._viewer_resized)
        v = QVBoxLayout(col)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("toolbar")
        th = QHBoxLayout(bar)
        th.setContentsMargins(16, 10, 16, 10)
        th.setSpacing(8)
        self.refine_btn = button("Upscale / refine", "upscale", "accent", icon_color=theme.ACCENT_TEXT)
        self.refine_btn.setToolTip("Upscale and refine the selected image with the settings under "
                                   "\"Upscale & refine\"")
        self.refine_btn.clicked.connect(self.refine_selected)
        self.load_btn = button("Load settings", "load")
        self.load_btn.setToolTip("Copy the selected image's prompt, seed, model, LoRAs and size into the form")
        self.load_btn.clicked.connect(self.load_selected_settings)
        th.addWidget(self.refine_btn)
        th.addWidget(self.load_btn)
        th.addSpacing(8)
        th.addWidget(vline())
        th.addSpacing(8)
        self.file_label = ElidedLabel("")
        self.file_label.setFont(theme.font(13, mono=True))
        set_tone(self.file_label, "strong")
        # Its full width when there is room, shortened when not; the type chip follows it.
        self.file_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.kind_chip = label("", 11, weight=QFont.Weight.DemiBold)
        self.kind_chip.setObjectName("chip")
        self.kind_chip.hide()
        th.addWidget(self.file_label)
        th.addWidget(self.kind_chip)
        th.addStretch(1)
        self.reveal_btn = icon_button("folder", "Show in folder")
        self.reveal_btn.clicked.connect(self._reveal_current)
        self.copy_img_btn = icon_button("copy", "Copy image")
        self.copy_img_btn.clicked.connect(self._copy_image)
        self.open_btn = icon_button("maximize", "Fullscreen (F11, or double-click the image)")
        self.open_btn.clicked.connect(self._toggle_fullscreen)
        self.view = ImageCanvas(dots=True)
        self._wire_canvas(self.view)
        self.zoom_btn = QToolButton()
        self.zoom_btn.setObjectName("zoomButton")
        self.zoom_btn.setFont(theme.font(12, mono=True))
        self.zoom_btn.setFixedHeight(36)
        self.zoom_btn.setMinimumWidth(60)
        self.zoom_btn.setAccessibleName("Zoom")
        self.zoom_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        zoom_menu = QMenu(self.zoom_btn)
        zoom_menu.aboutToShow.connect(lambda: self._fill_zoom_menu(zoom_menu, self.view))
        self.zoom_btn.setMenu(zoom_menu)
        self.view.zoom_changed.connect(self._update_zoom_btn)
        self._update_zoom_btn()
        th.addWidget(self.zoom_btn)
        for b in (self.reveal_btn, self.copy_img_btn, self.open_btn):
            th.addWidget(b)
        self._compact = False

        self.progress_card = ProgressCard()
        self.view.set_overlay(self.progress_card)
        self.progress_card.hide()
        self.cancel_btn = self.progress_card.cancel_btn
        self.cancel_btn.clicked.connect(self.cancel)
        v.addWidget(self.view, 1)
        v.addWidget(bar)

        strip_bar = QFrame()
        strip_bar.setObjectName("filmstripBar")
        strip_bar.setFixedHeight(118)
        sl = QHBoxLayout(strip_bar)
        sl.setContentsMargins(10, 8, 10, 4)
        self.strip = self._history_view(QSize(96, 96), badges=False, name="filmstrip")
        self.strip.setModel(self.history)
        self.strip.setFlow(QListView.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.strip.selectionModel().currentChanged.connect(
            lambda cur, _prev: self._on_view_current(cur, self.strip))
        sl.addWidget(self.strip)
        v.addWidget(strip_bar)
        return col

    def _update_zoom_btn(self) -> None:
        v = self.view
        self.zoom_btn.setText(zoom_text(v.zoom()) if v.pixmap() is not None else "Fit")
        self.zoom_btn.setToolTip(f"Zoom: {v.zoom_label()}. Scroll on the image to zoom, drag to pan, "
                                 "0 fits, 1 shows actual pixels")

    def _viewer_resized(self, width: int) -> None:
        """Below 600 px the toolbar's text buttons show only their icons, so nothing is cut off."""
        compact = width < 600
        if compact != self._compact:
            self._compact = compact
            for b, text in ((self.load_btn, "Load settings"), (self.refine_btn, "Upscale / refine")):
                b.setText("" if compact else text)
                b.setAccessibleName(text)
            self.kind_chip.setVisible(not compact and bool(self.kind_chip.text()))

    def _history_view(self, size: QSize, badges: bool, name: str, fit_height: bool = False,
                      trash_button: bool = False) -> ThumbGrid:
        """A thumbnail list; ``fit_height`` tiles keep each image's aspect ratio (see ThumbDelegate).
        Double-click opens the image in the lightbox; Delete moves the selected images to the
        trash, as does a hovered tile's ``trash_button``."""
        lv = ThumbGrid()
        lv.setObjectName(name)
        lv.setItemDelegate(ThumbDelegate(size, badges, lv, fit_height=fit_height,
                                         action=("trash", theme.RED) if trash_button else None))
        lv.setUniformItemSizes(not fit_height)
        lv.setMovement(QListView.Movement.Static)
        lv.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        lv.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        lv.setMouseTracking(True)
        lv.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        lv.customContextMenuRequested.connect(lambda pos: self._view_menu(lv, pos))
        lv.doubleClicked.connect(self._open_lightbox)
        lv.delete_pressed.connect(lambda: self.trash_images(self._view_paths(lv, lv.selected_rows())))
        lv.action_clicked.connect(lambda idx: self.trash_images(self._view_paths(lv, [idx])))
        return lv

    def _build_side_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setMinimumWidth(270)
        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 4, 0, 0)
        self.side_tabs = QTabWidget()
        self.side_tabs.setDocumentMode(True)
        self.details = DetailsPanel()
        self.details.copy_prompt.connect(lambda: self._copy_info("positive"))
        self.side_tabs.addTab(self._scrolled(self.details), "Details")
        queue_page = QWidget()
        queue_page.setObjectName("form")
        self.queue_box = QVBoxLayout(queue_page)
        self.queue_box.setContentsMargins(14, 16, 14, 16)
        self.queue_box.setSpacing(8)
        self.queue_empty = label("Nothing queued. Jobs you start while one is running wait here.", 12, "muted",
                                 wrap=True)
        self.queue_box.addWidget(self.queue_empty)
        self.queue_box.addStretch(1)
        self.side_tabs.addTab(self._scrolled(queue_page, margins=False), "Queue")
        v.addWidget(self.side_tabs)
        return panel

    @staticmethod
    def _scrolled(w: QWidget, margins: bool = True) -> QScrollArea:
        if margins:
            holder = QWidget()
            holder.setObjectName("form")
            hl = QVBoxLayout(holder)
            hl.setContentsMargins(14, 16, 14, 16)
            hl.addWidget(w)
            w = holder
        else:
            w.setObjectName("form")
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setFrameShape(QFrame.Shape.NoFrame)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        s.setWidget(w)
        return s

    # ---------------------------------------------------------- gallery page
    def _build_gallery_page(self) -> QWidget:
        page = QWidget()
        h = QHBoxLayout(page)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        main = QWidget()
        mv = QVBoxLayout(main)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(0)
        header = QFrame()
        header.setObjectName("galleryHeader")
        hv = QVBoxLayout(header)
        hv.setContentsMargins(28, 22, 28, 16)
        hv.setSpacing(16)
        top = QHBoxLayout()
        top.setSpacing(10)
        # character gallery only: back to the roster and the character's cover
        self.g_back = icon_button("back", "Back to Characters", outlined=True, size=40, icon_size=18)
        self.g_back.clicked.connect(lambda: self._show_page(PAGE_CHARACTERS))
        self.g_avatar = QLabel()
        self.g_avatar.setFixedSize(48, 60)
        top.addWidget(self.g_back, 0, Qt.AlignmentFlag.AlignVCenter)
        top.addSpacing(4)
        top.addWidget(self.g_avatar, 0, Qt.AlignmentFlag.AlignVCenter)
        titles = QVBoxLayout()
        titles.setSpacing(4)
        self.gallery_title = label("Gallery", 30, weight=QFont.Weight.DemiBold, heading=True)
        titles.addWidget(self.gallery_title)
        self.gallery_sub = ElidedLabel("", Qt.TextElideMode.ElideMiddle)
        self.gallery_sub.setFont(theme.font(13))
        set_tone(self.gallery_sub, "label")
        titles.addWidget(self.gallery_sub)
        top.addLayout(titles, 1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search prompts, seeds, models")
        self.search.addAction(theme.icon("search", theme.TEXT3, size=16), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(300)
        self.search.setAccessibleName("Search prompts")
        self.search.textChanged.connect(self.proxy.set_query)
        self.g_open_btn = button("Open image…", "folder")
        self.g_open_btn.clicked.connect(self.open_image)
        self.g_gen_btn = button("Generate with", "sparkles", "primary", icon_color=theme.ON_ACCENT)
        self.g_gen_btn.setToolTip("Make this the active character and go to Generate")
        self.g_gen_btn.clicked.connect(self._generate_from_gallery)
        self.g_edit_btn = icon_button("edit", "Edit character", outlined=True)
        self.g_edit_btn.clicked.connect(lambda: self.characters_page.edit(self.gallery_char))
        top.addWidget(self.search, 0, Qt.AlignmentFlag.AlignBottom)
        top.addWidget(self.g_open_btn, 0, Qt.AlignmentFlag.AlignBottom)
        top.addWidget(self.g_edit_btn, 0, Qt.AlignmentFlag.AlignBottom)
        top.addWidget(self.g_gen_btn, 0, Qt.AlignmentFlag.AlignBottom)
        hv.addLayout(top)
        chips = QHBoxLayout()
        chips.setSpacing(8)
        # two sets of filter chips: the whole gallery's, and a character gallery's (Refined first)
        F = HistoryFilter
        self.filters = QButtonGroup(self)
        self.char_filters = QButtonGroup(self)
        for group, modes in ((self.filters, ((F.ALL, "All"), (F.TXT2IMG, "txt2img"), (F.REFINED, "Refined"),
                                             (F.WITH_LORAS, "With LoRAs"))),
                             (self.char_filters, ((F.REFINED, "Refined"), (F.TXT2IMG, "txt2img"), (F.ALL, "All")))):
            for mode, text in modes:
                b = button(text, variant="chip")
                b.setCheckable(True)
                group.addButton(b, mode)
                chips.addWidget(b)
            group.button(modes[0][0]).setChecked(True)
            group.idClicked.connect(self.proxy.set_mode)
            group.idClicked.connect(lambda _id: self._update_gallery_empty())
        chips.addStretch(1)
        hv.addLayout(chips)
        # character gallery of a character with outfits: All outfits / each outfit / No outfit
        self.outfit_chips_box = QWidget()
        self.outfit_chips = QHBoxLayout(self.outfit_chips_box)
        self.outfit_chips.setContentsMargins(0, 0, 0, 0)
        self.outfit_chips.setSpacing(8)
        self.outfit_filters = QButtonGroup(self)
        self.outfit_filters.buttonClicked.connect(lambda b: self._set_gallery_outfit(b.property("oid") or None))
        self._outfit_chip_key: Optional[tuple] = None  # (character id, outfits) the chips were built for
        self.outfit_chips_box.hide()
        hv.addWidget(self.outfit_chips_box)
        mv.addWidget(header)

        self.gallery = self._history_view(QSize(176, 222), badges=True, name="gallery", fit_height=True,
                                          trash_button=True)
        self.gallery.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.gallery.setToolTip("Ctrl+click or Shift+click to select several, Delete to move them to the trash; "
                                "Ctrl+scroll to zoom")
        self.gallery.enable_hires()
        self.gallery.setModel(self.proxy)
        self.gallery.make_wall()
        self.gallery.selectionModel().currentChanged.connect(
            lambda cur, _prev: self._on_view_current(self.proxy.mapToSource(cur), self.gallery))
        self.gallery_empty = label("", 13, "muted", wrap=True)
        self.gallery_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gallery_empty.hide()
        for sig in (self.proxy.rowsInserted, self.proxy.rowsRemoved, self.proxy.modelReset, self.proxy.layoutChanged):
            sig.connect(lambda *_: self._update_gallery_empty())
        grid_holder = QWidget()
        gh = QVBoxLayout(grid_holder)
        gh.setContentsMargins(20, 14, 12, 12)
        gh.addWidget(self.gallery)
        gh.addWidget(self.gallery_empty, 1)
        mv.addWidget(grid_holder, 1)
        h.addWidget(main, 1)

        drawer = QFrame()
        drawer.setObjectName("panel")
        drawer.setFixedWidth(360)
        dv = QVBoxLayout(drawer)
        dv.setContentsMargins(0, 0, 0, 0)
        dv.setSpacing(0)
        dh = QFrame()
        dh.setObjectName("drawerHeader")
        dhl = QHBoxLayout(dh)
        dhl.setContentsMargins(16, 14, 16, 14)
        self.g_file = ElidedLabel("")
        self.g_file.setFont(theme.font(12, mono=True))
        set_tone(self.g_file, "strong")
        dhl.addWidget(self.g_file)
        dv.addWidget(dh)

        body = QWidget()
        bv = QVBoxLayout(body)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(16)
        self.g_view = ImageCanvas(dots=False, placeholder="No image selected")
        self.g_view.setFixedHeight(360)
        self._wire_canvas(self.g_view)
        bv.addWidget(self.g_view)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.g_use_btn = button("Use settings", "load", "primary", icon_color=theme.ON_ACCENT)
        self.g_use_btn.setToolTip("Load this image's settings into the form and go to Generate")
        self.g_use_btn.clicked.connect(lambda: (self.load_selected_settings(), self._show_page(0)))
        self.g_refine_btn = button("Upscale", "upscale", "accent", icon_color=theme.ACCENT_TEXT)
        self.g_refine_btn.setToolTip(self.refine_btn.toolTip())
        self.g_refine_btn.clicked.connect(self.refine_selected)
        actions.addWidget(self.g_use_btn, 1)
        actions.addWidget(self.g_refine_btn, 1)
        bv.addLayout(actions)
        self.g_details = DetailsPanel()
        self.g_details.copy_prompt.connect(lambda: self._copy_info("positive"))
        bv.addWidget(self.g_details)
        more = QHBoxLayout()
        more.setSpacing(8)
        copy_seed = button("Copy seed", "copy")
        copy_seed.clicked.connect(lambda: self._copy_info("seed"))
        copy_path = button("Copy path", "copy")
        copy_path.clicked.connect(lambda: self.current_path and QGuiApplication.clipboard().setText(self.current_path))
        reveal = icon_button("folder", "Show in folder", outlined=True)
        reveal.clicked.connect(self._reveal_current)
        more.addWidget(copy_seed, 1)
        more.addWidget(copy_path, 1)
        more.addWidget(reveal)
        bv.addLayout(more)
        bv.addStretch(1)
        dv.addWidget(self._scrolled(body), 1)
        h.addWidget(drawer)
        return page

    # ------------------------------------------------------------------ small factories
    @staticmethod
    def _combo(mono: bool = False) -> QComboBox:
        c = QComboBox()
        c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(8)
        c.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if mono:
            c.setFont(theme.font(12, mono=True))
        return c

    @staticmethod
    def _spin(lo: int, hi: int, step: int) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        no_buttons(s)
        return s

    @staticmethod
    def _dspin(lo: float, hi: float, step: float, decimals: int) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(decimals)
        no_buttons(s)
        return s

    def _set_size(self, w: int, h: int) -> None:
        self.width_.setValue(w)
        self.height_.setValue(h)
        self._size_changed()

    def _swap_size(self) -> None:
        self._set_size(self.height_.value(), self.width_.value())

    def _size_changed(self) -> None:
        w, h = self.width_.value(), self.height_.value()
        self.size_label.setText(f"{w} × {h}")
        for i, (_, aw, ah) in enumerate(ASPECTS):
            self.aspects.button(i).setChecked((w, h) == (aw, ah))

    def _seed_mode(self, random_on: bool) -> None:
        self.seed.setReadOnly(random_on)
        self.seed.style().unpolish(self.seed)
        self.seed.style().polish(self.seed)

    def _roll_seed(self) -> None:
        self.random_seed.setChecked(False)
        self.seed.setText(str(random.randint(0, MAX_SEED)))

    # ------------------------------------------------------------------ form <-> settings
    def _apply_to_form(self) -> None:
        """Show ``self.cfg`` in the form and on the Settings page, without saving anything.
        Combos are filled once ComfyUI has listed the installed files (``_on_ready``)."""
        c = self._loading
        self._loading = True
        try:
            s = self.cfg
            self._set_size(s.width, s.height)
            self.steps.setValue(s.steps)
            self.cfg_spin.setValue(s.cfg)
            self.upscale_by.setValue(s.upscale_by)
            self.denoise.setValue(s.denoise)
            self.ref_steps.setValue(s.ref_steps)
            self.loras.set_full_chain(merge_chain(s.loras, s.disabled_loras))
            if self.ready:
                self._fill_combos()
            self.packs.restore()
            self.settings_page.set_values(self.raw, self.config_file, self._path_defaults())
            if self.ready:
                self.settings_page.set_lists(self.lists["samplers"], self.lists["schedulers"], self.raw)
            self._update_template_hint()
        finally:
            self._loading = c
        self.snapshot.update({k: v for k, v in self._form_values().items()})
        self.config_label.setText(f"Not saved: {self.config_file.name} has errors" if self.config_error
                                  else f"Saved to {self.config_file.name}")
        self.settings_page.set_saved("error" if self.config_error else "saved", self.config_error or "")

    def _path_defaults(self) -> dict:
        return {"output_dir": str(PROJECT_DIR / "output") if not self.raw.output_dir else "",
                "characters_dir": str(characters.characters_dir(self.raw)),
                "lora_packs_dir": str(lorapacks.packs_dir(self.raw)), **DEFAULT_PATHS}

    def _update_template_hint(self) -> None:
        pos, neg = (self.raw.pos_template or "").strip(), (self.raw.neg_template or "").strip()
        tips = []
        if pos:
            tips.append(f"Appended to the prompt:\n{pos}")
        if neg:
            tips.append(f"Negative when the box is empty:\n{neg}")
        self.use_template.setToolTip("\n\n".join(tips) + "\n\nEdit them on the Settings page." if tips
                                     else "No templates set. Add them on the Settings page.")
        self.template_text.setText(pos if len(pos) <= 110 else pos[:110].rstrip() + "…")
        self.template_text.setToolTip(pos)
        self.template_hint.setVisible(self.use_template.isChecked() and bool(pos))
        self.characters_page.set_template(pos or None)

    def _settings(self) -> Settings:
        """The form as Settings, every field explicit (the form shows the workflow's value
        where the config sets none, so this is exactly what you see)."""
        s = self.cfg
        if not self.use_template.isChecked():
            s = dataclasses.replace(s, pos_template=None, neg_template=None)
        return dataclasses.replace(s, **self._form_values())

    def _negative(self) -> Optional[str]:
        return self.negative.toPlainText().strip() or None

    def _next_seed(self) -> int:
        if self.random_seed.isChecked() or not self.seed.text():
            seed = random.randint(0, MAX_SEED)
        else:
            seed = min(int(self.seed.text()), MAX_SEED)
        self.seed.setText(str(seed))
        return seed

    @staticmethod
    def _fill_combo(combo: QComboBox, names: List[str], current: Optional[str], none_text: str = "") -> None:
        combo.blockSignals(True)
        combo.clear()
        if none_text:
            combo.addItem(none_text, None)
        for n in names:
            combo.addItem(display_name(n), n)
            combo.setItemData(combo.count() - 1, n, Qt.ItemDataRole.ToolTipRole)
        if current:
            found = find_installed(current, names)
            idx = combo.findData(found) if found else -1
            if idx < 0:
                combo.addItem(f"{current} (not found)", current)
                idx = combo.count() - 1
            combo.setCurrentIndex(idx)
        elif not none_text and names:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def _fill_combos(self) -> None:
        s, lists = self.cfg, self.lists
        self._fill_combo(self.model, lists["models"], s.diffusion_model)
        self._fill_combo(self.vae, lists["vaes"], s.vae)
        self._fill_combo(self.text_encoder, lists["text_encoders"], s.text_encoder)
        self._fill_combo(self.sampler, lists["samplers"], s.sampler)
        self._fill_combo(self.scheduler, lists["schedulers"], s.scheduler)
        self._fill_combo(self.upscale_model, lists["upscalers"], s.upscale_model)
        self.loras.set_names(lists["loras"])

    # ------------------------------------------------------------------ characters
    # Two slots: slot 0 is the character, slot 1 a second character in the same image
    # (characters.compose_group). Slot 1 is only ever set while slot 0 is.
    _SLOT_KEYS = ("character", "character2")  # QSettings

    @property
    def character(self) -> Optional[Character]:
        """The first (or only) character on the prompt card."""
        return self._chars[0]

    @property
    def outfit(self) -> Optional[Outfit]:
        """The first character's outfit (None: base prompt alone)."""
        return self._outfits[0]

    def _slots(self) -> List[characters.Slot]:
        """The characters to generate with and their outfits, in order."""
        return [(c, o) for c, o in zip(self._chars, self._outfits) if c is not None]

    def _set_character(self, cid: Optional[str], quiet: bool = False, slot: int = 0) -> None:
        c = self.characters_page.get(cid)
        if cid and c is None and not quiet:
            self.statusBar().showMessage(f"No character {cid!r}", 5000)
        other = self._chars[1 - slot]
        if c is not None and other is not None and c.id == other.id:
            if not quiet:
                self.statusBar().showMessage(f"{c.name} is already in the image", 5000)
            return
        if slot == 0 and c is None and self._chars[1] is not None:  # the second becomes the only one
            c, self._chars[1], self._outfits[1] = self._chars[1], None, None
            self.qs.setValue(self._SLOT_KEYS[1], "")
            self._fill_outfits(1)
        if slot == 1 and self._chars[0] is None:
            slot = 0
        self._chars[slot] = c
        self.qs.setValue(self._SLOT_KEYS[slot], c.id if c else "")
        self._fill_outfits(slot)
        self._update_slot(slot)
        self._update_group()
        if not quiet and c is not None:
            o = self._outfits[slot]
            self.statusBar().showMessage(f"Generating with {characters.slots_title(self._slots())}"
                                         if self._chars[1] else
                                         f"Generating with {c.name}" + (f" in {o.name}" if o else ""), 4000)

    def _update_slot(self, slot: int) -> None:
        """The picker row of ``slot``: avatar, name and prompt."""
        ui, c = self.slot_ui[slot], self._chars[slot]
        ui.clear.setVisible(c is not None)
        w, h = ui.avatar.width(), ui.avatar.height()
        if c is None:
            ui.name.setText("No character")
            n = len(self.characters_page.chars)
            ui.sub.setText(f"Choose one of {n} to add its prompt and LoRAs" if n
                           else "Create characters on the Characters page")
            ui.sub.setToolTip("")
            ui.avatar.setPixmap(theme.pixmap("user", theme.TEXT3, 22))
            ui.avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
            return
        ui.name.setText(c.name)
        loras = ", ".join(f"{display_name(Path(n).name)} {w:g}" for n, w in c.loras)
        ui.sub.setText(c.prompt + (f" · {loras}" if loras else ""))
        ui.sub.setToolTip(f"{c.prompt}\n\nLoRAs: {loras}" if loras else c.prompt)
        ui.avatar.setPixmap(self._avatar(c, w, h, 7))

    def _update_group(self) -> None:
        """What depends on how many characters are set: slot 1's rows, the swap row, Add
        character, the hint, the card and prompt titles."""
        a, b = self._chars
        self.slot_ui[1].picker.setVisible(b is not None)
        self.swap_row.setVisible(b is not None)
        self.add_char_btn.setVisible(a is not None and b is None and len(self.characters_page.chars) > 1)
        self.char_card.title.setText("CHARACTERS" if b else "CHARACTER")
        if b is not None:
            slots = self._slots()
            bits = []
            tag = characters.group_count_tag(slots)
            if tag:
                bits.append(f"Starts with {tag}")
            if characters.group_layout(self.raw) == "sides":
                bits.append(f"{slots[0][0].name} on the left, {slots[1][0].name} on the right")
            scale = characters.group_lora_scale(self.raw)
            if scale != 1 and sum(1 for c, o in slots if c.loras or (o and o.loras)) > 1:
                bits.append(f"both characters' LoRAs ×{scale:g}")
            bits.append(f"saved to {characters.GROUP_DIR}/")
            self.group_hint.setText(" · ".join(bits))
            self.group_hint.setToolTip(characters.group_prefix(slots, characters.group_layout(self.raw)))
        self.group_hint.setVisible(b is not None)
        if a is None:
            self.prompt_title.setText("PROMPT")
            self.prompt.setPlaceholderText("1girl, silver hair, night city, rain")
        else:
            self.prompt_title.setText("SCENE")
            who = f"{a.name} and {b.name} are" if b else f"{a.name} is"
            self.prompt.setPlaceholderText(f"What {who} doing: rooftop at dawn, wind, looking back")

    def _swap_characters(self) -> None:
        if self._chars[1] is None:
            return
        self._chars.reverse()
        self._outfits.reverse()
        for i, c in enumerate(self._chars):
            self.qs.setValue(self._SLOT_KEYS[i], c.id if c else "")
            self._fill_outfits(i)
            self._update_slot(i)
        self._update_group()
        self.statusBar().showMessage(f"Generating with {characters.slots_title(self._slots())}", 4000)

    # ------------------------------------------------------------------ outfits
    def _fill_outfits(self, slot: int = 0) -> None:
        """The outfit picker of ``slot``, on its character's remembered outfit (QSettings
        ``outfit/<id>``), else its default outfit, else none."""
        ui, c = self.slot_ui[slot], self._chars[slot]
        combo = ui.outfit_combo
        combo.blockSignals(True)
        combo.clear()
        if c is not None and c.outfits:
            for o in c.outfits:
                combo.addItem(o.name + (" · default" if o.id == c.default_outfit else ""), o.id)
                tip = o.prompt or "(no prompt)"
                if o.loras:
                    tip += "\n\nLoRAs: " + ", ".join(f"{display_name(Path(n).name)} {w:g}" for n, w in o.loras)
                combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
            combo.insertSeparator(combo.count())
            combo.addItem("No outfit", characters.NO_OUTFIT)
            combo.setItemData(combo.count() - 1, f"{c.name}'s base prompt alone", Qt.ItemDataRole.ToolTipRole)
        elif c is not None:
            combo.addItem("No outfits", characters.NO_OUTFIT)
            combo.setItemData(0, f"{c.name} has no outfits: the base prompt alone", Qt.ItemDataRole.ToolTipRole)
        if c is not None:
            combo.insertSeparator(combo.count())
            combo.addItem("Edit outfits…" if c.outfits else "Add an outfit…", self._EDIT_OUTFITS)
        combo.blockSignals(False)
        ui.outfit_row.setVisible(c is not None)
        if c is None or not c.outfits:
            self._outfits[slot] = None
            combo.setCurrentIndex(0)
            combo.setToolTip(combo.itemData(0, Qt.ItemDataRole.ToolTipRole) or "")
            return
        saved = self.qs.value(f"outfit/{c.id}", "") or ""
        if saved != characters.NO_OUTFIT and c.outfit(saved) is None:
            saved = c.default_outfit or characters.NO_OUTFIT
        self._set_outfit(saved, remember=False, slot=slot)

    def _set_outfit(self, oid: Optional[str], remember: bool = True, slot: int = 0) -> None:
        """Dress the character in ``slot`` in its outfit ``oid`` (None or ``NO_OUTFIT``: none)."""
        c = self._chars[slot]
        if c is None:
            return
        self._outfits[slot] = c.outfit(oid)
        key = self._outfits[slot].id if self._outfits[slot] else characters.NO_OUTFIT
        combo = self.slot_ui[slot].outfit_combo
        i = combo.findData(key)
        if i >= 0:
            combo.setCurrentIndex(i)
            combo.setToolTip(combo.itemData(i, Qt.ItemDataRole.ToolTipRole) or "")
        if remember:
            self.qs.setValue(f"outfit/{c.id}", key)
        if self._chars[1] is not None:
            self._update_group()  # the count tag and LoRA note may change

    _EDIT_OUTFITS = "\x00edit"  # the picker's last item: opens the character editor

    def _outfit_chosen(self, slot: int = 0) -> None:
        combo, c = self.slot_ui[slot].outfit_combo, self._chars[slot]
        if combo.currentData() == self._EDIT_OUTFITS:
            self._fill_outfits(slot)  # back on the outfit worn
            if c is not None:
                self.characters_page.edit(c.id, add_outfit=not c.outfits)
            return
        self._set_outfit(combo.currentData(), slot=slot)
        if c is not None:
            o = self._outfits[slot]
            what = f"in {o.name}" if o else "with no outfit"
            self.statusBar().showMessage(f"Generating {c.name} {what}", 4000)

    def _avatar(self, c: Character, w: int, h: int, radius: float) -> QPixmap:
        """The character's cover (else its newest solo image, else a placeholder), rounded."""
        item = self.characters_page.items.get(c.id)
        pm = load_cover(c.cover_path(), 120) or (item.data(CoverRole) if item else None)
        return _rounded(pm or placeholder_cover(c.id, c.name, w, h), w, h, radius)

    def _out_dir_for(self, cids) -> Path:
        """Where images made with the characters ``cids`` (ids, in order) go: the group folder
        for two, the character's output folder for one, else the output folder."""
        folder = characters.characters_dir(self.raw)
        cids = [c for c in cids or () if c]
        if len(cids) > 1:
            return characters.group_output_dir(folder)
        return characters.output_dir(folder, cids[0] if cids else None) or self.out_dir

    def _fill_character_menu(self, slot: int, menu: QMenu) -> None:
        menu.clear()
        cur, other = self._chars[slot], self._chars[1 - slot]
        for c in self.characters_page.all():
            a = menu.addAction(c.name, lambda cid=c.id: self._set_character(cid, slot=slot))
            a.setCheckable(True)
            a.setChecked(cur is not None and c.id == cur.id)
            if other is not None and c.id == other.id:
                a.setEnabled(False)  # already the other character
        if self.characters_page.chars:
            menu.addSeparator()
        if slot == 0:
            menu.addAction("No character", lambda: self._set_character(None)).setEnabled(cur is not None)
        elif cur is not None:
            menu.addAction("Remove the second character", lambda: self._set_character(None, slot=1))
        menu.addAction("Manage characters…", lambda: self._show_page(PAGE_CHARACTERS))

    def _generate_with(self, cid: str, oid: Optional[str] = None) -> None:
        """Make ``cid`` the only character (in outfit ``oid`` if given) and go to Generate."""
        self._set_character(None, quiet=True, slot=1)
        self._set_character(cid)
        if oid and self.character and self.character.outfits:
            self._set_outfit(oid)
            self.statusBar().showMessage(f"Generating with {self.character.name}" +
                                         (f" in {self.outfit.name}" if self.outfit else ""), 4000)
        self._show_page(PAGE_GENERATE)
        self.prompt.setFocus()

    def _characters_changed(self) -> None:
        HistoryFilter.character_names = {c.id: c.name for c in self.characters_page.chars.values()}
        ids = [c.id if c else self.qs.value(key, "") or None for c, key in zip(self._chars, self._SLOT_KEYS)]
        ids = [cid if cid in self.characters_page.chars else None for cid in ids]
        if ids[0] is None:  # the first was deleted: the second becomes the only one
            ids = [ids[1], None]
        self._chars, self._outfits = [None, None], [None, None]
        self._set_character(ids[0], quiet=True)
        if self.character is not None and ids[1]:
            self._set_character(ids[1], quiet=True, slot=1)
        else:  # (slot 1 set to None would mean slot 0 here)
            self.qs.setValue(self._SLOT_KEYS[1], "")
            self._fill_outfits(1)
            self._update_slot(1)
            self._update_group()
        if self.gallery_char and self.gallery_char not in self.characters_page.chars:  # deleted
            on_it = self.pages.currentIndex() == PAGE_GALLERY
            self._set_gallery_character(None)
            if on_it:
                self._show_page(PAGE_CHARACTERS)
        else:
            self._update_gallery_header()  # renamed, new cover

    def _new_character_from_image(self) -> None:
        path = self.current_path
        if not path:
            return
        try:
            src = load_source(Path(path))
        except OSError as e:
            QMessageBox.warning(self, "New character", str(e))
            return
        prompt, _ = _strip_template(src.positive or "", self.raw.pos_template)
        neg = src.negative or ""
        if neg.strip() == (self.raw.neg_template or "").strip():
            neg = ""
        prefill = Character(id="", name="", prompt=prompt, negative=neg if neg != "" else "",
                            loras=[(n, w) for n, w in (src.loras or []) if w])
        self._show_page(PAGE_CHARACTERS)
        self.characters_page.new_character(prefill, cover_from=path)

    def _open_in_viewer(self, path: str) -> None:
        self._set_current(path)
        self._show_page(PAGE_GENERATE)

    # ------------------------------------------------------------------ actions
    def generate(self) -> None:
        if not self.ready:
            return
        seed, count = self._next_seed(), self.count.value()
        slots = self._slots()
        job = GenerateJob(self._settings(), self.prompt.toPlainText().strip(), self._negative(),
                          seed, count, self.use_template.isChecked(), self.upscale.isChecked(),
                          self._out_dir_for([c.id for c, _ in slots]), slots)
        self.worker.submit(job)
        seeds = f"seeds {seed}–{(seed + count - 1) % (MAX_SEED + 1)}" if count > 1 else f"seed {seed}"
        title = (f"{count} × txt2img" if count > 1 else "txt2img") + (" + upscale" if job.upscale else "")
        if slots:
            title += f" · {characters.slots_title(slots)}"
        self._track(job.id, title, f"{seeds} · {self.width_.value()}×{self.height_.value()}")

    def refine_selected(self) -> None:
        path = self.current_path
        if not self.ready or not path:
            return
        item = self.items.get(path)
        cids = item_characters(item) if item is not None and item.data(ParamsRole) is not None \
            else [cid for cid, _ in read_params(Path(path))[1]]
        job = RefineJob(Path(path), self._settings(), self.prompt.toPlainText().strip(), self._negative(),
                        self._next_seed(), self.use_template.isChecked(), self.use_image_models.isChecked(),
                        self._out_dir_for(cids))
        self.worker.submit(job)
        self._track(job.id, "Upscale / refine", Path(path).name)

    def cancel(self) -> None:
        if self.busy or self.queued:
            self.worker.cancel()
            self.progress_card.set_status("Cancelling…")

    def load_selected_settings(self) -> None:
        """Copy the image's prompt, character, seed, model, LoRAs and (txt2img) size, steps and
        CFG into the form. The form fields are saved to the config file as usual."""
        path = self.current_path
        if not path:
            return
        try:
            src = load_source(Path(path))
        except OSError as e:
            QMessageBox.warning(self, "Load settings", str(e))
            return
        if src.positive is None:
            self.statusBar().showMessage(f"{Path(path).name} has no generation info", 5000)
            return
        tmpl = self.raw.pos_template
        prompt, templated = _strip_template(src.positive, tmpl)
        loras = src.loras
        recorded = src.group or ([(src.character, src.outfit)] if src.character else [])
        found, notes = [], []  # (character, outfit, recorded outfit id)
        for cid, oid in recorded:
            char = self.characters_page.get(cid)
            if char is None:
                notes.append(f"character {cid!r} no longer exists")
                continue
            found.append((char, char.outfit(oid), oid))
            if oid and char.outfit(oid) is None:
                notes.append(f"{char.name} no longer has the outfit {oid!r}")
        slots = [(c, o) for c, o, _ in found]
        if slots:
            prompt, loras = characters.strip_group(prompt, loras, slots)
        self._set_character(None, quiet=True, slot=1)
        for i in range(2):
            self._set_character(found[i][0].id if i < len(found) else None, quiet=True, slot=i)
        for i, (char, outfit, _) in enumerate(found[:2]):
            if char.outfits:
                self._set_outfit(outfit.id if outfit else None, slot=i)
        if notes:
            msg = "; ".join(notes)
            self.statusBar().showMessage(msg[:1].upper() + msg[1:], 8000)
        self.prompt.setPlainText(prompt)
        neg = src.negative or ""
        if slots:
            neg = characters.strip_group_negative(neg, slots)
        self.negative.setPlainText("" if templated and neg == (self.raw.neg_template or "").strip() else neg)
        self.use_template.setChecked(templated or not tmpl)
        if src.seed is not None:
            self.random_seed.setChecked(False)
            self.seed.setText(str(src.seed))
        self._loading = True  # one config write for all of it
        try:
            if src.model:
                found = find_installed(src.model[1], [self.model.itemData(i) for i in range(self.model.count())])
                if found:
                    self.model.setCurrentIndex(self.model.findData(found))
                else:
                    self.statusBar().showMessage(f"Model {src.model[1]!r} is not installed", 8000)
            if loras is not None:
                self.loras.set_chain(loras)
                self.packs.refresh()
            extra = _base_pass_values(src.image)
            if extra.get("size"):
                self._set_size(*extra["size"])
            if extra.get("steps"):
                self.steps.setValue(extra["steps"])
            if extra.get("cfg") is not None:
                self.cfg_spin.setValue(extra["cfg"])
        finally:
            self._loading = False
        self._form_changed()
        who = f" ({characters.slots_title(slots)})" if slots else ""
        if not notes:
            self.statusBar().showMessage(f"Loaded settings from {Path(path).name}{who}", 5000)

    def open_image(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Open image", str(self.out_dir),
                                                "Images (*.png *.jpg *.jpeg *.webp)")
        self._add_external([Path(f) for f in files])

    def choose_out_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output folder", str(self.out_dir))
        if d:
            self._queue_write({"output_dir": d})
            self.out_dir = Path(d)
            self.settings_page.set_values(self.raw, self.config_file, self._path_defaults())
            self._output_dir_changed()

    def _output_dir_changed(self) -> None:
        """Show the new output folder's images."""
        self.history.clear()
        self.items.clear()
        self.current_path = None
        self._scan_history()
        self._update_counts()
        if self.current_path is None:
            self._show_current()
        self.statusBar().showMessage(f"Saving to {self.out_dir}", 5000)

    def _reveal_current(self) -> None:
        folder = Path(self.current_path).parent if self.current_path else self.out_dir
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _save_as(self) -> None:
        """Save a copy of the current image. Same format: the file is copied, metadata and
        all; another format is re-encoded (only PNG keeps the generation parameters)."""
        path = self.current_path
        if not path:
            return
        src = Path(path)
        filters = {".png": "PNG image (*.png)", ".jpg": "JPEG image (*.jpg *.jpeg)", ".webp": "WebP image (*.webp)"}
        src_ext = ".jpg" if src.suffix.lower() == ".jpeg" else src.suffix.lower()
        start = Path(self.qs.value("save_dir", "") or src.parent) / src.name
        dest, chosen = QFileDialog.getSaveFileName(self, "Save image as", str(start), ";;".join(filters.values()),
                                                   filters.get(src_ext, filters[".png"]))
        if not dest:
            return
        d = Path(dest)
        if d.suffix.lower() not in IMAGE_SUFFIXES:
            d = d.with_name(d.name + next((e for e, f in filters.items() if f == chosen), src_ext))
        d_ext = ".jpg" if d.suffix.lower() == ".jpeg" else d.suffix.lower()
        try:
            if d.exists() and d.resolve() == src.resolve():
                return
            if d_ext == src_ext:
                shutil.copyfile(src, d)
            else:
                reader = QImageReader(str(src))
                reader.setAutoTransform(True)
                image = reader.read()
                if image.isNull() or not image.save(str(d), quality=95):
                    raise OSError(f"couldn't write {d.suffix} image")
        except OSError as e:
            QMessageBox.warning(self, "Save image", f"Couldn't save {d.name}:\n{e}")
            return
        self.qs.setValue("save_dir", str(d.parent))
        note = "" if d_ext in (src_ext, ".png") else " (generation parameters not kept in this format)"
        self.statusBar().showMessage(f"Saved {d.name}{note}", 6000)

    def _toggle_fullscreen(self) -> None:
        if self.fs_view is not None:
            self.fs_view.close()
            return
        pm = self.view.pixmap()
        if not self.current_path or pm is None:
            return
        fs = ImageCanvas(dots=False, fullscreen=True)
        fs.setWindowTitle(Path(self.current_path).name)
        fs.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        fs.set_pixmap(pm, self.current_path)
        self._wire_canvas(fs)
        fs.destroyed.connect(lambda: setattr(self, "fs_view", None))
        self.fs_view = fs
        screen = self.screen()
        if screen is not None:
            fs.setGeometry(screen.geometry())
        fs.showFullScreen()
        fs.activateWindow()
        fs.setFocus()

    # the lightbox: the current image over the darkened window, from the filmstrip or the Gallery grid
    def _build_lightbox(self) -> None:
        lb = self.lightbox = Lightbox(self)
        lb.step_requested.connect(self._step_current)
        lb.closed.connect(
            lambda: (self.gallery if self.pages.currentIndex() == PAGE_GALLERY else self.strip).setFocus())
        lb.canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        lb.canvas.customContextMenuRequested.connect(
            lambda pos: self._image_menu(lb.canvas.mapToGlobal(pos), lb.canvas))
        lb.canvas.fullscreen_requested.connect(self._toggle_fullscreen)

    def _open_lightbox(self, idx: QModelIndex) -> None:
        """Double-click in the filmstrip (a history index) or the Gallery grid (a proxy index)."""
        self._set_current((self.proxy.mapToSource(idx) if idx.model() is self.proxy else idx).data(PathRole))
        if self.current_path:
            self.lightbox.open_box()
            self._show_current()

    def _browse_position(self) -> tuple:
        """(model, row of the current image in it or -1): the filmstrip's history, or the
        filtered grid on the Gallery page."""
        gallery = self.pages.currentIndex() == PAGE_GALLERY
        model = self.proxy if gallery else self.history
        item = self.items.get(self.current_path) if self.current_path else None
        idx = QModelIndex() if item is None else self.proxy.mapFromSource(item.index()) if gallery else item.index()
        return model, (idx.row() if idx.isValid() else -1)

    def _lightbox_position(self) -> tuple:
        """(row, count) for the lightbox caption."""
        model, row = self._browse_position()
        return row, model.rowCount()

    def _step_current(self, delta: int) -> None:
        """Previous / next image in the filmstrip, or in the filtered grid on the Gallery page."""
        model, row = self._browse_position()
        if row >= 0 and 0 <= row + delta < model.rowCount():
            self._set_current(model.index(row + delta, 0).data(PathRole))

    def _copy_image(self) -> None:
        pm = self.view.pixmap()
        if pm is not None:
            QGuiApplication.clipboard().setPixmap(pm)
            self.statusBar().showMessage("Image copied", 3000)

    # ------------------------------------------------------------------ worker signals
    def _on_ready(self, lists: dict) -> None:
        self.lists = lists
        self.ready = True
        self._apply_to_form()  # fills the combos and records what they show, so nothing is written yet
        self.characters_page.set_lora_names(lists["loras"])
        for w in (self.model, self.vae, self.text_encoder, self.sampler, self.scheduler, self.upscale_model,
                  self.loras, self.refresh_btn):
            w.setEnabled(True)
        self._on_state(False, 0)

    def _refresh_lists(self) -> None:
        self.refresh_btn.setEnabled(False)
        self.statusBar().showMessage("Rescanning the model folders…")
        self.worker.refresh_lists()

    def _on_lists_refreshed(self, lists: dict) -> None:
        """Refill the file combos, keeping what each one shows (a file that has gone is marked not found)."""
        self.refresh_btn.setEnabled(True)
        if not lists:  # the rescan failed and reported why
            self.statusBar().clearMessage()
            return
        old, self.lists = self.lists, lists
        for combo, key in ((self.model, "models"), (self.vae, "vaes"), (self.text_encoder, "text_encoders"),
                           (self.upscale_model, "upscalers")):
            self._fill_combo(combo, lists[key], combo.currentData())
        self.loras.set_names(lists["loras"])
        self.characters_page.set_lora_names(lists["loras"])
        keys = ("models", "vaes", "text_encoders", "upscalers", "loras")
        added = sum(len(set(lists[k]) - set(old.get(k, ()))) for k in keys)
        gone = sum(len(set(old.get(k, ())) - set(lists[k])) for k in keys)
        self.statusBar().showMessage(f"Model lists refreshed · {added} new, {gone} gone" if added or gone
                                     else "Model lists refreshed · no changes", 5000)

    def _on_start_failed(self, msg: str) -> None:
        self._set_engine("ComfyUI failed to start", theme.RED)
        QMessageBox.critical(self, "ComfyUI failed to start", msg)

    def _on_status(self, text: str) -> None:
        if self.busy:
            # the step count is shown separately on the card
            self.progress_card.set_status(re.sub(r"\s*\d+/\d+$", "", text))
        else:
            self._set_engine(text, theme.GREEN if self.ready else theme.AMBER)

    def _on_state(self, busy: bool, queued: int) -> None:
        self.busy, self.queued = busy, queued
        self.generate_btn.setEnabled(self.ready)
        self.generate_btn.setText(f"Generate · {queued} queued" if queued else "Generate")
        active = busy or queued > 0
        self.cancel_btn.setEnabled(active)
        if active and self.progress_card.isHidden():
            self.progress_card.set_status("Waiting…")
            self.progress_card.set_progress(0, 0)
        self.progress_card.setVisible(active)
        self.progress_card.set_queued(queued)
        self.view._place_overlay()
        # queue tab: queued entries are gone when nothing waits, the running one when idle
        self.jobs = [j for j in self.jobs if (j["running"] and busy) or (not j["running"] and queued)]
        self._refresh_queue()
        self._update_image_actions()

    def _on_job_started(self, job_id: int) -> None:
        self.jobs = [j for j in self.jobs if j["id"] >= job_id]
        for j in self.jobs:
            j["running"] = j["id"] == job_id
        self._refresh_queue()

    def _track(self, job_id: int, title: str, sub: str) -> None:
        if not any(j["id"] == job_id for j in self.jobs):
            self.jobs.append({"id": job_id, "title": title, "sub": sub, "running": False})
        self._refresh_queue()

    def _refresh_queue(self) -> None:
        while self.queue_box.count() > 2:  # keep the empty label and the stretch
            item = self.queue_box.takeAt(1)
            if item.widget():
                item.widget().deleteLater()
        for i, j in enumerate(self.jobs):
            row = QFrame()
            row.setObjectName("queueRow")
            h = QHBoxLayout(row)
            h.setContentsMargins(12, 10, 12, 10)
            h.setSpacing(10)
            dot = QLabel()
            dot.setFixedSize(8, 8)
            dot.setStyleSheet(f"background: {theme.ACCENT if j['running'] else theme.AMBER}; border-radius: 4px;")
            text = QVBoxLayout()
            text.setSpacing(2)
            text.addWidget(label(("Running · " if j["running"] else "") + j["title"], 12, "strong",
                                 QFont.Weight.DemiBold))
            sub = ElidedLabel(j["sub"])
            sub.setFont(theme.font(11, mono=True))
            set_tone(sub, "label")
            text.addWidget(sub)
            h.addWidget(dot, 0, Qt.AlignmentFlag.AlignVCenter)
            h.addLayout(text, 1)
            self.queue_box.insertWidget(1 + i, row)
        self.queue_empty.setVisible(not self.jobs)
        n = len(self.jobs)
        self.side_tabs.setTabText(1, f"Queue  {n}" if n else "Queue")

    def _on_image(self, path: str, image: QImage) -> None:
        thumb = image.scaled(THUMB, THUMB, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                             Qt.TransformationMode.SmoothTransformation)
        item = self._add_item(Path(path), front=True, params=read_params(Path(path)))
        self.characters_page.history_changed()
        item.setData(QPixmap.fromImage(thumb), ThumbRole)
        self._set_current(path)

    def _on_error(self, message: str, details: str) -> None:
        box = QMessageBox(QMessageBox.Icon.Warning, "Generation failed", message, parent=self)
        if details and details != message:
            box.setDetailedText(details)
        box.exec()

    # ------------------------------------------------------------------ history
    def _history_folders(self) -> List[Path]:
        """The output folder and every character's output folder."""
        folders, seen = [], set()
        for d in [self.out_dir, *characters.output_dirs(characters.characters_dir(self.raw))]:
            key = d.resolve()
            if key not in seen and d.is_dir():
                seen.add(key)
                folders.append(d)
        return folders

    def _scan_history(self) -> None:
        def mtime(p: Path) -> float:
            try:
                return p.stat().st_mtime
            except OSError:
                return 0.0
        files: List[Path] = []
        for d in self._history_folders():
            try:
                found = [p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
            except OSError:
                continue
            files += sorted(found, key=mtime, reverse=True)[:HISTORY_LIMIT]
        files.sort(key=mtime, reverse=True)
        for p in files:
            self._add_item(p)
        self._load_thumbs(files)
        if files:
            self._set_current(str(files[0]))

    def _load_thumbs(self, paths: List[Path]) -> None:
        if not paths:
            return
        loader = ThumbLoader(paths)
        loader.loaded.connect(self._on_thumb)
        loader.finished.connect(lambda: self.loaders.remove(loader))
        self.loaders.append(loader)
        loader.start()

    def _on_thumb(self, path: str, image: QImage, params: str, slots: tuple) -> None:
        item = self.items.get(path)
        if item is None:
            self.trash_page.set_thumb(path, image)
            return
        self._set_params(item, (params, slots))
        if not image.isNull():
            item.setData(QPixmap.fromImage(image), ThumbRole)
        if self.gallery_char and any(cid == self.gallery_char for cid, _ in slots):
            self._update_counts()

    def _set_params(self, item: QStandardItem, info: tuple) -> None:
        """``info``: (A1111 parameters text, ((character id, outfit id or None), ...)), as
        ``read_params`` returns them."""
        params, slots = info
        path = item.data(PathRole)
        seed, badge = item_badges(path, params)
        item.setData(params, ParamsRole)
        item.setData(tuple(cid for cid, _ in slots) or None, CharacterRole)
        item.setData(tuple(oid for _, oid in slots) or None, OutfitRole)
        item.setData(seed, SeedRole)
        item.setData(badge, BadgeRole)
        first = params.strip().split("\n", 1)[0][:200] if params else ""
        item.setToolTip(f"{Path(path).name}\n{first}".rstrip())

    def _add_item(self, path: Path, front: bool = False, params: Optional[tuple] = None,
                  row: Optional[int] = None) -> QStandardItem:
        """Add (or move) an image to the history: at the end, the front or ``row``."""
        key = str(path)
        if key in self.items:
            item = self.history.takeRow(self.items[key].row())[0]
        else:
            item = QStandardItem()
            item.setEditable(False)
            item.setData(key, PathRole)
            item.setToolTip(path.name)
            self.items[key] = item
        if params is not None:
            self._set_params(item, params)
        if front or row is not None:
            self.history.insertRow(0 if front else row, item)
        else:
            self.history.appendRow(item)
        self._update_counts()
        return item

    def _add_external(self, paths: List[Path]) -> None:
        paths = [p for p in paths if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
        for p in reversed(paths):
            self._add_item(p, front=True)
        self._load_thumbs(paths)
        if paths:
            self._set_current(str(paths[0]))

    # deleting: images go to the trash (the Recently deleted page) and come back from it
    def trash_images(self, paths: List[str]) -> None:
        paths = [p for p in dict.fromkeys(paths) if p in self.items]
        if not paths:
            return
        gone = set(paths)
        nxt = self.current_path
        if self.current_path in gone:  # the next image in the list being browsed, else the one before
            model, row = self._browse_position()
            order = [model.index(r, 0).data(PathRole) for r in range(model.rowCount())]
            nxt = next((p for p in order[row + 1:] if p not in gone), None) if row >= 0 else None
            if nxt is None and row >= 0:
                nxt = next((p for p in reversed(order[:row]) if p not in gone), None)
        try:
            moved = self.trash_page.trash.move_in([Path(p) for p in paths])
        except OSError as e:
            QMessageBox.warning(self, "Move to trash", f"Couldn't move the image to the trash:\n{e}")
            return
        self._syncing = True  # the views' current moves as rows go; pick the next one once, below
        try:
            added = []
            for src, entry in moved:
                item = self.items.pop(str(src))
                added.append((entry, item.data(ThumbRole)))
                self.history.removeRow(item.row())
        finally:
            self._syncing = False
        self.trash_page.add(added)
        self.characters_page.history_changed()
        self._update_counts()
        if self.current_path not in self.items:
            if nxt not in self.items:  # it couldn't be moved after all
                nxt = self.current_path if self.current_path in self.items else None
            self._set_current(nxt)
        n, skipped = len(moved), len(paths) - len(moved)
        msg = f"Moved {n} image{'s' if n != 1 else ''} to Recently deleted"
        self.statusBar().showMessage(msg + (f"; {skipped} couldn't be moved" if skipped else ""), 6000)

    def _restored_from_trash(self, restored: list) -> None:
        """``restored``: [(path, thumbnail or None)] put back by the Recently deleted page;
        each goes back in the history where its date puts it."""
        def mtime(p: str) -> float:
            try:
                return Path(p).stat().st_mtime
            except OSError:
                return 0.0
        times = [mtime(self.history.index(r, 0).data(PathRole)) for r in range(self.history.rowCount())]
        missing = []
        for path, pm in restored:
            t = mtime(path)
            row = next((r for r, other in enumerate(times) if other < t), len(times))
            times.insert(row, t)
            item = self._add_item(Path(path), params=read_params(Path(path)), row=row)
            if pm is not None and not pm.isNull():
                item.setData(pm, ThumbRole)
            else:
                missing.append(Path(path))
        self._load_thumbs(missing)
        self.characters_page.history_changed()
        if self.current_path is None and restored:
            self._set_current(restored[0][0])

    def _update_counts(self) -> None:
        n = self.history.rowCount()
        text = f"{n} image{'s' if n != 1 else ''}"
        self.count_label.setText(text)
        self.dir_label.setText(str(self.out_dir))
        if not hasattr(self, "gallery_sub"):
            return
        c = self.characters_page.get(self.gallery_char) if hasattr(self, "characters_page") else None
        if c is None:
            self.gallery_sub.setText(f"{text} · {self.out_dir}")
        else:
            mine = [self.history.index(row, 0) for row in range(n)
                    if c.id in item_characters(self.history.index(row, 0))]
            text = f"{len(mine)} image{'s' if len(mine) != 1 else ''}"
            group = sum(1 for idx in mine if len(item_characters(idx)) > 1)
            if group:
                text += f" · {group} with others"
            if self.gallery_outfit and c.outfits:
                worn = sum(1 for idx in mine if (item_outfit(idx, c.id) or characters.NO_OUTFIT) == self.gallery_outfit)
                o = c.outfit(self.gallery_outfit)
                text += f" · {worn} {'in ' + o.name if o else 'with no outfit'}"
            where = str(c.output_dir()) + (f" + {characters.GROUP_DIR}/" if group else "")
            self.gallery_sub.setText(f"{text} · {where}")

    # selection: one current image, mirrored in the filmstrip and the gallery grid (where
    # Ctrl / Shift+click select several around it)
    def _on_view_current(self, src_index: QModelIndex, origin: QListView) -> None:
        if not self._syncing:
            self._set_current(src_index.data(PathRole) if src_index.isValid() else None, origin)

    def _set_current(self, path: Optional[str], origin: Optional[QListView] = None) -> None:
        """Make ``path`` the current image and select it alone in the views, except in
        ``origin``, the view the user picked it in, which keeps its own selection."""
        item = self.items.get(path) if path else None
        self._syncing = True
        try:
            for view, idx in ((self.strip, item.index() if item else QModelIndex()),
                              (self.gallery, self.proxy.mapFromSource(item.index()) if item else QModelIndex())):
                if view is origin:
                    continue
                sel = view.selectionModel()
                if idx.isValid():
                    sel.setCurrentIndex(idx, QItemSelectionModel.SelectionFlag.ClearAndSelect)
                    view.scrollTo(idx)
                else:
                    sel.clear()
        finally:
            self._syncing = False
        if path != self.current_path or item is None:
            self.current_path = path if item else None
            self._show_current()

    def _show_current(self) -> None:
        self._update_image_actions()
        path = self.current_path
        canvases, panels = (self.view, self.g_view), (self.details, self.g_details)
        lightbox = self.lightbox.isVisible()
        if path is None:
            self.lightbox.close_box()
            if self.fs_view is not None:
                self.fs_view.close()
            for c in canvases:
                c.clear_image()
            for d in panels:
                d.clear()
            self.file_label.setText("")
            self.g_file.setText("")
            self.kind_chip.hide()
            return
        name = Path(path).name
        self.file_label.setText(name)
        self.g_file.setText(name)
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            for c in canvases:
                c.clear_image(f"Can't read {name}")
            for d in panels:
                d.clear(f"Can't read {name}")
            if lightbox:
                self.lightbox.set_unreadable(path, *self._lightbox_position())
            self.kind_chip.hide()
            return
        params = image.text("parameters")
        item = self.items.get(path)
        if item is not None and item.data(ParamsRole) is None:
            keys = (characters.PNG_KEY, characters.OUTFIT_KEY, characters.GROUP_KEY, characters.GROUP_OUTFITS_KEY)
            self._set_params(item, (params, tuple(characters.read_group_text({k: image.text(k) for k in keys}))))
        pm = QPixmap.fromImage(image)
        for c in canvases:
            c.set_pixmap(pm, path)
        if self.fs_view is not None:
            self.fs_view.set_pixmap(pm, path)
            self.fs_view.setWindowTitle(name)
        if lightbox:
            self.lightbox.set_pixmap(pm, path, *self._lightbox_position())
        for d in panels:
            d.show_info(path, image.size(), params)
        details = parse_parameters(params)["details"]
        self.kind_chip.setText("refined" if is_refined(path, details) else "txt2img")
        self.kind_chip.setVisible(bool(params) and not self._compact)

    def _update_image_actions(self) -> None:
        has = self.current_path is not None
        for b in (self.refine_btn, self.g_refine_btn):
            b.setEnabled(has and self.ready)
        for b in (self.load_btn, self.g_use_btn, self.open_btn, self.copy_img_btn, self.reveal_btn, self.zoom_btn):
            b.setEnabled(has)

    def _view_menu(self, view: ThumbGrid, pos) -> None:
        idx = view.indexAt(pos)
        targets: List[str] = []
        if idx.isValid():
            sel = view.selectionModel()
            if not sel.isSelected(idx):
                sel.setCurrentIndex(idx, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            elif idx != view.currentIndex():  # keep the selection; show the clicked image
                sel.setCurrentIndex(idx, QItemSelectionModel.SelectionFlag.NoUpdate)
            targets = self._view_paths(view, view.selected_rows())
        if self.current_path:
            self._image_menu(view.viewport().mapToGlobal(pos), trash=targets)

    def _view_paths(self, view: QListView, rows: List[QModelIndex]) -> List[str]:
        """The image paths of ``rows`` of ``view`` (the filmstrip or the gallery grid)."""
        return [(self.proxy.mapToSource(i) if view is self.gallery else i).data(PathRole) for i in rows if i.isValid()]

    def _wire_canvas(self, canvas: ImageCanvas) -> None:
        canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        canvas.customContextMenuRequested.connect(lambda pos: self._image_menu(canvas.mapToGlobal(pos), canvas))
        canvas.fullscreen_requested.connect(self._toggle_fullscreen)
        canvas.step_requested.connect(self._step_current)

    def _image_menu(self, global_pos, canvas: Optional[ImageCanvas] = None,
                    trash: Optional[List[str]] = None) -> None:
        """``trash``: the images "Move to trash" moves (default: the current one)."""
        path = self.current_path
        trash = trash or ([path] if path else [])
        m = QMenu(canvas or self)
        if path:
            m.addAction("Open in image viewer", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
            m.addAction("Copy image", self._copy_image)
            m.addAction("Save as…", self._save_as)
            if canvas is not None:
                m.addSeparator()
                self._fill_zoom_menu(m.addMenu("Zoom"), canvas)
                m.addAction("Exit fullscreen" if canvas is self.fs_view else "Fullscreen", self._toggle_fullscreen)
            m.addSeparator()
            m.addAction("Upscale / refine", self.refine_selected).setEnabled(self.ready)
            m.addAction("Load settings", self.load_selected_settings)
            m.addAction("New character from image…", self._new_character_from_image)
            if self.character:
                c = self.character
                m.addAction(f"Use as {c.name}'s cover", lambda: self.characters_page.set_cover_from(c.id, path))
            m.addSeparator()
            m.addAction("Copy prompt", lambda: self._copy_info("positive"))
            m.addAction("Copy seed", lambda: self._copy_info("seed"))
            m.addAction("Copy path", lambda: QGuiApplication.clipboard().setText(path))
            m.addAction("Open containing folder",
                        lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent))))
            m.addSeparator()
            n = len(trash)
            a = m.addAction(theme.icon("trash", theme.RED, size=16), f"Move {n} images to trash" if n > 1 else
                            "Move to trash", lambda: self.trash_images(trash))
            a.setShortcut(QKeySequence(QKeySequence.StandardKey.Delete))
            a.setShortcutVisibleInContextMenu(True)
            m.addSeparator()
        m.addAction("Open image…", self.open_image)
        m.exec(global_pos)

    @staticmethod
    def _fill_zoom_menu(m: QMenu, canvas: ImageCanvas) -> None:
        m.clear()
        has = canvas.pixmap() is not None
        z, fit = canvas.zoom(), canvas.is_fit()

        def add(text: str, fn, keys: str = "", checked: Optional[bool] = None) -> None:
            a = m.addAction(text, fn)
            a.setEnabled(has)
            if keys:
                a.setShortcut(QKeySequence(keys))
            if checked is not None:
                a.setCheckable(True)
                a.setChecked(has and checked)

        add("Zoom in", canvas.zoom_in, "+")
        add("Zoom out", canvas.zoom_out, "-")
        m.addSeparator()
        add("Fit to window", canvas.fit_to_view, "0", fit)
        for preset in ZOOM_PRESETS:
            text = f"{round(preset * 100)}%" + (" (actual pixels)" if preset == 1.0 else "")
            add(text, lambda p=preset: canvas.set_zoom(p), "1" if preset == 1.0 else "",
                not fit and abs(z - preset) < 1e-3)

    def _copy_info(self, key: str) -> None:
        path = self.current_path
        if not path:
            return
        try:
            value = getattr(load_source(Path(path)), key)
        except OSError:
            value = None
        if value is None:
            self.statusBar().showMessage(f"No {key} stored in {Path(path).name}", 5000)
        else:
            QGuiApplication.clipboard().setText(str(value))
            self.statusBar().showMessage(f"Copied the {'prompt' if key == 'positive' else key}", 3000)

    # ------------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, event) -> None:
        if any(u.isLocalFile() and u.toLocalFile().lower().endswith(IMAGE_SUFFIXES)
               for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self._add_external([Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()])

    # ------------------------------------------------------------------ persistence
    def _restore(self) -> None:
        q = self.qs
        if q.value("geometry"):
            self.restoreGeometry(q.value("geometry"))
        if q.value("layout/split"):
            self.split.restoreState(q.value("layout/split"))
        if q.value("layout/characters_split"):
            self.characters_page.split.restoreState(q.value("layout/characters_split"))
        self.prompt.setPlainText(q.value("prompt", "") or "")
        self.negative.setPlainText(q.value("negative", "") or "")
        self.use_template.setChecked(q.value("use_template", True, type=bool))
        self.random_seed.setChecked(q.value("random_seed", True, type=bool))
        self._seed_mode(self.random_seed.isChecked())
        self.seed.setText(q.value("seed", "") or "")
        self.upscale.setChecked(q.value("upscale", False, type=bool))
        self.use_image_models.setChecked(q.value("use_image_models", True, type=bool))
        self.gallery.restore_zoom(q.value("gallery/zoom", 1.0, type=float))
        self._update_template_hint()

    def closeEvent(self, event) -> None:
        q = self.qs
        q.setValue("geometry", self.saveGeometry())
        q.setValue("layout/split", self.split.saveState())
        q.setValue("layout/characters_split", self.characters_page.split.saveState())
        q.setValue("prompt", self.prompt.toPlainText())
        q.setValue("negative", self.negative.toPlainText())
        q.setValue("use_template", self.use_template.isChecked())
        q.setValue("random_seed", self.random_seed.isChecked())
        q.setValue("seed", self.seed.text())
        q.setValue("upscale", self.upscale.isChecked())
        q.setValue("use_image_models", self.use_image_models.isChecked())
        q.setValue("gallery/zoom", self.gallery.zoom_setting())
        self._write_config()
        q.sync()
        if self.fs_view is not None:
            self.fs_view.close()
        self._set_engine("Shutting down…", theme.AMBER)
        for loader in self.loaders:
            loader.requestInterruption()
        self.worker.stop()
        # Shutdown frees the models on the worker thread before the process exits (see
        # Engine.shutdown); wait for it so atexit has nothing left to do.
        self.worker.wait()
        for loader in list(self.loaders):
            loader.wait()
        self.gallery.shutdown()
        event.accept()


# ====================================================================== helpers
class _CharSlot:
    """One character slot on the prompt card: the picker row and the outfit row under it.
    Slot 0 is the character; slot 1 the second character of a group image."""

    def __init__(self, win: "MainWindow", i: int) -> None:
        self.i = i
        second = i == 1
        self.picker = QFrame()
        self.picker.setObjectName("charPicker")
        self.picker.setCursor(Qt.CursorShape.PointingHandCursor)
        ph = QHBoxLayout(self.picker)
        ph.setContentsMargins(8, 8, 6, 8)
        ph.setSpacing(10)
        self.avatar = QLabel()
        self.avatar.setFixedSize(36, 44)
        names = QVBoxLayout()
        names.setSpacing(2)
        self.name = label("No character", 13, "strong", QFont.Weight.DemiBold)
        self.sub = ElidedLabel("")
        self.sub.setFont(theme.font(11))
        set_tone(self.sub, "muted")
        names.addWidget(self.name)
        names.addWidget(self.sub)
        self.btn = icon_button("down", "Choose the second character" if second else "Choose a character",
                               size=30, icon_size=16)
        self.menu = QMenu(self.btn)
        self.menu.aboutToShow.connect(lambda: win._fill_character_menu(i, self.menu))
        self.btn.setMenu(self.menu)
        self.btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0; }")
        self.clear = icon_button("x", "Remove the second character" if second else "No character",
                                 size=30, icon_size=14)
        self.clear.clicked.connect(lambda: win._set_character(None, slot=i))
        ph.addWidget(self.avatar)
        ph.addLayout(names, 1)
        ph.addWidget(self.btn)
        ph.addWidget(self.clear)
        self.picker.mousePressEvent = lambda _e: self.btn.showMenu()

        # the slot character's outfit
        self.outfit_row = QWidget()
        orow = QHBoxLayout(self.outfit_row)
        orow.setContentsMargins(0, 0, 0, 0)
        orow.setSpacing(8)
        shirt = QLabel()
        shirt.setPixmap(theme.pixmap("shirt", theme.TEXT3, 16))
        shirt.setToolTip("Outfit")
        self.outfit_combo = win._combo()
        self.outfit_combo.setAccessibleName("Second character's outfit" if second else "Outfit")
        self.outfit_combo.activated.connect(lambda _i: win._outfit_chosen(i))
        orow.addWidget(shirt)
        orow.addWidget(self.outfit_combo, 1)
        self.outfit_row.hide()


def _hline() -> QFrame:
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background: {theme.DIVIDER}; border: none;")
    return line


def _rounded(pm: QPixmap, w: int, h: int, radius: float) -> QPixmap:
    """``pm`` cover-cropped to w×h with rounded corners."""
    out = QPixmap(w * 2, h * 2)
    out.setDevicePixelRatio(2.0)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, w, h), radius, radius)
    p.setClipPath(path)
    draw_cover(p, QRectF(0, 0, w, h), pm)
    p.end()
    return out


def _strip_template(prompt: str, template: Optional[str]) -> tuple:
    """Undo ``apply_template``: (prompt without the template, whether it was there)."""
    t = (template or "").strip()
    if t and prompt.endswith(t):
        return prompt[:-len(t)].rstrip().rstrip(",").rstrip(), True
    return prompt, False


def _base_pass_values(img) -> dict:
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


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Anima Generator GUI")
    ap.add_argument("-c", "--config", default=None,
                    help="config file (default: $ANIMA_CONFIG, ./config.ini, ~/.config/anima-generator/config.ini)")
    ap.add_argument("--comfy-dir", default=None,
                    help="ComfyUI checkout (default: $ANIMA_COMFY_DIR, else the config's [ENGINE] comfy_dir)")
    ap.add_argument("--fast-disk", action="store_true",
                    help="keep model weights backed by the model files instead of copying them "
                         "into RAM: much less RAM, may be slower on slow disks")
    ap.add_argument("-v", "--verbose", action="store_true")
    a, qt_args = ap.parse_known_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    QGuiApplication.setDesktopFileName(APP_NAME)
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName("Anima Generator")
    theme.apply(app)
    win = MainWindow(a.config, a.comfy_dir, a.verbose, a.fast_disk)
    win.show()
    return app.exec()
