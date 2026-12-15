"""Generation settings: config file + overrides, and injection into a workflow.

Precedence (lowest to highest): values already in the workflow JSON, the config
file, then explicit overrides (CLI flags / GUI). A setting left as ``None`` keeps
whatever the level below it had.

The config file is INI and uses the same sections and keys as ComfyUI-DiscordBot's
``config.properties``, so that file can be passed with ``--config`` as-is::

    [PROMPT_TEMPLATE]  pos, neg
    [DIFFUSION_MODEL]  diffusion_model_name
    [CHECKPOINT]       checkpoint_name
    [LORA]             loras (a chain: "name:strength, name:strength" or one per line),
                       or the bot's single lora_name + strength; disabled (this app only:
                       LoRAs switched off in the chain, "name:strength@position"),
                       packs_dir (LoRA packs, see ``lorapacks``)
    [VAE]              vae_name
    [TEXT_ENCODER]     clip_name (CLIPLoader)
    [TEXT2IMG]         workflow (or the bot's "config"), width, height
    [BASE_SAMPLER_CFG] steps, cfg, sampler, scheduler
    [REF_SAMPLER_CFG]  steps, cfg, sampler, scheduler, denoise (img2img / refine samplers)
    [UPSCALE]          workflow, scale, upscale_model (img2img / upscale)
    [OUTPUT]           dir (where images are saved)
    [CHARACTERS]       dir (character files, see ``characters``)
    [ENGINE]           comfy_dir, python, fast_disk
    [SERVER]           enabled, port (the phone app, see ``server``)
    [CHAT]             url, default_model, user_name, num_ctx, num_gpu, keep_alive, summarise_at,
                       summarise_hard, keep_recent, memory_budget, image_size (see ``chat``)

The bot's ``[UPSCALE] config`` key is ignored: it points at a workflow that needs the
impact-pack custom nodes. ``populate`` is the port of the bot's ``populate_nodes``.

The GUI edits the same file in place (``update_config``), the way the bot's slash
commands do, so the CLI, the bot and the GUI share one set of settings.
"""

from __future__ import annotations

import configparser
import dataclasses
import os
import re
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .workflow import (bypass_upscale_models, find_prompt_node_ids, get_loras, is_sampler, load_workflow,
                       sampler_role, set_input_image, set_loras, set_seed)

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_SEARCH = (
    PROJECT_DIR / "config.ini",
    Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "ensemble" / "config.ini",
)
# Tracked defaults; config.ini itself is local (gitignored). Read when no config.ini exists,
# and copied to config.ini the first time the GUI saves.
EXAMPLE_CONFIG = PROJECT_DIR / "config.example.ini"

MODEL_LOADERS = ("UNETLoader", "DiffusionModel")
CHECKPOINT_LOADERS = ("CheckpointLoaderSimple", "CheckpointLoader")
DEFAULT_TXT2IMG_WORKFLOW = "txt2img-api.json"
DEFAULT_IMG2IMG_WORKFLOW = "img2img-api.json"
DEFAULT_UPSCALE = 1.25  # net scale of the img2img pass when nothing else sets it
SIZE_MULTIPLE = 16      # img2img target sizes are rounded to this (VAE x8, Anima patch x2)

Lora = Tuple[str, float]
DisabledLora = Tuple[int, str, float]  # (position in the full chain, name, strength)
ChainEntry = Tuple[str, float, bool]   # (name, strength, enabled): a chain with its switched-off rows


@dataclass
class Settings:
    workflow: Optional[str] = None
    pos_template: Optional[str] = None
    neg_template: Optional[str] = None
    diffusion_model: Optional[str] = None
    checkpoint: Optional[str] = None
    loras: Optional[List[Lora]] = None  # None: keep the workflow's LoRAs; []: remove them
    # LoRAs switched off in the GUI's chain: kept with their place but never applied. Their own
    # [LORA] key, because ComfyUI-DiscordBot reads `loras` and must see only what's applied.
    disabled_loras: Optional[List[DisabledLora]] = None
    vae: Optional[str] = None
    text_encoder: Optional[str] = None  # CLIPLoader clip_name
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    cfg: Optional[float] = None
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    # img2img / refine samplers (latent from VAEEncode or another sampler). steps and
    # denoise fall back to the workflow's values; cfg/sampler/scheduler to the base ones.
    ref_steps: Optional[int] = None
    ref_cfg: Optional[float] = None
    ref_sampler: Optional[str] = None
    ref_scheduler: Optional[str] = None
    denoise: Optional[float] = None
    img2img_workflow: Optional[str] = None
    upscale_by: Optional[float] = None      # net scale; None -> DEFAULT_UPSCALE
    upscale_model: Optional[str] = None     # UpscaleModelLoader model_name
    output_dir: Optional[str] = None
    characters_dir: Optional[str] = None
    lora_packs_dir: Optional[str] = None
    fast_disk: Optional[bool] = None
    comfy_dir: Optional[str] = None  # ComfyUI checkout imported by the engine
    python: Optional[str] = None     # interpreter the launchers run (ComfyUI's venv)
    server_enabled: Optional[bool] = None  # the window serves the phone app ([SERVER], see server.py)
    server_port: Optional[int] = None
    # Character chat through Ollama ([CHAT], see chat.py). None: chat.py's defaults.
    chat_url: Optional[str] = None
    chat_default_model: Optional[str] = None
    chat_user_name: Optional[str] = None
    chat_num_ctx: Optional[int] = None
    chat_num_gpu: Optional[int] = None
    chat_keep_alive: Optional[str] = None
    chat_summarise_at: Optional[float] = None
    chat_summarise_hard: Optional[float] = None
    chat_keep_recent: Optional[int] = None
    chat_memory_budget: Optional[float] = None
    chat_image_size: Optional[int] = None
    source: Optional[str] = None  # config file these came from, for messages

    def merged(self, **overrides: Any) -> "Settings":
        """Copy with every non-None override applied."""
        return dataclasses.replace(self, **{k: v for k, v in overrides.items() if v is not None})

    def summary(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name != "source" and getattr(self, f.name) not in (None, "")}


def _bool(raw: str) -> bool:
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError("expected true or false")


# (section, key(s), field, type). The first key present wins; writes use the first key.
_CONFIG_MAP = (
    ("PROMPT_TEMPLATE", ("pos",), "pos_template", str),
    ("PROMPT_TEMPLATE", ("neg",), "neg_template", str),
    ("DIFFUSION_MODEL", ("diffusion_model_name",), "diffusion_model", str),
    ("CHECKPOINT", ("checkpoint_name",), "checkpoint", str),
    ("VAE", ("vae_name",), "vae", str),
    ("TEXT_ENCODER", ("clip_name",), "text_encoder", str),
    ("TEXT2IMG", ("workflow", "config"), "workflow", str),
    ("TEXT2IMG", ("width",), "width", int),
    ("TEXT2IMG", ("height",), "height", int),
    ("BASE_SAMPLER_CFG", ("steps",), "steps", int),
    ("BASE_SAMPLER_CFG", ("cfg",), "cfg", float),
    ("BASE_SAMPLER_CFG", ("sampler",), "sampler", str),
    ("BASE_SAMPLER_CFG", ("scheduler",), "scheduler", str),
    ("REF_SAMPLER_CFG", ("steps",), "ref_steps", int),
    ("REF_SAMPLER_CFG", ("cfg",), "ref_cfg", float),
    ("REF_SAMPLER_CFG", ("sampler",), "ref_sampler", str),
    ("REF_SAMPLER_CFG", ("scheduler",), "ref_scheduler", str),
    ("REF_SAMPLER_CFG", ("denoise",), "denoise", float),
    ("UPSCALE", ("workflow",), "img2img_workflow", str),
    ("UPSCALE", ("scale",), "upscale_by", float),
    ("UPSCALE", ("upscale_model",), "upscale_model", str),
    ("OUTPUT", ("dir",), "output_dir", str),
    ("CHARACTERS", ("dir",), "characters_dir", str),
    ("LORA", ("packs_dir",), "lora_packs_dir", str),
    ("ENGINE", ("comfy_dir",), "comfy_dir", str),
    ("ENGINE", ("python",), "python", str),
    ("ENGINE", ("fast_disk",), "fast_disk", _bool),
    ("SERVER", ("enabled",), "server_enabled", _bool),
    ("SERVER", ("port",), "server_port", int),
    ("CHAT", ("url",), "chat_url", str),
    ("CHAT", ("default_model",), "chat_default_model", str),
    ("CHAT", ("user_name",), "chat_user_name", str),
    ("CHAT", ("num_ctx",), "chat_num_ctx", int),
    ("CHAT", ("num_gpu",), "chat_num_gpu", int),
    ("CHAT", ("keep_alive",), "chat_keep_alive", str),
    ("CHAT", ("summarise_at",), "chat_summarise_at", float),
    ("CHAT", ("summarise_hard",), "chat_summarise_hard", float),
    ("CHAT", ("keep_recent",), "chat_keep_recent", int),
    ("CHAT", ("memory_budget",), "chat_memory_budget", float),
    ("CHAT", ("image_size",), "chat_image_size", int),
)
# Fields that hold a path, relative to the config file's folder.
PATH_FIELDS = ("workflow", "img2img_workflow", "output_dir", "characters_dir", "lora_packs_dir", "comfy_dir")
NO_LORAS = "none"  # [LORA] loras = none: remove every LoRA, the workflow's too

# Placeholder values shipped in the bot's example config; treat as unset.
_PLACEHOLDERS = ("YOUR_CHECKPOINT_NAME_HERE.safetensors",)


def find_config(path: Optional[str] = None) -> Optional[Path]:
    """Explicit path, else $ENSEMBLE_CONFIG, else the first of CONFIG_SEARCH that exists, else
    the shipped config.example.ini."""
    explicit = path or os.environ.get("ENSEMBLE_CONFIG")
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"config file not found: {p}")
        return p
    found = next((p for p in CONFIG_SEARCH if p.is_file()), None)
    return found or (EXAMPLE_CONFIG if EXAMPLE_CONFIG.is_file() else None)


def load_settings(path: Optional[str] = None) -> Settings:
    """Read settings from a config file (see module doc). No file -> all None."""
    p = find_config(path)
    if p is None:
        return Settings()
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(p)
    sections = {s.upper(): s for s in cp.sections()}

    values: Dict[str, Any] = {}
    for section, keys, field, typ in _CONFIG_MAP:
        real = sections.get(section)
        if real is None:
            continue
        for key in keys:
            raw = cp.get(real, key, fallback="").strip()
            if not raw or raw in _PLACEHOLDERS:
                continue
            try:
                values[field] = typ(raw)
            except ValueError as e:
                raise ValueError(f"{p}: [{section}] {key} = {raw!r}: {e}") from None
            break

    lora = sections.get("LORA")
    if lora is not None:
        try:
            raw = cp.get(lora, "loras", fallback="").strip()
            if raw.lower() == NO_LORAS:
                values["loras"] = []
            elif raw:
                values["loras"] = parse_loras(raw)
            elif cp.get(lora, "lora_name", fallback="").strip():
                strength = cp.get(lora, "strength", fallback="").strip()
                values["loras"] = [(cp.get(lora, "lora_name").strip(), float(strength) if strength else 1.0)]
            disabled = cp.get(lora, "disabled", fallback="").strip()
            if disabled:
                values["disabled_loras"] = parse_disabled(disabled)
        except ValueError as e:
            raise ValueError(f"{p}: [LORA]: {e}") from None

    # A relative workflow path is relative to the config file (the bot's paths are
    # relative to its repo, where config.properties lives). Fall back to load_workflow's
    # lookup in workflows/ if it doesn't exist there.
    for key in ("workflow", "img2img_workflow"):
        wf = values.get(key)
        if wf and not Path(wf).is_absolute() and (p.parent / wf).is_file():
            values[key] = str(p.parent / wf)
    for key in ("output_dir", "characters_dir", "lora_packs_dir", "comfy_dir", "python"):
        d = values.get(key)
        if d:
            d = Path(d).expanduser()
            values[key] = str(d if d.is_absolute() else p.resolve().parent / d)

    return Settings(source=str(p), **values)


# ------------------------------------------------------------------ writing
def config_path(path: Optional[str] = None) -> Path:
    """The file the GUI saves to: the config in use. When that would be the example (no
    config.ini yet), config.ini is created from it, so the example is never edited."""
    found = find_config(path)
    if found is not None and found != EXAMPLE_CONFIG:
        return found
    target = CONFIG_SEARCH[0]
    if found == EXAMPLE_CONFIG and not target.exists():
        target.write_text(EXAMPLE_CONFIG.read_text())
    return target


def format_loras(loras: Optional[List[Lora]]) -> str:
    if loras is None:
        return ""
    if not loras:
        return NO_LORAS
    return ", ".join(f"{n}:{w:g}" for n, w in loras)


def format_disabled(disabled: Optional[List[DisabledLora]]) -> str:
    return ", ".join(f"{n}:{w:g}@{i}" for i, n, w in disabled or [])


def _format(field: str, value: Any, base: Path) -> str:
    if value is None:
        return ""
    if field == "loras":
        return format_loras(value)
    if field == "disabled_loras":
        return format_disabled(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    if field in PATH_FIELDS:
        p = Path(str(value)).expanduser()
        try:
            return str(p.resolve().relative_to(base.resolve())) if p.is_absolute() else str(p)
        except ValueError:
            return str(p)
    return str(value)


_KEY_LINE = re.compile(r"([^\s=:#;\[][^=:]*?)\s*[=:]")
_SECTION_LINE = re.compile(r"\[([^\]]+)\]")


def update_config(path: Path, values: Dict[str, Any]) -> str:
    """Write Settings fields into an INI config in place, keeping comments, other keys
    and their order. A key that exists is rewritten where it is; a missing one is added
    to the end of its section (the section is added if needed). ``None`` writes an empty
    value, which means "not set". Returns the new file text.
    """
    sections = {f: (sec, keys[0]) for sec, keys, f, _ in _CONFIG_MAP}
    sections["loras"] = ("LORA", "loras")
    sections["disabled_loras"] = ("LORA", "disabled")
    path = Path(path)
    base = path.parent
    pending: Dict[Tuple[str, str], str] = {}
    for field, value in values.items():
        sec, key = sections[field]
        pending[(sec, key)] = _format(field, value, base)

    def entry(key: str, value: str) -> List[str]:
        first, *rest = value.split("\n") if value else [""]
        return [f"{key} = {first}".rstrip()] + [f"    {line.strip()}" for line in rest if line.strip()]

    lines = path.read_text().splitlines() if path.is_file() else []
    out: List[str] = []
    section: Optional[str] = None
    last_kv = -1  # index in out after the last key of the current section

    def flush() -> None:
        nonlocal last_kv
        add = [k for k in list(pending) if k[0] == section]
        if not add:
            return
        new = [l for k in add for l in entry(k[1], pending.pop(k))]
        at = last_kv if last_kv >= 0 else len(out)
        out[at:at] = new

    i = 0
    while i < len(lines):
        line = lines[i]
        m = _SECTION_LINE.match(line)
        if m:
            flush()
            section, last_kv = m.group(1).strip().upper(), len(out) + 1
            out.append(line)
            i += 1
            continue
        k = _KEY_LINE.match(line) if section else None
        j = i + 1
        while j < len(lines) and lines[j][:1].isspace() and lines[j].strip():
            j += 1  # continuation lines of a multi-line value
        if k and (section, k.group(1).strip().lower()) in pending:
            out.extend(entry(k.group(1).strip(), pending.pop((section, k.group(1).strip().lower()))))
        else:
            out.extend(lines[i:j])
        if k:
            last_kv = len(out)
        i = j
    flush()
    for sec in dict.fromkeys(s for s, _ in pending):
        if out and out[-1].strip():
            out.append("")
        section, last_kv = sec, -1
        out.append(f"[{sec}]")
        flush()

    text = "\n".join(out) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    return text


def workflow_defaults(txt2img: str, img2img: str) -> Settings:
    """The values the workflows themselves carry, for the fields a form shows: loader
    names, size, base and refine sampler settings, the upscale model and the LoRA chain
    (strength-0 LoRAs left out, since they do nothing)."""
    out: Dict[str, Any] = {}
    for path, role in ((txt2img, "base"), (img2img, "refine")):
        try:
            wf = load_workflow(path)
        except (OSError, ValueError):
            continue
        for nid, node in wf.items():
            ct, inp = node.get("class_type", ""), node.get("inputs", {})
            # A blank value (the shipped workflows carry no model names) counts as unset.
            lit = lambda k: inp.get(k) if inp.get(k) not in ("", None) and not isinstance(inp.get(k), list) else None  # noqa: E731
            if ct in MODEL_LOADERS:
                out.setdefault("diffusion_model", lit("unet_name"))
            elif ct in CHECKPOINT_LOADERS:
                out.setdefault("checkpoint", lit("ckpt_name"))
            elif ct == "VAELoader":
                out.setdefault("vae", lit("vae_name"))
            elif ct == "CLIPLoader":
                out.setdefault("text_encoder", lit("clip_name"))
            elif ct == "UpscaleModelLoader":
                out.setdefault("upscale_model", lit("model_name"))
            elif ct.startswith("Empty") and "Latent" in ct and role == "base":
                out.setdefault("width", lit("width"))
                out.setdefault("height", lit("height"))
            elif is_sampler(ct) and sampler_role(wf, nid) == role:
                if role == "base":
                    out.setdefault("steps", lit("steps"))
                    out.setdefault("cfg", lit("cfg"))
                    out.setdefault("sampler", lit("sampler_name"))
                    out.setdefault("scheduler", lit("scheduler"))
                else:
                    out.setdefault("ref_steps", lit("steps"))
                    out.setdefault("denoise", lit("denoise"))
        if role == "base":
            out["loras"] = [(n, w) for n, w in get_loras(wf) if w]
    out = {k: v for k, v in out.items() if v is not None}
    for k in ("cfg", "denoise"):
        if k in out:
            out[k] = float(out[k])
    return Settings(**out)


def effective_settings(s: Settings) -> Settings:
    """``s`` with every field a form shows filled in: the config's value, else the
    workflow's, else a fixed default. Nothing is left as "the workflow's"."""
    d = workflow_defaults(s.workflow or DEFAULT_TXT2IMG_WORKFLOW, s.img2img_workflow or DEFAULT_IMG2IMG_WORKFLOW)
    d = d.merged(**{f.name: getattr(s, f.name) for f in fields(s)})
    fixed = dict(width=1024, height=1024, steps=20, cfg=1.0, upscale_by=DEFAULT_UPSCALE, denoise=0.4,
                 ref_steps=12, loras=[])
    return d.merged(**{k: v for k, v in fixed.items() if getattr(d, k) is None})


# Loader inputs that name a model file -> (what, where to set it), for missing_models.
_MODEL_INPUTS = {
    "UNETLoader": ("unet_name", "diffusion model", "[DIFFUSION_MODEL] diffusion_model_name", "-m"),
    "CheckpointLoaderSimple": ("ckpt_name", "checkpoint", "[CHECKPOINT] checkpoint_name", "--checkpoint"),
    "CLIPLoader": ("clip_name", "text encoder", "[TEXT_ENCODER] clip_name", "--text-encoder"),
    "VAELoader": ("vae_name", "VAE", "[VAE] vae_name", "--vae"),
    "UpscaleModelLoader": ("model_name", "upscale model", "[UPSCALE] upscale_model", "--upscale-model"),
}


def missing_models(workflow: dict) -> List[str]:
    """One message per loader in ``workflow`` that will run with no model file named. The
    shipped workflows carry none, so the names come from the config or flags. Loaders that
    nothing uses (e.g. a bypassed upscale model) are skipped."""
    used = {v[0] for n in workflow.values() for v in n.get("inputs", {}).values()
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)}
    out = []
    for nid, node in workflow.items():
        spec = _MODEL_INPUTS.get(node.get("class_type", ""))
        if spec and nid in used and node.get("inputs", {}).get(spec[0]) == "":
            out.append(f"no {spec[1]} chosen ({spec[2]} in the config, {spec[3]} on the command line)")
    return sorted(set(out))


def parse_loras(text: str, default_strength: float = 1.0) -> List[Lora]:
    """Parse ``"name:0.6, other, third:-0.3"`` (commas or newlines) into (name, strength).

    A missing or non-numeric suffix means ``default_strength`` (so names may contain colons).
    """
    out: List[Lora] = []
    for item in text.replace("\n", ",").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, tail = item.rpartition(":")
        try:
            strength = float(tail) if sep else None
        except ValueError:
            strength = None
        if strength is None:
            name, strength = item, default_strength
        if not name.strip():
            raise ValueError(f"empty LoRA name in {item!r}")
        out.append((name.strip(), strength))
    return out


def parse_disabled(text: str) -> List[DisabledLora]:
    """Parse ``[LORA] disabled``: ``"name:0.6@2, other:1@0"`` into (position, name, strength).
    An entry without ``@position`` goes at the end of the chain."""
    out: List[DisabledLora] = []
    for item in text.replace("\n", ",").split(","):
        item = item.strip()
        if not item:
            continue
        head, sep, tail = item.rpartition("@")
        pos = int(tail) if sep and tail.strip().isdigit() else -1
        for name, strength in parse_loras(head if pos >= 0 else item):
            out.append((pos, name, strength))
    return out


def merge_chain(loras: Optional[List[Lora]], disabled: Optional[List[DisabledLora]] = None) -> List[ChainEntry]:
    """The full chain: the applied ``loras`` with the ``disabled`` ones put back at their positions."""
    full: List[ChainEntry] = [(n, w, True) for n, w in loras or []]
    placed = sorted((d for d in disabled or [] if d[0] >= 0), key=lambda d: d[0])
    for pos, name, strength in placed:
        full.insert(min(pos, len(full)), (name, strength, False))
    full += [(n, w, False) for pos, n, w in disabled or [] if pos < 0]
    return full


def split_chain(full: Iterable[ChainEntry]) -> Tuple[List[Lora], List[DisabledLora]]:
    """Undo ``merge_chain``: (applied LoRAs, disabled ones with their positions)."""
    loras: List[Lora] = []
    disabled: List[DisabledLora] = []
    for i, (name, strength, enabled) in enumerate(full):
        if enabled:
            loras.append((name, strength))
        else:
            disabled.append((i, name, strength))
    return loras, disabled


OFF_PREFIX = "!"  # in TOML chains (characters, packs): "!name:0.6" is a switched-off LoRA


def parse_chain_items(items: Iterable[str]) -> List[ChainEntry]:
    """A TOML chain (``["name:0.6", "!other:0.4"]``) as (name, strength, enabled)."""
    out: List[ChainEntry] = []
    for item in items:
        item = item.strip()
        enabled = not item.startswith(OFF_PREFIX)
        out += [(n, w, enabled) for n, w in parse_loras(item if enabled else item[len(OFF_PREFIX):])]
    return out


def format_chain_items(full: Iterable[ChainEntry]) -> List[str]:
    """Undo ``parse_chain_items``."""
    return [f"{'' if on else OFF_PREFIX}{n}:{w:g}" for n, w, on in full]


# ------------------------------------------------------------------ name resolution
def resolve_name(name: str, available: Iterable[str], what: str = "model") -> str:
    """Match a user-supplied model name against the files ComfyUI knows about.

    Accepts the exact relative path, a basename, or a stem (no extension), case-insensitive,
    e.g. ``my-lora`` -> ``anima/my-lora.safetensors``. Unknown names are returned
    unchanged so ComfyUI's validation reports them.
    """
    avail = list(available)
    if name in avail:
        return name
    low = name.lower()
    for key in (lambda f: f.lower(),
                lambda f: os.path.basename(f).lower(),
                lambda f: os.path.splitext(os.path.basename(f))[0].lower(),
                lambda f: os.path.splitext(f)[0].lower()):
        hits = [f for f in avail if key(f) == low]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"{what} {name!r} is ambiguous: {', '.join(sorted(hits))}")
    return name


def resolve_names(s: Settings, list_files: Callable[[str], List[str]]) -> Settings:
    """Resolve model/LoRA/VAE names in ``s``. ``list_files(folder)`` lists a model folder,
    e.g. ``folder_paths.get_filename_list``."""
    out: Dict[str, Any] = {}
    for field, folder in (("diffusion_model", "diffusion_models"), ("checkpoint", "checkpoints"),
                          ("vae", "vae"), ("text_encoder", "text_encoders"),
                          ("upscale_model", "upscale_models")):
        v = getattr(s, field)
        if v:
            out[field] = resolve_name(v, list_files(folder), field.replace("_", " "))
    if s.loras:
        avail = list_files("loras")
        out["loras"] = [(resolve_name(n, avail, "LoRA"), w) for n, w in s.loras]
    return dataclasses.replace(s, **out)


# ------------------------------------------------------------------ injection
def apply_template(prompt: str, template: Optional[str]) -> str:
    """Append a template to a prompt, joined with ", " (as the bot does)."""
    prompt, template = (prompt or "").strip(), (template or "").strip()
    if not template:
        return prompt
    if not prompt:
        return template
    return f"{prompt.rstrip(', ')}, {template}"


def upscale_size(size: Tuple[int, int], factor: float) -> Tuple[int, int]:
    """Target size for an img2img pass: ``size * factor``, rounded to SIZE_MULTIPLE."""
    return tuple(max(SIZE_MULTIPLE, round(d * factor / SIZE_MULTIPLE) * SIZE_MULTIPLE) for d in size)


def populate(workflow: Dict[str, Any], s: Settings, prompt: str,
             negative: Optional[str] = None, seed: Optional[int] = None,
             image_name: Optional[str] = None, image_size: Optional[Tuple[int, int]] = None,
             use_template: bool = True) -> Dict[str, Any]:
    """Write prompts, seed, models and sampler settings into an API workflow, in place.

    Port of ComfyUI-DiscordBot's ``populate_nodes``:

    - positive prompt = ``prompt`` + ``pos_template`` (unless ``use_template`` is false);
    - negative prompt = ``negative`` if given, else ``neg_template``, else the workflow's;
    - every loader/sampler/latent node of a matching type gets the non-None settings;
      inputs are only set where the node already has them, and linked inputs are left alone;
    - base samplers (fed by an empty latent) get the base settings; refine samplers (fed by
      ``VAEEncode`` or another sampler) get the ``ref_*`` settings and ``denoise``;
    - ``loras`` (if not None) replaces the workflow's LoRA nodes with a chain, see
      ``workflow.set_loras``.

    img2img: ``image_name`` is written into every ``LoadImage`` node (pass the image to
    ``Engine.generate(images={image_name: img})``). With ``image_size`` (the input image's
    size), every ``ImageScale`` node is set to ``upscale_size(image_size, upscale_by)``, and
    the upscale model is skipped when ``upscale_by <= 1``.
    """
    pos_id, neg_id = find_prompt_node_ids(workflow)
    if pos_id is None:
        raise ValueError("could not find a positive prompt node connected to a sampler")
    workflow[pos_id]["inputs"]["text"] = apply_template(prompt, s.pos_template if use_template else None)
    neg = negative if negative is not None else s.neg_template
    if neg_id is not None and neg is not None:
        workflow[neg_id]["inputs"]["text"] = neg

    if seed is not None:
        set_seed(workflow, seed)

    if s.loras is not None:
        set_loras(workflow, s.loras)

    if image_name is not None and not set_input_image(workflow, image_name):
        raise ValueError("the workflow has no LoadImage node for the input image")
    factor = s.upscale_by if s.upscale_by is not None else DEFAULT_UPSCALE
    target = upscale_size(image_size, factor) if image_size else None
    if image_size and factor <= 1:
        bypass_upscale_models(workflow)

    def put(inputs: dict, key: str, value: Any) -> None:
        if value is not None and key in inputs and not isinstance(inputs[key], list):
            inputs[key] = value

    def first(*values: Any) -> Any:
        return next((v for v in values if v is not None), None)

    for nid, node in workflow.items():
        ct = node.get("class_type", "")
        inputs = node.setdefault("inputs", {})
        if ct in MODEL_LOADERS:
            put(inputs, "unet_name", s.diffusion_model)
        elif ct in CHECKPOINT_LOADERS:
            put(inputs, "ckpt_name", s.checkpoint)
        elif ct == "VAELoader":
            put(inputs, "vae_name", s.vae)
        elif ct == "CLIPLoader":
            put(inputs, "clip_name", s.text_encoder)
        elif ct == "UpscaleModelLoader":
            put(inputs, "model_name", s.upscale_model)
        elif is_sampler(ct) and sampler_role(workflow, nid) == "refine":
            put(inputs, "steps", s.ref_steps)
            put(inputs, "cfg", first(s.ref_cfg, s.cfg))
            put(inputs, "sampler_name", first(s.ref_sampler, s.sampler))
            put(inputs, "scheduler", first(s.ref_scheduler, s.scheduler))
            put(inputs, "denoise", s.denoise)
        elif is_sampler(ct):
            put(inputs, "steps", s.steps)
            put(inputs, "cfg", s.cfg)
            put(inputs, "sampler_name", s.sampler)
            put(inputs, "scheduler", s.scheduler)
        elif ct.startswith("Empty") and "Latent" in ct:
            put(inputs, "width", s.width)
            put(inputs, "height", s.height)
        elif ct == "ImageScale" and target:
            put(inputs, "width", target[0])
            put(inputs, "height", target[1])
    return workflow
