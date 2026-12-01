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
                       or the bot's single lora_name + strength
    [VAE]              vae_name
    [TEXT2IMG]         workflow (or the bot's "config"), width, height
    [BASE_SAMPLER_CFG] steps, cfg, sampler, scheduler

``populate`` is the port of the bot's ``populate_nodes``.
"""

from __future__ import annotations

import configparser
import dataclasses
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .workflow import find_prompt_node_ids, set_loras, set_seed

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_SEARCH = (
    PROJECT_DIR / "config.ini",
    Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "anima-generator" / "config.ini",
)

MODEL_LOADERS = ("UNETLoader", "DiffusionModel")
CHECKPOINT_LOADERS = ("CheckpointLoaderSimple", "CheckpointLoader")

Lora = Tuple[str, float]


@dataclass
class Settings:
    workflow: Optional[str] = None
    pos_template: Optional[str] = None
    neg_template: Optional[str] = None
    diffusion_model: Optional[str] = None
    checkpoint: Optional[str] = None
    loras: Optional[List[Lora]] = None  # None: keep the workflow's LoRAs; []: remove them
    vae: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    cfg: Optional[float] = None
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    source: Optional[str] = None  # config file these came from, for messages

    def merged(self, **overrides: Any) -> "Settings":
        """Copy with every non-None override applied."""
        return dataclasses.replace(self, **{k: v for k, v in overrides.items() if v is not None})

    def summary(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name != "source" and getattr(self, f.name) not in (None, "")}


# (section, key(s), field, type). The first key present wins.
_CONFIG_MAP = (
    ("PROMPT_TEMPLATE", ("pos",), "pos_template", str),
    ("PROMPT_TEMPLATE", ("neg",), "neg_template", str),
    ("DIFFUSION_MODEL", ("diffusion_model_name",), "diffusion_model", str),
    ("CHECKPOINT", ("checkpoint_name",), "checkpoint", str),
    ("VAE", ("vae_name",), "vae", str),
    ("TEXT2IMG", ("workflow", "config"), "workflow", str),
    ("TEXT2IMG", ("width",), "width", int),
    ("TEXT2IMG", ("height",), "height", int),
    ("BASE_SAMPLER_CFG", ("steps",), "steps", int),
    ("BASE_SAMPLER_CFG", ("cfg",), "cfg", float),
    ("BASE_SAMPLER_CFG", ("sampler",), "sampler", str),
    ("BASE_SAMPLER_CFG", ("scheduler",), "scheduler", str),
)

# Placeholder values shipped in the bot's example config; treat as unset.
_PLACEHOLDERS = ("YOUR_CHECKPOINT_NAME_HERE.safetensors",)


def find_config(path: Optional[str] = None) -> Optional[Path]:
    """Explicit path, else $ANIMA_CONFIG, else the first of CONFIG_SEARCH that exists."""
    explicit = path or os.environ.get("ANIMA_CONFIG")
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"config file not found: {p}")
        return p
    return next((p for p in CONFIG_SEARCH if p.is_file()), None)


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
            if cp.get(lora, "loras", fallback="").strip():
                values["loras"] = parse_loras(cp.get(lora, "loras"))
            elif cp.get(lora, "lora_name", fallback="").strip():
                strength = cp.get(lora, "strength", fallback="").strip()
                values["loras"] = [(cp.get(lora, "lora_name").strip(), float(strength) if strength else 1.0)]
        except ValueError as e:
            raise ValueError(f"{p}: [LORA]: {e}") from None

    # A relative workflow path is relative to the config file (the bot's paths are
    # relative to its repo, where config.properties lives). Fall back to load_workflow's
    # lookup in workflows/ if it doesn't exist there.
    wf = values.get("workflow")
    if wf and not Path(wf).is_absolute() and (p.parent / wf).is_file():
        values["workflow"] = str(p.parent / wf)

    return Settings(source=str(p), **values)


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
                          ("vae", "vae")):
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


def populate(workflow: Dict[str, Any], s: Settings, prompt: str,
             negative: Optional[str] = None, seed: Optional[int] = None) -> Dict[str, Any]:
    """Write prompts, seed, models and sampler settings into an API workflow, in place.

    Port of ComfyUI-DiscordBot's ``populate_nodes``:

    - positive prompt = ``prompt`` + ``pos_template``;
    - negative prompt = ``negative`` if given, else ``neg_template``, else the workflow's;
    - every loader/sampler/latent node of a matching type gets the non-None settings;
      inputs are only set where the node already has them, and linked inputs are left alone;
    - ``loras`` (if not None) replaces the workflow's LoRA nodes with a chain, see
      ``workflow.set_loras``.
    """
    pos_id, neg_id = find_prompt_node_ids(workflow)
    if pos_id is None:
        raise ValueError("could not find a positive prompt node connected to a sampler")
    workflow[pos_id]["inputs"]["text"] = apply_template(prompt, s.pos_template)
    neg = negative if negative is not None else s.neg_template
    if neg_id is not None and neg is not None:
        workflow[neg_id]["inputs"]["text"] = neg

    if seed is not None:
        set_seed(workflow, seed)

    if s.loras is not None:
        set_loras(workflow, s.loras)

    def put(inputs: dict, key: str, value: Any) -> None:
        if value is not None and key in inputs and not isinstance(inputs[key], list):
            inputs[key] = value

    for node in workflow.values():
        ct = node.get("class_type", "")
        inputs = node.setdefault("inputs", {})
        if ct in MODEL_LOADERS:
            put(inputs, "unet_name", s.diffusion_model)
        elif ct in CHECKPOINT_LOADERS:
            put(inputs, "ckpt_name", s.checkpoint)
        elif ct == "VAELoader":
            put(inputs, "vae_name", s.vae)
        elif "KSampler" in ct or "SamplerCustom" in ct:
            put(inputs, "steps", s.steps)
            put(inputs, "cfg", s.cfg)
            put(inputs, "sampler_name", s.sampler)
            put(inputs, "scheduler", s.scheduler)
        elif ct.startswith("Empty") and "Latent" in ct:
            put(inputs, "width", s.width)
            put(inputs, "height", s.height)
    return workflow
