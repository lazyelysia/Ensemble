"""Generation steps shared by the CLI (generate.py) and the GUI (gui.py).

Both build a generation the same way: ``load_settings`` -> ``merged(...)`` ->
``resolve_names`` -> ``populate`` -> ``Engine.generate`` -> ``save_image``.
This module holds the pieces around those calls: input images for img2img and
the model/LoRA inheritance from them, and saving PNGs with metadata.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .settings import Settings, resolve_name

_MODEL_FIELDS = {"diffusion_models": "diffusion_model", "checkpoints": "checkpoint"}


@dataclass
class Source:
    """An input image for img2img, with whatever generation info it carries."""
    path: Path
    image: object  # PIL.Image.Image
    positive: Optional[str]
    negative: Optional[str]
    seed: Optional[int]
    model: Optional[tuple]   # (folder or None, name)
    loras: Optional[list]    # [(name, strength)]; None if the image says nothing
    character: Optional[str] = None  # character id of a solo image (``characters.PNG_KEY``)
    outfit: Optional[str] = None     # its outfit id (``characters.OUTFIT_KEY``)
    group: Optional[List[Tuple[str, Optional[str]]]] = None  # a group image: (character id, outfit id) per slot

    def text(self) -> Optional[Dict[str, str]]:
        """The character/outfit text chunks to copy to an image made from this one."""
        if self.group:
            from .characters import group_chunks
            return group_chunks(self.group)
        return {k: v for k, v in (("character", self.character), ("outfit", self.outfit)) if v} or None


def load_source(path: Path) -> Source:
    """Open an image and read the generation info stored in it (``params_from_image``)."""
    from PIL import Image
    from .characters import read_group_text
    from .metadata import params_from_image
    path = Path(path)
    img = Image.open(path)
    img.load()
    p = params_from_image(img)
    slots = read_group_text(img.info)
    char, outfit = slots[0] if len(slots) == 1 else (None, None)
    return Source(path, img, p["positive"], p["negative"], p["seed"], p["model"], p["loras"],
                  char, outfit, slots if len(slots) > 1 else None)


def inherit(settings: Settings, src: Source, keep_model: bool = False, keep_loras: bool = False,
            list_files: Optional[Callable[[str], List[str]]] = None,
            warn: Callable[[str], None] = logging.warning) -> Settings:
    """Settings for refining ``src``: its model and LoRAs replace the ones in ``settings``,
    unless ``keep_model`` / ``keep_loras`` (the user chose them explicitly).

    With ``list_files`` the inherited names are matched against the installed files; ones
    that aren't installed are skipped with a ``warn`` message (the model then stays the
    one in ``settings``).
    """
    over = {}
    if src.model and not keep_model:
        folder, name = src.model
        for f in [folder] if folder in _MODEL_FIELDS else list(_MODEL_FIELDS):
            found = find_installed(name, list_files(f)) if list_files else name
            if found:
                over[_MODEL_FIELDS[f]] = found
                break
        else:
            current = settings.diffusion_model or settings.checkpoint or "the workflow's"
            warn(f"{src.path.name}: model {name!r} is not installed; using {current}")
    if src.loras is not None and not keep_loras:
        avail = list_files("loras") if list_files else None
        loras = []
        for name, strength in src.loras:
            found = find_installed(name, avail) if avail is not None else name
            if found:
                loras.append((found, strength))
            else:
                warn(f"{src.path.name}: LoRA {name!r} is not installed; skipping it")
        over["loras"] = loras
    return dataclasses.replace(settings, **over)


def find_installed(name: str, avail: list) -> Optional[str]:
    """``name`` as an installed file: exact, basename or stem (resolve_name), else the cleaned
    stem that A1111 metadata uses. None if not installed or ambiguous."""
    from .metadata import clean_name
    try:
        found = resolve_name(name, avail)
    except ValueError:
        return None
    if found in avail:
        return found
    hits = [f for f in avail if clean_name(f).lower() == name.lower()]
    return hits[0] if len(hits) == 1 else None


def latent_size(wf: dict) -> Optional[Tuple[int, int]]:
    """(width, height) of the first empty-latent node, if it has literal values."""
    for node in wf.values():
        ct, inp = node.get("class_type", ""), node.get("inputs", {})
        if ct.startswith("Empty") and "Latent" in ct and isinstance(inp.get("width"), int):
            return inp["width"], inp.get("height")
    return None


def copy_workflow(wf: dict) -> dict:
    return json.loads(json.dumps(wf))


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def png_metadata(workflow: dict, size: tuple, source_size: Optional[tuple] = None,
                 text: Optional[Dict[str, str]] = None):
    """A1111 "parameters" (read by Civitai and most image browsers) plus the ComfyUI
    "prompt" chunk, so the PNG can still be dragged back into ComfyUI. ``text`` adds
    more chunks, e.g. ``{"character": id}``."""
    from PIL.PngImagePlugin import PngInfo
    from .metadata import build_parameters
    try:
        import comfyui_version
        version = f"ComfyUI v{comfyui_version.__version__}"
    except ImportError:
        version = "ComfyUI"
    info = PngInfo()
    params = build_parameters(workflow, size, version=f"anima-generator {version}", source_size=source_size)
    if params:
        info.add_text("parameters", params)
    info.add_text("prompt", json.dumps(workflow))
    for key, value in (text or {}).items():
        if value:
            info.add_text(key, value)
    return info


def save_images(images: list, workflow: dict, out_dir: Path, stem: str,
                source_size: Optional[tuple] = None, text: Optional[Dict[str, str]] = None) -> List[Path]:
    """Save a generation's images as ``<stem>.png`` (``<stem>_<j>.png`` for several), adding
    ``-1``, ``-2``, ... instead of overwriting. Returns the paths, in order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for j, img in enumerate(images):
        name = f"{stem}_{j}" if len(images) > 1 else stem
        path, n = out_dir / f"{name}.png", 1
        while path.exists():  # same second and seed, e.g. a repeated refine
            path, n = out_dir / f"{name}-{n}.png", n + 1
        img.save(path, pnginfo=png_metadata(workflow, img.size, source_size, text))
        saved.append(path)
    return saved
