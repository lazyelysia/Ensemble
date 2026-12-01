#!/usr/bin/env python3
"""Headless CLI: run a ComfyUI API workflow in-process and save the result as PNG.

    ./generate.py "1girl, silver hair, night city" --seed 42
    ./generate.py "..." --model my-model --lora my-lora:0.6 --lora other-lora:0.3
    ./generate.py "..." --upscale                 # generate, then upscale + refine the result
    ./generate.py -i output/picture.png           # upscale + refine an existing image

Settings come from the workflow JSON, then the config file (config.ini, see
anima_generator/settings.py), then these flags. Model, LoRA and VAE names may be
given without folder or extension.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from anima_generator.engine import DEFAULT_COMFY_DIR, Engine, WorkflowError
from anima_generator.settings import (DEFAULT_IMG2IMG_WORKFLOW, DEFAULT_TXT2IMG_WORKFLOW, Settings,
                                      load_settings, parse_loras, populate, resolve_name, resolve_names)
from anima_generator.workflow import load_workflow

LISTABLE = {"models": "diffusion_models", "checkpoints": "checkpoints", "loras": "loras",
            "vaes": "vae", "upscalers": "upscale_models", "samplers": None, "schedulers": None}

# Flag name -> Settings field, for flags that override a setting directly.
SETTING_FLAGS = ("workflow", "diffusion_model", "checkpoint", "vae", "width", "height", "steps", "cfg",
                 "sampler", "scheduler", "ref_steps", "ref_cfg", "ref_sampler", "ref_scheduler", "denoise",
                 "img2img_workflow", "upscale_by", "upscale_model")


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?",
                    help="positive prompt (the config's pos template is appended). With -i it may be "
                         "left out to reuse the prompt stored in the image")
    ap.add_argument("-n", "--negative", default=None,
                    help="negative prompt (default: the config's neg template, else the workflow's)")
    ap.add_argument("-s", "--seed", type=int, default=None,
                    help="seed (default: the input image's with -i, else random)")
    ap.add_argument("-w", "--workflow", default=None,
                    help=f"txt2img API workflow JSON (default: config, else {DEFAULT_TXT2IMG_WORKFLOW})")
    ap.add_argument("-c", "--config", default=None,
                    help="config file (default: $ANIMA_CONFIG, ./config.ini, ~/.config/anima-generator/config.ini)")
    ap.add_argument("-o", "--out", default="output", help="output directory")
    ap.add_argument("--count", type=int, default=1, help="generate N images with consecutive seeds")

    g = ap.add_argument_group("generation settings (override the config file)")
    g.add_argument("-m", "--model", dest="diffusion_model", help="diffusion model (UNETLoader)")
    g.add_argument("--checkpoint", help="checkpoint (CheckpointLoader workflows)")
    g.add_argument("--lora", action="append", metavar="NAME[:STRENGTH]",
                   help="add a LoRA to the chain; repeat to chain several, in order "
                        "(replaces the config's LoRAs)")
    g.add_argument("--lora-strength", type=float, default=1.0,
                   help="strength for --lora entries that don't give one (default 1.0)")
    g.add_argument("--no-lora", action="store_true", help="remove all LoRAs (config's and workflow's)")
    g.add_argument("--vae", help="VAE name")
    g.add_argument("-W", "--width", type=int)
    g.add_argument("-H", "--height", type=int)
    g.add_argument("--steps", type=int)
    g.add_argument("--cfg", type=float)
    g.add_argument("--sampler")
    g.add_argument("--scheduler")
    g.add_argument("--no-template", action="store_true", help="don't apply the config's prompt templates")

    u = ap.add_argument_group("img2img / upscale")
    u.add_argument("-i", "--img2img", action="append", metavar="IMAGE", type=Path,
                   help="upscale and refine an existing image (repeatable); the prompt, seed, model "
                        "and LoRAs default to the ones stored in the image")
    u.add_argument("--upscale", action="store_true",
                   help="after generating, upscale and refine each image too (both are saved)")
    u.add_argument("--img2img-workflow", metavar="JSON",
                   help=f"img2img API workflow (default: config, else {DEFAULT_IMG2IMG_WORKFLOW})")
    u.add_argument("--upscale-by", type=float, metavar="F",
                   help="net scale factor (default: config, else 1.25); 1 refines without upscaling")
    u.add_argument("--upscale-model", metavar="NAME", help="upscale model (see --list upscalers)")
    u.add_argument("--denoise", type=float, help="refine denoise strength")
    u.add_argument("--ref-steps", type=int, help="refine sampler steps")
    u.add_argument("--ref-cfg", type=float, help="refine sampler cfg (default: --cfg)")
    u.add_argument("--ref-sampler", help="refine sampler (default: --sampler)")
    u.add_argument("--ref-scheduler", help="refine scheduler (default: --scheduler)")

    ap.add_argument("--list", choices=sorted(LISTABLE), help="list available names and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the populated workflow JSON and exit, without loading ComfyUI "
                         "(names are not resolved)")
    ap.add_argument("--comfy-dir", default=DEFAULT_COMFY_DIR)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if a.prompt is None and not a.list and not a.img2img:
        ap.error("a prompt is required (or an input image with -i)")
    if a.img2img and a.upscale:
        ap.error("--upscale is for txt2img runs; -i already upscales")

    try:
        settings = load_settings(a.config)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if a.no_template:
        settings.pos_template = settings.neg_template = None
    if a.no_lora:
        settings.loras = []
    elif a.lora:
        try:
            settings.loras = [l for item in a.lora for l in parse_loras(item, a.lora_strength)]
        except ValueError as e:
            ap.error(f"--lora: {e}")
    settings = settings.merged(**{k: getattr(a, k) for k in SETTING_FLAGS})
    if settings.source:
        logging.info("config: %s", settings.source)

    try:
        sources = [_load_source(p) for p in a.img2img or []]
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    txt_wf = settings.workflow or DEFAULT_TXT2IMG_WORKFLOW
    i2i_wf = settings.img2img_workflow or DEFAULT_IMG2IMG_WORKFLOW
    random_seed = random.randint(0, 2**32 - 1)

    if a.dry_run:
        if sources:
            src = sources[0]
            prompt, negative, seed, use_template = _source_prompt(a, src, random_seed)
            if prompt is None:
                ap.error(f"{src.path}: no prompt given and none stored in the image")
            out = populate(load_workflow(i2i_wf), _inherit(settings, src, a), prompt, negative, seed,
                           image_name=src.path.name, image_size=src.image.size, use_template=use_template)
        else:
            seed = a.seed if a.seed is not None else random_seed
            out = populate(load_workflow(txt_wf), settings, a.prompt, a.negative, seed)
            if a.upscale:
                size = _latent_size(out)
                out = {"txt2img": out, "img2img": populate(
                    load_workflow(i2i_wf), settings, a.prompt, a.negative, seed,
                    image_name="base.png", image_size=size)}
        print(json.dumps(out, indent=2))
        return 0

    t0 = time.perf_counter()
    engine = Engine(a.comfy_dir, verbose=a.verbose)
    engine.start()
    logging.info("ComfyUI initialised in %.1fs", time.perf_counter() - t0)

    if a.list:
        folder = LISTABLE[a.list]
        names = (engine.list_models(folder) if folder else
                 engine.samplers() if a.list == "samplers" else engine.schedulers())
        print("\n".join(names))
        return 0

    try:
        settings = resolve_names(settings, engine.list_models)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    i2i_base = load_workflow(i2i_wf) if sources or a.upscale else None

    def run(wf: dict, stem: str, images: Optional[dict] = None, source_size=None) -> list:
        t1 = time.perf_counter()
        result = engine.generate(wf, progress=_print_progress(wf), images=images)
        print(file=sys.stderr)
        logging.info("generated %d image(s) in %.1fs", len(result.images), time.perf_counter() - t1)
        saved = []
        for j, img in enumerate(result.images):
            name = f"{stem}_{j}" if len(result.images) > 1 else stem
            path, n = out_dir / f"{name}.png", 1
            while path.exists():  # same second and seed, e.g. a repeated -i
                path, n = out_dir / f"{name}-{n}.png", n + 1
            img.save(path, pnginfo=_png_metadata(result.workflow, img.size, source_size))
            print(path)
            saved.append((path, img))
        return saved

    def img2img(img, name: str, prompt: str, negative: Optional[str], seed: int, stem: str,
                use_template: bool = True, s: Settings = settings) -> list:
        wf = populate(_copy(i2i_base), s, prompt, negative, seed,
                      image_name=name, image_size=img.size, use_template=use_template)
        return run(wf, stem, images={name: img}, source_size=img.size)

    try:
        if sources:
            for src in sources:
                prompt, negative, seed, use_template = _source_prompt(a, src, random_seed)
                if prompt is None:
                    print(f"error: {src.path}: no prompt given and none stored in the image",
                          file=sys.stderr)
                    return 1
                s = _inherit(settings, src, a, engine.list_models)
                logging.info("img2img %s (%dx%d), seed %d, model %s, LoRAs %s", src.path, *src.image.size,
                             seed, s.diffusion_model or s.checkpoint or "(workflow's)",
                             ", ".join(f"{n}:{w:g}" for n, w in s.loras) if s.loras is not None else "(workflow's)")
                for i in range(a.count):
                    img2img(src.image, src.path.name, prompt, negative, seed + i,
                            f"{_stamp()}_{seed + i}_{src.path.stem}_up", use_template, s)
        else:
            seed = a.seed if a.seed is not None else random_seed
            base = load_workflow(txt_wf)
            for i in range(a.count):
                wf = populate(_copy(base), settings, a.prompt, a.negative, seed + i)
                for path, img in run(wf, f"{_stamp()}_{seed + i}"):
                    if a.upscale:
                        img2img(img, path.name, a.prompt, a.negative, seed + i, f"{path.stem}_up")
    except (WorkflowError, ValueError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 1
    return 0


def _load_source(path: Path) -> Source:
    from PIL import Image
    from anima_generator.metadata import params_from_image
    img = Image.open(path)
    img.load()
    p = params_from_image(img)
    return Source(path, img, p["positive"], p["negative"], p["seed"], p["model"], p["loras"])


_MODEL_FIELDS = {"diffusion_models": "diffusion_model", "checkpoints": "checkpoint"}


def _inherit(settings: Settings, src: Source, a, list_files=None) -> Settings:
    """Settings for one -i source: its model and LoRAs replace the config's, unless flags
    set them (-m/--checkpoint, --lora/--no-lora). With ``list_files`` the inherited names
    are matched against the installed files; ones that aren't installed are skipped with a
    warning (the model then stays the config's)."""
    over = {}
    if src.model and not (a.diffusion_model or a.checkpoint):
        folder, name = src.model
        for f in [folder] if folder in _MODEL_FIELDS else list(_MODEL_FIELDS):
            found = _find_installed(name, list_files(f)) if list_files else name
            if found:
                over[_MODEL_FIELDS[f]] = found
                break
        else:
            logging.warning("%s: model %r is not installed; using %s", src.path, name,
                            settings.diffusion_model or settings.checkpoint or "the workflow's")
    if src.loras is not None and not (a.lora or a.no_lora):
        avail = list_files("loras") if list_files else None
        loras = []
        for name, strength in src.loras:
            found = _find_installed(name, avail) if avail is not None else name
            if found:
                loras.append((found, strength))
            else:
                logging.warning("%s: LoRA %r is not installed; skipping it", src.path, name)
        over["loras"] = loras
    return dataclasses.replace(settings, **over)


def _find_installed(name: str, avail: list) -> Optional[str]:
    """``name`` as an installed file: exact, basename or stem (resolve_name), else the cleaned
    stem that A1111 metadata uses. None if not installed or ambiguous."""
    from anima_generator.metadata import clean_name
    try:
        found = resolve_name(name, avail)
    except ValueError:
        return None
    if found in avail:
        return found
    hits = [f for f in avail if clean_name(f).lower() == name.lower()]
    return hits[0] if len(hits) == 1 else None


def _source_prompt(a, src: Source, random_seed: int):
    """(prompt, negative, seed, use_template) for an img2img source. A prompt given on the
    command line gets the template as usual; one read from the image already has it."""
    if a.prompt is not None:
        prompt, negative, use_template = a.prompt, a.negative, True
    else:
        prompt, use_template = src.positive, False
        negative = a.negative if a.negative is not None else src.negative
    seed = a.seed if a.seed is not None else src.seed if src.seed is not None else random_seed
    return prompt, negative, seed, use_template


def _latent_size(wf: dict):
    for node in wf.values():
        ct, inp = node.get("class_type", ""), node.get("inputs", {})
        if ct.startswith("Empty") and "Latent" in ct and isinstance(inp.get("width"), int):
            return inp["width"], inp.get("height")
    return None


def _copy(wf: dict) -> dict:
    return json.loads(json.dumps(wf))


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _print_progress(wf: dict):
    def cb(ev: dict) -> None:
        if ev["event"] == "executing" and ev.get("node"):
            ct = wf.get(str(ev["node"]), {}).get("class_type", "?")
            sys.stderr.write(f"\r\033[K{ct}")
        elif ev["event"] == "progress":
            ct = wf.get(str(ev.get("node")), {}).get("class_type", "")
            v, m = ev["value"], ev["max"]
            bar = "#" * int(20 * v / m) if m else ""
            sys.stderr.write(f"\r\033[K{ct} [{bar:<20}] {v}/{m}")
        sys.stderr.flush()
    return cb


def _png_metadata(workflow: dict, size: tuple, source_size: Optional[tuple] = None):
    """A1111 "parameters" (read by Civitai and most image browsers) plus the ComfyUI
    "prompt" chunk, so the PNG can still be dragged back into ComfyUI."""
    from PIL.PngImagePlugin import PngInfo
    from anima_generator.metadata import build_parameters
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
    return info


if __name__ == "__main__":
    sys.exit(main())
