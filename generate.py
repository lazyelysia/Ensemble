#!/usr/bin/env python3
"""Headless CLI: run a ComfyUI API workflow in-process and save the result as PNG.

    ./generate.py "1girl, silver hair, night city" --seed 42
    ./generate.py "..." --model my-model --lora my-lora:0.6 --lora other-lora:0.3

Settings come from the workflow JSON, then the config file (config.ini, see
anima_generator/settings.py), then these flags. Model, LoRA and VAE names may be
given without folder or extension.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

from anima_generator.engine import DEFAULT_COMFY_DIR, Engine, WorkflowError
from anima_generator.settings import load_settings, parse_loras, populate, resolve_names
from anima_generator.workflow import load_workflow

LISTABLE = {"models": "diffusion_models", "checkpoints": "checkpoints", "loras": "loras",
            "vaes": "vae", "samplers": None, "schedulers": None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="positive prompt (the config's pos template is appended)")
    ap.add_argument("-n", "--negative", default=None,
                    help="negative prompt (default: the config's neg template, else the workflow's)")
    ap.add_argument("-s", "--seed", type=int, default=None, help="seed (default: random)")
    ap.add_argument("-w", "--workflow", default=None,
                    help="API-format workflow JSON (default: config, else txt2img-api.json)")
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

    ap.add_argument("--list", choices=sorted(LISTABLE), help="list available names and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the populated workflow JSON and exit, without loading ComfyUI "
                         "(names are not resolved)")
    ap.add_argument("--comfy-dir", default=DEFAULT_COMFY_DIR)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if a.prompt is None and not a.list:
        ap.error("a prompt is required")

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
    settings = settings.merged(**{k: getattr(a, k) for k in (
        "workflow", "diffusion_model", "checkpoint", "vae",
        "width", "height", "steps", "cfg", "sampler", "scheduler")})
    if settings.source:
        logging.info("config: %s", settings.source)

    seed = a.seed if a.seed is not None else random.randint(0, 2**32 - 1)

    if a.dry_run:
        wf = populate(load_workflow(settings.workflow or "txt2img-api.json"), settings,
                      a.prompt, a.negative, seed)
        print(json.dumps(wf, indent=2))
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
    base = load_workflow(settings.workflow or "txt2img-api.json")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(a.count):
        wf = populate(json.loads(json.dumps(base)), settings, a.prompt, a.negative, seed + i)

        t1 = time.perf_counter()
        try:
            result = engine.generate(wf, progress=_print_progress(wf))
        except WorkflowError as e:
            print(f"\nerror: {e}", file=sys.stderr)
            return 1
        print(file=sys.stderr)
        logging.info("generated %d image(s) in %.1fs", len(result.images), time.perf_counter() - t1)

        for j, img in enumerate(result.images):
            path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{seed + i}_{j}.png"
            img.save(path, pnginfo=_png_metadata(result.workflow, img.size))
            print(path)
    return 0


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


def _png_metadata(workflow: dict, size: tuple):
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
    params = build_parameters(workflow, size, version=f"anima-generator {version}")
    if params:
        info.add_text("parameters", params)
    info.add_text("prompt", json.dumps(workflow))
    return info


if __name__ == "__main__":
    sys.exit(main())
