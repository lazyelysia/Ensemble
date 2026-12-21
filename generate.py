#!/usr/bin/env python3
"""Headless CLI: run a ComfyUI API workflow in-process and save the result as PNG.

    ./generate.py "1girl, silver hair, night city" --seed 42
    ./generate.py "..." --model my-model --lora my-lora:0.6 --lora other-lora:0.3
    ./generate.py "..." --upscale                 # generate, then upscale + refine the result
    ./generate.py -i output/picture.png           # upscale + refine an existing image
    ./generate.py "rooftop at dawn" -C nyx        # with a character's base prompt and LoRAs
    ./generate.py "rooftop at dawn" -C nyx --outfit casual   # ... wearing one of its outfits
    ./generate.py --list trash                    # the trashed images and chats and their size
    ./generate.py --empty-trash --older-than 30   # delete what was trashed over 30 days ago for good
    ./generate.py --serve                         # run headless for the phone app (LAN, HTTPS, paired devices; ./run-headless.sh)

Settings come from the workflow JSON, then the config file (config.ini, see
ensemble/settings.py), then these flags. Model, LoRA and VAE names may be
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
from typing import Optional

from ensemble import characters, lorapacks, trash
from ensemble.engine import Engine, WorkflowError, find_comfy_dir
from ensemble.pipeline import (Source, copy_workflow, inherit, latent_size, load_source,
                                      save_images, stamp)
from ensemble.settings import (DEFAULT_IMG2IMG_WORKFLOW, DEFAULT_TXT2IMG_WORKFLOW, Settings,
                                      load_settings, missing_models, parse_loras, populate,
                                      resolve_names)
from ensemble.workflow import get_loras, load_workflow

LISTABLE = {"models": "diffusion_models", "checkpoints": "checkpoints", "loras": "loras",
            "vaes": "vae", "text-encoders": "text_encoders", "upscalers": "upscale_models",
            "samplers": None, "schedulers": None, "characters": None, "lora-packs": None, "trash": None}

# Flag name -> Settings field, for flags that override a setting directly.
SETTING_FLAGS = ("workflow", "diffusion_model", "checkpoint", "vae", "text_encoder", "width", "height", "steps",
                 "cfg", "sampler", "scheduler", "ref_steps", "ref_cfg", "ref_sampler", "ref_scheduler", "denoise",
                 "img2img_workflow", "upscale_by", "upscale_model")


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
                    help="config file (default: $ENSEMBLE_CONFIG, ./config.ini, ~/.config/ensemble/config.ini)")
    ap.add_argument("-o", "--out", default=None, help="output directory (default: the character's output folder "
                                                      "for images made with one, else the config's [OUTPUT] dir, "
                                                      "else ./output)")
    ap.add_argument("-C", "--character", metavar="NAME",
                    help="generate with a character (see --list characters): its base prompt goes before "
                         "the prompt, its negative is added and its LoRAs go first in the chain")
    ap.add_argument("--outfit", metavar="NAME",
                    help="with -C: the outfit to wear (see --list characters); its prompt goes after the "
                         "character's, its negative and LoRAs are added too. Default: the character's "
                         "default outfit; 'none' for the base prompt alone")
    ap.add_argument("--count", type=int, default=1, help="generate N images with consecutive seeds")

    g = ap.add_argument_group("generation settings (override the config file)")
    g.add_argument("-m", "--model", dest="diffusion_model", help="diffusion model (UNETLoader)")
    g.add_argument("--checkpoint", help="checkpoint (CheckpointLoader workflows)")
    # --lora and --lora-pack share one list, so the chain keeps the order they're given in.
    g.add_argument("--lora", action="append", dest="chain", type=lambda v: ("lora", v), metavar="NAME[:STRENGTH]",
                   help="add a LoRA to the chain; repeat to chain several, in order "
                        "(replaces the config's LoRAs)")
    g.add_argument("--lora-pack", action="append", dest="chain", type=lambda v: ("pack", v), metavar="NAME",
                   help="add a LoRA pack's LoRAs to the chain (see --list lora-packs; its switched-off "
                        "LoRAs are skipped); repeatable, combines with --lora in the order given")
    g.add_argument("--lora-strength", type=float, default=1.0,
                   help="strength for --lora entries that don't give one (default 1.0)")
    g.add_argument("--no-lora", action="store_true", help="remove all LoRAs (config's and workflow's)")
    g.add_argument("--vae", help="VAE name")
    g.add_argument("--text-encoder", help="text encoder (CLIPLoader)")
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

    t = ap.add_argument_group("trash (the GUI's Recently deleted page: images and chats; no ComfyUI load)")
    t.add_argument("--empty-trash", action="store_true",
                   help="delete the images and chats in the trash for good, after asking")
    t.add_argument("--older-than", type=float, metavar="DAYS",
                   help="with --empty-trash or --list trash: only what was trashed more than DAYS days ago")
    t.add_argument("-y", "--yes", action="store_true", help="with --empty-trash: don't ask")
    s = ap.add_argument_group("phone server (see ensemble/server.py)")
    s.add_argument("--serve", action="store_true",
                   help="start the engine and serve the phone app over HTTPS on the local network until Ctrl+C; "
                        "prints a pairing code")
    s.add_argument("--port", type=int, default=None, help="with --serve: port (default: [SERVER] port, else 8765)")
    s.add_argument("--host", default=None,
                   help="with --serve: address to listen on (default: this PC's LAN address, plus 127.0.0.1)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the populated workflow JSON and exit, without loading ComfyUI "
                         "(names are not resolved)")
    ap.add_argument("--comfy-dir", default=None,
                    help="ComfyUI checkout (default: $ENSEMBLE_COMFY_DIR, else the config's [ENGINE] comfy_dir)")
    ap.add_argument("--fast-disk", action="store_true",
                    help="keep model weights backed by the model files instead of copying them "
                         "into RAM: much less RAM, may be slower on slow disks")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if a.older_than is not None and not (a.empty_trash or a.list == "trash"):
        ap.error("--older-than goes with --empty-trash or --list trash")
    if a.older_than is not None and a.older_than < 0:
        ap.error("--older-than must be 0 or more")
    if a.serve:
        if a.prompt is not None or a.list or a.img2img or a.character or a.empty_trash:
            ap.error("--serve doesn't combine with generating, lists or the trash")
        from ensemble import server
        return server.serve(a.config, a.comfy_dir, a.port, a.host, a.verbose, a.fast_disk)
    if (a.port is not None or a.host is not None) and not a.serve:
        ap.error("--port and --host go with --serve")
    if a.list == "trash" or a.empty_trash:
        if a.list and a.list != "trash" or a.prompt is not None or a.img2img or a.character:
            ap.error("--list trash and --empty-trash don't combine with generating or other lists")
        return _trash_command(a)
    if a.prompt is None and not a.list and not a.img2img and not a.character:
        ap.error("a prompt is required (or an input image with -i, or a character with -C)")
    if a.outfit is not None and not a.character:
        ap.error("--outfit needs a character (-C)")
    if a.character and a.img2img and a.prompt is None:
        ap.error("-C with -i needs a prompt (the scene); without one the image's own prompt is used")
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
    elif a.chain:
        chain = []
        for kind, value in a.chain:
            if kind == "lora":
                try:
                    chain += parse_loras(value, a.lora_strength)
                except ValueError as e:
                    ap.error(f"--lora: {e}")
                continue
            try:
                pack = lorapacks.find(value, lorapacks.packs_dir(settings))
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
            logging.info("LoRA pack: %s (%s)", pack.name, ", ".join(f"{n}:{w:g}" for n, w in pack.loras) or "no LoRAs")
            chain += pack.loras
        settings.loras = chain
    settings = settings.merged(**{k: getattr(a, k) for k in SETTING_FLAGS})
    if settings.source:
        logging.info("config: %s", settings.source)

    if a.list in ("characters", "lora-packs"):
        if a.list == "characters":
            items, errors = characters.load_all(characters.characters_dir(settings))
            lines = [characters.describe(c) for c in items]
        else:
            items, errors = lorapacks.load_all(lorapacks.packs_dir(settings))
            lines = [lorapacks.describe(p) for p in items]
        if lines:
            print("\n".join(lines))
        for e in errors:
            print(f"warning: {e}", file=sys.stderr)
        return 0
    char = outfit = None
    if a.character:
        try:
            char = characters.find(a.character, characters.characters_dir(settings))
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        try:
            outfit = characters.find_outfit(char, a.outfit) if a.outfit is not None else char.default()
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        logging.info("character: %s (%s)%s", char.name, char.id, f", outfit {outfit.name} ({outfit.id})"
                     if outfit else ", no outfit" if char.outfits else "")
    prompt = a.prompt or ""

    try:
        sources = [load_source(p) for p in a.img2img or []]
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
            wf = load_workflow(i2i_wf)
            s, prompt, negative = characters.compose(_inherit(settings, src, a), char, prompt, negative,
                                                     get_loras(wf), outfit)
            out = populate(wf, s, prompt, negative, seed,
                           image_name=src.path.name, image_size=src.image.size, use_template=use_template)
        else:
            seed = a.seed if a.seed is not None else random_seed
            base = load_workflow(txt_wf)
            s, p, n = characters.compose(settings, char, prompt, a.negative, get_loras(base), outfit)
            out = populate(base, s, p, n, seed)
            if a.upscale:
                size = latent_size(out)
                out = {"txt2img": out, "img2img": populate(
                    load_workflow(i2i_wf), s, p, n, seed, image_name="base.png", image_size=size)}
        print(json.dumps(out, indent=2))
        return 0

    t0 = time.perf_counter()
    engine = Engine(find_comfy_dir(a.comfy_dir, settings.comfy_dir), verbose=a.verbose,
                    fast_disk=a.fast_disk or bool(settings.fast_disk))
    try:
        engine.start()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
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
    default_out = Path(a.out or settings.output_dir or "output")
    chars_dir = characters.characters_dir(settings)

    def out_dir(cid: Optional[str]) -> Path:
        """-o if given, else the character's output folder, else the default."""
        return default_out if a.out else characters.output_dir(chars_dir, cid) or default_out

    i2i_base = load_workflow(i2i_wf) if sources or a.upscale else None

    def run(wf: dict, stem: str, images: Optional[dict] = None, source_size=None,
            text: Optional[dict] = None) -> list:
        missing = missing_models(wf)
        if missing:
            raise ValueError("; ".join(missing))
        t1 = time.perf_counter()
        result = engine.generate(wf, progress=_print_progress(wf), images=images)
        print(file=sys.stderr)
        logging.info("generated %d image(s) in %.1fs", len(result.images), time.perf_counter() - t1)
        cid = (text or {}).get(characters.PNG_KEY)
        saved = save_images(result.images, result.workflow, out_dir(cid), stem, source_size, text)
        for path in saved:
            print(path)
        return list(zip(saved, result.images))

    def img2img(img, name: str, prompt: str, negative: Optional[str], seed: int, stem: str,
                use_template: bool = True, s: Settings = settings, text: Optional[dict] = None) -> list:
        wf = populate(copy_workflow(i2i_base), s, prompt, negative, seed,
                      image_name=name, image_size=img.size, use_template=use_template)
        return run(wf, stem, images={name: img}, source_size=img.size, text=text)

    try:
        if sources:
            for src in sources:
                prompt, negative, seed, use_template = _source_prompt(a, src, random_seed)
                if prompt is None:
                    print(f"error: {src.path}: no prompt given and none stored in the image",
                          file=sys.stderr)
                    return 1
                s = _inherit(settings, src, a, engine.list_models)
                s, prompt, negative = characters.compose(s, char, prompt, negative, get_loras(i2i_base), outfit)
                s = resolve_names(s, engine.list_models)
                text = characters.png_text(char, outfit) if char else src.text()
                logging.info("img2img %s (%dx%d), seed %d, model %s, LoRAs %s", src.path, *src.image.size,
                             seed, s.diffusion_model or s.checkpoint or "(workflow's)",
                             ", ".join(f"{n}:{w:g}" for n, w in s.loras) if s.loras is not None else "(workflow's)")
                for i in range(a.count):
                    img2img(src.image, src.path.name, prompt, negative, seed + i,
                            f"{stamp()}_{seed + i}_{src.path.stem}_up", use_template, s, text)
        else:
            seed = a.seed if a.seed is not None else random_seed
            base = load_workflow(txt_wf)
            s, p, n = characters.compose(settings, char, prompt, a.negative, get_loras(base), outfit)
            s = resolve_names(s, engine.list_models)
            text = characters.png_text(char, outfit)
            for i in range(a.count):
                wf = populate(copy_workflow(base), s, p, n, seed + i)
                for path, img in run(wf, f"{stamp()}_{seed + i}", text=text):
                    if a.upscale:
                        img2img(img, path.name, p, n, seed + i, f"{path.stem}_up", s=s, text=text)
    except (WorkflowError, ValueError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 1
    return 0


def _trash_command(a) -> int:
    """--list trash / --empty-trash: the trash folder is fixed, so no config or ComfyUI is needed."""
    tr = trash.Trash(trash.DEFAULT_DIR)
    entries = tr.entries()
    if a.older_than is not None:
        cutoff = time.time() - a.older_than * 86400
        entries = [e for e in entries if e.deleted < cutoff]
    n, size = len(entries), trash.human_size(sum(e.size for e in entries))
    what = _trash_count(entries)
    scope = f" trashed over {a.older_than:g} days ago" if a.older_than is not None else ""

    if not entries:
        print(f"Nothing in the trash{scope}.")
        return 0
    if a.list == "trash":
        width = max(len(e.path.name) for e in entries)
        now = time.time()
        for e in entries:
            if e.kind == trash.CHAT:
                where = (f"chat with {e.character or '(unknown character)'} · "
                         f"{(repr(e.title) if e.title else '(untitled)')} · "
                         f"{e.messages} message{'s' if e.messages != 1 else ''}")
            else:
                where = _short(e.original.parent) if e.original else "(original folder unknown)"
            print(f"{e.path.name:<{width}}  {trash.human_size(e.size):>9}  {trash.ago(e.deleted, now):>8}  {where}")
        print(f"{what}{scope} · {size} · {_short(tr.folder)}")
        return 0

    if not a.yes:
        if not sys.stdin.isatty():
            print("error: --empty-trash asks before deleting; pass -y to skip that when not "
                  "at a terminal", file=sys.stderr)
            return 1
        try:
            answer = input(f"Delete {what}{scope} ({size}) for good? This can't be undone. [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("Nothing deleted.")
            return 0
    gone = tr.delete(entries)
    freed = trash.human_size(sum(e.size for e in gone))
    print(f"Deleted {_trash_count(gone)} for good, freed {freed}.")
    if len(gone) < n:
        print(f"error: {n - len(gone)} couldn't be deleted", file=sys.stderr)
        return 1
    return 0


def _trash_count(entries) -> str:
    """``3 images, 1 chat`` style (images alone when there are no chats)."""
    chats = sum(1 for e in entries if e.kind == trash.CHAT)
    images = len(entries) - chats
    parts = [f"{images} image{'s' if images != 1 else ''}"] if images or not chats else []
    if chats:
        parts.append(f"{chats} chat{'s' if chats != 1 else ''}")
    return ", ".join(parts)


def _short(path: Path) -> str:
    """``path`` relative to the current folder when it is inside it."""
    try:
        return str(path.relative_to(Path.cwd())) or "."
    except ValueError:
        return str(path)


def _inherit(settings: Settings, src: Source, a, list_files=None) -> Settings:
    """Settings for one -i source: its model and LoRAs, unless flags set them."""
    return inherit(settings, src, keep_model=bool(a.diffusion_model or a.checkpoint),
                   keep_loras=bool(a.chain or a.no_lora), list_files=list_files)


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


if __name__ == "__main__":
    sys.exit(main())
