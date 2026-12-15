"""A1111-style "parameters" PNG metadata, readable by Civitai.

Format (what Civitai's automatic1111 parser in @civitai/generation-metadata expects):

    <positive prompt> <lora:name:weight>
    Negative prompt: <negative prompt>
    Steps: 8, Sampler: er_sde, Schedule type: Simple, CFG scale: 1, Seed: 42, Size: 1024x1328,
    Model hash: 0123456789, Model: name, VAE hash: ..., VAE: name, Lora hashes: "name: hash",
    Version: ComfyUI ..., Hashes: {"model": "...", "lora:name": "...", "vae": "..."}

(the details line is a single line). img2img outputs also get ``Denoising strength`` and,
when an upscale model ran, ``Hires upscaler`` and ``Hires upscale`` (the net factor). Hashes are AutoV2 (first 10 hex chars of the file's
SHA-256), which Civitai uses to link resources. Values are extracted by tracing the executed
API workflow graph upstream from its output node, so unused loaders are ignored.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .workflow import TEXT_ENCODE_TYPES

# ComfyUI sampler -> A1111 label (inverse of Civitai's samplerMap). Unknown names pass through.
SAMPLER_NAMES = {
    "euler_ancestral": "Euler a", "euler": "Euler", "lms": "LMS", "heun": "Heun",
    "dpm_2": "DPM2", "dpm_2_ancestral": "DPM2 a", "dpmpp_2s_ancestral": "DPM++ 2S a",
    "dpmpp_2m": "DPM++ 2M", "dpmpp_sde": "DPM++ SDE", "dpmpp_sde_gpu": "DPM++ SDE",
    "dpmpp_2m_sde": "DPM++ 2M SDE", "dpmpp_2m_sde_gpu": "DPM++ 2M SDE",
    "dpmpp_3m_sde": "DPM++ 3M SDE", "dpmpp_3m_sde_gpu": "DPM++ 3M SDE",
    "dpm_fast": "DPM fast", "dpm_adaptive": "DPM adaptive", "ddim": "DDIM",
    "uni_pc": "UniPC", "uni_pc_bh2": "UniPC", "lcm": "LCM", "restart": "Restart",
}
SCHEDULER_NAMES = {
    "simple": "Simple", "normal": "Normal", "karras": "Karras", "exponential": "Exponential",
    "sgm_uniform": "SGM Uniform", "beta": "Beta", "ddim_uniform": "DDIM",
    "kl_optimal": "KL Optimal", "linear_quadratic": "Linear Quadratic",
}

SAMPLER_TYPES = ("KSampler", "KSamplerAdvanced")
MODEL_LOADERS = {"UNETLoader": ("diffusion_models", "unet_name"),
                 "CheckpointLoaderSimple": ("checkpoints", "ckpt_name"),
                 "CheckpointLoader": ("checkpoints", "ckpt_name")}
LORA_LOADERS = ("LoraLoader", "LoraLoaderModelOnly")
# AnimaCaptureImage: the capture node's name before the rename to Ensemble, in older images.
OUTPUT_TYPES = ("SaveImage", "PreviewImage", "EnsembleCaptureImage", "AnimaCaptureImage")

HASH_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ensemble" / "hashes.json"


# --------------------------------------------------------------------------- hashing
def sha256_file(path: str) -> str:
    """SHA-256 of a model file. Uses a ``<stem>.sha256`` sidecar if present, else a cache."""
    p = Path(path).resolve()
    sidecar = p.with_suffix(".sha256")
    if sidecar.is_file():
        m = re.match(r"\s*([0-9a-fA-F]{64})", sidecar.read_text(errors="ignore"))
        if m:
            return m.group(1).lower()

    st = p.stat()
    key = str(p)
    cache = _load_cache()
    hit = cache.get(key)
    if hit and hit.get("size") == st.st_size and hit.get("mtime") == st.st_mtime:
        return hit["sha256"]

    logging.info("hashing %s (first time only)", p.name)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    cache[key] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": digest}
    _save_cache(cache)
    return digest


def autov2(path: str) -> str:
    return sha256_file(path)[:10]


def _load_cache() -> dict:
    try:
        return json.loads(HASH_CACHE.read_text())
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict) -> None:
    try:
        HASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = HASH_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=1))
        tmp.replace(HASH_CACHE)
    except OSError:
        logging.warning("could not write hash cache %s", HASH_CACHE)


def _model_hash(folder: str, name: str) -> Optional[str]:
    try:
        import folder_paths  # available once the Engine has started
        full = folder_paths.get_full_path(folder, name)
        return autov2(full) if full else None
    except Exception:
        logging.warning("could not hash %s/%s", folder, name, exc_info=True)
        return None


# --------------------------------------------------------------------------- graph
def _is_link(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int))


def _resolve(wf: dict, v: Any, key: str, depth: int = 0) -> Any:
    """Resolve an input that may be a link to a primitive-ish node (SeedNode, PrimitiveInt...)."""
    if not _is_link(v) or depth > 10:
        return v
    src = wf.get(str(v[0]), {}).get("inputs", {})
    if key in src:
        return _resolve(wf, src[key], key, depth + 1)
    literals = [x for x in src.values() if not _is_link(x)]
    return literals[0] if len(literals) == 1 else None


def _upstream(wf: dict, start: str) -> List[str]:
    """Node ids reachable upstream from ``start`` (inclusive), breadth-first."""
    seen, order, queue = set(), [], [str(start)]
    while queue:
        nid = queue.pop(0)
        if nid in seen or nid not in wf:
            continue
        seen.add(nid)
        order.append(nid)
        queue.extend(str(v[0]) for v in wf[nid].get("inputs", {}).values() if _is_link(v))
    return order


def _text_of(wf: dict, link: Any) -> str:
    if not _is_link(link):
        return ""
    for nid in _upstream(wf, str(link[0])):
        node = wf[nid]
        if node.get("class_type") in TEXT_ENCODE_TYPES:
            t = _resolve(wf, node["inputs"].get("text"), "text")
            return t if isinstance(t, str) else ""
    return ""


def extract_params(wf: dict) -> Dict[str, Any]:
    """Pull generation parameters out of an executed API workflow."""
    outputs = [nid for nid, n in wf.items() if n.get("class_type") in OUTPUT_TYPES]
    reach = _upstream(wf, outputs[0]) if outputs else list(wf)
    sampler_id = next((n for n in reach if wf[n].get("class_type") in SAMPLER_TYPES), None)
    if sampler_id is None:
        return {}
    s = wf[sampler_id]["inputs"]
    p: Dict[str, Any] = {
        "positive": _text_of(wf, s.get("positive")),
        "negative": _text_of(wf, s.get("negative")),
        "steps": _resolve(wf, s.get("steps"), "steps"),
        "sampler": _resolve(wf, s.get("sampler_name"), "sampler_name"),
        "scheduler": _resolve(wf, s.get("scheduler"), "scheduler"),
        "cfg": _resolve(wf, s.get("cfg"), "cfg"),
        "seed": _resolve(wf, s.get("seed", s.get("noise_seed")), "seed"),
        "denoise": _resolve(wf, s.get("denoise", 1.0), "denoise"),
        "model": None, "loras": [], "vae": None, "upscaler": None,
    }

    for nid in _upstream(wf, str(s["model"][0])) if _is_link(s.get("model")) else []:
        node = wf[nid]
        ct, inp = node.get("class_type"), node.get("inputs", {})
        if ct in MODEL_LOADERS and p["model"] is None:
            folder, key = MODEL_LOADERS[ct]
            p["model"] = (folder, inp.get(key))
        elif ct in LORA_LOADERS:
            strength = _resolve(wf, inp.get("strength_model", 1.0), "strength_model")
            if isinstance(strength, (int, float)) and strength != 0:
                p["loras"].append((inp.get("lora_name"), float(strength)))
    p["loras"].reverse()  # upstream-first order == order applied

    for nid in reach:
        if wf[nid].get("class_type") == "VAELoader":
            p["vae"] = wf[nid]["inputs"].get("vae_name")
            break
    for nid in reach:
        if wf[nid].get("class_type") == "UpscaleModelLoader" and any(
                wf[c].get("class_type") == "ImageUpscaleWithModel" for c in reach):
            p["upscaler"] = wf[nid]["inputs"].get("model_name")
            break
    return p


# --------------------------------------------------------------------------- format
def _num(x: Any) -> str:
    return f"{x:g}" if isinstance(x, float) else str(x)


def clean_name(filename: str) -> str:
    """Model name as A1111 shows it: file stem, no folders; safe for Civitai's parsers."""
    stem = Path(filename).stem
    return re.sub(r"[^A-Za-z0-9_.-]", "_", stem)


def _clean_value(v: str) -> str:
    # Commas and colons delimit the details line.
    return re.sub(r"[,:\n]", " ", str(v)).strip()


def build_parameters(wf: dict, size: Tuple[int, int], version: Optional[str] = None,
                     source_size: Optional[Tuple[int, int]] = None) -> Optional[str]:
    """Build the A1111 "parameters" text for an executed workflow and output image size.

    ``source_size`` is the input image's size for img2img, used for ``Hires upscale``."""
    p = extract_params(wf)
    if not p:
        return None

    hashes: Dict[str, str] = {}
    lora_tags, lora_hashes = [], []
    for fname, weight in p["loras"]:
        name = clean_name(fname)
        lora_tags.append(f"<lora:{name}:{_num(weight)}>")
        h = _model_hash("loras", fname)
        if h:
            lora_hashes.append(f"{name}: {h}")
            hashes[f"lora:{name}"] = h

    positive = p["positive"].strip()
    if lora_tags:
        positive = f"{positive} {' '.join(lora_tags)}".strip()

    d: List[Tuple[str, Any]] = [
        ("Steps", p["steps"]),
        ("Sampler", SAMPLER_NAMES.get(p["sampler"], p["sampler"])),
        ("Schedule type", SCHEDULER_NAMES.get(p["scheduler"], p["scheduler"])),
        ("CFG scale", p["cfg"]),
        ("Seed", p["seed"]),
        ("Size", f"{size[0]}x{size[1]}"),
    ]
    if p["model"] and p["model"][1]:
        folder, fname = p["model"]
        h = _model_hash(folder, fname)
        if h:
            d.append(("Model hash", h))
            hashes["model"] = h
        d.append(("Model", clean_name(fname)))
    if p["vae"]:
        h = _model_hash("vae", p["vae"])
        if h:
            d.append(("VAE hash", h))
            hashes["vae"] = h
        d.append(("VAE", _clean_value(p["vae"])))
    if isinstance(p["denoise"], (int, float)) and p["denoise"] < 1:
        d.append(("Denoising strength", p["denoise"]))
    if p["upscaler"]:
        if source_size and source_size[0]:
            d.append(("Hires upscale", round(size[0] / source_size[0], 3)))
        d.append(("Hires upscaler", clean_name(p["upscaler"])))
    if lora_hashes:
        d.append(("Lora hashes", '"' + ", ".join(lora_hashes) + '"'))
    if version:
        d.append(("Version", _clean_value(version)))

    details = ", ".join(f"{k}: {_num(v) if k == 'Lora hashes' else _clean_value(_num(v))}"
                        for k, v in d if v is not None)
    if hashes:
        details += ", Hashes: " + json.dumps(hashes)

    # A prompt line starting with "Steps: " would be mistaken for the details line.
    positive = re.sub(r"(?m)^Steps: ", "Steps ", positive)
    negative = re.sub(r"(?m)^Steps: ", "Steps ", p["negative"].strip())
    text = positive
    if negative:
        text += f"\nNegative prompt: {negative}"
    return f"{text}\n{details}"


# --------------------------------------------------------------------------- reading
def params_from_image(img) -> Dict[str, Any]:
    """Generation info stored in a PNG: from its ComfyUI ``prompt`` chunk if there is one,
    else from A1111 ``parameters`` text. Missing values are None.

    - ``positive``: as generated, i.e. with the template already applied, without ``<lora:>`` tags;
    - ``model``: ``(folder, name)``; folder is None when it came from A1111 text (``Model: stem``);
    - ``loras``: ``[(name, strength)]`` in the order applied, ``[]`` if the image used none.
      From A1111 text, names are the cleaned stems of the ``<lora:>`` tags.
    """
    info = getattr(img, "info", {}) or {}
    out: Dict[str, Any] = {"positive": None, "negative": None, "seed": None,
                           "model": None, "loras": None}
    try:
        wf = json.loads(info["prompt"]) if "prompt" in info else None
    except (TypeError, ValueError):
        wf = None
    if isinstance(wf, dict):
        try:
            p = extract_params(wf)
        except Exception:
            logging.debug("could not read the ComfyUI prompt chunk", exc_info=True)
            p = {}
        if p:
            out["positive"] = p["positive"] or None
            out["negative"] = p["negative"] or None
            out["seed"] = p["seed"] if isinstance(p["seed"], int) else None
            out["model"] = p["model"] if p["model"] and p["model"][1] else None
            out["loras"] = [(n, w) for n, w in p["loras"] if n]
            return out

    text = info.get("parameters")
    if not isinstance(text, str) or not text.strip():
        return out
    lines = text.strip().split("\n")
    details = ""
    if lines and lines[-1].startswith("Steps: "):
        details = lines.pop()
    neg_at = next((i for i, l in enumerate(lines) if l.startswith("Negative prompt: ")), None)
    pos_lines = lines if neg_at is None else lines[:neg_at]
    pos_text = "\n".join(pos_lines)
    out["loras"] = [(n.strip(), float(w)) for n, w in re.findall(r"<lora:([^:>]+):(-?[\d.]+)>", pos_text)]
    positive = re.sub(r"\s*<lora:[^>]+>", "", pos_text).strip()
    out["positive"] = positive or None
    if neg_at is not None:
        neg = "\n".join(lines[neg_at:])[len("Negative prompt: "):].strip()
        out["negative"] = neg or None
    m = re.search(r"(?:^|, )Model: ([^,]+)", details)
    if m:
        out["model"] = (None, m.group(1).strip())
    m = re.search(r"(?:^|, )Seed: (\d+)", details)
    if m:
        out["seed"] = int(m.group(1))
    return out


# ------------------------------------------------------------------ reading A1111 text
def parse_parameters(text: Optional[str]) -> dict:
    """Split A1111 ``parameters`` text into positive (without ``<lora:>`` tags), negative,
    loras ``[(name, strength)]`` and the ``details`` line as a dict."""
    out: dict = {"positive": None, "negative": None, "loras": [], "details": {}}
    if not text or not text.strip():
        return out
    lines = text.strip().split("\n")
    details = lines.pop() if lines and lines[-1].startswith("Steps: ") else ""
    neg_at = next((i for i, line in enumerate(lines) if line.startswith("Negative prompt: ")), None)
    pos = "\n".join(lines if neg_at is None else lines[:neg_at])
    out["loras"] = [(n.strip(), float(w)) for n, w in re.findall(r"<lora:([^:>]+):(-?\d+(?:\.\d+)?)>", pos)]
    out["positive"] = re.sub(r"\s*<lora:[^>]+>", "", pos).strip() or None
    if neg_at is not None:
        out["negative"] = "\n".join(lines[neg_at:])[len("Negative prompt: "):].strip() or None
    details = details.split(", Hashes: ", 1)[0]
    for m in re.finditer(r'(?:^|, )([A-Za-z][\w ]*?): ("(?:[^"\\]|\\.)*"|[^,]*)', details):
        out["details"][m.group(1)] = m.group(2).strip().strip('"')
    return out


def is_refined(path: str, details: dict) -> bool:
    return "Denoising strength" in details or re.search(r"_up(-\d+)?$", Path(path).stem) is not None
