"""Workflow JSON helpers: loading, prompt-node discovery, basic parameter injection.

``trace_to_text_node`` / ``find_prompt_node_ids`` are ported from
ComfyUI-DiscordBot/imageGen.py. The rest of ``populate_nodes`` (templates, LoRA,
model, sampler settings) is ``settings.populate``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TEXT_ENCODE_TYPES = ("CLIPTextEncode", "CLIPTextEncodeSDXL", "BNK_CLIPTextEncodeAdvanced")
WORKFLOW_DIR = Path(__file__).resolve().parent.parent / "workflows"


def load_workflow(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists() and (WORKFLOW_DIR / p).exists():
        p = WORKFLOW_DIR / p
    with open(p) as f:
        return json.load(f)


def trace_to_text_node(workflow: Dict[str, Any], start_node_id: str,
                       _seen: Optional[set] = None) -> Optional[str]:
    """Recursively trace backward from a sampler input to the originating text encoder."""
    _seen = set() if _seen is None else _seen
    start_node_id = str(start_node_id)
    if start_node_id in _seen:
        return None
    _seen.add(start_node_id)

    node = workflow.get(start_node_id)
    if not node:
        return None
    if node.get("class_type", "") in TEXT_ENCODE_TYPES:
        return start_node_id

    for value in node.get("inputs", {}).values():
        if isinstance(value, list) and value and str(value[0]) in workflow:
            result = trace_to_text_node(workflow, str(value[0]), _seen)
            if result:
                return result
    return None


def find_prompt_node_ids(workflow: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Find positive and negative prompt node IDs via KSampler links."""
    pos_id, neg_id = None, None
    for node in workflow.values():
        class_type = node.get("class_type", "")
        if "KSampler" in class_type or "SamplerCustom" in class_type:
            inputs = node.get("inputs", {})
            if isinstance(inputs.get("positive"), list):
                pos_id = trace_to_text_node(workflow, str(inputs["positive"][0]))
            if isinstance(inputs.get("negative"), list):
                neg_id = trace_to_text_node(workflow, str(inputs["negative"][0]))
            if pos_id or neg_id:
                break
    return pos_id, neg_id


def set_prompts(workflow: Dict[str, Any], positive: str, negative: Optional[str] = None) -> None:
    pos_id, neg_id = find_prompt_node_ids(workflow)
    if pos_id is None:
        raise ValueError("Could not find a positive prompt node connected to a sampler")
    workflow[pos_id]["inputs"]["text"] = positive
    if neg_id is not None and negative is not None:
        workflow[neg_id]["inputs"]["text"] = negative


def set_seed(workflow: Dict[str, Any], seed: int) -> None:
    """Set the seed on seed nodes and on any sampler whose seed is a literal value."""
    for node in workflow.values():
        class_type = node.get("class_type", "")
        inputs = node.get("inputs", {})
        if "seed" in inputs and not isinstance(inputs["seed"], list):
            if class_type in ("SeedNode", "KSamplerSeed") or "seed" in class_type.lower() \
                    or "KSampler" in class_type or "SamplerCustom" in class_type:
                inputs["seed"] = seed
        if "noise_seed" in inputs and not isinstance(inputs["noise_seed"], list):
            inputs["noise_seed"] = seed


# ------------------------------------------------------------------ LoRA chains
LORA_LOADER_TYPES = ("LoraLoader", "LoraLoaderModelOnly")
MODEL_LOADER_TYPES = ("UNETLoader", "CheckpointLoaderSimple", "CheckpointLoader")
_CHECKPOINT_TYPES = ("CheckpointLoaderSimple", "CheckpointLoader")


def _is_ref(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int))


def _rewire(workflow: Dict[str, Any], old: list, new: Optional[list]) -> None:
    """Point every input that links to ``old`` at ``new`` instead."""
    for node in workflow.values():
        inputs = node.get("inputs", {})
        for k, v in inputs.items():
            if _is_ref(v) and str(v[0]) == str(old[0]) and v[1] == old[1]:
                inputs[k] = list(new) if new is not None else v


def _new_ids(workflow: Dict[str, Any]):
    n = max((int(k) for k in workflow if str(k).isdigit()), default=0)
    while True:
        n += 1
        if str(n) not in workflow:
            yield str(n)


def get_loras(workflow: Dict[str, Any]) -> List[Tuple[str, float]]:
    """The workflow's own LoRA loaders as (name, model strength), upstream first."""
    nodes = {k: n for k, n in workflow.items() if n.get("class_type") in LORA_LOADER_TYPES}

    def depth(nid: str, seen: frozenset = frozenset()) -> int:
        ref = nodes[nid].get("inputs", {}).get("model")
        up = str(ref[0]) if _is_ref(ref) else None
        return 1 + depth(up, seen | {nid}) if up in nodes and up not in seen else 0

    out = []
    for nid in sorted(nodes, key=depth):
        inp = nodes[nid].get("inputs", {})
        name, strength = inp.get("lora_name"), inp.get("strength_model", 1.0)
        if isinstance(name, str) and not isinstance(strength, list):
            out.append((name, float(strength)))
    return out


def set_loras(workflow: Dict[str, Any], loras: List[Tuple[str, float]]) -> List[str]:
    """Replace the workflow's LoRA loaders with a chain of ``loras`` (name, strength), in place.

    The chain goes where the existing LoRA nodes were (so a LoRA placed after e.g. a
    ModelSampling node stays there), or straight after the model loader if there were none.
    Each chain point gets ``LoraLoaderModelOnly`` nodes, or ``LoraLoader`` when the original
    LoRA node or the checkpoint loader also carried CLIP. An empty list removes all LoRAs.
    Returns the new node ids, upstream first.
    """
    # 1. Collapse existing LoRA nodes, remembering where their chains started.
    removed: set = set()
    points: List[Tuple[list, Optional[list]]] = []  # (model ref, clip ref or None)
    for nid in [k for k, n in workflow.items() if n.get("class_type") in LORA_LOADER_TYPES]:
        inp = workflow[nid].get("inputs", {})
        model_in = inp.get("model")
        clip_in = inp.get("clip") if _is_ref(inp.get("clip")) else None
        if not _is_ref(model_in):
            continue
        _rewire(workflow, [nid, 0], model_in)
        if clip_in is not None:
            _rewire(workflow, [nid, 1], clip_in)
        del workflow[nid]
        removed.add(nid)
        points.append((list(model_in), list(clip_in) if clip_in else None))
    # Keep only chain starts (inputs that don't come from another removed LoRA), deduped.
    starts: List[Tuple[list, Optional[list]]] = []
    for m, c in points:
        if str(m[0]) in removed:
            continue
        if c is not None and str(c[0]) in removed:
            c = next((c2 for m2, c2 in points if m2 == m and c2 and str(c2[0]) not in removed), None)
        if all(m != s[0] for s in starts):
            starts.append((m, c))

    # 2. No LoRA nodes before: chain straight after each used model loader.
    if not starts:
        used = {str(v[0]) for n in workflow.values() for v in n.get("inputs", {}).values() if _is_ref(v)}
        for nid, n in workflow.items():
            if n.get("class_type") in MODEL_LOADER_TYPES and nid in used:
                ckpt = n["class_type"] in _CHECKPOINT_TYPES
                starts.append(([nid, 0], [nid, 1] if ckpt else None))

    if not loras:
        return []

    # 3. Insert a chain at each start point.
    new_ids: List[str] = []
    ids = _new_ids(workflow)
    for model_ref, clip_ref in starts:
        chain = []
        prev_m, prev_c = model_ref, clip_ref
        for name, strength in loras:
            nid = next(ids)
            if clip_ref is not None:
                node = {"class_type": "LoraLoader", "inputs": {
                    "lora_name": name, "strength_model": strength, "strength_clip": strength,
                    "model": prev_m, "clip": prev_c}}
            else:
                node = {"class_type": "LoraLoaderModelOnly", "inputs": {
                    "lora_name": name, "strength_model": strength, "model": prev_m}}
            node["_meta"] = {"title": f"Load LoRA ({os.path.basename(name)})"}
            chain.append((nid, node))
            prev_m, prev_c = [nid, 0], ([nid, 1] if clip_ref is not None else None)
        # Rewire consumers before adding the chain, so the chain's own first input is kept.
        _rewire(workflow, model_ref, prev_m)
        if clip_ref is not None:
            _rewire(workflow, clip_ref, prev_c)
        for nid, node in chain:
            workflow[nid] = node
            new_ids.append(nid)
    return new_ids


# ------------------------------------------------------------------ img2img / upscale
LOAD_IMAGE_TYPES = ("LoadImage",)
UPSCALE_WITH_MODEL_TYPES = ("ImageUpscaleWithModel",)


def is_sampler(class_type: str) -> bool:
    return "KSampler" in class_type or "SamplerCustom" in class_type


def set_input_image(workflow: Dict[str, Any], name: str) -> List[str]:
    """Point every ``LoadImage`` node at ``name``, in place. Returns their ids.

    Pass the image itself to ``Engine.generate(..., images={name: pil_image})``.
    """
    ids = [nid for nid, n in workflow.items() if n.get("class_type") in LOAD_IMAGE_TYPES]
    for nid in ids:
        workflow[nid].setdefault("inputs", {})["image"] = name
    return ids


def bypass_upscale_models(workflow: Dict[str, Any]) -> List[str]:
    """Remove ``ImageUpscaleWithModel`` nodes, passing their input image straight through.

    Used when the net scale is 1 or less, where running a 4x model only to shrink the
    result again would be wasted time. The orphaned model loader isn't executed.
    Returns the removed ids.
    """
    removed = []
    for nid in [k for k, n in workflow.items() if n.get("class_type") in UPSCALE_WITH_MODEL_TYPES]:
        src = workflow[nid].get("inputs", {}).get("image")
        if not _is_ref(src):
            continue
        del workflow[nid]
        _rewire(workflow, [nid, 0], src)
        removed.append(nid)
    return removed


def sampler_role(workflow: Dict[str, Any], sampler_id: str) -> str:
    """``"refine"`` if the sampler's latent comes from an encoded image (``VAEEncode*``) or
    from another sampler (a hires pass), ``"base"`` if it comes from an empty latent or
    can't be traced."""
    link = workflow.get(str(sampler_id), {}).get("inputs", {}).get("latent_image")
    if not _is_ref(link):
        return "base"
    seen, queue = set(), [str(link[0])]
    while queue:
        nid = queue.pop(0)
        if nid in seen or nid not in workflow:
            continue
        seen.add(nid)
        ct = workflow[nid].get("class_type", "")
        if ct.startswith("VAEEncode") or is_sampler(ct):
            return "refine"
        if ct.startswith("Empty") and "Latent" in ct:
            return "base"
        queue.extend(str(v[0]) for v in workflow[nid].get("inputs", {}).values() if _is_ref(v))
    return "base"
