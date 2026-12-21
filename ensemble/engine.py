"""In-process ComfyUI execution engine.

Imports ComfyUI from an existing checkout and runs API-format workflow JSON
directly through ``execution.PromptExecutor`` -- no server, HTTP or websocket.

Startup mirrors the parts of ComfyUI's ``main.py`` that matter for headless
execution (allocator env, DynamicVRAM, model paths, cache config, progress
hook). Keep one ``Engine`` alive for the life of the app: the executor caches
loaded models, so later generations skip the model-load time.
"""

from __future__ import annotations

import atexit
import copy
import logging
import os
import sys
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

COMFY_DIR_ENV = "ENSEMBLE_COMFY_DIR"

# Output node classes in a workflow that get swapped for the in-memory capture node.
_SAVE_NODE_TYPES = ("SaveImage", "PreviewImage")
_CAPTURE_NODE_TYPE = "EnsembleCaptureImage"
# LoadImage nodes whose image is supplied in memory get swapped for this node.
_LOAD_NODE_TYPES = ("LoadImage",)
_INPUT_NODE_TYPE = "EnsembleLoadImage"

ProgressCallback = Callable[[dict], None]


class WorkflowError(RuntimeError):
    """Workflow failed validation or execution."""


@dataclass
class GenerationResult:
    images: list  # list[PIL.Image.Image]
    prompt_id: str
    workflow: dict  # the workflow as submitted (before the capture-node swap)
    messages: list = field(default_factory=list)


class _HeadlessServer:
    """Satisfies comfy_execution.server_protocol.ExecutionServer.

    Every event the executor would push over the websocket arrives in
    ``send_sync`` and is forwarded to the engine's progress callback.
    """

    def __init__(self) -> None:
        self.client_id: Optional[str] = None
        self.last_node_id: Optional[str] = None
        self.last_prompt_id: Optional[str] = None
        self.sockets_metadata: dict = {}
        self.callback: Optional[ProgressCallback] = None
        self.node_replace_manager = None  # app.node_replace_manager.NodeReplaceManager, set in Engine.start

    def send_progress_text(self, text, node_id, sid=None) -> None:
        if isinstance(text, (bytes, bytearray)):
            text = text.decode("utf-8", "replace")
        self.send_sync("progress_text", {"node": str(node_id), "text": text}, sid)

    def send_sync(self, event, data, sid=None) -> None:
        if self.callback is not None and isinstance(event, str):
            try:
                self.callback({"event": event, **(data if isinstance(data, dict) else {"data": data})})
            except Exception:
                logging.exception("progress callback raised")

    def queue_updated(self) -> None:
        pass


def find_comfy_dir(explicit: Optional[str] = None, configured: Optional[str] = None) -> Optional[str]:
    """The ComfyUI checkout to use: ``--comfy-dir``, else $ENSEMBLE_COMFY_DIR, else the config's
    ``[ENGINE] comfy_dir``. None when none is set; ``Engine.start`` then explains."""
    d = explicit or os.environ.get(COMFY_DIR_ENV) or configured
    return os.path.expanduser(d) if d else None


class Engine:
    def __init__(self, comfy_dir: Optional[str], verbose: bool = False,
                 fast_disk: bool = False) -> None:
        self.comfy_dir = os.path.abspath(os.path.expanduser(comfy_dir)) if comfy_dir else None
        self.verbose = verbose
        self.fast_disk = fast_disk
        self._lock = threading.Lock()
        self._captured: dict[str, list] = {}
        self._inputs: dict[str, Any] = {}  # content key -> PIL image, for EnsembleLoadImage
        self._server = _HeadlessServer()
        self._started = False

    # ------------------------------------------------------------------ setup
    def start(self) -> None:
        """Import and initialise ComfyUI. Safe to call more than once."""
        if self._started:
            return
        if self.comfy_dir is None:
            raise FileNotFoundError(
                "No ComfyUI folder set. Set comfy_dir in the [ENGINE] section of config.ini "
                f"(or pass --comfy-dir, or set ${COMFY_DIR_ENV}).")
        if not os.path.isfile(os.path.join(self.comfy_dir, "execution.py")):
            raise FileNotFoundError(f"Not a ComfyUI checkout: {self.comfy_dir} "
                                    "(check [ENGINE] comfy_dir in config.ini)")
        if self.comfy_dir not in sys.path:
            sys.path.insert(0, self.comfy_dir)

        if "torch" in sys.modules:
            logging.warning("torch was imported before ComfyUI init; allocator settings may not apply")

        # Args parsing is off unless comfy.options.enable_args_parsing() is called,
        # so cli_args parses [] and leaves our sys.argv alone.
        from comfy.cli_args import args, enables_dynamic_vram
        if self.fast_disk:
            # Load weights backed by the model files (reclaimable page cache) instead of
            # copying them into RAM. ComfyUI only does this by itself on disks it detects
            # as fast NVMe.
            args.fast_disk = True

        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("DO_NOT_TRACK", "1")
        import cuda_malloc  # noqa: F401  sets PYTORCH_CUDA_ALLOC_CONF before torch loads

        import comfy_aimdo.control
        if enables_dynamic_vram():
            try:
                comfy_aimdo.control.init(simple_vram_headroom=None, nvml_pressure=not args.disable_nvml_pressure)
            except TypeError:
                try:
                    comfy_aimdo.control.init(simple_vram_headroom=None)
                except TypeError:
                    comfy_aimdo.control.init()

        import folder_paths
        import utils.extra_config
        extra_cfg = os.path.join(self.comfy_dir, "extra_model_paths.yaml")
        if os.path.isfile(extra_cfg):
            utils.extra_config.load_extra_path_config(extra_cfg)

        import asyncio
        import comfy.model_management as mm
        import comfy.memory_management
        import comfy.model_patcher
        import comfy.utils
        import execution
        import nodes

        # DynamicVRAM, as main.py enables it by default on NVIDIA.
        if enables_dynamic_vram() and mm.is_nvidia() and mm.torch_version_numeric >= (2, 8):
            try:
                ok = comfy_aimdo.control.init_devices(
                    (d.index, int(args.vram_headroom * 1024 ** 3)) for d in mm.get_all_torch_devices())
            except TypeError:
                ok = comfy_aimdo.control.init_devices(d.index for d in mm.get_all_torch_devices())
            if ok:
                comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
                comfy.memory_management.aimdo_enabled = True
                logging.info("DynamicVRAM enabled")

        # Core nodes reach the server through PromptServer.instance (node replacement
        # registration, progress text). Point it at the headless stub.
        import server
        from app.node_replace_manager import NodeReplaceManager
        self._server.node_replace_manager = NodeReplaceManager()
        server.PromptServer.instance = self._server

        asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
        mm.set_cudnn_benchmark()
        nodes.NODE_CLASS_MAPPINGS[_CAPTURE_NODE_TYPE] = self._make_capture_node()
        nodes.NODE_CLASS_MAPPINGS[_INPUT_NODE_TYPE] = self._make_input_node()

        # Same cache configuration main.py uses by default.
        cache_ram = min(10.0, max(2.0, mm.total_ram * 0.10 / 1024.0))
        cache_ram_inactive = min(128.0, mm.total_ram / 1024.0)
        self._executor = execution.PromptExecutor(
            self._server,
            cache_type=execution.CacheType.RAM_PRESSURE,
            cache_args={"lru": 0, "ram": cache_ram, "ram_inactive": cache_ram_inactive},
        )

        comfy.utils.set_progress_bar_global_hook(self._progress_hook)
        self._execution = execution
        self._folder_paths = folder_paths
        self._started = True
        # Free CUDA memory while the interpreter is intact. Otherwise tensors freed by the
        # final GC at shutdown hit comfy-aimdo's cudaFreeAsync hook, which logs through a
        # ctypes callback into an already torn-down Python and segfaults.
        atexit.register(self.shutdown)

    def models_loaded(self) -> bool:
        """True while ComfyUI holds a model in GPU memory (it keeps them between jobs)."""
        if not self._started:
            return False
        import comfy.model_management as mm
        return bool(mm.current_loaded_models)

    def unload_models(self) -> None:
        """Free the loaded models from VRAM and the node cache from RAM, as ComfyUI's ``/free`` does,
        without stopping ComfyUI: the next job loads them again. Only call it between jobs."""
        if not self._started:
            return
        import gc
        import comfy.model_management as mm

        self._executor.reset()
        self._captured.clear()
        self._inputs.clear()
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    def shutdown(self) -> None:
        """Unload models and release GPU memory. Called automatically at exit."""
        if not self._started:
            return
        self._started = False
        import gc
        import ctypes
        import comfy.model_management as mm
        import comfy_aimdo.control as aimdo

        try:
            self._executor.reset()
            self._executor = None
            self._captured.clear()
            self._inputs.clear()
            mm.unload_all_models()
            gc.collect()
            mm.soft_empty_cache()
        except Exception:
            logging.exception("error while unloading models")
        if aimdo.lib is not None:
            # Anything still freed after this point must not call back into Python.
            aimdo.lib.set_log_callback(ctypes.cast(None, aimdo._LOG_CALLBACK))

    def _make_capture_node(self):
        captured = self._captured

        class EnsembleCaptureImage:
            """Output node that hands decoded images back in memory instead of writing files."""

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"images": ("IMAGE",)}, "hidden": {"unique_id": "UNIQUE_ID"}}

            RETURN_TYPES = ()
            FUNCTION = "capture"
            OUTPUT_NODE = True
            CATEGORY = "image"

            @classmethod
            def IS_CHANGED(cls, **kwargs):
                return float("nan")  # always run, so repeat prompts still return images

            def capture(self, images, unique_id=None):
                captured.setdefault(str(unique_id), []).append(images.detach().cpu().clone())
                return {"ui": {}}

        return EnsembleCaptureImage

    def _make_input_node(self):
        inputs = self._inputs

        class EnsembleLoadImage:
            """LoadImage that takes the image from memory instead of ComfyUI's input dir.

            ``image`` is a key derived from the pixel content, so the executor's cache is
            only reused when the image itself is the same.
            """

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"image": ("STRING", {"default": ""})}}

            RETURN_TYPES = ("IMAGE", "MASK")
            FUNCTION = "load"
            CATEGORY = "image"

            def load(self, image):
                if image not in inputs:
                    raise ValueError(f"no in-memory image for key {image!r}")
                return pil_to_tensor(inputs[image])

        return EnsembleLoadImage

    def _progress_hook(self, value, total, preview_image, prompt_id=None, node_id=None):
        from comfy_execution.utils import get_executing_context
        import comfy.model_management as mm

        ctx = get_executing_context()
        if node_id is None and ctx is not None:
            node_id = ctx.node_id
        mm.throw_exception_if_processing_interrupted()
        self._server.send_sync("progress", {
            "value": value, "max": total, "node": node_id,
            "prompt_id": prompt_id or self._server.last_prompt_id,
        })

    # -------------------------------------------------------------- execution
    @staticmethod
    def prepare(workflow: dict, image_keys: Optional[dict] = None) -> dict:
        """Return a copy with SaveImage/PreviewImage replaced by the capture node, and
        LoadImage nodes whose ``image`` is in ``image_keys`` (name -> content key)
        replaced by the in-memory input node."""
        wf = copy.deepcopy(workflow)
        image_keys = image_keys or {}
        for node in wf.values():
            ct, inputs = node.get("class_type"), node.get("inputs", {})
            if ct in _SAVE_NODE_TYPES:
                node["class_type"] = _CAPTURE_NODE_TYPE
                node["inputs"] = {"images": inputs["images"]}
            elif ct in _LOAD_NODE_TYPES and inputs.get("image") in image_keys:
                node["class_type"] = _INPUT_NODE_TYPE
                node["inputs"] = {"image": image_keys[inputs["image"]]}
        return wf

    def generate(self, workflow: dict, progress: Optional[ProgressCallback] = None,
                 images: Optional[dict] = None) -> GenerationResult:
        """Run an API-format workflow and return its output images as PIL images.

        ``images`` maps names to PIL images: every ``LoadImage`` node whose ``image`` input
        is one of those names gets that image from memory (see ``workflow.set_input_image``).
        Other ``LoadImage`` nodes read ComfyUI's input dir as usual.
        """
        import asyncio

        self.start()
        from PIL import ImageOps
        # Apply EXIF orientation before keying, so the key matches the pixels loaded.
        images = {name: ImageOps.exif_transpose(img) for name, img in (images or {}).items()}
        image_keys = {name: _image_key(img) for name, img in images.items()}
        wf = self.prepare(workflow, image_keys)
        prompt_id = str(uuid.uuid4())

        with self._lock:
            # Upgrade deprecated node types, as server.py does before validating.
            self._server.node_replace_manager.apply_replacements(wf)
            valid, error, outputs, node_errors = asyncio.run(
                self._execution.validate_prompt(prompt_id, wf, None))
            if not valid:
                raise WorkflowError(_format_validation_error(error, node_errors, wf))

            self._captured.clear()
            self._inputs.clear()
            self._inputs.update({image_keys[n]: img for n, img in images.items()})
            self._server.callback = progress
            self._server.last_prompt_id = prompt_id
            try:
                # client_id makes the executor emit executing/executed events.
                run = self._executor.execute(wf, prompt_id, {"client_id": "local"}, outputs)
            finally:
                self._server.callback = None
                self._inputs.clear()

            # Newer ComfyUI returns a PromptRun carrying the result; older versions
            # returned None and kept it on the executor.
            result = run if run is not None else self._executor
            messages = list(result.status_messages)
            if not result.success:
                raise WorkflowError(_format_execution_error(messages))
            tensors = [t for nid in outputs for t in self._captured.get(str(nid), [])]
            self._captured.clear()

        return GenerationResult(
            images=[img for t in tensors for img in tensor_to_pil(t)],
            prompt_id=prompt_id, workflow=copy.deepcopy(workflow), messages=messages)

    def list_models(self, folder: str) -> list:
        """Files ComfyUI sees in a model folder ("diffusion_models", "loras", "vae", ...)."""
        self.start()
        return list(self._folder_paths.get_filename_list(folder))

    def rescan(self) -> None:
        """Forget ComfyUI's cached file lists, so the next ``list_models`` reads the folders again."""
        self.start()
        self._folder_paths.filename_list_cache.clear()

    @staticmethod
    def samplers() -> list:
        import comfy.samplers
        return list(comfy.samplers.KSampler.SAMPLERS)

    @staticmethod
    def schedulers() -> list:
        import comfy.samplers
        return list(comfy.samplers.KSampler.SCHEDULERS)

    def interrupt(self) -> None:
        import nodes
        nodes.interrupt_processing(True)


def tensor_to_pil(t) -> list:
    """ComfyUI IMAGE (BHWC float 0-1) -> list of PIL images."""
    import numpy as np
    from PIL import Image

    arr = (t.float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    return [Image.fromarray(a) for a in arr]


def pil_to_tensor(img) -> tuple:
    """PIL image -> (IMAGE, MASK) the way ComfyUI's LoadImage builds them: RGB float 0-1
    in BHWC, mask = 1 - alpha (or 64x64 zeros without alpha). EXIF orientation is applied
    by ``Engine.generate``."""
    import numpy as np
    import torch
    import comfy.model_management as mm

    dtype, device = mm.intermediate_dtype(), mm.intermediate_device()
    rgb = torch.from_numpy(np.array(img.convert("RGB")).astype(np.float32) / 255.0)[None,]
    if "A" in img.getbands():
        mask = 1.0 - torch.from_numpy(np.array(img.getchannel("A")).astype(np.float32) / 255.0)
    else:
        mask = torch.zeros((64, 64), dtype=torch.float32)
    return rgb.to(device=device, dtype=dtype), mask.unsqueeze(0).to(device=device, dtype=dtype)


def _image_key(img) -> str:
    """Content key for an in-memory input image (size, mode and pixels)."""
    import hashlib
    h = hashlib.sha256(f"{img.mode}:{img.size}".encode())
    h.update(img.tobytes())
    return f"ensemble-input-{h.hexdigest()[:24]}"


def _format_validation_error(error, node_errors, wf) -> str:
    lines = [f"{error.get('message', 'Validation failed')}"]
    if error.get("details"):
        lines.append(str(error["details"]))
    for nid, info in (node_errors or {}).items():
        title = wf.get(nid, {}).get("_meta", {}).get("title", "")
        for e in info.get("errors", []):
            lines.append(f"  node {nid} ({info.get('class_type')} {title!r}): {e.get('message')}: {e.get('details')}")
    return "\n".join(lines)


def _format_execution_error(messages) -> str:
    for event, data in messages:
        if event == "execution_error":
            return (f"node {data.get('node_id')} ({data.get('node_type')}) raised "
                    f"{data.get('exception_type')}: {data.get('exception_message')}\n"
                    + "".join(data.get("traceback", [])))
        if event == "execution_interrupted":
            return "generation interrupted"
    return "execution failed"
