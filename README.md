# anima-generator

Runs ComfyUI API-format workflows **in-process**: no ComfyUI server, HTTP or websocket.
ComfyUI is imported as a library from an existing checkout (`~/ComfyUI`,
override with `ANIMA_COMFY_DIR`) and uses its venv (`~/ComfyUI/venv`,
override with `ANIMA_PYTHON`).

## Usage

```sh
./run.sh "1girl, silver hair, night city, rain" -n "worst quality, blurry" --seed 42
./run.sh "..." --count 4 -o ~/Pictures/anima        # 4 images, consecutive seeds
./run.sh "..." -w path/to/other-workflow-api.json
./run.sh "..." -m my-model --lora my-lora:0.6 --steps 8 -W 832 -H 1216
./run.sh "..." --lora my-lora:0.6 --lora other-lora:0.4  # chain LoRAs, applied in order
./run.sh "..." --no-lora                            # remove all LoRAs
./run.sh --list loras                               # also: models, checkpoints, vaes, samplers, schedulers
./run.sh "..." --dry-run                            # print the populated workflow JSON, don't load ComfyUI
```

## Settings

Each setting is taken from the first of these that sets it: CLI flags, then the config file, then the
workflow JSON. The config file is the first of `--config`, `$ANIMA_CONFIG`, `./config.ini` and
`~/.config/anima-generator/config.ini` that exists.
It uses the same INI sections as ComfyUI-DiscordBot's `config.properties`, so you can pass that file directly
(`-c ../ComfyUI-DiscordBot/config.properties`):

| Section | Keys | CLI |
|---|---|---|
| `[PROMPT_TEMPLATE]` | `pos` (appended to the prompt), `neg` (used when no `-n`) | `--no-template` |
| `[DIFFUSION_MODEL]` / `[CHECKPOINT]` | `diffusion_model_name` / `checkpoint_name` | `-m` / `--checkpoint` |
| `[LORA]` | `loras` (a chain: `name:strength`, separated by commas or newlines), or the bot's `lora_name` + `strength` | `--lora NAME[:STRENGTH]` (repeatable), `--lora-strength` (default for entries without one, 1.0), `--no-lora` |
| `[VAE]` | `vae_name` | `--vae` |
| `[TEXT2IMG]` | `workflow` (or the bot's `config`), `width`, `height` | `-w`, `-W`, `-H` |
| `[BASE_SAMPLER_CFG]` | `steps`, `cfg`, `sampler`, `scheduler` | `--steps`, `--cfg`, `--sampler`, `--scheduler` |

Model, LoRA and VAE names may leave out the folder and extension, case-insensitively (`my-lora` →
`anima/my-lora.safetensors`). A name that matches more than one file is an error. `settings.populate()`
(the port of the bot's `populate_nodes`) writes the values into every matching loader, sampler and
`Empty*Latent*` node, and only touches inputs that the node already has and that aren't links.

**LoRA chains** (`workflow.set_loras`): if LoRAs are set (by `--lora` or the config, where `--lora` replaces
the config's list), the workflow's LoRA nodes are removed and a new chain is inserted in their place. If the
workflow had no LoRA nodes, the chain goes straight after the model loader. Each LoRA becomes a
`LoraLoaderModelOnly` node, or a `LoraLoader` (with the CLIP rewired through it) when the original LoRA node or a
checkpoint loader carried CLIP. If no LoRAs are set, the workflow's own LoRA nodes are left as they are.

PNGs go to `./output/` by default and carry two text chunks:

- `parameters`: A1111-style generation info (`anima_generator/metadata.py`), which Civitai,
  A1111/Forge "PNG Info" and most image browsers read:
  ```
  1girl, witch hat <lora:my-lora:0.6>
  Negative prompt: worst quality, low quality
  Steps: 8, Sampler: er_sde, Schedule type: Simple, CFG scale: 1, Seed: 123, Size: 1024x1328, Model hash: 0123456789, Model: my-model, VAE hash: 9876543210, VAE: vae.safetensors, Lora hashes: "my-lora: abcdef0123", Version: ..., Hashes: {...}
  ```
  Values come from tracing the executed graph upstream from the output node. LoRAs at strength 0
  are left out. Hashes are AutoV2 (the first 10 hex characters of the SHA-256), which Civitai uses
  to link resources. They come from a `<model>.sha256` sidecar file if one exists; otherwise they
  are computed once and cached in `~/.cache/anima-generator/hashes.json`.
- `prompt`: the submitted ComfyUI API workflow, so the PNG can be dragged back into ComfyUI.
  Civitai's A1111 parser runs first and accepts an embedded ComfyUI graph alongside it.

## Library use

```python
from anima_generator.engine import Engine
from anima_generator.settings import load_settings, populate, resolve_names
from anima_generator.workflow import load_workflow

engine = Engine()          # keep one alive: models stay loaded between generations
engine.start()
settings = resolve_names(load_settings().merged(steps=8, loras=[("my-lora", 0.6), ("other-lora", 0.4)]),
                         engine.list_models)
wf = populate(load_workflow(settings.workflow or "txt2img-api.json"), settings, "1girl, cat ears", seed=7)
result = engine.generate(wf, progress=lambda ev: print(ev))   # ev["event"]: executing / progress / ...
result.images[0].save("out.png")                              # PIL images
```

## How it works (`anima_generator/engine.py`)

- **Startup** mirrors the relevant parts of ComfyUI's `main.py`: cudaMallocAsync allocator
  env, DynamicVRAM (comfy-aimdo), `extra_model_paths.yaml`, the default RAM-pressure cache
  config, and `init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)`.
- **`sys.argv`** is safe: `comfy.cli_args` only parses argv after `comfy.options.enable_args_parsing()`,
  which only `main.py` calls. Otherwise it parses `[]`.
- **Server stub**: `_HeadlessServer` implements `comfy_execution.server_protocol.ExecutionServer`,
  plus `node_replace_manager` and `send_progress_text`, which core nodes reach through
  `PromptServer.instance`. Executor events are forwarded to the `progress` callback.
- **Images come back in memory**: `SaveImage`/`PreviewImage` nodes are swapped for an
  internal `AnimaCaptureImage` output node that returns the tensors. Nothing is written to
  ComfyUI's output dir. That node is always re-run, so an identical repeat prompt returns
  instantly from cache and still yields the image.
- **Validation**: node replacements are applied, then `execution.validate_prompt` runs (as in
  `server.py`). It supplies the output node list and readable errors, e.g. for a missing model file.

- **Shutdown**: `Engine.shutdown()` runs via `atexit`. It unloads models and frees CUDA memory
  while the interpreter is still intact, then detaches comfy-aimdo's log callback. Without this,
  the final garbage collection frees tensors through aimdo's `cudaFreeAsync` hook, which calls
  into a torn-down Python and segfaults on exit.

## Timings (8 GB VRAM GPU, txt2img 1024x1328, 8 steps)

First generation ~20 s (includes model load), next ones ~6 s, identical repeat ~0 s.
