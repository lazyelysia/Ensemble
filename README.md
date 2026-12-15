# Ensemble

Runs ComfyUI API-format workflows **in-process**: no ComfyUI server, HTTP or websocket.
ComfyUI is imported as a library from an existing checkout and runs with that checkout's venv.
Set both in `config.ini` (copy `config.example.ini`):

```ini
[ENGINE]
comfy_dir = ~/ComfyUI
# empty: venv/ or .venv/ inside comfy_dir
python = ~/ComfyUI/venv/bin/python
```

`--comfy-dir` / `ENSEMBLE_COMFY_DIR` and `ENSEMBLE_PYTHON` override them. `run.sh`, `run-gui.sh` and `run-headless.sh` start
`launch.py` with the system `python3`, which picks the interpreter and runs the app with it.

## Usage

```sh
./run.sh "1girl, silver hair, night city, rain" -n "worst quality, blurry" --seed 42
./run.sh "..." --count 4 -o ~/Pictures/ensemble       # 4 images, consecutive seeds
./run.sh "..." -w path/to/other-workflow-api.json
./run.sh "..." -m my-model --lora my-lora:0.6 --steps 8 -W 832 -H 1216
./run.sh "..." --lora my-lora:0.6 --lora other-lora:0.4  # chain LoRAs, applied in order
./run.sh "..." --no-lora                            # remove all LoRAs
./run.sh "..." --lora-pack ink-style --lora my-lora:0.4   # a saved LoRA pack, then one more LoRA
./run.sh --list lora-packs
./run.sh "rooftop at dawn" -C nyx                   # with a character: its base prompt, negative and LoRAs
./run.sh "rooftop at dawn" -C nyx --outfit casual   # ... in one of its outfits (--outfit none: no outfit)
./run.sh --list characters
./run.sh "..." --upscale                            # generate, then upscale + refine (saves both)
./run.sh -i output/picture.png                      # upscale + refine an existing image
./run.sh -i output/picture.png --upscale-by 1 --denoise 0.3   # refine only, same size
./run.sh --list loras                               # also: models, checkpoints, vaes, text-encoders, upscalers, samplers, schedulers
./run.sh "..." --dry-run                            # print the populated workflow JSON, don't load ComfyUI
./run.sh "..." --fast-disk                          # read model weights from disk instead of copying them into RAM
./run.sh --list trash                               # the GUI's Recently deleted images, their age and size
./run.sh --empty-trash                              # delete them for good (asks; -y to skip, e.g. in scripts)
./run.sh --empty-trash --older-than 30              # only images trashed more than 30 days ago
```

The trash commands don't load ComfyUI or read the config. Without `-y`, `--empty-trash` refuses to run when
stdin isn't a terminal. `--older-than DAYS` also filters `--list trash`.

**RAM.** By default ComfyUI copies the model weights into RAM unless it detects the model disk as fast
NVMe (about 8 GB peak for txt2img + upscale with the default models). `--fast-disk` keeps them backed by
the model files instead, as reclaimable page cache (about 2.6 GB peak, same images). The first load reads
the files from disk, so it is slower on slow disks.

## GUI

```sh
./run-gui.sh                       # also: -c CONFIG, --comfy-dir DIR, --fast-disk, -v
```

PySide6 is kept out of ComfyUI's venv, in `./deps` (gitignored). Install it once:

```sh
~/ComfyUI/venv/bin/python -m pip install --target deps PySide6-Essentials   # your [ENGINE] python
```

- Layout: an icon rail on the left switches between **Generate** (Ctrl+1: settings, viewer with a filmstrip of
  recent images, and a Details / Queue panel), **Characters** (Ctrl+2, see below), **Gallery** (Ctrl+3: the output
  folder as a searchable grid, filterable by txt2img / refined / with LoRAs) and **Settings** (Ctrl+,). The menu
  button at the bottom of the rail has Open image, the output folder options and Quit. The look (dark, teal accent)
  lives in `ensemble/theme.py`.
- **The form is the config file.** It shows the config's values (where the config sets none, the workflow's own
  value, so there is no "(workflow's)" option), and each change is written back into the config file in place,
  comments kept, like the Discord bot's slash commands do. The CLI and the bot then use exactly what the GUI shows.
  The file is watched: edits made in an editor or by the bot show up in the form. Each row of the **LoRA chain** has an
  on/off switch: a row switched off keeps its place and strength but isn't applied. `loras` holds only the LoRAs
  applied (so the bot uses the same ones), the switched-off ones go in `[LORA] disabled`, and a chain with nothing
  applied writes `loras = none`. The **Settings** page has the rest of the file: prompt
  templates, the refine sampler, the output and characters folders, the workflows and `fast_disk`.
- **Characters**: the prompt card starts with a character picker. With a character active, the prompt box is the
  *scene*: the character's base prompt goes first, its negative additions are added and its LoRAs go first in
  the chain. The Characters page shows each character's base prompt (copy button), negative, LoRAs, notes and the
  images made with it; **Full prompt** copies the base prompt (and the default outfit's) with the quality
  template. Under the character picker is an **outfit** picker (remembered per character, else its default
  outfit; "No outfit" is the base prompt alone; its last item adds or edits outfits). Outfits are edited in the
  character editor and listed on its sheet (**Add outfit**), where each has a button to generate in it. **New character**, or
  right-click an image › **New character from image** (prefills its prompt, LoRAs and cover). Images record their
  character, so searching the Gallery for a character's name finds them, and Load settings brings the character back.
  **Double-click a character's card** (or press Enter) to open its own gallery: its images (by the character
  recorded in them, wherever they are saved), with **Refined** / txt2img / All tabs, Refined first, and for a
  character with outfits a row of outfit chips (All outfits / each outfit / No outfit). Images made
  with a character, and refines of them, are saved to its `output` folder.
- **Generate** (Ctrl+Enter) queues a job; you can queue more while one runs (they're listed in the Queue tab).
  A card over the viewer shows the running job's step, progress and queue; its **Cancel** (Esc) interrupts the
  running job through `Engine.interrupt()` and clears the queue.
- **Upscale & refine → Each new image** is `--upscale`. **Upscale / refine** on a selected image is `-i`: it reuses
  the image's prompt, negative and seed, and its model and LoRAs unless "Refine with the image's own model and
  LoRAs" is unchecked.
- **Load settings** (Gallery: **Use settings**) copies a selected image's prompt (with the template and its
  character's base prompt and outfit stripped), character, outfit, negative, seed, model, LoRAs and, for txt2img
  images, size, steps
  and CFG into the form.
- History shows the output folder and the characters' output folders, newest first. Drop images onto the window, or use Open image, to add others.
  Double-click a thumbnail to open the file. In the viewer, scroll to zoom (about the cursor), drag to pan,
  middle-click to toggle fit / 100%; keys `+` `-`, `0` fit, `1` actual pixels (100% = one image pixel per screen
  pixel), `←` `→` previous / next. The zoom button below the image has presets. Double-click the image (or F11) for
  fullscreen; Esc or double-click leaves it. Right-click for open, copy image, save as (Ctrl+Shift+S), zoom,
  copy prompt / seed / path, new character from image.
- **Deleting** an image (Gallery tile's trash button, Delete key, right-click › Move to trash) moves it to
  `trash/` in the project folder. **Recently deleted** (Ctrl+4) shows how much space the trash takes, and restores
  images to where they were or deletes them for good. It never empties itself; use Empty trash or `--empty-trash`.
- The prompt, negative, seed mode, active character and window layout are the window's own
  (`~/.config/ensemble/ensemble.conf`); everything else is in the config file.
- The `Engine` runs on a worker thread for the life of the window, and closing the window waits for it to
  unload the models (see Shutdown below).
- The GUI is a front end on a Qt-free core, `ensemble/service.py`: `JobRunner` owns the engine and
  the job queue, `Library` is the only writer of the trash, characters, LoRA packs and the config file (the
  window's views follow its events), and `ImageIndex` lists every image by id with a change counter. It's
  the base for a planned phone companion app that drives the PC over the local network.

## Settings

Each setting is taken from the first of these that sets it: CLI flags, then the config file, then the
workflow JSON. The config file is the first of `--config`, `$ENSEMBLE_CONFIG`, `./config.ini` and
`~/.config/ensemble/config.ini` that exists, else the tracked `config.example.ini`. `config.ini` is
gitignored: the GUI creates it from the example the first time it saves a change.
The shipped workflows name no model files (their loaders are blank and they have no LoRA node), so the config
must set the diffusion model, VAE, text encoder and upscale model; the GUI's combos pick the first file found
until you choose. A loader left blank stops the job with a message naming the config key.
It uses the same INI sections as ComfyUI-DiscordBot's `config.properties`, so you can pass that file directly
(`-c ../ComfyUI-DiscordBot/config.properties`):

| Section | Keys | CLI |
|---|---|---|
| `[PROMPT_TEMPLATE]` | `pos` (appended to the prompt), `neg` (used when no `-n`) | `--no-template` |
| `[DIFFUSION_MODEL]` / `[CHECKPOINT]` | `diffusion_model_name` / `checkpoint_name` | `-m` / `--checkpoint` |
| `[LORA]` | `loras` (a chain: `name:strength`, separated by commas or newlines), or the bot's `lora_name` + `strength`; `disabled` (LoRAs switched off in the GUI, `name:strength@position`, never applied; the bot ignores it); `packs_dir` (LoRA packs, default `lora-packs/` next to the config file) | `--lora NAME[:STRENGTH]` (repeatable), `--lora-pack NAME` (repeatable), `--lora-strength` (default for entries without one, 1.0), `--no-lora` |
| `[VAE]` | `vae_name` | `--vae` |
| `[TEXT_ENCODER]` | `clip_name` (the `CLIPLoader`'s file, from `models/text_encoders`) | `--text-encoder` |
| `[TEXT2IMG]` | `workflow` (or the bot's `config`), `width`, `height` | `-w`, `-W`, `-H` |
| `[BASE_SAMPLER_CFG]` | `steps`, `cfg`, `sampler`, `scheduler` | `--steps`, `--cfg`, `--sampler`, `--scheduler` |
| `[REF_SAMPLER_CFG]` | `steps`, `cfg`, `sampler`, `scheduler`, `denoise` (refine samplers) | `--ref-steps`, `--ref-cfg`, `--ref-sampler`, `--ref-scheduler`, `--denoise` |
| `[UPSCALE]` | `workflow`, `scale` (net factor, default 1.25), `upscale_model` | `--img2img-workflow`, `--upscale-by`, `--upscale-model` |
| `[OUTPUT]` | `dir` (default `./output`) | `-o` |
| `[CHARACTERS]` | `dir` (default `characters/` next to the config file) | `-C` / `--character` |
| `[ENGINE]` | `comfy_dir` (the ComfyUI checkout), `python` (its venv's interpreter; empty: `venv/` or `.venv/` in `comfy_dir`), `fast_disk` (`true` / `false`) | `--comfy-dir`, `$ENSEMBLE_PYTHON`, `--fast-disk` |
| `[CHAT]` | Character chat through Ollama (work in progress): `url`, `default_model`, `user_name` (fills `{{user}}`), `num_ctx` / `num_gpu` (context size and GPU layers, sent with every request; default 8192 / 16), `keep_alive`, `summarise_at` / `summarise_hard` / `keep_recent`, `memory_budget`, `image_size` | |

Relative paths are relative to the config file's folder. `[LORA] loras = none` removes every LoRA, the workflow's
too (empty keeps the workflow's). The GUI writes this file (`settings.update_config`): it rewrites the keys that
changed where they are and adds missing ones to the end of their section, keeping comments and everything else.

Model, LoRA and VAE names may leave out the folder and extension, case-insensitively (`my-lora` →
`anima/my-lora.safetensors`). A name that matches more than one file is an error. `settings.populate()`
(the port of the bot's `populate_nodes`) writes the values into every matching loader, sampler and
`Empty*Latent*` node, and only touches inputs that the node already has and that aren't links.

**Base and refine samplers.** A sampler whose latent comes from an empty latent is a *base* sampler and gets
`[BASE_SAMPLER_CFG]`. One whose latent comes from `VAEEncode` (img2img) or from another sampler (a hires pass)
is a *refine* sampler and gets `[REF_SAMPLER_CFG]`. For refine samplers, an unset `cfg`/`sampler`/`scheduler`
falls back to the base value and an unset `steps`/`denoise` keeps the workflow's. The bot's `[UPSCALE] config`
key is ignored, because it points at a workflow that needs the impact-pack custom nodes.

**LoRA chains** (`workflow.set_loras`): if LoRAs are set (by `--lora` or the config, where `--lora` replaces
the config's list), the workflow's LoRA nodes are removed and a new chain is inserted in their place. If the
workflow had no LoRA nodes, the chain goes straight after the model loader. Each LoRA becomes a
`LoraLoaderModelOnly` node, or a `LoraLoader` (with the CLIP rewired through it) when the original LoRA node or a
checkpoint loader carried CLIP. If no LoRAs are set, the workflow's own LoRA nodes are left as they are.

## Characters

A character is a folder in the characters folder; the folder name is its id (kept when it is renamed):

```
characters/nyx/character.toml   # below
characters/nyx/cover.jpg        # its cover; the GUI stores a downscaled copy here
characters/nyx/output/          # images generated with it (-o overrides)
```

Characters saved the older way (`characters/nyx.toml` and `nyx.jpg`) are moved into folders when the folder is
loaded. `character.toml`:

```toml
name = "Nyx"
description = "Night-shift courier"
tags = ["original", "courier"]
prompt = "1girl, nyx, silver hair, red eyes"
negative = "blonde hair"            # added to the negative prompt
loras = ["nyx-lora:0.8", "!other:0.5"]  # go first in the LoRA chain; "!" = switched off, not applied
cover = "cover.jpg"                 # optional: in the same folder, or an absolute path
notes = '''
Works best at 0.7-0.85.'''
default_outfit = "courier"          # optional: the outfit it starts in

[[outfits]]                         # optional, any number; after every other key
id = "courier"                      # kept on rename; the slug of the name if left out
name = "Courier"
prompt = "black bomber jacket, cargo pants"
negative = "skirt"                  # optional
loras = ["courier-lora:0.6"]        # optional, after the character's LoRAs

[[outfits]]
id = "casual"
name = "Casual"
prompt = "oversized hoodie, jeans"
```

An outfit only adds to the base prompt, so for a character with outfits keep clothing out of `prompt`.

`-C NAME` (id or name, a unique prefix is enough) generates with it (`characters.compose`): the prompt becomes
`<character prompt>, <outfit prompt>, <prompt>, <pos template>`, its and the outfit's negatives are appended to the
negative, and its and the outfit's LoRAs are put in front of the chain (a LoRA in both keeps the character's or
outfit's strength). `--outfit NAME` (id or name, a unique prefix is enough) picks the outfit; without it the
character's `default_outfit` is worn, and `--outfit none` wears none. `--list characters` lists each character's
outfits under it (`*` marks the default). With `-i`, `-C` needs a prompt. Images made with a character carry its id
in a `character` PNG text chunk and the outfit's id in an `outfit` chunk, which `-i` refines keep; both are saved
to the character's `output` folder unless `-o` is given.

## LoRA packs

A LoRA pack is a saved LoRA chain, one TOML file in the packs folder; the file name is its id (kept when it is
renamed). `lora-packs/ink-style.toml`:

```toml
name = "Ink style"
description = "lineart + flat colour"
loras = ["my-lora:0.6", "!my-other-lora:0.4"]   # "!" = switched off, not applied
```

`--lora-pack NAME` (id or name, a unique prefix is enough) puts the pack's LoRAs in the chain, skipping its
switched-off ones. Like `--lora`, it replaces the config's chain; `--lora` and `--lora-pack` can be repeated and
mixed, and the chain follows the order they're given in.

In the GUI, the **Packs** menu on the Generate page's LoRA chain card saves the chain as a pack (switched-off
LoRAs included) and loads one, which replaces the chain; it asks first if the chain isn't saved in any pack. The
pack last loaded or saved is shown under the card's title, marked "edited" once the chain differs, and
*Update "…"* writes the chain back to it. *Manage packs…* renames, describes, deletes and loads packs. The packs
folder is on the Settings page.

## img2img / upscale

`workflows/img2img-api.json` uses core nodes only:
`LoadImage` → `ImageUpscaleWithModel` (`4x-upscaler.pth`) → `ImageScale` (lanczos, to the target size)
→ `VAEEncode` → `KSampler` (denoise 0.4) → `VAEDecode` → `SaveImage`.

- The target size is the input size × `--upscale-by`, rounded to a multiple of 16. With a factor of 1 or less,
  the upscale model is skipped and the image goes straight to `ImageScale`.
- The input image is passed in memory. `Engine.generate(wf, images={name: pil_image})` swaps every `LoadImage`
  node whose `image` is `name` for an internal `EnsembleLoadImage` node, keyed by the pixel content, so the
  executor cache is reused only for the same image. Nothing is written to ComfyUI's `input/` dir.
- `-i IMAGE` (repeatable) refines existing images. With no prompt on the command line, the prompt, negative and
  seed stored in the image are reused (from its ComfyUI `prompt` chunk, else its A1111 `parameters` text). The
  stored prompt already has the template applied, so it isn't added again.
- `-i` also reuses the image's **model and LoRAs** in place of the config's, unless `-m`/`--checkpoint` or
  `--lora`/`--no-lora` are given. An image made without LoRAs is refined without them. Names from A1111 text
  (cleaned stems) are matched against the installed files; a model or LoRA that isn't installed is skipped with a
  warning. Sampler settings, VAE and the upscale settings still come from the config and flags.
- `--upscale` runs the img2img workflow on each txt2img result in the same process, with the same prompt and seed.
  Outputs are `<time>_<seed>.png` and `<time>_<seed>_up.png`.
- Metadata of img2img outputs adds `Denoising strength`, and when the upscale model ran, `Hires upscale` (the net
  factor) and `Hires upscaler`. Civitai's parser reads these. `Steps`, `Sampler` and so on describe the refine pass.

## Output

PNGs go to `./output/` by default and carry two text chunks:

- `parameters`: A1111-style generation info (`ensemble/metadata.py`), which Civitai,
  A1111/Forge "PNG Info" and most image browsers read:
  ```
  1girl, witch hat <lora:my-lora:0.6>
  Negative prompt: worst quality, low quality
  Steps: 8, Sampler: er_sde, Schedule type: Simple, CFG scale: 1, Seed: 123, Size: 1024x1328, Model hash: 0123456789, Model: my-model, VAE hash: 9876543210, VAE: vae.safetensors, Lora hashes: "my-lora: abcdef0123", Version: ..., Hashes: {...}
  ```
  Values come from tracing the executed graph upstream from the output node. LoRAs at strength 0
  are left out. Hashes are AutoV2 (the first 10 hex characters of the SHA-256), which Civitai uses
  to link resources. They come from a `<model>.sha256` sidecar file if one exists; otherwise they
  are computed once and cached in `~/.cache/ensemble/hashes.json`.
- `prompt`: the submitted ComfyUI API workflow, so the PNG can be dragged back into ComfyUI.
  Civitai's A1111 parser runs first and accepts an embedded ComfyUI graph alongside it.

## Phone server (work in progress)

A companion phone app is planned that drives this PC over the local network. Its server works already: it serves
the config, model lists, characters, LoRA packs, the gallery with thumbnails and the trash, takes generate and
refine jobs (they share one queue with the desktop app), streams progress and changes over a WebSocket, and takes
edits: config changes, characters (with outfits and covers), LoRA packs, deleting images and the trash. Edits go
through the same code as the desktop app's, which shows them at once. A character edit made from an out-of-date copy
is refused with the current version, so nothing is silently overwritten.

- **In the desktop app:** Settings › Phone › Allow phone connections. The app then serves the phone with its own
  engine, so phone jobs share its queue and phone edits show up at once. Pair a phone… shows the pairing QR code;
  paired phones are listed there with Unpair. The status bar shows "Phone · N connected" while it's on.
- **Without the window (headless):**

```sh
./run-headless.sh                  # starts the engine, listens on this PC's LAN address + 127.0.0.1, port 8765
./run-headless.sh --port 9000 --host 0.0.0.0
```

  `./run-headless.sh` is `./run.sh --serve`. It runs until Ctrl+C or SIGTERM (e.g. `kill`, or a systemd user
  service), then stops the server and the engine cleanly.

Both use `[SERVER] enabled` / `port` in the config file (`--serve` ignores `enabled`). Only one of them can run
at a time on a GPU with little VRAM, since each loads the models.

- **HTTPS only**, with a self-signed certificate made on first run; the app pins its fingerprint, which the
  pairing code carries.
- **Pairing:** a one-time code, shown as a QR code and as text (the QR code needs `segno`:
  `<your [ENGINE] python> -m pip install --target deps segno`; without it `--serve` prints the link and code only).
  A code works once, for 10 minutes (New code in the dialog, Enter with `--serve`). Each paired device gets its
  own token; only a hash of it is stored.
- **Found on the network:** while it runs, the server announces itself over mDNS (`_ensemble._tcp`, with its
  certificate fingerprint), so the phone lists it and finds it again when the PC's address changes. Needs
  `zeroconf`: `<your [ENGINE] python> -m pip install --target deps zeroconf`; without it, pairing and
  connecting by address still work.
- The certificate, key and paired devices live in `~/.config/ensemble/server/`, never in the project.
  Delete `devices.json` there to unpair everything.
- The API is described at the top of `ensemble/server.py` (`/api/v1/...`).

## Library use

```python
from ensemble.engine import Engine
from ensemble.settings import load_settings, populate, resolve_names
from ensemble.workflow import load_workflow

engine = Engine("~/ComfyUI")   # keep one alive: models stay loaded between generations
engine.start()
settings = resolve_names(load_settings().merged(steps=8, loras=[("my-lora", 0.6), ("other-lora", 0.4)]),
                         engine.list_models)
wf = populate(load_workflow(settings.workflow or "txt2img-api.json"), settings, "1girl, cat ears", seed=7)
result = engine.generate(wf, progress=lambda ev: print(ev))   # ev["event"]: executing / progress / ...
result.images[0].save("out.png")                              # PIL images

# img2img / upscale the result, reusing the loaded models
img = result.images[0]
wf2 = populate(load_workflow(settings.img2img_workflow or "img2img-api.json"), settings, "1girl, cat ears",
               seed=7, image_name="base.png", image_size=img.size)
upscaled = engine.generate(wf2, images={"base.png": img}).images[0]
```

## How it works (`ensemble/engine.py`)

- **Startup** mirrors the relevant parts of ComfyUI's `main.py`: cudaMallocAsync allocator
  env, DynamicVRAM (comfy-aimdo), `extra_model_paths.yaml`, the default RAM-pressure cache
  config, and `init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)`.
- **`sys.argv`** is safe: `comfy.cli_args` only parses argv after `comfy.options.enable_args_parsing()`,
  which only `main.py` calls. Otherwise it parses `[]`.
- **Server stub**: `_HeadlessServer` implements `comfy_execution.server_protocol.ExecutionServer`,
  plus `node_replace_manager` and `send_progress_text`, which core nodes reach through
  `PromptServer.instance`. Executor events are forwarded to the `progress` callback.
- **Images come back in memory**: `SaveImage`/`PreviewImage` nodes are swapped for an
  internal `EnsembleCaptureImage` output node that returns the tensors. Nothing is written to
  ComfyUI's output dir. That node is always re-run, so an identical repeat prompt returns
  instantly from cache and still yields the image.
- **Validation**: node replacements are applied, then `execution.validate_prompt` runs (as in
  `server.py`). It supplies the output node list and readable errors, e.g. for a missing model file.

- **Shutdown**: `Engine.shutdown()` runs via `atexit`. It unloads models and frees CUDA memory
  while the interpreter is still intact, then detaches comfy-aimdo's log callback. Without this,
  the final garbage collection frees tensors through aimdo's `cudaFreeAsync` hook, which calls
  into a torn-down Python and segfaults on exit.

## Timings (8 GB VRAM GPU)

- txt2img 1024x1328, 8 steps: first generation ~20 s (includes model load), next ones ~6 s, identical repeat ~0 s.
- img2img 896x1152 → 1120x1440 (a 4x upscale model, 4 refine steps): ~13 s warm, most of it the upscale model.
