# Ensemble

A desktop app and command line tool that generates images with ComfyUI workflows. ComfyUI runs in-process,
imported as a library from your existing checkout: no server, no browser tab. On top of that it adds
characters with outfits, saved LoRA chains, upscale and refine, a gallery, and a server for a phone app.

<img width="1920" height="1129" alt="Screenshot From 2026-12-15 14-08-18" src="https://github.com/user-attachments/assets/3662700e-b56c-4990-b469-da396c357999" />

## Setup

You need a working ComfyUI checkout and its venv. Copy `config.example.ini` to `config.ini` and point it at them:

```ini
[ENGINE]
comfy_dir = ~/ComfyUI
# empty: venv/ or .venv/ inside comfy_dir
python = ~/ComfyUI/venv/bin/python
```

The bundled workflows don't name any model files, so also set the diffusion model, VAE, text encoder and
upscale model, in `config.ini` or from the app.

The desktop app needs PySide6. Install it into `deps/` with ComfyUI's Python, so ComfyUI's venv stays clean:

```sh
~/ComfyUI/venv/bin/python -m pip install --target deps PySide6-Essentials
```

## Running it

```sh
./run-gui.sh          # desktop app
./run.sh "prompt"     # command line
./run-headless.sh     # phone server, no window
```

Some command line examples (`./run.sh --help` lists every option):

```sh
./run.sh "1girl, silver hair, night city" -n "blurry" --seed 42 --count 4
./run.sh "..." -m my-model --lora my-lora:0.6 --lora other-lora:0.4 --steps 8 -W 832 -H 1216
./run.sh "..." --lora-pack ink-style             # a saved LoRA chain
./run.sh "rooftop at dawn" -C nyx --outfit casual
./run.sh "..." --upscale                         # generate, then upscale and refine
./run.sh -i output/picture.png                   # upscale and refine an existing image
./run.sh --list loras                            # also models, characters, lora-packs, samplers, trash...
./run.sh "..." --dry-run                         # print the workflow JSON without loading ComfyUI
```

`--fast-disk` reads model weights from disk instead of copying them into RAM: much less memory, but a
slower first load on a slow disk.

## Desktop app

- Four pages: **Generate**, **Characters**, **Gallery** and **Settings** (Ctrl+1, Ctrl+2, Ctrl+3, Ctrl+,).
- The form edits `config.ini` directly and keeps its comments, so the command line always uses what the app
  shows. Edits made to the file elsewhere show up in the app.
- Jobs queue up while one runs. Esc cancels.
- The ☰ menu's **Unload image model** and **Unload chat model** free GPU memory. The next job or chat
  message loads the model again. When the chat model doesn't fit in GPU memory beside the image model, the
  image model is unloaded for it on its own.
- **Use settings** on an image copies its prompt, seed, model, LoRAs and character back into the form.
- Deleted images go to a trash folder. **Recently deleted** (Ctrl+4) restores them or deletes them for good.

## Configuration

Each setting comes from the first of: command line flags, the config file, the workflow JSON. The config file
is the first that exists of `--config`, `$ENSEMBLE_CONFIG`, `./config.ini` and `~/.config/ensemble/config.ini`.
The sections match ComfyUI-DiscordBot's `config.properties`, so `-c` accepts that file as well.

| Section | Keys |
|---|---|
| `[ENGINE]` | `comfy_dir`, `python`, `fast_disk` |
| `[DIFFUSION_MODEL]` / `[CHECKPOINT]` | `diffusion_model_name` / `checkpoint_name` |
| `[VAE]`, `[TEXT_ENCODER]` | `vae_name`, `clip_name` |
| `[LORA]` | `loras` (`name:strength`, comma separated; `none` removes all), `packs_dir` |
| `[TEXT2IMG]` | `workflow`, `width`, `height` |
| `[BASE_SAMPLER_CFG]` | `steps`, `cfg`, `sampler`, `scheduler` |
| `[REF_SAMPLER_CFG]` | the same plus `denoise`, for the refine pass |
| `[UPSCALE]` | `workflow`, `scale` (default 1.25), `upscale_model` |
| `[PROMPT_TEMPLATE]` | `pos` (added to every prompt), `neg` (the default negative) |
| `[OUTPUT]`, `[CHARACTERS]` | `dir` |
| `[SERVER]` | `enabled`, `port` |
| `[CHAT]` | character chat through Ollama (work in progress): `url`, `default_model`, `user_name`, `num_ctx`, `num_gpu` |

Model and LoRA names can leave out the folder and extension: `my-lora` finds `style/my-lora.safetensors`.

## Characters

Each character is a folder in `characters/` holding a `character.toml`, a cover image and an `output/` folder
for its images:

```toml
name = "Nyx"
prompt = "1girl, nyx, silver hair, red eyes"
negative = "blonde hair"
loras = ["nyx-lora:0.8"]
default_outfit = "courier"

[[outfits]]
id = "courier"
name = "Courier"
prompt = "black bomber jacket, cargo pants"
```

Generating with a character puts its prompt and outfit before yours, adds its negatives and puts its LoRAs
first in the chain. Keep clothing in outfits, not in the base prompt.

## LoRA packs

A LoRA pack is a named LoRA chain saved in `lora-packs/`. Save and load them from the **Packs** menu on the
Generate page, or use one with `--lora-pack`.

```toml
name = "Ink style"
loras = ["my-lora:0.6", "!my-other-lora:0.4"]   # "!" = switched off
```

## Output

Images are PNGs in `output/`, or in the character's own folder. Each carries A1111-style generation info that
Civitai and most image browsers read (model and LoRA hashes included), plus the ComfyUI workflow, so you can
drag an image back into ComfyUI.

## Phone server (work in progress)

A phone app that drives this PC over the local network is in the works. Its server already handles
generating, the gallery, characters, LoRA packs and settings. Turn it on in **Settings › Phone** (the app's
queue is shared with the phone) or run `./run-headless.sh`. It uses HTTPS with a self-signed certificate
and one-time pairing codes. For the pairing QR code and network discovery, install `segno` and `zeroconf`
into `deps/` the same way as PySide6. The API is described at the top of `ensemble/server.py`.

## Using it as a library

```python
from ensemble.engine import Engine
from ensemble.settings import load_settings, populate, resolve_names
from ensemble.workflow import load_workflow

engine = Engine("~/ComfyUI")   # keep it alive: models stay loaded between runs
engine.start()
settings = resolve_names(load_settings().merged(steps=8), engine.list_models)
wf = populate(load_workflow(settings.workflow or "txt2img-api.json"), settings, "1girl, cat ears", seed=7)
engine.generate(wf).images[0].save("out.png")
```
