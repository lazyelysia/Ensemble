"""The phone server: an HTTPS + JSON API on the local network, on top of ``service``.

It runs on its own thread with its own asyncio loop (aiohttp, already in ComfyUI's venv) and
calls into the Qt-free core: ``Hub`` bundles the ``JobRunner``, ``Library`` and ``ImageIndex``
it serves, so the same server can run headless (``./run.sh --serve``, ``serve()``) or later
inside the GUI, sharing the window's engine.

Security:

- **TLS** with a self-signed certificate made on first run (``cryptography``). The phone pins
  its SHA-256 fingerprint, which the pairing QR code carries, so no CA is involved.
- **Pairing:** a one-time code (shown as text and as a QR code) is exchanged at ``POST pair``
  for a per-device bearer token. Only a hash of each token is stored; devices are listed and
  revocable. Codes expire and stop working after a few wrong tries.
- Everything except ``GET info`` and ``POST pair`` needs ``Authorization: Bearer <token>``.
- Image ids are checked by ``ImageIndex.image_path`` (no path from a client is trusted).

State (certificate, key, devices) lives in ``~/.config/anima-generator/server/``, never in the
project folder.

API v1 (read-only so far; see notes/plans/android-app.md):

    GET  /api/v1/info                     app, api version, PC name, engine state (no auth)
    POST /api/v1/pair                     {"code", "device"} -> {"token", "device_id"} (no auth)
    GET  /api/v1/config                   {"config": values set in the file, "effective": as the form shows them}
    GET  /api/v1/models/{folder}          diffusion_models | loras | vae | text_encoders | upscale_models
    GET  /api/v1/samplers, /schedulers
    GET  /api/v1/characters               [character]; GET characters/{id}; GET characters/{id}/cover
    GET  /api/v1/packs                    [pack]
    GET  /api/v1/images?offset=&limit=    full listing, newest first, + "cursor" (keep the first page's)
    GET  /api/v1/images?since=<cursor>    changes since (410 when the cursor has expired: list again)
    GET  /api/v1/images/{id}/thumb?w=     JPEG, short side w (64-1024, default 256)
    GET  /api/v1/images/{id}              the original file, metadata intact
    GET  /api/v1/trash                    [trash entry]; GET trash/{name}/thumb?w=
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import hmac
import io
import json
import logging
import os
import secrets
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import characters
from .characters import Character
from .lorapacks import Pack
from .service import (CACHE_DIR, IMAGE_SUFFIXES, CursorExpired, ImageIndex, JobRunner, Library)
from .settings import PROJECT_DIR, Settings, effective_settings, load_settings

API_VERSION = 1
DEFAULT_PORT = 8765
STATE_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "anima-generator" / "server"
THUMB_DIR = CACHE_DIR / "thumbs"
MODEL_FOLDERS = ("diffusion_models", "loras", "vae", "text_encoders", "upscale_models")
LIST_KEYS = {"diffusion_models": "models", "loras": "loras", "vae": "vaes", "text_encoders": "text_encoders",
             "upscale_models": "upscalers"}  # JobRunner.lists() keys
# Config values the phone sees (paths and the engine section stay on the PC).
CONFIG_FIELDS = ("pos_template", "neg_template", "diffusion_model", "checkpoint", "loras", "disabled_loras", "vae",
                 "text_encoder", "width", "height", "steps", "cfg", "sampler", "scheduler", "ref_steps", "ref_cfg",
                 "ref_sampler", "ref_scheduler", "denoise", "upscale_by", "upscale_model")
PAIR_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I/L
PAIR_TTL = 600         # seconds a pairing code stays valid
PAIR_TRIES = 5         # wrong codes before the current one is replaced
DEPS = PROJECT_DIR / "deps"  # optional extras (segno for the QR code), as gui.py loads PySide6


# ====================================================================== TLS
def ensure_certificate(folder: Path = STATE_DIR) -> Tuple[Path, Path, str]:
    """(cert, key, SHA-256 fingerprint of the cert) in ``folder``, made on first use: a
    self-signed EC P-256 certificate valid for 10 years."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    folder.mkdir(parents=True, exist_ok=True)
    cert_path, key_path = folder / "cert.pem", folder / "key.pem"
    if not (cert_path.is_file() and key_path.is_file()):
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "anima-generator")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(days=1))
                .not_valid_after(now + datetime.timedelta(days=3650))
                .add_extension(x509.SubjectAlternativeName([x509.DNSName("anima-generator")]), critical=False)
                .sign(key, hashes.SHA256()))
        _write_private(key_path, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                   serialization.NoEncryption()))
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    return cert_path, key_path, cert.fingerprint(hashes.SHA256()).hex()


def _write_private(path: Path, data: bytes) -> None:
    """Write ``data`` readable by the owner only (atomically)."""
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


# ====================================================================== devices and pairing
def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Devices:
    """Paired devices in ``devices.json``: id, name, a hash of its token, when it paired and was last seen."""

    def __init__(self, path: Path = STATE_DIR / "devices.json") -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._devices: List[dict] = self._read()
        self._last_write = 0.0

    def _read(self) -> List[dict]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return []
        return [d for d in data if isinstance(d, dict) and {"id", "name", "token_sha256"} <= d.keys()] \
            if isinstance(data, list) else []

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_private(self.path, json.dumps(self._devices, indent=1).encode())
        self._last_write = time.time()

    def list(self) -> List[dict]:
        with self._lock:
            return [{k: v for k, v in d.items() if k != "token_sha256"} for d in self._devices]

    def add(self, name: str) -> Tuple[str, str]:
        """Pair a device: (device id, token). The token is shown once; only its hash is kept."""
        token = secrets.token_urlsafe(32)
        did = secrets.token_hex(6)
        now = time.time()
        with self._lock:
            self._devices.append({"id": did, "name": name, "token_sha256": _hash_token(token),
                                  "paired": now, "last_seen": now})
            self._write()
        return did, token

    def verify(self, token: str) -> Optional[dict]:
        """The device this token belongs to (its last_seen updated), or None."""
        digest = _hash_token(token)
        with self._lock:
            found = None
            for d in self._devices:  # compare every one, in constant time each
                if hmac.compare_digest(d["token_sha256"], digest):
                    found = d
            if found is None:
                return None
            found["last_seen"] = time.time()
            if time.time() - self._last_write > 60:  # don't rewrite the file on every request
                self._write()
            return {k: v for k, v in found.items() if k != "token_sha256"}

    def revoke(self, device_id: str) -> bool:
        with self._lock:
            n = len(self._devices)
            self._devices = [d for d in self._devices if d["id"] != device_id]
            if len(self._devices) == n:
                return False
            self._write()
            return True


class Pairing:
    """The current one-time pairing code. A code works once, for ``PAIR_TTL`` seconds, and is
    replaced after ``PAIR_TRIES`` wrong guesses; ``on_new_code`` hears about each new code."""

    def __init__(self, on_new_code: Optional[Callable[[str], None]] = None) -> None:
        self.on_new_code = on_new_code
        self._lock = threading.Lock()
        self.code = ""
        self.expires = 0.0
        self._wrong = 0
        self.new_code()

    def new_code(self) -> str:
        with self._lock:
            raw = "".join(secrets.choice(PAIR_ALPHABET) for _ in range(8))
            self.code = f"{raw[:4]}-{raw[4:]}"
            self.expires = time.time() + PAIR_TTL
            self._wrong = 0
            code = self.code
        if self.on_new_code:
            self.on_new_code(code)
        return code

    def current(self) -> str:
        """The code, renewed first if it has expired."""
        if time.time() >= self.expires:
            return self.new_code()
        return self.code

    def redeem(self, code: str) -> bool:
        """True (and the code is used up) if ``code`` is the current, unexpired code."""
        given = "".join(ch for ch in str(code).upper() if ch.isalnum())
        with self._lock:
            valid = time.time() < self.expires and hmac.compare_digest(given, self.code.replace("-", ""))
            if not valid:
                self._wrong += 1
                renew = self._wrong >= PAIR_TRIES or time.time() >= self.expires
            else:
                renew = True
        if renew:
            self.new_code()
        return valid


# ====================================================================== the hub
class Hub:
    """What the server serves: the library, the image index and (when there is one) the job
    runner, plus the engine's state and name lists as its events report them."""

    def __init__(self, library: Library, index: ImageIndex, runner: Optional[JobRunner] = None) -> None:
        self.library = library
        self.index = index
        self.runner = runner
        self.engine_state = "none" if runner is None else "starting"
        self.engine_error = ""
        self.lists: Dict[str, List[str]] = {}
        if runner is not None:
            runner.events.subscribe(self._on_runner)
            index.attach(library.events, runner.events)
        else:
            index.attach(library.events)

    def _on_runner(self, ev: dict) -> None:
        t = ev["type"]
        if t == "ready":
            self.lists, self.engine_state = dict(ev["lists"]), "ready"
        elif t == "lists_refreshed" and ev["lists"]:
            self.lists = dict(ev["lists"])
        elif t == "start_failed":
            self.engine_state, self.engine_error = "failed", ev["message"]


# ====================================================================== JSON views
def _sha256_files(*paths: Optional[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(b"\0")
        if p is not None:
            try:
                h.update(p.read_bytes())
            except OSError:
                pass
    return h.hexdigest()


def character_rev(c: Character) -> str:
    """sha256 of character.toml and the cover file (whatever ``cover_path()`` resolves to)."""
    return _sha256_files(c.path, c.cover_path())


def _chain(loras, disabled) -> Tuple[list, list]:
    return [[n, w] for n, w in loras or []], [[i, n, w] for i, n, w in disabled or []]


def character_json(c: Character) -> dict:
    loras, disabled = _chain(c.loras, c.disabled_loras)
    outfits = []
    for o in c.outfits:
        ol, od = _chain(o.loras, o.disabled_loras)
        outfits.append({"id": o.id, "name": o.name, "prompt": o.prompt, "negative": o.negative,
                        "loras": ol, "disabled_loras": od})
    return {"id": c.id, "name": c.name, "description": c.description, "tags": list(c.tags), "prompt": c.prompt,
            "negative": c.negative, "loras": loras, "disabled_loras": disabled, "notes": c.notes,
            "outfits": outfits, "default_outfit": c.default_outfit if c.default() else None,
            "has_cover": c.cover_path() is not None, "rev": character_rev(c)}


def pack_json(p: Pack) -> dict:
    return {"id": p.id, "name": p.name, "description": p.description,
            "chain": [[n, w, on] for n, w, on in p.chain]}


def _jsonable(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return v


def settings_json(s: Settings) -> dict:
    return {k: _jsonable(getattr(s, k)) for k in CONFIG_FIELDS}


# ====================================================================== thumbnails
def make_thumb(path: Path, width: int, cache_key: str) -> bytes:
    """A JPEG of ``path`` with its short side ``width`` (never upscaled), cached by ``cache_key``."""
    from PIL import Image, ImageOps
    cached = THUMB_DIR / f"{cache_key}_{width}.jpg"
    try:
        return cached.read_bytes()
    except OSError:
        pass
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = width / min(w, h)
        if scale < 1:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
    data = buf.getvalue()
    try:
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_name(f".{cached.name}.{secrets.token_hex(4)}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, cached)
    except OSError:
        logging.warning("could not cache thumbnail %s", cached)
    return data


# ====================================================================== the app
def build_app(hub: Hub, devices: Devices, pairing: Pairing):
    from aiohttp import web

    open_paths = {"/api/v1/info", "/api/v1/pair"}

    def error(status: int, message: str):
        return web.json_response({"error": message}, status=status)

    @web.middleware
    async def guard(request, handler):
        try:
            if request.path not in open_paths:
                auth = request.headers.get("Authorization", "")
                device = devices.verify(auth[7:]) if auth.startswith("Bearer ") else None
                if device is None:
                    return error(401, "not paired (missing or revoked token)")
                request["device"] = device
            return await handler(request)
        except web.HTTPException as e:
            if e.status >= 400 and e.content_type != "application/json":
                return error(e.status, e.reason)
            raise
        except Exception:
            logging.exception("request %s %s failed", request.method, request.path)
            return error(500, "internal error (see the PC's log)")

    async def blocking(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def width_param(request) -> int:
        try:
            w = int(request.query.get("w", "256"))
        except ValueError:
            raise web.HTTPBadRequest(reason="w must be a whole number")
        return min(1024, max(64, w))

    def int_param(request, key: str, default: int, lo: int, hi: int) -> int:
        try:
            v = int(request.query.get(key, str(default)))
        except ValueError:
            raise web.HTTPBadRequest(reason=f"{key} must be a whole number")
        return min(hi, max(lo, v))

    # ------------------------------------------------------------------ connection
    async def info(request):
        return web.json_response({"app": "anima-generator", "api": API_VERSION, "name": socket.gethostname(),
                                  "engine": hub.engine_state, "engine_error": hub.engine_error or None})

    async def pair(request):
        try:
            body = await request.json()
        except ValueError:
            return error(400, "expected JSON")
        if not isinstance(body, dict):
            return error(400, "expected a JSON object")
        name = body.get("device")
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            return error(400, "device must be a name (up to 80 characters)")
        if not pairing.redeem(body.get("code", "")):
            return error(403, "wrong or expired pairing code")
        did, token = devices.add(name.strip())
        logging.info("paired a device: %s (%s)", name.strip(), did)
        return web.json_response({"token": token, "device_id": did, "api": API_VERSION})

    # ------------------------------------------------------------------ config and models
    async def config(request):
        def read():
            raw = hub.library.settings()
            return {"config": settings_json(raw), "effective": settings_json(effective_settings(raw))}
        return web.json_response(await blocking(read))

    def need_engine():
        if hub.engine_state != "ready":
            raise web.HTTPServiceUnavailable(reason=f"engine {hub.engine_state}"
                                             + (f": {hub.engine_error}" if hub.engine_error else ""))

    async def models(request):
        folder = request.match_info["folder"]
        if folder not in MODEL_FOLDERS:
            return error(404, f"no model folder {folder!r} (one of {', '.join(MODEL_FOLDERS)})")
        need_engine()
        return web.json_response(hub.lists.get(LIST_KEYS[folder], []))

    async def samplers(request):
        need_engine()
        return web.json_response(hub.lists.get("samplers", []))

    async def schedulers(request):
        need_engine()
        return web.json_response(hub.lists.get("schedulers", []))

    # ------------------------------------------------------------------ characters and packs
    def find_character(cid: str) -> Character:
        folder = hub.library.characters_dir()
        if characters.output_dir(folder, cid) is None:  # validates the id; needs character.toml
            raise web.HTTPNotFound(reason=f"no character {cid!r}")
        try:
            return characters.load(folder / cid / characters.FILE)
        except (OSError, ValueError) as e:
            raise web.HTTPInternalServerError(reason=f"character {cid!r} can't be read: {e}")

    async def list_characters(request):
        def read():
            found, errors = characters.load_all(hub.library.characters_dir())
            return {"characters": [character_json(c) for c in found], "errors": errors}
        return web.json_response(await blocking(read))

    async def get_character(request):
        c = await blocking(find_character, request.match_info["id"])
        return web.json_response(await blocking(character_json, c))

    async def get_cover(request):
        c = await blocking(find_character, request.match_info["id"])
        p = c.cover_path()
        if p is None:
            return error(404, f"{c.name} has no cover")
        return web.FileResponse(p, headers={"Cache-Control": "private, no-cache"})

    async def list_packs(request):
        from . import lorapacks
        def read():
            found, errors = lorapacks.load_all(hub.library.packs_dir())
            return {"packs": [pack_json(p) for p in found], "errors": errors}
        return web.json_response(await blocking(read))

    # ------------------------------------------------------------------ images
    async def list_images(request):
        limit = int_param(request, "limit", 500, 1, 2000)
        since = request.query.get("since")
        if since is not None:
            try:
                changes, cursor, more = await blocking(hub.index.changes, since, limit)
            except CursorExpired:
                return error(410, "cursor expired: list the images again (without since)")
            return web.json_response({"changes": changes, "cursor": cursor, "more": more})
        offset = int_param(request, "offset", 0, 0, 10 ** 9)

        def read():
            entries, cursor = hub.index.snapshot()  # later pages may shift; since=<first cursor> catches up
            return entries[offset:offset + limit], cursor, len(entries)
        page, cursor, total = await blocking(read)
        nxt = offset + len(page) if offset + len(page) < total else None
        return web.json_response({"images": page, "cursor": cursor, "total": total, "next_offset": nxt})

    def image_or_404(iid: str) -> Path:
        p = hub.index.image_path(iid)
        if p is None:
            raise web.HTTPNotFound(reason=f"no image {iid!r}")
        return p

    async def image_thumb(request):
        iid = request.match_info["id"]
        p = image_or_404(iid)
        w = width_param(request)
        entry = hub.index.get(iid)
        if entry is not None:
            key = entry["sha256"]
        else:  # not indexed yet (just made): key by name, size and time
            st = p.stat()
            key = hashlib.sha256(f"{p}\0{st.st_size}\0{st.st_mtime}".encode()).hexdigest()
        etag = f'"{key[:32]}-{w}"'
        if request.headers.get("If-None-Match") == etag:
            return web.Response(status=304, headers={"ETag": etag})
        data = await blocking(make_thumb, p, w, key)
        return web.Response(body=data, content_type="image/jpeg",
                            headers={"ETag": etag, "Cache-Control": "private, max-age=86400"})

    async def image_file(request):
        p = image_or_404(request.match_info["id"])
        return web.FileResponse(p, headers={"Cache-Control": "private, no-cache"})

    # ------------------------------------------------------------------ trash
    def trash_entries():
        out = []
        for e in hub.library.trash.entries():
            original = hub.index.image_id(e.original) if e.original else None
            out.append({"name": e.path.name, "original": original, "deleted": e.deleted, "size": e.size})
        return out

    async def list_trash(request):
        entries = await blocking(trash_entries)
        return web.json_response({"trash": entries, "total_size": sum(e["size"] for e in entries)})

    async def trash_thumb(request):
        name = request.match_info["name"]
        folder = hub.library.trash.folder
        if name != Path(name).name or name.startswith(".") or Path(name).suffix.lower() not in IMAGE_SUFFIXES:
            return error(404, f"no trashed image {name!r}")
        p = folder / name
        if not p.is_file():
            return error(404, f"no trashed image {name!r}")
        w = width_param(request)
        st = p.stat()
        key = hashlib.sha256(f"trash\0{name}\0{st.st_size}\0{st.st_mtime}".encode()).hexdigest()
        data = await blocking(make_thumb, p, w, key)
        return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    app = web.Application(middlewares=[guard], client_max_size=1 << 20)
    v = "/api/v1"
    app.router.add_get(f"{v}/info", info)
    app.router.add_post(f"{v}/pair", pair)
    app.router.add_get(f"{v}/config", config)
    app.router.add_get(f"{v}/models/{{folder}}", models)
    app.router.add_get(f"{v}/samplers", samplers)
    app.router.add_get(f"{v}/schedulers", schedulers)
    app.router.add_get(f"{v}/characters", list_characters)
    app.router.add_get(f"{v}/characters/{{id}}", get_character)
    app.router.add_get(f"{v}/characters/{{id}}/cover", get_cover)
    app.router.add_get(f"{v}/packs", list_packs)
    app.router.add_get(f"{v}/images", list_images)
    app.router.add_get(f"{v}/images/{{id:.+}}/thumb", image_thumb)  # before the catch-all below
    app.router.add_get(f"{v}/images/{{id:.+}}", image_file)
    app.router.add_get(f"{v}/trash", list_trash)
    app.router.add_get(f"{v}/trash/{{name}}/thumb", trash_thumb)
    return app


# ====================================================================== running it
def lan_address() -> str:
    """This PC's address on the local network (the interface the default route uses); no
    packet is sent. 127.0.0.1 if there is no network."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def pairing_link(host: str, port: int, code: str, fingerprint: str) -> str:
    """What the QR code holds: everything the phone needs to connect and pair."""
    return f"anima://pair?h={host}&p={port}&c={code.replace('-', '')}&f={fingerprint}"


def qr_text(data: str) -> Optional[str]:
    """``data`` as a QR code drawn with text, if ``segno`` is installed (else None)."""
    if str(DEPS) not in sys.path and DEPS.is_dir():
        sys.path.append(str(DEPS))
    try:
        import segno
    except ImportError:
        return None
    buf = io.StringIO()
    segno.make(data, error="m").terminal(out=buf, compact=True)
    return buf.getvalue()


class Server:
    """The aiohttp app on its own thread and event loop, listening with TLS on ``hosts``."""

    def __init__(self, hub: Hub, hosts: List[str], port: int = DEFAULT_PORT, state_dir: Path = STATE_DIR,
                 on_new_code: Optional[Callable[[str], None]] = None) -> None:
        self.hub = hub
        self.hosts = hosts
        self.port = port
        self.cert, self.key, self.fingerprint = ensure_certificate(state_dir)
        self.devices = Devices(state_dir / "devices.json")
        self.pairing = Pairing(on_new_code)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._runner = None
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()
        self._error: Optional[BaseException] = None

    def start(self) -> None:
        """Start listening; raises (e.g. OSError: port in use) if it can't."""
        self._thread = threading.Thread(target=self._run, name="phone-server", daemon=True)
        self._thread.start()
        self._started.wait()
        if self._error is not None:
            raise self._error

    def _run(self) -> None:
        import ssl
        from aiohttp import web
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(self.cert, self.key)
            self._runner = web.AppRunner(build_app(self.hub, self.devices, self.pairing), access_log=None)
            self._loop.run_until_complete(self._runner.setup())
            for host in self.hosts:
                site = web.TCPSite(self._runner, host, self.port, ssl_context=ctx)
                self._loop.run_until_complete(site.start())
        except BaseException as e:
            self._error = e
            self._started.set()
            return
        self._started.set()
        try:
            self._loop.run_forever()
        finally:
            self._loop.run_until_complete(self._runner.cleanup())
            self._loop.close()

    def stop(self) -> None:
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(10)


class ConfigSettings:
    """The config file's settings for headless use, re-read when the file changes (the last good
    values are kept while it doesn't parse)."""

    def __init__(self, config: Optional[str]) -> None:
        self.config = config
        self._stamp: Optional[Tuple[float, int]] = None
        self._settings = load_settings(config)
        self._remember()
        self._lock = threading.Lock()

    def _remember(self) -> None:
        src = self._settings.source
        try:
            st = Path(src).stat() if src else None
            self._stamp = (st.st_mtime, st.st_size) if st else None
        except OSError:
            self._stamp = None

    def __call__(self) -> Settings:
        with self._lock:
            src = self._settings.source
            if src:
                try:
                    st = Path(src).stat()
                    stamp = (st.st_mtime, st.st_size)
                except OSError:
                    stamp = None
                if stamp != self._stamp:
                    try:
                        self._settings = load_settings(src)
                    except (FileNotFoundError, ValueError) as e:
                        logging.warning("config not reloaded: %s", e)
                    self._remember()
            return self._settings


def serve(config: Optional[str], comfy_dir: Optional[str], port: int = DEFAULT_PORT, host: Optional[str] = None,
          verbose: bool = False, fast_disk: bool = False, state_dir: Path = STATE_DIR) -> int:
    """``./run.sh --serve``: start the engine and the phone server, show the pairing code, and run
    until Ctrl+C. The output folder, characters and trash are rescanned every 5 s, so images made
    by the CLI or the GUI meanwhile show up."""
    from .engine import Engine, find_comfy_dir
    from .service import default_out_dir

    settings = ConfigSettings(config)
    library = Library(Path(settings().source) if settings().source else PROJECT_DIR / "config.ini", settings,
                      lambda: default_out_dir(settings()))
    index = ImageIndex(library)
    runner = JobRunner(Engine(find_comfy_dir(comfy_dir, settings().comfy_dir), verbose=verbose,
                              fast_disk=fast_disk or bool(settings().fast_disk)))
    hub = Hub(library, index, runner)
    runner.events.subscribe(lambda ev: ev["type"] == "status" and logging.info("%s", ev["text"]))
    engine_thread = threading.Thread(target=runner.run, name="engine", daemon=True)
    engine_thread.start()

    lan = host or lan_address()
    hosts = [lan] if lan in ("0.0.0.0", "127.0.0.1") else [lan, "127.0.0.1"]  # loopback too: adb reverse
    shown: Dict[str, Any] = {}

    def show_code(code: str) -> None:
        srv = shown.get("server")
        if srv is None:
            return
        link = pairing_link(lan, port, code, srv.fingerprint)
        qr = qr_text(link)
        lines = ["", "Pair a phone: scan this code in the app, or enter it by hand", ""]
        if qr:
            lines.append(qr)
        lines += [f"  PC:          {lan}:{port}", f"  Pairing code: {code}  (valid {PAIR_TTL // 60} min, once)",
                  f"  Certificate:  {':'.join(srv.fingerprint[i:i + 2] for i in range(0, 16, 2))}…",
                  f"  Link:        {link}"]
        if not qr:
            lines.append("  (install segno into deps/ for a QR code here: <python> -m pip install --target deps segno)")
        if sys.stdin.isatty():
            lines.append("  Press Enter for a new pairing code.")
        print("\n".join(lines) + "\n", flush=True)

    try:
        server = Server(hub, hosts, port, state_dir, on_new_code=show_code)
        server.start()
    except OSError as e:
        print(f"error: can't listen on port {port}: {e}", file=sys.stderr)
        runner.stop()
        engine_thread.join(30)
        return 1
    except ImportError as e:
        print(f"error: {e} (the server needs aiohttp and cryptography in ComfyUI's venv)", file=sys.stderr)
        runner.stop()
        engine_thread.join(30)
        return 1
    shown["server"] = server
    logging.info("phone server on https://%s (state in %s)", ", ".join(f"{h}:{port}" for h in hosts), state_dir)
    n = len(server.devices.list())
    logging.info("%d paired device%s", n, "" if n == 1 else "s")
    show_code(server.pairing.current())
    threading.Thread(target=lambda: logging.info("image index: %d images", len(index.listing())),
                     name="index-scan", daemon=True).start()
    if sys.stdin.isatty():
        def read_enter() -> None:
            for _line in sys.stdin:
                server.pairing.new_code()
        threading.Thread(target=read_enter, name="stdin", daemon=True).start()
    try:
        while engine_thread.is_alive():  # ends if the engine fails to start
            engine_thread.join(5)
            try:
                index.scan()
            except Exception:
                logging.exception("rescanning the image folders failed")
    except KeyboardInterrupt:
        print()
    logging.info("shutting down")
    server.stop()
    runner.stop()
    engine_thread.join(60)
    return 0 if hub.engine_state != "failed" else 1

