"""Character chat through a local Ollama model: the client and the chat files.

No Qt and no dependency beyond the standard library (PIL only to store attached images), so
the GUI, the phone server and the CLI can all use it. ``chat_service.Chats`` is the only
writer of these files; this module doesn't lock across processes.

Files, beside the character's own (``characters.py``)::

    characters/<id>/chat/settings.toml                  the character's chat settings (ChatSettings)
    characters/<id>/chat/chats/<chat-id>/chat.json      transcript + summaries (Chat)
    characters/<id>/chat/chats/<chat-id>/memory.md      this chat's memory (Memory)
    characters/<id>/chat/chats/<chat-id>/memory.log.jsonl  every automatic memory change, for Undo
    characters/<id>/chat/chats/<chat-id>/images/        copies of the images attached to messages

Deleting a character leaves ``chat/`` in place (``characters.delete`` only removes an empty
folder), so its chats stay readable under the name kept in ``settings.toml``.

Every chat is isolated: its memory and summaries never reach another chat, even with the
same character. Ids (character, chat, image file) may come from the phone, so they're
validated as bare names before they touch a path.

Ollama gets ``options.num_gpu`` and ``options.num_ctx`` with every request: a value set in
``ollama run`` lasts only for that session, and a request with different values makes it
reload the model. The defaults (16 GPU layers, 8192 tokens, no thinking) were tested to run
beside the image model on an 8 GB card. ``prompt_eval_count`` in a reply is the size of the
whole context, even when Ollama reused its cache.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import http.client
import json
import logging
import os
import re
import secrets
import socket
import threading
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Union
from urllib.parse import urlsplit

from .characters import FILE as CHARACTER_FILE, toml_str
from .settings import Settings
from .trash import Entry as TrashEntry, Trash

CHAT_DIR = "chat"
SETTINGS_FILE = "settings.toml"
CHATS_DIR = "chats"
CHAT_FILE = "chat.json"
MEMORY_FILE = "memory.md"
MEMORY_LOG = "memory.log.jsonl"
IMAGES_DIR = "images"
FORMAT_VERSION = 1


# ------------------------------------------------------------------ config ([CHAT])
@dataclass(frozen=True)
class ChatConfig:
    """``[CHAT]`` in the config, with defaults for every key that isn't set."""
    url: str = "http://127.0.0.1:11434"
    default_model: str = ""
    user_name: str = "User"
    num_ctx: int = 8192
    num_gpu: int = 16
    keep_alive: str = "30m"
    summarise_at: float = 0.75     # fraction of num_ctx that starts a background summary
    summarise_hard: float = 0.90   # fraction where the next send waits for a summary
    keep_recent: int = 8           # messages always sent word for word
    memory_budget: float = 0.15    # fraction of num_ctx the memory may use
    image_size: int = 768          # long side of images sent to the model

    @classmethod
    def from_settings(cls, s: Settings) -> "ChatConfig":
        values = {f.name: getattr(s, f"chat_{f.name}") for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in values.items() if v not in (None, "")})


# ------------------------------------------------------------------ per-character settings
_PLACEHOLDER = re.compile(r"\{\{\s*(char|user)\s*\}\}", re.I)


def fill(text: str, char: str, user: str) -> str:
    """Replace ``{{char}}`` and ``{{user}}`` (any case, spaces allowed inside the braces)."""
    return _PLACEHOLDER.sub(lambda m: char if m.group(1).lower() == "char" else user, text or "")


@dataclass
class ChatSettings:
    """``characters/<id>/chat/settings.toml``. ``None`` and empty strings fall back to ``[CHAT]``."""
    name: str = ""                  # the character's name, kept so its chats stay labelled after a delete
    model: str = ""
    system_prompt: str = ""
    greeting: str = ""              # first assistant message of each new chat
    user_name: str = ""
    persona: str = ""               # another character's id: chat as them ({{user}} is their name)
    include_description: bool = True
    show_cover: bool = True
    auto_memory: bool = True
    num_ctx: Optional[int] = None
    num_gpu: Optional[int] = None
    num_predict: int = 512
    think: bool = False
    temperature: Optional[float] = None   # sampling: None sends nothing, so the Modelfile's defaults apply
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    presence_penalty: Optional[float] = None

    def resolved_model(self, cfg: ChatConfig) -> str:
        return self.model or cfg.default_model

    def resolved_user(self, cfg: ChatConfig) -> str:
        return self.user_name or cfg.user_name

    def options(self, cfg: ChatConfig, **extra: Any) -> Dict[str, Any]:
        """Ollama ``options`` for a reply. Summaries and memory requests pass ``extra`` but
        keep num_ctx/num_gpu, so Ollama never reloads the model between them."""
        opts: Dict[str, Any] = {"num_ctx": self.num_ctx or cfg.num_ctx, "num_gpu": cfg.num_gpu
                                if self.num_gpu is None else self.num_gpu, "num_predict": self.num_predict}
        for k in _SAMPLING:
            if getattr(self, k) is not None:
                opts[k] = getattr(self, k)
        opts.update(extra)
        return opts


_SAMPLING = ("temperature", "top_p", "top_k", "presence_penalty")
_SETTING_TYPES = {f.name: f.type for f in dataclasses.fields(ChatSettings)}


def _coerce(key: str, value: Any) -> Any:
    """A TOML value as ``ChatSettings.key`` expects it; ValueError if it can't be."""
    kind = _SETTING_TYPES[key]
    if "bool" in kind:
        if isinstance(value, bool):
            return value
        raise ValueError("expected true or false")
    if "int" in kind:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
            raise ValueError("expected a whole number")
        return int(value)
    if "float" in kind:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("expected a number")
        return float(value)
    if not isinstance(value, str):
        raise ValueError("expected a string")
    return value


def settings_from_dict(data: Dict[str, Any], where: str = "") -> ChatSettings:
    """Chat settings from a dict (TOML, or JSON from the phone, where null unsets an optional key).
    Unknown keys are ignored; a bad value raises ValueError naming the key."""
    values = {}
    for key, value in data.items():
        if key not in _SETTING_TYPES:
            continue
        if value is None and "Optional" in _SETTING_TYPES[key]:
            values[key] = None
            continue
        try:
            values[key] = _coerce(key, value)
        except ValueError as e:
            raise ValueError(f"{where}{key}: {e}") from None
    return ChatSettings(**values)


def load_settings(path: Path) -> ChatSettings:
    """Read a chat ``settings.toml``. Unknown keys are ignored; a bad value raises ValueError."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return settings_from_dict(data, f"{path}: ")


def format_settings(s: ChatSettings) -> str:
    defaults = ChatSettings()
    lines = []
    for f in dataclasses.fields(ChatSettings):
        v = getattr(s, f.name)
        if v is None or (v == getattr(defaults, f.name) and f.name not in ("model", "name")):
            continue
        if isinstance(v, bool):
            lines.append(f"{f.name} = {'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            lines.append(f"{f.name} = {v!r}")
        else:
            lines.append(f"{f.name} = {toml_str(v)}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Ollama client
class OllamaError(Exception):
    """A failed Ollama request. ``hint`` says what the user can do about it."""

    def __init__(self, message: str, hint: str = "", status: Optional[int] = None, oom: bool = False) -> None:
        super().__init__(message)
        self.hint = hint
        self.status = status
        self.oom = oom      # out of GPU memory (the model didn't fit when it loaded)


def _error(message: str, model: str = "", status: Optional[int] = None) -> OllamaError:
    low = message.lower()
    if model and ("not found" in low or status == 404):
        return OllamaError(f"Model {model} isn't in Ollama", f"ollama pull {model}", status)
    if "out of memory" in low or "cudamalloc" in low or "cuda error" in low:
        return OllamaError(message, "Lower GPU layers or context size", status, oom=True)
    return OllamaError(message, status=status)


@dataclass
class ChatResult:
    text: str = ""
    cancelled: bool = False
    done_reason: str = ""           # "stop", "length" (hit num_predict), ...
    model: str = ""
    prompt_eval_count: int = 0      # the whole context sent, cache or not
    eval_count: int = 0             # tokens generated
    prompt_eval_duration: float = 0.0   # seconds
    eval_duration: float = 0.0
    load_duration: float = 0.0
    total_duration: float = 0.0

    @classmethod
    def from_final(cls, final: dict, text: str) -> "ChatResult":
        sec = lambda k: (final.get(k) or 0) / 1e9  # noqa: E731
        return cls(text=text, done_reason=final.get("done_reason") or "", model=final.get("model") or "",
                   prompt_eval_count=final.get("prompt_eval_count") or 0, eval_count=final.get("eval_count") or 0,
                   prompt_eval_duration=sec("prompt_eval_duration"), eval_duration=sec("eval_duration"),
                   load_duration=sec("load_duration"), total_duration=sec("total_duration"))


class ChatStream:
    """One streamed ``/api/chat`` reply. Iterate it for text pieces; ``result`` is set when the
    iteration ends. ``cancel()`` may be called from any thread: it closes the connection, which
    makes Ollama stop generating at once, even while it is still loading or reading the prompt."""

    def __init__(self, client: "OllamaClient", body: dict) -> None:
        self._client, self._body = client, body
        self._conn: Optional[http.client.HTTPConnection] = None
        self._lock = threading.Lock()
        self._cancelled = False
        self.result: Optional[ChatResult] = None

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            conn = self._conn
        if conn is not None and conn.sock is not None:
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def __iter__(self) -> Iterator[str]:
        parts: List[str] = []
        retried = False
        while True:
            try:
                yield from self._attempt(parts)
                return
            except OllamaError as e:
                # out of GPU memory before any text: the model didn't fit when it loaded
                if parts or retried or self._cancelled or not self._client._make_room(e):
                    raise
                retried = True

    def _attempt(self, parts: List[str]) -> Iterator[str]:
        model = self._body.get("model", "")
        with self._lock:
            if self._cancelled:
                self.result = ChatResult(cancelled=True)
                return
            self._conn = self._client._connect(self._client.read_timeout)
        try:
            try:
                resp = self._client._send(self._conn, "POST", "/api/chat", self._body)
                if resp.status != 200:
                    raise self._client._http_error(resp, model)
                final: dict = {}
                for line in resp:
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise _error(str(chunk["error"]), model)
                    piece = (chunk.get("message") or {}).get("content") or ""
                    if piece:
                        parts.append(piece)
                        yield piece
                    if chunk.get("done"):
                        final = chunk
                        break
                    if self._cancelled:
                        break
            except (OSError, http.client.HTTPException, ValueError) as e:
                if not self._cancelled:
                    if isinstance(e, ValueError):
                        raise OllamaError(f"Bad reply from Ollama: {e}") from None
                    raise self._client._conn_error(e) from None
            if self._cancelled:
                self.result = ChatResult(text="".join(parts), cancelled=True, model=model)
            else:
                self.result = ChatResult.from_final(final, "".join(parts))
        finally:
            self._conn.close()


class OllamaClient:
    """Ollama's HTTP API: ``/api/version``, ``/api/tags``, ``/api/show``, ``/api/ps`` and ``/api/chat``
    (``/api/generate`` only to unload a model)."""

    def __init__(self, url: str = ChatConfig.url, timeout: float = 10.0, read_timeout: float = 600.0,
                 make_room: Optional[Callable[[], bool]] = None) -> None:
        parts = urlsplit(url if "://" in url else f"http://{url}")
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"not an Ollama URL: {url!r}")
        self.url = url
        self._https = parts.scheme == "https"
        self._host = parts.hostname
        self._port = parts.port or (443 if self._https else 80)
        self._base = parts.path.rstrip("/")
        self.timeout = timeout
        self.read_timeout = read_timeout   # a reply may wait on a model load or a long prompt
        # Called when a request fails because the model didn't fit in GPU memory (before any text came):
        # it frees some (unloads the image model) and returns True, and the request is sent once more.
        self.make_room = make_room

    @property
    def local(self) -> bool:
        """Ollama runs on this machine, so it shares the GPU with the image model."""
        return self._host in ("localhost", "::1") or self._host.startswith("127.")

    # -------------------------------------------------------------- plumbing
    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        return cls(self._host, self._port, timeout=timeout)

    def _send(self, conn: http.client.HTTPConnection, method: str, path: str,
              body: Optional[dict] = None) -> http.client.HTTPResponse:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        conn.request(method, self._base + path, body=data, headers=headers)
        return conn.getresponse()

    def _conn_error(self, e: Exception) -> OllamaError:
        if isinstance(e, (ConnectionRefusedError, socket.gaierror)):
            return OllamaError(f"Ollama isn't running at {self.url}", "Start it with: ollama serve")
        if isinstance(e, (TimeoutError, socket.timeout)):
            return OllamaError(f"Ollama at {self.url} didn't answer in time")
        return OllamaError(f"Can't reach Ollama at {self.url}: {e}")

    def _http_error(self, resp: http.client.HTTPResponse, model: str = "") -> OllamaError:
        raw = resp.read().decode("utf-8", "replace")
        try:
            message = str(json.loads(raw).get("error") or raw)
        except (ValueError, AttributeError):
            message = raw.strip() or f"HTTP {resp.status}"
        return _error(message, model, resp.status)

    def _make_room(self, e: OllamaError) -> bool:
        if not e.oom or self.make_room is None:
            return False
        try:
            return bool(self.make_room())
        except Exception:
            logging.exception("making room in GPU memory failed")
            return False

    def _json(self, method: str, path: str, body: Optional[dict] = None, model: str = "",
              timeout: Optional[float] = None) -> Any:
        try:
            return self._json_once(method, path, body, model, timeout)
        except OllamaError as e:
            if not self._make_room(e):
                raise
        return self._json_once(method, path, body, model, timeout)

    def _json_once(self, method: str, path: str, body: Optional[dict], model: str,
                   timeout: Optional[float]) -> Any:
        conn = self._connect(timeout or self.timeout)
        try:
            resp = self._send(conn, method, path, body)
            if resp.status != 200:
                raise self._http_error(resp, model)
            return json.loads(resp.read())
        except (OSError, http.client.HTTPException) as e:
            raise self._conn_error(e) from None
        except ValueError as e:
            raise OllamaError(f"Bad reply from Ollama: {e}") from None
        finally:
            conn.close()

    # -------------------------------------------------------------- API
    def version(self) -> str:
        return str(self._json("GET", "/api/version").get("version", ""))

    def tags(self) -> List[dict]:
        """The pulled models: ``name``, ``size`` (bytes), ``details`` (family, parameter_size, ...)."""
        return list(self._json("GET", "/api/tags").get("models") or [])

    def show(self, model: str) -> dict:
        """``capabilities`` (``vision``, ``thinking``, ...), ``model_info``, ``parameters``."""
        return self._json("POST", "/api/show", {"model": model}, model=model)

    def loaded(self) -> List[dict]:
        """The models in memory now: ``name``, ``size``, ``size_vram`` (bytes), ``expires_at``."""
        return list(self._json("GET", "/api/ps").get("models") or [])

    def unload(self, model: str) -> None:
        """Unload ``model`` now (``keep_alive`` 0). A request running on it finishes first."""
        self._json("POST", "/api/generate", {"model": model, "keep_alive": 0}, model=model,
                   timeout=self.read_timeout)

    @staticmethod
    def body(model: str, messages: List[dict], options: Optional[dict] = None, think: bool = False,
             keep_alive: Optional[str] = None, format: Optional[Union[str, dict]] = None,
             stream: bool = True) -> dict:
        b: Dict[str, Any] = {"model": model, "messages": messages, "stream": stream, "think": think,
                             "options": dict(options or {})}
        if keep_alive:
            b["keep_alive"] = keep_alive
        if format is not None:
            b["format"] = format
        return b

    def stream(self, model: str, messages: List[dict], **kw: Any) -> ChatStream:
        """A streamed reply (see ``body`` for the keywords). Nothing is sent until it's iterated."""
        return ChatStream(self, self.body(model, messages, stream=True, **kw))

    def chat(self, model: str, messages: List[dict], **kw: Any) -> ChatResult:
        """A whole reply at once: summaries, memory extraction (``format``: a JSON schema), captions."""
        body = self.body(model, messages, stream=False, **kw)

        def once() -> dict:
            final = self._json_once("POST", "/api/chat", body, model, self.read_timeout)
            if "error" in final:
                raise _error(str(final["error"]), model)
            return final
        try:
            final = once()
        except OllamaError as e:
            if not self._make_room(e):
                raise
            final = once()
        return ChatResult.from_final(final, (final.get("message") or {}).get("content") or "")


@dataclass
class ModelInfo:
    name: str
    size: int = 0
    caps: List[str] = field(default_factory=list)

    def text(self) -> str:
        parts = [self.name]
        if self.size:
            parts.append(f"{self.size / 1e9:.1f} GB")
        if self.caps:
            parts.append(", ".join(self.caps))
        return " · ".join(parts)


def fetch_models(url: str) -> List[ModelInfo]:
    """Ollama's pulled models, with their capabilities (one ``/api/show`` each)."""
    client = OllamaClient(url, timeout=3.0, read_timeout=15.0)
    out = []
    for t in client.tags():
        name = str(t.get("name") or t.get("model") or "")
        if not name:
            continue
        caps: List[str] = []
        try:
            caps = [c for c in client.show(name).get("capabilities") or [] if c != "completion"]
        except OllamaError:
            pass
        out.append(ModelInfo(name, int(t.get("size") or 0), caps))
    return sorted(out, key=lambda m: m.name)


def encode_image(path: Path) -> str:
    """An image file as the base64 string Ollama takes in a message's ``images``."""
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


# ------------------------------------------------------------------ chats
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


TITLE_LENGTH = 48


def title_from(text: str) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= TITLE_LENGTH else text[:TITLE_LENGTH - 1].rstrip() + "…"


@dataclass
class ImageRef:
    file: str                       # in the chat's images/ folder
    caption: str = ""               # sent instead of the pixels once the message is old
    source: str = ""                # where it was attached from (a gallery image), for the GUI
    w: int = 0                      # its stored size, so a chat can lay it out before it loads
    h: int = 0                      # (0: stored before sizes were kept)

    def to_json(self) -> dict:
        return {k: v for k, v in dataclasses.asdict(self).items() if v or k == "file"}


@dataclass
class Message:
    id: str
    role: str                       # "user" or "assistant"
    content: str
    ts: str = ""
    model: str = ""                 # assistant: the model that wrote it
    tokens: int = 0                 # assistant: eval_count
    images: List[ImageRef] = field(default_factory=list)

    def to_json(self) -> dict:
        d: Dict[str, Any] = {"id": self.id, "role": self.role, "content": self.content, "ts": self.ts}
        if self.model:
            d["model"] = self.model
        if self.tokens:
            d["tokens"] = self.tokens
        if self.images:
            d["images"] = [i.to_json() for i in self.images]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Message":
        return cls(id=str(d["id"]), role=str(d["role"]), content=str(d.get("content") or ""),
                   ts=str(d.get("ts") or ""), model=str(d.get("model") or ""), tokens=int(d.get("tokens") or 0),
                   images=[ImageRef(file=str(i["file"]), caption=str(i.get("caption") or ""),
                                    source=str(i.get("source") or ""), w=int(i.get("w") or 0),
                                    h=int(i.get("h") or 0)) for i in d.get("images") or []])


@dataclass
class Summary:
    """One chunk: a run of messages summarised once and never rewritten by the model."""
    from_id: str
    through: str
    text: str
    ts: str = ""
    tokens: int = 0
    stale: bool = False             # a message inside it was edited or deleted: rebuild before the next send
    parts: List["Summary"] = field(default_factory=list)   # a merged chunk keeps the two it was made from

    def to_json(self) -> dict:
        d: Dict[str, Any] = {"from": self.from_id, "through": self.through, "text": self.text, "ts": self.ts}
        if self.tokens:
            d["tokens"] = self.tokens
        if self.stale:
            d["stale"] = True
        if self.parts:
            d["parts"] = [p.to_json() for p in self.parts]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Summary":
        return cls(from_id=str(d["from"]), through=str(d["through"]), text=str(d.get("text") or ""),
                   ts=str(d.get("ts") or ""), tokens=int(d.get("tokens") or 0), stale=bool(d.get("stale")),
                   parts=[cls.from_json(p) for p in d.get("parts") or []])


@dataclass
class Chat:
    id: str
    title: str = ""
    created: str = ""
    updated: str = ""
    messages: List[Message] = field(default_factory=list)
    summaries: List[Summary] = field(default_factory=list)
    next_id: int = 1                # message ids are never reused, so logs and summaries can name them
    context: int = 0                # tokens in the last context sent + its reply (the context meter)
    calib: float = 1.0              # text tokens seen / estimated, from the last reply (chat_session)
    memory_through: str = ""         # the last message memory was updated from (by number: ids aren't reused)
    outfit: str = ""                # what the character wears in this chat: an outfit id, characters.NO_OUTFIT,
                                    # or "" (its default outfit); pictures of the scene draw it

    def add(self, role: str, content: str, **kw: Any) -> Message:
        if role not in ("user", "assistant"):
            raise ValueError(f"bad role {role!r}")
        msg = Message(id=f"m{self.next_id}", role=role, content=content, ts=now_iso(), **kw)
        self.next_id += 1
        self.messages.append(msg)
        if role == "user" and not self.title:
            self.title = title_from(content)
        return msg

    def find(self, msg_id: str) -> Optional[Message]:
        return next((m for m in self.messages if m.id == msg_id), None)

    def to_json(self) -> dict:
        return {"version": FORMAT_VERSION, "id": self.id, "title": self.title, "created": self.created,
                "updated": self.updated, "next_id": self.next_id,
                "context": {"tokens": self.context, "calib": round(self.calib, 4)},
                "memory": {"through": self.memory_through},
                **({"outfit": self.outfit} if self.outfit else {}),
                "messages": [m.to_json() for m in self.messages],
                "summaries": [s.to_json() for s in self.summaries]}

    @classmethod
    def from_json(cls, d: dict) -> "Chat":
        if not isinstance(d, dict) or int(d.get("version", 1)) > FORMAT_VERSION:
            raise ValueError("unknown chat format")
        messages = [Message.from_json(m) for m in d.get("messages") or []]
        used = [int(m.id[1:]) for m in messages if re.fullmatch(r"m\d+", m.id)]
        ctx = d.get("context") if isinstance(d.get("context"), dict) else {}
        return cls(id=str(d["id"]), title=str(d.get("title") or ""), created=str(d.get("created") or ""),
                   updated=str(d.get("updated") or ""), messages=messages,
                   summaries=[Summary.from_json(s) for s in d.get("summaries") or []],
                   context=int(ctx.get("tokens") or 0), calib=float(ctx.get("calib") or 1.0),
                   memory_through=str((d.get("memory") if isinstance(d.get("memory"), dict) else {}).get("through") or ""),
                   outfit=str(d.get("outfit") or ""),
                   next_id=max([int(d.get("next_id") or 1)] + [n + 1 for n in used]))


@dataclass
class ChatInfo:
    """A chat in a list: what the chat list shows, without the transcript."""
    id: str
    title: str
    created: str
    updated: str
    messages: int
    last: str                       # the last message, for the list's second line


# ------------------------------------------------------------------ memory
PINNED, REMEMBERED = "Pinned", "Remembered"


@dataclass
class Memory:
    """``memory.md``: Pinned lines are the user's and never changed by the model; Remembered
    lines are the model's (the user may edit them). One fact per line."""
    pinned: List[str] = field(default_factory=list)
    remembered: List[str] = field(default_factory=list)

    @classmethod
    def parse(cls, text: str) -> "Memory":
        mem, target = cls(), None
        for raw in text.splitlines():
            line = raw.strip()
            heading = re.fullmatch(r"#+\s*(.+?)\s*", line)
            if heading:
                name = heading.group(1).lower()
                target = mem.pinned if name == PINNED.lower() else mem.remembered if name == REMEMBERED.lower() else None
                continue
            line = re.sub(r"^[-*]\s+", "", line)
            if line and target is not None:
                target.append(line)
        return mem

    def format(self) -> str:
        one = lambda s: " ".join(s.split())  # noqa: E731
        out = [f"## {PINNED}"] + [f"- {one(s)}" for s in self.pinned if s.strip()]
        out += ["", f"## {REMEMBERED}"] + [f"- {one(s)}" for s in self.remembered if s.strip()]
        return "\n".join(out) + "\n"


# ------------------------------------------------------------------ the store
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}\.(jpg|jpeg|png|webp)", re.I)


class ChatNotFound(LookupError):
    pass


def valid_id(value: Any) -> bool:
    """A bare folder name: no path separators, no leading dot, nothing odd."""
    return isinstance(value, str) and _ID.fullmatch(value) is not None and ".." not in value


def new_chat_id(exists: Any = lambda cid: False) -> str:
    while True:
        cid = f"{time.strftime('%Y%m%d-%H%M')}-{secrets.token_hex(2)}"
        if not exists(cid):
            return cid


def _write_atomic(path: Path, data: Union[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    if isinstance(data, str):
        tmp.write_text(data, encoding="utf-8")
    else:
        tmp.write_bytes(data)
    os.replace(tmp, path)


class ChatStore:
    """Reads and writes the chat files of every character in ``characters_dir``."""

    def __init__(self, characters_dir: Path) -> None:
        self.folder = Path(characters_dir)
        self._lock = threading.RLock()

    # -------------------------------------------------------------- paths (validated)
    def _char(self, cid: str) -> Path:
        if not valid_id(cid):
            raise ChatNotFound(f"bad character id {cid!r}")
        return self.folder / cid

    def root(self, cid: str) -> Path:
        return self._char(cid) / CHAT_DIR

    def character_exists(self, cid: str) -> bool:
        return (self._char(cid) / CHARACTER_FILE).is_file()

    def chat_dir(self, cid: str, chat_id: str) -> Path:
        """An existing chat's folder; ChatNotFound otherwise."""
        if not valid_id(chat_id):
            raise ChatNotFound(f"bad chat id {chat_id!r}")
        d = self.root(cid) / CHATS_DIR / chat_id
        if not (d / CHAT_FILE).is_file():
            raise ChatNotFound(f"no chat {chat_id} for {cid}")
        return d

    def image_path(self, cid: str, chat_id: str, file: str) -> Path:
        if not isinstance(file, str) or not _FILE.fullmatch(file) or ".." in file:
            raise ChatNotFound(f"bad image name {file!r}")
        p = self.chat_dir(cid, chat_id) / IMAGES_DIR / file
        if not p.is_file():
            raise ChatNotFound(f"no image {file}")
        return p

    # -------------------------------------------------------------- characters
    def character_ids(self) -> List[str]:
        """Every character with a chat folder, deleted characters included."""
        if not self.folder.is_dir():
            return []
        return sorted(p.parent.name for p in self.folder.glob(f"*/{CHAT_DIR}")
                      if p.is_dir() and valid_id(p.parent.name))

    def settings(self, cid: str) -> ChatSettings:
        """The character's chat settings; defaults if it has none yet."""
        path = self.root(cid) / SETTINGS_FILE
        return load_settings(path) if path.is_file() else ChatSettings()

    def has_settings(self, cid: str) -> bool:
        return (self.root(cid) / SETTINGS_FILE).is_file()

    def save_settings(self, cid: str, s: ChatSettings) -> None:
        if not self.character_exists(cid):
            raise ChatNotFound(f"no character {cid}")
        with self._lock:
            _write_atomic(self.root(cid) / SETTINGS_FILE, format_settings(s))

    # -------------------------------------------------------------- chats
    def new_chat(self, cid: str, greeting: str = "", model: str = "") -> Chat:
        """Create a chat, starting with ``greeting`` (placeholders already filled) if given."""
        if not self.character_exists(cid):
            raise ChatNotFound(f"no character {cid}")
        with self._lock:
            chats = self.root(cid) / CHATS_DIR
            chat = Chat(id=new_chat_id(lambda c: (chats / c).exists()), created=now_iso())
            if greeting:
                chat.add("assistant", greeting, model=model)
            (chats / chat.id).mkdir(parents=True)
            self.save(cid, chat)
            return chat

    def load(self, cid: str, chat_id: str) -> Chat:
        path = self.chat_dir(cid, chat_id) / CHAT_FILE
        try:
            chat = Chat.from_json(json.loads(path.read_text(encoding="utf-8")))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{path}: {e}") from None
        chat.id = chat_id  # the folder decides, not the file
        return chat

    def save(self, cid: str, chat: Chat, touch: bool = True) -> str:
        """Write ``chat.json``; returns the new rev."""
        with self._lock:
            d = self.root(cid) / CHATS_DIR / chat.id
            if not valid_id(chat.id) or not d.is_dir():
                raise ChatNotFound(f"no chat {chat.id} for {cid}")
            if touch or not chat.updated:
                chat.updated = now_iso()
            data = json.dumps(chat.to_json(), ensure_ascii=False, indent=1).encode("utf-8")
            _write_atomic(d / CHAT_FILE, data)
            return hashlib.sha256(data).hexdigest()[:16]

    def rev(self, cid: str, chat_id: str) -> str:
        """A short hash of ``chat.json``, for If-Match from the phone."""
        return hashlib.sha256((self.chat_dir(cid, chat_id) / CHAT_FILE).read_bytes()).hexdigest()[:16]

    def rename(self, cid: str, chat_id: str, title: str) -> Chat:
        with self._lock:
            chat = self.load(cid, chat_id)
            chat.title = " ".join(title.split())
            self.save(cid, chat, touch=False)
            return chat

    def chats(self, cid: str) -> List[ChatInfo]:
        """The character's chats, most recently updated first. Unreadable ones are skipped."""
        folder = self.root(cid) / CHATS_DIR
        out = []
        for d in folder.iterdir() if folder.is_dir() else ():
            if not valid_id(d.name):
                continue
            try:
                chat = self.load(cid, d.name)
            except (OSError, ValueError, ChatNotFound):
                continue
            last = chat.messages[-1].content if chat.messages else ""
            out.append(ChatInfo(chat.id, chat.title, chat.created, chat.updated, len(chat.messages),
                                " ".join(last.split())[:120]))
        return sorted(out, key=lambda c: (c.updated, c.id), reverse=True)

    def trash_chat(self, cid: str, chat_id: str, trash: Trash) -> TrashEntry:
        """Move the chat's whole folder into ``trash`` (restore it with ``Trash.restore``). A chat
        whose ``chat.json`` is unreadable is still trashed, with no title."""
        with self._lock:
            d = self.chat_dir(cid, chat_id)
            try:
                chat = self.load(cid, chat_id)
                title, n = chat.title, len(chat.messages)
            except (OSError, ValueError):
                title, n = "", 0
            return trash.move_chat_in(d, cid, title, n)

    # -------------------------------------------------------------- memory
    def memory(self, cid: str, chat_id: str) -> Memory:
        path = self.chat_dir(cid, chat_id) / MEMORY_FILE
        return Memory.parse(path.read_text(encoding="utf-8")) if path.is_file() else Memory()

    def save_memory(self, cid: str, chat_id: str, mem: Memory) -> None:
        with self._lock:
            _write_atomic(self.chat_dir(cid, chat_id) / MEMORY_FILE, mem.format())

    def log_memory(self, cid: str, chat_id: str, entry: dict) -> None:
        """Append one applied (or undone, or rejected) batch of memory changes."""
        with self._lock:
            path = self.chat_dir(cid, chat_id) / MEMORY_LOG
            torn = False
            if path.is_file() and path.stat().st_size:
                with open(path, "rb") as f:
                    f.seek(-1, os.SEEK_END)
                    torn = f.read(1) != b"\n"
            with open(path, "a", encoding="utf-8") as f:
                if torn:                       # a crash mid-write: don't glue this entry onto it
                    f.write("\n")
                f.write(json.dumps({"ts": now_iso(), **entry}, ensure_ascii=False) + "\n")

    def memory_log(self, cid: str, chat_id: str) -> List[dict]:
        """The memory change log, oldest first. A torn last line (a crash mid-write) is skipped."""
        path = self.chat_dir(cid, chat_id) / MEMORY_LOG
        out = []
        for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                out.append(entry)
        return out

    # -------------------------------------------------------------- images
    def add_image(self, cid: str, chat_id: str, msg_id: str, src: Union[Path, bytes],
                  max_side: int = ChatConfig.image_size, source: str = "") -> ImageRef:
        """Store a JPEG copy of an image (a path or the file's bytes) for message ``msg_id``,
        at most ``max_side`` pixels on its long side. Returns the ref to put on the message."""
        import io

        from PIL import Image
        if not re.fullmatch(r"m\d+", msg_id or ""):
            raise ValueError(f"bad message id {msg_id!r}")
        with self._lock:
            folder = self.chat_dir(cid, chat_id) / IMAGES_DIR
            folder.mkdir(exist_ok=True)
            n = 1
            while (folder / f"{msg_id}-{n}.jpg").exists():
                n += 1
            dest = folder / f"{msg_id}-{n}.jpg"
            with Image.open(io.BytesIO(src) if isinstance(src, bytes) else src) as im:
                im = im.convert("RGB")
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                w, h = im.size
            _write_atomic(dest, buf.getvalue())
            return ImageRef(file=dest.name, source=str(source or ""), w=w, h=h)

    def remove_images(self, cid: str, chat_id: str, refs: List[ImageRef]) -> None:
        """Delete the stored copies of a deleted message's images (missing ones are skipped)."""
        with self._lock:
            for ref in refs:
                try:
                    self.image_path(cid, chat_id, ref.file).unlink()
                except (ChatNotFound, OSError):
                    pass
