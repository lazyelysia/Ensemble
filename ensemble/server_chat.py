"""The phone's chat API: routes under ``/api/v1`` on top of ``chat_service.Chats``, and the chat
events the server forwards over its WebSocket. ``server.build_app`` adds them when the hub has a
``Chats`` (the window's, or one of its own under ``--serve``). The PC runs the model; the phone
only sends and shows, so Ollama stays bound to this PC.

Routes (``{id}``: a character id, ``{chat}``: a chat id; both checked as untrusted):

====== =========================================== ==================================================
GET    ``chat``                                    Ollama: url, version (null if not running), error,
                                                   hint, default_model, user_name
GET    ``chat/models``                             pulled models: name, size, caps
GET    ``chats``                                   every character with a chat folder, deleted ones
                                                   included: id, name, character (still there), chats
GET    ``characters/{id}/chat``                    chat settings and their rev
PUT    ``characters/{id}/chat``                    the keys given replace those saved (If-Match: rev)
GET    ``characters/{id}/chats``                   its chats, newest first
POST   ``characters/{id}/chats``                   a new chat, opening on the greeting (201)
GET    ``characters/{id}/chats/{chat}``            the chat (ETag: its rev)
PATCH  ``characters/{id}/chats/{chat}``            ``{title}``
DELETE ``characters/{id}/chats/{chat}``            to the trash
POST   ``.../chats/{chat}/messages``               ``{text, images: [{image: gallery id} | {data:
                                                   base64}]}``: the message, then a reply (202)
PATCH  ``.../chats/{chat}/messages/{msg}``         ``{text, resend}``: edit; ``resend`` drops what came
                                                   after it and asks for a new reply
DELETE ``.../chats/{chat}/messages/{msg}``
POST   ``.../chats/{chat}/reply``                  ``{kind: reply | continue | regenerate}`` (202)
POST   ``.../chats/{chat}/summarise``              "Summarise now" (202)
DELETE ``.../chats/{chat}/requests``               stop the reply, drop what's queued for the chat
GET    ``.../chats/{chat}/images/{file}``          an attached image (``?w=``: a JPEG thumbnail)
DELETE ``.../chats/{chat}/images/{file}``          a picture of the scene, keeping its reply (400
                                                   for one the user attached)
PUT    ``.../chats/{chat}/outfit``                 ``{outfit: id | "none" | ""}``: what the character
                                                   wears in this chat ("": its default); the chat
POST   ``.../chats/{chat}/picture``                picture the scene at the last reply (202
                                                   ``{request_id}``; 503 without an image engine)
DELETE ``.../chats/{chat}/picture``                stop this chat's picture
GET    ``.../chats/{chat}/memory``                 pinned, remembered, auto_memory, tokens, budget,
                                                   history (newest first)
PUT    ``.../chats/{chat}/memory``                 ``{pinned, remembered}``
POST   ``.../chats/{chat}/memory/update``          (202)
POST   ``.../chats/{chat}/memory/undo/{n}``
====== =========================================== ==================================================

Writes to a chat take an optional ``If-Match: <rev>`` (412 with the chat as it is now when it
changed meanwhile). 409: the chat is busy (a reply is running on it, or one is already on its
way); the phone waits for ``chat_done`` and tries again. Model requests answer 202 with the
request; what happens next comes as events.

Events (``ChatEvents``; requests as ``request_json``): chat_state (busy, waiting) · chat_queued /
chat_started (request) · chat_dropped (ids) · chat_status (request, status) · chat_token (request,
text: tokens joined over about a tenth of a second, so a long reply doesn't flood a slow phone) ·
chat_error (request, message, hint) · chat_done (request, outcome, text, message: the reply) ·
chat_notice (cid, chat_id, notice) · chat_changed (cid, chat_id, rev) · memory_changed (cid,
chat_id) · chat_created (cid, chat_id) · chat_trashed (cid, chat_id) · chat_restored (chats: [{cid,
chat_id}]) · chat_settings_saved (cid, rev) · picture_queued / picture_started (cid, chat_id,
request_id) · picture_done (cid, chat_id, request_id, outcome, message, stage, attached). Hello
carries ``chat``: busy, waiting, requests.

A chat (GET) also has ``outfit`` (as stored), ``worn`` (the outfit id it resolves to, or null),
``outfits`` ([{id, name, usual}]: the character's) and ``pictures`` ([{request_id, stage}]: on
their way; stage scene, queued or drawing).

A message's ``images`` are [{file, caption, image: gallery id or null, w, h}]; w and h are the
stored picture's size, missing on pictures stored before sizes were kept.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import dataclasses
import hashlib
import math
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import characters
from . import chat_memory as CM
from .chat import (Chat, ChatInfo, ChatNotFound, ChatSettings, Memory, Message, OllamaClient, OllamaError,
                   fetch_models, format_settings, settings_from_dict, valid_id)
from .chat_service import CONDENSE, MEMORY, REBUILD, REGENERATE, REPLY, CONTINUE, SUMMARISE, ChatBusy, ChatRequest
from .chat_session import CHARS_PER_TOKEN, Usage, worn_outfit

TOKEN_FLUSH = 0.1             # seconds of tokens sent as one chat_token message
MAX_UPLOAD = 12 << 20         # bytes of one attached image, decoded
REPLY_KINDS = {"reply": REPLY, "continue": CONTINUE, "regenerate": REGENERATE}


def is_image(data: bytes) -> bool:
    """Whether Pillow can read ``data`` as an image (header check, no decode)."""
    import io

    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return False


# ====================================================================== JSON views
def settings_rev(s: ChatSettings) -> str:
    return hashlib.sha256(format_settings(s).encode()).hexdigest()[:16]


def settings_json(s: ChatSettings) -> dict:
    return dataclasses.asdict(s)


def info_json(i: ChatInfo) -> dict:
    return {"id": i.id, "title": i.title, "created": i.created, "updated": i.updated, "messages": i.messages,
            "last": i.last}


def request_json(r: ChatRequest, running: Optional[bool] = None) -> dict:
    d = {"id": r.id, "kind": r.kind, "cid": r.cid, "chat_id": r.chat_id, "background": r.background,
         "source": r.source}
    if running is not None:
        d["running"] = running
    return d


def usage_json(u: Usage) -> dict:
    return {"tokens": u.tokens, "num_ctx": u.num_ctx, "last": u.last, "soft": u.soft, "hard": u.hard,
            "memory_cut": u.memory_cut}


def message_json(m: Message, image_id: Callable[[str], Optional[str]]) -> dict:
    d = m.to_json()
    if m.images:   # where an image came from is a path on this PC: the phone gets its gallery id
        d["images"] = [{"file": i.file, "caption": i.caption, "image": image_id(i.source) if i.source else None,
                        **({"w": i.w, "h": i.h} if i.w and i.h else {})} for i in m.images]
    return d


def summary_json(s) -> dict:
    return {"from": s.from_id, "through": s.through, "text": s.text, "ts": s.ts, "stale": s.stale,
            "merged": bool(s.parts)}


def state_json(chats) -> dict:
    busy = waiting = 0
    reqs = []
    for r, running in chats.requests():
        reqs.append(request_json(r, running))
        busy |= running
        waiting += not running
    return {"busy": bool(busy), "waiting": waiting, "requests": reqs}


# ====================================================================== events
class ChatEvents:
    """``Chats`` events as WebSocket messages, through the server's ``Broadcaster`` (``send``, from
    any thread). Tokens are buffered per request and sent together; any other message about a
    request first sends the tokens still waiting, so the phone sees them in order."""

    def __init__(self, broadcaster, image_id: Callable[[str], Optional[str]]) -> None:
        self.b = broadcaster
        self.image_id = image_id
        self._lock = threading.Lock()
        self._tokens: Dict[str, List[Any]] = {}   # request id -> [request, [texts]]
        self._timer = False

    def _flush(self, only: Optional[str] = None) -> None:
        with self._lock:
            if only is None:
                pending, self._tokens = self._tokens, {}
                self._timer = False
            else:
                pending = {only: self._tokens.pop(only)} if only in self._tokens else {}
            for rid, (req, texts) in pending.items():   # under the lock: two flushes can't swap their order
                self.b.send({"type": "chat_token", "request": rid, "cid": req.cid, "chat_id": req.chat_id,
                             "text": "".join(texts)})

    def _schedule(self) -> None:
        loop = self.b.loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(lambda: loop.call_later(TOKEN_FLUSH, self._flush))
        except RuntimeError:   # loop closing
            pass

    def on(self, ev: dict) -> None:
        t = ev["type"]
        req: Optional[ChatRequest] = ev.get("request")
        if t == "chat_token":
            with self._lock:
                self._tokens.setdefault(req.id, [req, []])[1].append(ev["text"])
                start, self._timer = not self._timer, True
            if start:
                self._schedule()
            return
        if req is not None:
            self._flush(req.id)
        msg = self.translate(ev)
        if msg is not None:
            self.b.send(msg)

    def translate(self, ev: dict) -> Optional[dict]:
        t = ev["type"]
        req: Optional[ChatRequest] = ev.get("request")
        if t == "chat_state":
            return {"type": t, "busy": ev["busy"], "waiting": ev["waiting"]}
        if t in ("chat_queued", "chat_started"):
            return {"type": t, "request": request_json(req)}
        if t == "chat_dropped":
            return {"type": t, "ids": [r.id for r in ev["requests"]],
                    "requests": [request_json(r) for r in ev["requests"]]}
        if t == "chat_status":
            return {"type": t, "request": req.id, "cid": req.cid, "chat_id": req.chat_id, "status": ev["status"]}
        if t == "chat_error":
            return {"type": t, "request": request_json(req), "message": ev["message"], "hint": ev["hint"]}
        if t == "chat_done":
            msg = {"type": t, "request": request_json(req), "outcome": ev["outcome"], "text": ev["text"]}
            result = ev["result"]
            if isinstance(result, Message):
                msg["message"] = message_json(result, self.image_id)
            elif req.kind == SUMMARISE and isinstance(result, list):
                msg["summaries"] = len(result)
            elif req.kind == MEMORY and isinstance(result, int):
                msg["changes"] = result
            elif req.kind == REBUILD:
                msg["rebuilt"] = bool(result)
            elif req.kind == CONDENSE and isinstance(result, CM.Condensed):
                msg["condensed"] = {"before": result.before, "after": result.after, "problems": result.problems}
            return msg
        if t == "chat_notice":
            n = ev["notice"]
            return {"type": t, "cid": ev["cid"], "chat_id": ev["chat_id"],
                    "notice": {"kind": n.kind, "message": n.message, "text": n.text, "reasons": list(n.reasons),
                               "from": n.from_id, "through": n.through}}
        if t == "chat_changed":
            return {"type": t, "cid": ev["cid"], "chat_id": ev["chat_id"], "rev": ev["rev"]}
        if t in ("memory_changed", "chat_created", "chat_trashed"):
            return {"type": t, "cid": ev["cid"], "chat_id": ev["chat_id"]}
        if t == "chat_restored":
            return {"type": t, "chats": [{"cid": cid, "chat_id": chat_id} for _e, cid, chat_id in ev["restored"]]}
        if t == "chat_settings_saved":
            return {"type": t, "cid": ev["cid"], "rev": settings_rev(ev["settings"])}
        if t in ("picture_queued", "picture_started"):
            return {"type": t, "cid": ev["cid"], "chat_id": ev["chat_id"], "request_id": ev["request_id"]}
        if t == "picture_done":
            return {"type": t, "cid": ev["cid"], "chat_id": ev["chat_id"], "request_id": ev["request_id"],
                    "outcome": ev["outcome"], "message": ev["message"], "stage": ev["stage"],
                    "attached": ev["attached"]}
        return None


# ====================================================================== routes
def add_routes(app, hub, h) -> None:
    """Add the chat routes. ``h`` holds the server's helpers: error, blocking, body_json, source,
    if_match, width_param, make_thumb."""
    from aiohttp import web

    def chats():
        if hub.chats is None:
            raise web.HTTPServiceUnavailable(reason="this server has no chat")
        return hub.chats

    def ids(request, chat: bool = True):
        cid = request.match_info["id"]
        if not valid_id(cid):
            raise web.HTTPNotFound(reason=f"no character {cid!r}")
        if not chat:
            return cid, None
        chat_id = request.match_info["chat"]
        if not valid_id(chat_id):
            raise web.HTTPNotFound(reason=f"no chat {chat_id!r}")
        return cid, chat_id

    def image_id(source: str) -> Optional[str]:
        try:
            return hub.index.image_id(Path(source)) if source else None
        except (OSError, ValueError):
            return None

    async def call(fn, *args, **kw):
        """Run a Chats call off the loop, with its errors as HTTP errors."""
        try:
            return await h.blocking(lambda: fn(*args, **kw))
        except ChatBusy as e:
            raise web.HTTPConflict(reason=str(e) or "the chat is busy: a reply is running")
        except (ChatNotFound, LookupError) as e:
            raise web.HTTPNotFound(reason=str(e).strip("'\"") or "not found")
        except ValueError as e:
            raise web.HTTPBadRequest(reason=str(e))
        except OSError as e:
            raise web.HTTPInternalServerError(reason=f"couldn't write: {e.strerror or e}")

    def names(c, s: ChatSettings, cid: str) -> Dict[str, str]:
        """The character's and the user's names as the chat shows them (the persona's, if set)."""
        cfg = c.config()
        folder = Path(c.characters_dir())

        def name_of(x: str) -> str:
            try:
                p = folder / x / characters.FILE
                return characters.load(p).name if p.is_file() else ""
            except (OSError, ValueError):
                return ""
        persona = name_of(s.persona) if s.persona and s.persona != cid and valid_id(s.persona) else ""
        return {"char": name_of(cid) or s.name or cid, "user": persona or s.resolved_user(cfg),
                "persona": persona}

    def outfit_json(cid: str, outfit: str) -> dict:
        try:
            p = Path(chats().characters_dir()) / cid / characters.FILE
            char = characters.load(p) if p.is_file() else None
        except (OSError, ValueError):
            char = None
        worn = worn_outfit(char, outfit)
        return {"outfit": outfit, "worn": worn.id if worn else None,
                "outfits": [{"id": o.id, "name": o.name, "usual": o.id == char.default_outfit}
                            for o in (char.outfits if char else [])]}

    def chat_body(cid: str, chat_id: str) -> dict:
        c = chats()
        chat: Chat = c.load(cid, chat_id)
        s = c.settings(cid)
        body = {"cid": cid, "id": chat.id, "title": chat.title, "created": chat.created, "updated": chat.updated,
                "rev": c.rev(cid, chat_id), "model": s.resolved_model(c.config()),
                "names": names(c, s, cid),
                "messages": [message_json(m, image_id) for m in chat.messages],
                "summaries": [summary_json(x) for x in chat.summaries],
                "memory_through": chat.memory_through,
                **outfit_json(cid, chat.outfit),
                "pictures": [{"request_id": p.request_id, "stage": p.stage}
                             for p in (hub.pictures.pending(cid, chat_id) if hub.pictures is not None else [])],
                "usage": usage_json(c.usage(cid, chat_id)),
                "requests": [request_json(r, running) for r, running in c.requests() if r.key == (cid, chat_id)]}
        return body

    def chat_response(body: dict, status: int = 200):
        return web.json_response(body, status=status, headers={"ETag": f'"{body["rev"]}"'})

    async def check_rev(request, cid: str, chat_id: str) -> Optional[web.Response]:
        rev = h.if_match(request, required=False)
        if rev is None:
            return None
        body = await call(chat_body, cid, chat_id)
        if body["rev"] != rev:
            return web.json_response({"error": "changed on the PC meanwhile", "current": body}, status=412)
        return None

    # ------------------------------------------------------------------ Ollama
    async def status(request):
        c = chats()
        cfg = c.config()

        def read():
            try:
                return OllamaClient(cfg.url, timeout=3.0).version(), "", ""
            except OllamaError as e:
                return None, str(e), e.hint
        version, err, hint = await h.blocking(read)
        return web.json_response({"url": cfg.url, "version": version, "error": err or None, "hint": hint or None,
                                  "default_model": cfg.default_model, "user_name": cfg.user_name})

    async def models(request):
        c = chats()
        try:
            found = await h.blocking(fetch_models, c.config().url)
        except OllamaError as e:
            return h.error(503, str(e))
        return web.json_response([{"name": m.name, "size": m.size, "caps": m.caps} for m in found])

    # ------------------------------------------------------------------ characters' chats
    async def overview(request):
        c = chats()

        def read():
            folder = Path(c.characters_dir())
            out = []
            for cid in c.characters():
                s = c.settings(cid)
                there = (folder / cid / characters.FILE).is_file()
                out.append({"id": cid, "name": names(c, s, cid)["char"], "character": there,
                            "chats": [info_json(i) for i in c.chats(cid)]})
            return out
        return web.json_response({"characters": await call(read), **state_json(c)})

    async def get_settings(request):
        c = chats()
        cid, _ = ids(request, chat=False)
        s = await call(c.settings, cid)
        return web.json_response({"settings": settings_json(s), "rev": settings_rev(s)},
                                 headers={"ETag": f'"{settings_rev(s)}"'})

    async def put_settings(request):
        c = chats()
        cid, _ = ids(request, chat=False)
        data = await h.body_json(request)
        if not isinstance(data, dict):
            return h.error(400, "expected a JSON object of settings")
        rev = h.if_match(request, required=False)
        current = await call(c.settings, cid)
        if rev is not None and rev != settings_rev(current):
            return web.json_response({"error": "changed on the PC meanwhile",
                                      "current": {"settings": settings_json(current), "rev": settings_rev(current)}},
                                     status=412)
        try:
            s = settings_from_dict({**settings_json(current), **data})
        except ValueError as e:
            return h.error(400, str(e))
        if s.persona and not valid_id(s.persona):
            return h.error(400, f"persona: no character {s.persona!r}")
        if not s.name:   # the label a chat keeps if the character is deleted
            s.name = names(c, s, cid)["char"]
        await call(c.save_settings, cid, s, source=h.source(request))
        return web.json_response({"settings": settings_json(s), "rev": settings_rev(s)},
                                 headers={"ETag": f'"{settings_rev(s)}"'})

    async def list_chats(request):
        c = chats()
        cid, _ = ids(request, chat=False)
        return web.json_response({"chats": [info_json(i) for i in await call(c.chats, cid)]})

    async def new_chat(request):
        c = chats()
        cid, _ = ids(request, chat=False)
        if not (Path(c.characters_dir()) / cid / characters.FILE).is_file():
            return h.error(404, f"no character {cid!r}")
        chat = await call(c.new_chat, cid, source=h.source(request))
        return chat_response(await call(chat_body, cid, chat.id), 201)

    # ------------------------------------------------------------------ one chat
    async def get_chat(request):
        cid, chat_id = ids(request)
        return chat_response(await call(chat_body, cid, chat_id))

    async def patch_chat(request):
        c = chats()
        cid, chat_id = ids(request)
        data = await h.body_json(request)
        title = data.get("title") if isinstance(data, dict) else None
        if not isinstance(title, str) or not title.strip() or len(title) > 200:
            return h.error(400, "title must be text (up to 200 characters)")
        stale = await check_rev(request, cid, chat_id)
        if stale is not None:
            return stale
        await call(c.rename, cid, chat_id, title, source=h.source(request))
        return chat_response(await call(chat_body, cid, chat_id))

    async def delete_chat(request):
        c = chats()
        cid, chat_id = ids(request)
        stale = await check_rev(request, cid, chat_id)
        if stale is not None:
            return stale
        await call(c.cancel_chat, cid, chat_id)   # a running reply would hold it: stop it first
        entry = None
        for _ in range(20):   # the reply stops at once, but its request needs a moment to let go of the chat
            try:
                entry = await call(c.trash_chat, cid, chat_id, source=h.source(request))
                break
            except web.HTTPConflict:
                await asyncio.sleep(0.1)
        if entry is None:
            return h.error(409, "the chat is busy: try again in a moment")
        return web.json_response({"deleted": chat_id, "trash": entry.path.name})

    def images_from(data: Any) -> list:
        if data is None:
            return []
        if not isinstance(data, list) or len(data) > 8:
            raise web.HTTPBadRequest(reason="images must be a list (up to 8)")
        out = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("image"), str):
                path = hub.index.image_path(item["image"])
                if path is None:
                    raise web.HTTPBadRequest(reason=f"no image {item['image']!r}")
                out.append((path, str(path)))
            elif isinstance(item, dict) and isinstance(item.get("data"), str):
                if len(item["data"]) > MAX_UPLOAD * 4 // 3 + 4:
                    raise web.HTTPRequestEntityTooLarge(max_size=MAX_UPLOAD, actual_size=len(item["data"]) * 3 // 4)
                try:
                    data = base64.b64decode(item["data"], validate=True)
                except (binascii.Error, ValueError):
                    raise web.HTTPBadRequest(reason="image data must be base64")
                if not is_image(data):
                    raise web.HTTPBadRequest(reason="image data isn't an image (JPEG, PNG or WebP)")
                out.append(data)
            else:
                raise web.HTTPBadRequest(reason="each image is {image: <gallery id>} or {data: <base64>}")
        return out

    async def post_message(request):
        c = chats()
        cid, chat_id = ids(request)
        data = await h.body_json(request)
        if not isinstance(data, dict):
            return h.error(400, "expected {text, images}")
        text = data.get("text") or ""
        if not isinstance(text, str) or len(text) > 100_000:
            return h.error(400, "text must be text")
        images = images_from(data.get("images"))
        if not text.strip() and not images:
            return h.error(400, "empty message")
        await call(c.load, cid, chat_id)   # 404 for a chat that isn't there, before anything is queued
        req = await call(c.send, cid, chat_id, text, images, source=h.source(request))
        return web.json_response({"request": request_json(req), "rev": await call(c.rev, cid, chat_id)}, status=202)

    async def patch_message(request):
        c = chats()
        cid, chat_id = ids(request)
        mid = request.match_info["msg"]
        data = await h.body_json(request)
        text = data.get("text") if isinstance(data, dict) else None
        resend = bool(data.get("resend")) if isinstance(data, dict) else False
        if text is not None and (not isinstance(text, str) or len(text) > 100_000):
            return h.error(400, "text must be text")
        stale = await check_rev(request, cid, chat_id)
        if stale is not None:
            return stale
        chat = await call(c.load, cid, chat_id)
        m = chat.find(mid)
        if m is None:
            return h.error(404, f"no message {mid!r}")
        if resend and m.role != "user":
            return h.error(400, "only your own messages can be resent")
        src = h.source(request)
        if text is not None and text != m.content:
            await call(c.edit, cid, chat_id, mid, text, source=src)
        req = None
        if resend:
            await call(c.truncate_after, cid, chat_id, mid, source=src)
            req = request_json(await call(c.reply, cid, chat_id, source=src))
        body = await call(chat_body, cid, chat_id)
        return chat_response({**body, "request": req}, 202 if req else 200)

    async def delete_message(request):
        c = chats()
        cid, chat_id = ids(request)
        mid = request.match_info["msg"]
        stale = await check_rev(request, cid, chat_id)
        if stale is not None:
            return stale
        chat = await call(c.load, cid, chat_id)
        if chat.find(mid) is None:
            return h.error(404, f"no message {mid!r}")
        await call(c.delete_message, cid, chat_id, mid, source=h.source(request))
        return chat_response(await call(chat_body, cid, chat_id))

    async def delete_picture(request):
        c = chats()
        cid, chat_id = ids(request)
        stale = await check_rev(request, cid, chat_id)
        if stale is not None:
            return stale
        await call(c.remove_picture, cid, chat_id, request.match_info["file"], source=h.source(request))
        return chat_response(await call(chat_body, cid, chat_id))

    async def post_reply(request):
        c = chats()
        cid, chat_id = ids(request)
        data = await h.body_json(request) if request.can_read_body else {}
        kind = (data or {}).get("kind", "reply") if isinstance(data, dict) else None
        if kind not in REPLY_KINDS:
            return h.error(400, "kind must be reply, continue or regenerate")
        fn = {REPLY: c.reply, CONTINUE: c.continue_reply, REGENERATE: c.regenerate}[REPLY_KINDS[kind]]
        req = await call(fn, cid, chat_id, source=h.source(request))
        return web.json_response({"request": request_json(req)}, status=202)

    async def put_outfit(request):
        c = chats()
        cid, chat_id = ids(request)
        data = await h.body_json(request)
        outfit = data.get("outfit") if isinstance(data, dict) else None
        if outfit is None:
            outfit = ""
        if not isinstance(outfit, str) or (outfit not in ("", characters.NO_OUTFIT) and not valid_id(outfit)):
            return h.error(400, 'outfit must be an outfit id, "none" or ""')
        stale = await check_rev(request, cid, chat_id)
        if stale is not None:
            return stale
        await call(c.set_outfit, cid, chat_id, outfit, source=h.source(request))
        return chat_response(await call(chat_body, cid, chat_id))

    def pictures():
        if hub.pictures is None:
            raise web.HTTPServiceUnavailable(reason="this server has no image engine for pictures")
        return hub.pictures

    async def post_picture(request):
        p = pictures()
        cid, chat_id = ids(request)
        await call(chats().load, cid, chat_id)   # 404 for a chat that isn't there
        try:
            req = await h.blocking(lambda: p.request(cid, chat_id, source=h.source(request)))
        except ChatBusy as e:
            return h.error(409, str(e))
        except ValueError as e:
            return h.error(503, str(e))
        return web.json_response({"request_id": req.id}, status=202)

    async def cancel_picture(request):
        p = pictures()
        cid, chat_id = ids(request)
        await h.blocking(lambda: p.cancel(cid, chat_id))
        return web.json_response({"cancelled": True})

    async def post_summarise(request):
        c = chats()
        cid, chat_id = ids(request)
        req = await call(c.summarise, cid, chat_id, source=h.source(request))
        return web.json_response({"request": request_json(req)}, status=202)

    async def cancel(request):
        c = chats()
        cid, chat_id = ids(request)
        await call(c.cancel_chat, cid, chat_id)
        return web.json_response({"cancelled": True})

    async def chat_image(request):
        c = chats()
        cid, chat_id = ids(request)
        name = request.match_info["file"]
        try:
            path = await h.blocking(c.store().image_path, cid, chat_id, name)
        except (LookupError, ValueError):
            return h.error(404, f"no image {name!r}")
        if not path.is_file():
            return h.error(404, f"no image {name!r}")
        if "w" not in request.query:
            return web.FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})
        w = h.width_param(request)
        st = path.stat()
        key = hashlib.sha256(f"chat\0{cid}\0{chat_id}\0{name}\0{st.st_size}\0{st.st_mtime}".encode()).hexdigest()
        data = await h.blocking(h.make_thumb, path, w, key)
        return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    # ------------------------------------------------------------------ memory
    def memory_body(cid: str, chat_id: str) -> dict:
        c = chats()
        mem: Memory = c.memory(cid, chat_id)
        chat = c.load(cid, chat_id)
        s, cfg = c.settings(cid), c.config()
        lines = [x for x in mem.pinned + mem.remembered if x.strip()]
        tokens = math.ceil(sum(len(x) + 3 for x in lines) / CHARS_PER_TOKEN * chat.calib) if lines else 0
        return {"pinned": mem.pinned, "remembered": mem.remembered, "auto_memory": s.auto_memory,
                "tokens": tokens, "budget": int(cfg.memory_budget * (s.num_ctx or cfg.num_ctx)),
                "history": [{"n": x.n, "entry": x.entry, "undone": x.undone, "can_undo": x.can_undo,
                             "reason": x.reason} for x in c.memory_history(cid, chat_id)]}

    async def get_memory(request):
        cid, chat_id = ids(request)
        return web.json_response(await call(memory_body, cid, chat_id))

    async def put_memory(request):
        c = chats()
        cid, chat_id = ids(request)
        data = await h.body_json(request)
        lists = [data.get(k) if isinstance(data, dict) else None for k in ("pinned", "remembered")]
        if not all(isinstance(x, list) and all(isinstance(y, str) for y in x) for x in lists):
            return h.error(400, "expected {pinned: [text], remembered: [text]}")
        await call(c.set_memory, cid, chat_id, lists[0], lists[1], source=h.source(request))
        return web.json_response(await call(memory_body, cid, chat_id))

    async def update_memory(request):
        c = chats()
        cid, chat_id = ids(request)
        req = await call(c.update_memory, cid, chat_id, source=h.source(request))
        return web.json_response({"request": request_json(req)}, status=202)

    async def undo_memory(request):
        c = chats()
        cid, chat_id = ids(request)
        try:
            n = int(request.match_info["n"])
        except ValueError:
            return h.error(404, "no such change")
        await call(c.undo_memory, cid, chat_id, n, source=h.source(request))
        return web.json_response(await call(memory_body, cid, chat_id))

    v = "/api/v1"
    one = f"{v}/characters/{{id}}/chats/{{chat}}"
    r = app.router
    r.add_get(f"{v}/chat", status)
    r.add_get(f"{v}/chat/models", models)
    r.add_get(f"{v}/chats", overview)
    r.add_get(f"{v}/characters/{{id}}/chat", get_settings)
    r.add_put(f"{v}/characters/{{id}}/chat", put_settings)
    r.add_get(f"{v}/characters/{{id}}/chats", list_chats)
    r.add_post(f"{v}/characters/{{id}}/chats", new_chat)
    r.add_get(one, get_chat)
    r.add_patch(one, patch_chat)
    r.add_delete(one, delete_chat)
    r.add_post(f"{one}/messages", post_message)
    r.add_patch(f"{one}/messages/{{msg}}", patch_message)
    r.add_delete(f"{one}/messages/{{msg}}", delete_message)
    r.add_post(f"{one}/reply", post_reply)
    r.add_post(f"{one}/summarise", post_summarise)
    r.add_delete(f"{one}/requests", cancel)
    r.add_get(f"{one}/images/{{file}}", chat_image)
    r.add_delete(f"{one}/images/{{file}}", delete_picture)
    r.add_put(f"{one}/outfit", put_outfit)
    r.add_post(f"{one}/picture", post_picture)
    r.add_delete(f"{one}/picture", cancel_picture)
    r.add_get(f"{one}/memory", get_memory)
    r.add_put(f"{one}/memory", put_memory)
    r.add_post(f"{one}/memory/update", update_memory)
    r.add_post(f"{one}/memory/undo/{{n}}", undo_memory)
