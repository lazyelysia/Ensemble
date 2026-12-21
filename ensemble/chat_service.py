"""Character chat as a service: the only writer of chat files, with one worker thread for the model.

``Chats`` sits between the GUI (and later the phone server) and ``chat_session.ChatSession``, the
way ``service.Library`` sits in front of characters and the trash. Qt-free; everything it does is
announced through ``Events``.

**Two kinds of call.**

- *Model requests* (a reply, continue, regenerate, summarise, rebuild a chunk, update memory,
  condense, describe the scene for a picture) are queued and run one at a time on the worker thread: Ollama serves one request at a
  time on this hardware anyway. A user's request goes ahead of background ones (the summary after
  a reply, the memory update when a chat goes idle). Their progress comes as events.
- *Quick changes* (add a message, edit, delete, rename, memory edits, undo, trash, put a picture
  on a reply, change the character's outfit) run at once on
  the caller's thread. While the worker is running a request **on that chat** they raise
  ``ChatBusy`` instead of waiting: a reply can take a minute, and the window mustn't freeze.

Each chat has a lock; the worker holds it for a whole request, a quick change for its few writes.
Sessions (the loaded chats) are kept for the last few chats used and only touched under their
chat's lock.

**Sending while the chat is busy.** If the worker is running a background request on the chat
(typically the summary that follows a reply above ``summarise_at``), the new message travels with
its reply request and is added when that request starts; the request is in ``chat_queued`` so the
window can show it as waiting. Otherwise the message is added at once and only the reply waits.
A chat has at most one reply (reply, continue, regenerate) queued or running: another raises
``ChatBusy``.

**Cancel.** A reply stops at once (the connection is closed; the text so far is kept). A queued
request is dropped. A running summary, memory update or condense isn't streamed and finishes (they
take seconds); a cancel during the summary a reply waits for still stops the reply.

**Memory triggers** (step 3 built after-summary and on-demand): when a chat has had no activity for
``idle_seconds``, or is closed or switched away from (``close``), a background memory update is
queued if the character has ``auto_memory`` on and there are messages memory hasn't seen.

Events (each a dict with ``type``; delivered on the thread that caused them, so listeners must be
quick and hand off to their own thread or loop):

- ``chat_state`` (busy, waiting);
- ``chat_queued`` (request), ``chat_started`` (request), ``chat_dropped`` (requests: removed before
  they started);
- ``chat_status`` (request, status: a ``chat_session`` status such as ``generating``);
- ``chat_token`` (request, text);
- ``chat_error`` (request, message, hint);
- ``chat_done`` (request, outcome: done / cancelled / failed, text, result: the reply ``Message``
  or None, the summaries added, the memory changes applied, whether a rebuild worked, the
  ``Condensed`` proposal, or a scene's ``chat_session.Scene``);
- ``chat_notice`` (cid, chat_id, notice: a ``chat_session.Notice``);
- ``chat_changed`` (cid, chat_id, rev, source): ``chat.json`` changed (messages, title, summaries);
- ``memory_changed`` (cid, chat_id, source): ``memory.md`` or its log changed;
- ``chat_created`` (cid, chat_id, source), ``chat_trashed`` (cid, chat_id, entry, source),
  ``chat_restored`` (restored: [(trash Entry, cid, chat_id)], source);
- ``chat_settings_saved`` (cid, settings, source);
- ``chat_models_unloaded`` (ok, models: the names unloaded, message): after ``unload_models``.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

from . import chat_memory as CM
from .chat import (Chat, ChatConfig, ChatInfo, ChatNotFound, ChatSettings, ChatStore, Memory, Message,
                   OllamaClient, OllamaError, valid_id)
from .chat_session import ChatSession, ImageSource, Usage, num
from .service import Events
from .trash import CHAT, Entry, Trash

REPLY, CONTINUE, REGENERATE = "reply", "continue", "regenerate"
SUMMARISE, REBUILD, MEMORY, CONDENSE = "summarise", "rebuild", "memory", "condense"
SCENE = "scene"               # what a picture of the last reply would show (chat_pictures draws it)
REPLY_KINDS = (REPLY, CONTINUE, REGENERATE)
IDLE_SECONDS = 180.0          # a chat this long without activity gets its memory updated
SESSIONS = 8                  # loaded chats kept

Key = Tuple[str, str]


class ChatBusy(Exception):
    """The worker is running a request on this chat, or a reply is already on its way."""


@dataclass(eq=False)
class ChatRequest:
    """One queued model request. ``text``/``images``: a reply's new user message, when it had to
    wait for the chat (see the module doc)."""
    kind: str
    cid: str
    chat_id: str
    background: bool = False
    text: str = ""
    images: Tuple[ImageSource, ...] = ()
    index: int = -1             # REBUILD: which chunk
    force: bool = False         # SUMMARISE: "Summarise now" (everything but keep_recent)
    source: str = "desktop"
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    cancelled: bool = False

    @property
    def key(self) -> Key:
        return (self.cid, self.chat_id)


class Chats:
    """Every chat of every character. ``characters_dir`` and ``config`` are read at each use, so
    a changed folder or ``[CHAT]`` section applies from the next call. Model requests start the
    worker thread on first use; ``stop()`` ends it."""

    def __init__(self, characters_dir: Callable[[], Path], config: Callable[[], ChatConfig], trash: Trash,
                 idle_seconds: float = IDLE_SECONDS) -> None:
        self.characters_dir, self.config, self.trash = characters_dir, config, trash
        self.idle_seconds = idle_seconds
        self.events = Events()
        # Queue changes are announced while this lock is held, so they reach listeners in order.
        self._cond = threading.Condition(threading.RLock())
        self._pending: Deque[ChatRequest] = collections.deque()
        self._current: Optional[ChatRequest] = None
        self._current_session: Optional[ChatSession] = None
        self._running: Optional[Key] = None          # the chat whose lock the worker holds
        self._locks: Dict[Key, threading.Lock] = {}
        self._sessions: "collections.OrderedDict[Key, ChatSession]" = collections.OrderedDict()
        self._idle: Dict[Key, float] = {}            # chat -> when it counts as idle (monotonic)
        self._store: Optional[ChatStore] = None
        self._clients: Dict[str, OllamaClient] = {}
        self._thread: Optional[threading.Thread] = None
        self._stopping = False
        # Frees GPU memory when the chat model doesn't fit (the window and the phone server set it to
        # JobRunner.make_room, which unloads the image model); True if it freed some. Used only when
        # Ollama runs on this machine.
        self.make_room: Optional[Callable[[], bool]] = None

    @classmethod
    def for_library(cls, library: Any, **kw: Any) -> "Chats":
        """Chats over a ``service.Library``'s characters folder, config and trash."""
        return cls(library.characters_dir, lambda: ChatConfig.from_settings(library.settings()), library.trash, **kw)

    # ---------------------------------------------------------------- plumbing
    def store(self) -> ChatStore:
        folder = Path(self.characters_dir())
        with self._cond:
            if self._store is None or self._store.folder != folder:
                self._store = ChatStore(folder)
                self._sessions.clear()
            return self._store

    def client(self) -> OllamaClient:
        url = self.config().url
        with self._cond:
            if url not in self._clients:
                client = OllamaClient(url)
                if client.local:
                    client.make_room = lambda: self.make_room is not None and self.make_room()
                self._clients[url] = client
            return self._clients[url]

    def _lock_for(self, key: Key) -> threading.Lock:
        with self._cond:
            return self._locks.setdefault(key, threading.Lock())

    def _session(self, key: Key) -> ChatSession:
        """The loaded chat (call with its lock held). Store, client and config are refreshed."""
        store, client, cfg = self.store(), self.client(), self.config()
        with self._cond:
            sess = self._sessions.pop(key, None)
        if sess is None or sess.store is not store:
            sess = ChatSession(store, client, cfg, *key)
        sess.client, sess.cfg = client, cfg
        with self._cond:
            self._sessions[key] = sess
            while len(self._sessions) > SESSIONS:
                self._sessions.popitem(last=False)
        return sess

    def _forget(self, key: Key) -> None:
        with self._cond:
            self._sessions.pop(key, None)
            self._idle.pop(key, None)

    @staticmethod
    def _key(cid: str, chat_id: str) -> Key:
        if not valid_id(cid) or not valid_id(chat_id):
            raise ChatNotFound(f"bad chat {cid!r}/{chat_id!r}")
        return (cid, chat_id)

    @contextlib.contextmanager
    def _use(self, cid: str, chat_id: str) -> Iterator[ChatSession]:
        """A quick change: the chat's session under its lock; ChatBusy if the worker has it."""
        key = self._key(cid, chat_id)
        lock = self._lock_for(key)
        while True:
            with self._cond:
                if self._running == key:
                    raise ChatBusy("The chat is busy with a model request")
            if lock.acquire(timeout=0.05):  # held by another quick change, or the worker just took it
                break
        try:
            yield self._session(key)
        finally:
            lock.release()

    def _sig(self, key: Key) -> Tuple[str, str]:
        """(chat rev, memory fingerprint), to tell what an operation changed."""
        store = self.store()
        try:
            d = store.chat_dir(*key)
        except ChatNotFound:
            return "", ""
        h = hashlib.sha256()
        for name in ("memory.md", "memory.log.jsonl"):
            p = d / name
            h.update(p.read_bytes() if p.is_file() else b"-")
        try:
            rev = store.rev(*key)
        except OSError:
            rev = ""
        return rev, h.hexdigest()[:16]

    def _announce(self, key: Key, before: Tuple[str, str], source: str) -> None:
        rev, mem = self._sig(key)
        if rev != before[0]:
            self.events.emit("chat_changed", cid=key[0], chat_id=key[1], rev=rev, source=source)
        if mem != before[1]:
            self.events.emit("memory_changed", cid=key[0], chat_id=key[1], source=source)

    def _quick(self, cid: str, chat_id: str, fn: Callable[[ChatSession], Any], source: str,
               touch: bool = True) -> Any:
        with self._use(cid, chat_id) as sess:
            before = self._sig((cid, chat_id))
            try:
                return fn(sess)
            finally:
                self._notices(sess)
                self._announce((cid, chat_id), before, source)
                if touch:
                    self._touch((cid, chat_id))

    def _notices(self, sess: ChatSession) -> None:
        for n in sess.take_notices():
            self.events.emit("chat_notice", cid=sess.cid, chat_id=sess.chat.id, notice=n)

    # ---------------------------------------------------------------- reading (no lock needed: writes are atomic)
    def characters(self) -> List[str]:
        """Ids of every character with a chat folder, deleted characters included."""
        return self.store().character_ids()

    def chats(self, cid: str) -> List[ChatInfo]:
        return self.store().chats(cid)

    def load(self, cid: str, chat_id: str) -> Chat:
        """The chat as saved (a copy: changing it changes nothing)."""
        return self.store().load(*self._key(cid, chat_id))

    def rev(self, cid: str, chat_id: str) -> str:
        return self.store().rev(*self._key(cid, chat_id))

    def settings(self, cid: str) -> ChatSettings:
        return self.store().settings(cid)

    def memory(self, cid: str, chat_id: str) -> Memory:
        return self.store().memory(*self._key(cid, chat_id))

    def memory_history(self, cid: str, chat_id: str) -> List[CM.HistoryItem]:
        store = self.store()
        key = self._key(cid, chat_id)
        return CM.history(store.memory_log(*key), store.memory(*key).remembered)

    def usage(self, cid: str, chat_id: str) -> Usage:
        """The context meter. While the worker has the chat, it's measured on the chat as saved."""
        try:
            with self._use(cid, chat_id) as sess:
                return sess.usage()
        except ChatBusy:
            return ChatSession(self.store(), self.client(), self.config(), cid, chat_id).usage()

    # ---------------------------------------------------------------- quick changes
    def save_settings(self, cid: str, s: ChatSettings, source: str = "desktop") -> None:
        self.store().save_settings(cid, s)
        self.events.emit("chat_settings_saved", cid=cid, settings=s, source=source)

    def new_chat(self, cid: str, source: str = "desktop") -> Chat:
        """A new chat with the character (opening on its greeting). ChatNotFound if the character
        was deleted."""
        sess = ChatSession.new(self.store(), self.client(), self.config(), cid)
        key = (cid, sess.chat.id)
        with self._cond:
            self._sessions[key] = sess
        self.events.emit("chat_created", cid=cid, chat_id=sess.chat.id, source=source)
        return self.load(*key)

    def rename(self, cid: str, chat_id: str, title: str, source: str = "desktop") -> None:
        def run(sess: ChatSession) -> None:
            sess.chat.title = " ".join(title.split())
            sess.store.save(cid, sess.chat, touch=False)
        self._quick(cid, chat_id, run, source, touch=False)

    def edit(self, cid: str, chat_id: str, msg_id: str, text: str, source: str = "desktop") -> Message:
        return self._quick(cid, chat_id, lambda s: s.edit(msg_id, text), source)

    def delete_message(self, cid: str, chat_id: str, msg_id: str, source: str = "desktop") -> None:
        self._quick(cid, chat_id, lambda s: s.delete(msg_id), source)

    def truncate_after(self, cid: str, chat_id: str, msg_id: str, source: str = "desktop") -> int:
        """Delete every message after ``msg_id`` (then ``reply`` to resend from there)."""
        return self._quick(cid, chat_id, lambda s: s.truncate_after(msg_id), source)

    def edit_summary(self, cid: str, chat_id: str, index: int, text: str, source: str = "desktop") -> None:
        self._quick(cid, chat_id, lambda s: s.edit_summary(index, text), source)

    def unmerge(self, cid: str, chat_id: str, index: int, source: str = "desktop") -> None:
        self._quick(cid, chat_id, lambda s: s.unmerge(index), source)

    def set_memory(self, cid: str, chat_id: str, pinned: Sequence[str], remembered: Sequence[str],
                   source: str = "desktop") -> Memory:
        return self._quick(cid, chat_id, lambda s: s.set_memory(pinned, remembered), source, touch=False)

    def undo_memory(self, cid: str, chat_id: str, n: int, source: str = "desktop") -> Memory:
        return self._quick(cid, chat_id, lambda s: s.undo_memory(n), source, touch=False)

    def apply_condense(self, cid: str, chat_id: str, c: CM.Condensed, force: bool = False,
                       source: str = "desktop") -> Memory:
        return self._quick(cid, chat_id, lambda s: s.apply_condense(c, force), source, touch=False)

    def set_outfit(self, cid: str, chat_id: str, outfit: str, source: str = "desktop") -> None:
        """What the character wears in this chat (``ChatSession.set_outfit``)."""
        self._quick(cid, chat_id, lambda s: s.set_outfit(outfit), source)

    def add_picture(self, cid: str, chat_id: str, msg_id: str, path: Path, caption: str = "",
                    source: str = "desktop") -> Message:
        """Put a picture of the scene on reply ``msg_id`` (LookupError if it's gone)."""
        return self._quick(cid, chat_id, lambda s: s.add_picture(msg_id, path, caption), source,
                           touch=False)

    def remove_picture(self, cid: str, chat_id: str, file: str, source: str = "desktop") -> Message:
        """Delete a picture of the scene, keeping its reply (``ChatSession.remove_picture``)."""
        return self._quick(cid, chat_id, lambda s: s.remove_picture(file), source, touch=False)

    def trash_chat(self, cid: str, chat_id: str, source: str = "desktop") -> Entry:
        """Move the chat to the trash; its queued requests are dropped. ChatBusy while the worker
        has it (cancel first)."""
        key = self._key(cid, chat_id)
        with self._use(cid, chat_id) as sess:
            entry = sess.store.trash_chat(cid, chat_id, self.trash)
            self._forget(key)
            self._drop(lambda r: r.key == key)
        self.events.emit("chat_trashed", cid=cid, chat_id=chat_id, entry=entry, source=source)
        return entry

    def restore(self, entries: Sequence[Entry], source: str = "desktop") -> List[Tuple[Entry, str, str]]:
        """Put trashed chats back (only the chat entries are used). A clash at the original place
        gets a ``-N`` id. Returns (entry, cid, chat_id) for each; OSError if none could be."""
        chats = [e for e in entries if e.kind == CHAT]
        if not chats:
            return []
        restored = [(e, dest.parent.parent.parent.name, dest.name)
                    for e, dest in self.trash.restore(chats, Path(self.characters_dir()))]
        for _, cid, chat_id in restored:
            self._forget((cid, chat_id))
        if restored:
            self.events.emit("chat_restored", restored=restored, source=source)
        return restored

    # ---------------------------------------------------------------- model requests
    def send(self, cid: str, chat_id: str, text: str, images: Sequence[ImageSource] = (),
             source: str = "desktop") -> ChatRequest:
        """Add the user's message and queue the character's reply. ChatBusy if a reply is already
        on its way; ValueError if the message is empty."""
        key = self._key(cid, chat_id)
        text = (text or "").strip()
        if not text and not images:
            raise ValueError("empty message")
        self._check_no_reply(key)
        # Not under self._cond: the worker takes a chat's lock before self._cond, never after.
        try:
            self._quick(cid, chat_id, lambda s: s.send(text, images), source)
            carry: Tuple[str, Tuple[ImageSource, ...]] = ("", ())
        except ChatBusy:
            carry = (text, tuple(images))  # a background request has the chat: added when the reply starts
        with self._cond:
            if not carry[0] and not carry[1]:
                queued = next((r for r in self._pending if r.key == key and r.kind == REPLY
                               and not r.text and not r.images), None)
                if queued is not None:   # another send got in first: its reply answers both
                    return queued
            return self._enqueue(ChatRequest(REPLY, cid, chat_id, text=carry[0], images=carry[1], source=source))

    def reply(self, cid: str, chat_id: str, source: str = "desktop") -> ChatRequest:
        """The character's reply to the chat as it stands (after an edit and ``truncate_after``)."""
        return self._request_reply(REPLY, cid, chat_id, source)

    def continue_reply(self, cid: str, chat_id: str, source: str = "desktop") -> ChatRequest:
        return self._request_reply(CONTINUE, cid, chat_id, source)

    def regenerate(self, cid: str, chat_id: str, source: str = "desktop") -> ChatRequest:
        return self._request_reply(REGENERATE, cid, chat_id, source)

    def summarise(self, cid: str, chat_id: str, source: str = "desktop") -> ChatRequest:
        """"Summarise now": everything but the last keep_recent messages."""
        return self._request(ChatRequest(SUMMARISE, cid, chat_id, force=True, source=source))

    def rebuild(self, cid: str, chat_id: str, index: int, source: str = "desktop") -> ChatRequest:
        return self._request(ChatRequest(REBUILD, cid, chat_id, index=index, source=source))

    def update_memory(self, cid: str, chat_id: str, source: str = "desktop") -> ChatRequest:
        """"Update memory" (whether or not automatic memory is on)."""
        return self._request(ChatRequest(MEMORY, cid, chat_id, source=source))

    def condense(self, cid: str, chat_id: str, source: str = "desktop") -> ChatRequest:
        """Ask for a condensed memory; ``chat_done``'s result is the proposal, ``apply_condense`` it."""
        return self._request(ChatRequest(CONDENSE, cid, chat_id, source=source))

    def scene(self, cid: str, chat_id: str, source: str = "desktop") -> ChatRequest:
        """Ask the model what a picture of the last reply would show; ``chat_done``'s result is the
        ``Scene``. ``chat_pictures.ScenePictures`` turns it into an image job."""
        return self._request(ChatRequest(SCENE, cid, chat_id, source=source))

    def close(self, cid: str, chat_id: str) -> None:
        """The chat was closed or switched away from: update its memory now if it's due."""
        key = self._key(cid, chat_id)
        with self._cond:
            self._idle.pop(key, None)
            if not self._queued(key) and self._memory_due(key):
                self._enqueue(ChatRequest(MEMORY, cid, chat_id, background=True))

    def _check_no_reply(self, key: Key) -> None:
        with self._cond:
            if any(r.key == key and r.kind in REPLY_KINDS and not r.cancelled for r, _ in self.requests()):
                raise ChatBusy("A reply is already on its way")

    def _request_reply(self, kind: str, cid: str, chat_id: str, source: str) -> ChatRequest:
        key = self._key(cid, chat_id)
        with self._cond:
            self._check_no_reply(key)
            return self._enqueue(ChatRequest(kind, *key, source=source))

    def _request(self, req: ChatRequest) -> ChatRequest:
        self._key(req.cid, req.chat_id)
        with self._cond:
            same = next((r for r in self._pending if r.key == req.key and r.kind == req.kind
                         and r.force == req.force and r.index == req.index), None)
            return same if same is not None else self._enqueue(req)

    def _enqueue(self, req: ChatRequest) -> ChatRequest:
        """Queue ``req``: a user's request before the background ones, a background request once."""
        with self._cond:
            if req.background:
                same = next((r for r in self._pending if r.key == req.key and r.kind == req.kind), None)
                if same is not None:
                    return same
                self._pending.append(req)
            else:
                i = next((i for i, r in enumerate(self._pending) if r.background), len(self._pending))
                self._pending.insert(i, req)
            self._start()
            self._cond.notify_all()
            self.events.emit("chat_queued", request=req)
            self._emit_state()
        return req

    def _queued(self, key: Key) -> bool:
        with self._cond:
            return any(r.key == key for r, _ in self.requests())

    def _memory_due(self, key: Key) -> bool:
        """Automatic memory is on and there are messages memory hasn't seen."""
        try:
            store = self.store()
            if not store.settings(key[0]).auto_memory:
                return False
            chat = store.load(*key)
        except (OSError, ValueError, ChatNotFound):
            return False
        done = num(chat.memory_through)
        return any(num(m.id) > done for m in chat.messages)

    def _touch(self, key: Key) -> None:
        with self._cond:
            self._idle[key] = time.monotonic() + self.idle_seconds
            self._start()
            self._cond.notify_all()

    # ---------------------------------------------------------------- queue (any thread)
    def requests(self) -> List[Tuple[ChatRequest, bool]]:
        """(request, running) for the running request and every queued one, in order."""
        with self._cond:
            out = [(self._current, True)] if self._current is not None else []
            return out + [(r, False) for r in self._pending]

    def cancel(self, request_id: str) -> bool:
        """Cancel one request, queued or running. False if there's no such request."""
        with self._cond:
            if self._current is not None and self._current.id == request_id:
                self._cancel_current()
                return True
            return bool(self._drop(lambda r: r.id == request_id))

    def cancel_chat(self, cid: str, chat_id: str) -> None:
        """Stop: the chat's running request and everything queued for it."""
        key = (cid, chat_id)
        with self._cond:
            self._drop(lambda r: r.key == key)
            if self._current is not None and self._current.key == key:
                self._cancel_current()

    def cancel_all(self) -> None:
        with self._cond:
            self._drop(lambda r: True)
            if self._current is not None:
                self._cancel_current()

    def unload_models(self) -> List[str]:
        """Unload every model Ollama has in memory, to free VRAM for the image model; the next
        request loads its model again. Blocks (an HTTP call per model), so call it off the window's
        thread. A reply running now finishes first. Returns the names unloaded and emits
        ``chat_models_unloaded``."""
        client, done = self.client(), []
        try:
            for m in client.loaded():
                name = str(m.get("name") or m.get("model") or "")
                if name:
                    client.unload(name)
                    done.append(name)
        except OllamaError as e:
            msg = f"Could not unload the chat model: {e}"
            self.events.emit("chat_models_unloaded", ok=False, models=done, message=msg)
            raise
        msg = f"Unloaded {', '.join(done)}" if done else "No chat model was loaded"
        self.events.emit("chat_models_unloaded", ok=True, models=done, message=msg)
        return done

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        """Cancel everything and end the worker thread."""
        self.cancel_all()
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _cancel_current(self) -> None:
        self._current.cancelled = True
        if self._current_session is not None:
            self._current_session.cancel()

    def _drop(self, which: Callable[[ChatRequest], bool]) -> List[ChatRequest]:
        with self._cond:
            dropped = [r for r in self._pending if which(r)]
            if dropped:
                self._pending = collections.deque(r for r in self._pending if not which(r))
                for r in dropped:
                    r.cancelled = True
                self.events.emit("chat_dropped", requests=dropped)
                self._emit_state()
            return dropped

    def _emit_state(self) -> None:
        self.events.emit("chat_state", busy=self._current is not None, waiting=len(self._pending))

    def _start(self) -> None:
        with self._cond:
            if self._thread is None and not self._stopping:
                self._thread = threading.Thread(target=self._run, name="chats", daemon=True)
                self._thread.start()

    # ---------------------------------------------------------------- worker thread
    def _next(self) -> Optional[ChatRequest]:
        with self._cond:
            while True:
                if self._stopping:
                    return None
                self._queue_idle()
                if self._pending:
                    req = self._pending.popleft()
                    self._current = req
                    self.events.emit("chat_started", request=req)
                    self._emit_state()
                    return req
                wait = min(self._idle.values()) - time.monotonic() if self._idle else None
                self._cond.wait(None if wait is None else max(wait, 0.01))

    def _queue_idle(self) -> None:
        now = time.monotonic()
        for key in [k for k, t in self._idle.items() if t <= now]:
            del self._idle[key]
            if self._queued(key):
                self._idle[key] = now + self.idle_seconds  # not idle: try again later
            elif self._memory_due(key):
                self._enqueue(ChatRequest(MEMORY, *key, background=True))

    def _run(self) -> None:
        while True:
            req = self._next()
            if req is None:
                return
            outcome, text, result = "failed", "Failed", None
            lock = self._lock_for(req.key)
            lock.acquire()
            try:
                with self._cond:
                    self._running = req.key
                if req.cancelled:
                    outcome, text = "cancelled", "Cancelled"
                else:
                    try:
                        result = self._execute(req)
                        outcome, text = ("cancelled", "Cancelled") if req.cancelled else ("done", "Done")
                    except OllamaError as ex:
                        text = str(ex)
                        self.events.emit("chat_error", request=req, message=text, hint=ex.hint)
                    except (LookupError, ValueError, OSError) as ex:  # ChatNotFound is a LookupError
                        text = str(ex)
                        self.events.emit("chat_error", request=req, message=text, hint="")
                    except Exception as ex:
                        logging.exception("chat request failed")
                        text = f"{type(ex).__name__}: {ex}"
                        self.events.emit("chat_error", request=req, message=text, hint="")
            finally:
                with self._cond:
                    self._running = None
                    self._current_session = None
                lock.release()
                with self._cond:
                    self._current = None
                    self.events.emit("chat_done", request=req, outcome=outcome, text=text, result=result)
                    self._emit_state()
            if outcome == "done" and req.kind in REPLY_KINDS:
                self._after_reply(req)

    def _execute(self, req: ChatRequest) -> Any:
        sess = self._session(req.key)
        with self._cond:
            self._current_session = sess
            if req.cancelled:
                sess.cancel()
        before = self._sig(req.key)

        # A cancel that lands before the reply's stream exists is reset by the session when the
        # reply starts, so it's passed on again: "generating" comes once the stream is set.
        def status(s: str) -> None:
            if req.cancelled:
                sess.cancel()
            self.events.emit("chat_status", request=req, status=s)

        def token(t: str) -> None:
            if req.cancelled:
                sess.cancel()
            self.events.emit("chat_token", request=req, text=t)

        try:
            if req.kind == REPLY:
                if req.text or req.images:
                    sess.send(req.text, req.images)
                    self._announce(req.key, before, req.source)
                    before = self._sig(req.key)
                return sess.reply(token, status)
            if req.kind == CONTINUE:
                return sess.continue_reply(token, status)
            if req.kind == REGENERATE:
                return sess.regenerate(token, status)
            if req.kind == SUMMARISE:
                if req.background and not sess.usage().soft:
                    return []
                return sess.summarise(force=req.force, on_status=status)
            if req.kind == REBUILD:
                return sess.rebuild(req.index)
            if req.kind == MEMORY:
                if req.background and not sess.store.settings(req.cid).auto_memory:
                    return 0
                return sess.update_memory(on_status=status)
            if req.kind == CONDENSE:
                return sess.condense_memory()
            if req.kind == SCENE:
                status("scene")
                return sess.scene()
            raise ValueError(f"unknown chat request {req.kind!r}")
        finally:
            self._notices(sess)
            self._announce(req.key, before, req.source)
            if req.kind in REPLY_KINDS:
                self._touch(req.key)

    def _after_reply(self, req: ChatRequest) -> None:
        """Past summarise_at, summarise in the background while the user reads and types."""
        try:
            with self._use(req.cid, req.chat_id) as sess:
                soft = sess.usage().soft
        except (ChatBusy, LookupError, OSError, ValueError):
            return
        if soft:
            self._enqueue(ChatRequest(SUMMARISE, req.cid, req.chat_id, background=True, source=req.source))
