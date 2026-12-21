"""Pictures of the scene in a chat: the character drawn as it is at the last reply.

Three steps, each on the thread that already does that kind of work:

1. ``Chats.scene`` (the chat worker): the chat model reads the last messages and writes an image
   prompt for the moment (pose, action, place, light, framing: not the character's look or clothes)
   and a one-line description (``chat_session.Scene``).
2. An image job (the ``JobRunner``): the character composed with the chat's outfit (``Chat.outfit``,
   picked in the chat) and that prompt, at the config's settings, saved to the character's gallery
   like any other image.
3. ``Chats.add_picture``: a copy goes on the reply it shows, captioned with the description. The
   model then sees it like an attached image (pixels while recent, the caption after that).

``ScenePictures`` ties them together. Qt-free: the window and (later) the phone server use the same
one. Both services raise their events while holding their own locks, so its listeners only queue
the event; its own thread does the work.

Events, on ``Chats.events`` so chat views get them with the rest (each carries cid, chat_id,
request_id: the scene's ``ChatRequest`` id, source; not ``request``, which chat listeners read as a
``ChatRequest``):

- ``picture_queued`` (job_id, msg_id): the scene was written and the image job queued;
- ``picture_started`` (job_id): the image job started;
- ``picture_done`` (job_id, outcome: done / cancelled / failed, message, stage: where it ended (scene,
  queued, drawing; a failed scene was also told in ``chat_error``, with its hint), path: the gallery
  image or None, attached: whether it went on the reply).
"""

from __future__ import annotations

import dataclasses
import logging
import queue
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import characters
from .chat_service import SCENE, ChatBusy, ChatRequest, Chats
from .chat_session import Scene
from .service import MAX_SEED, GenerateJob, JobRunner, Library
from .settings import effective_settings

JOB_SOURCE = "chat"            # the queue shows "· from chat"
RETRY_SECONDS = 1.0            # the chat was busy (a reply streaming): try attaching again after this
RETRY_FOR = 900.0              # ... for at most this long


@dataclass
class Picture:
    """One picture on its way, from its scene request to the chat."""
    cid: str
    chat_id: str
    request_id: str                 # the scene's ChatRequest id
    source: str
    msg_id: str = ""
    caption: str = ""
    job_id: str = ""
    stage: str = "scene"            # scene, queued, drawing
    path: Optional[Path] = None     # the saved image
    error: str = ""


class ScenePictures:
    """Draws the character in a chat's current scene and puts the picture on the reply."""

    def __init__(self, chats: Chats, runner: JobRunner, library: Library) -> None:
        self.chats, self.runner, self.library = chats, runner, library
        self._lock = threading.Lock()
        self._pictures: Dict[str, Picture] = {}     # scene request id -> picture, until it's done
        self._inbox: "queue.Queue[Optional[dict]]" = queue.Queue()
        self._unsubscribe = [chats.events.subscribe(self._inbox.put), runner.events.subscribe(self._inbox.put)]
        self._thread = threading.Thread(target=self._run, name="scene-pictures", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- any thread
    def request(self, cid: str, chat_id: str, source: str = "desktop") -> ChatRequest:
        """Picture the chat's last reply. ValueError if the image engine failed to start; ChatBusy
        if a picture of this chat is already on its way."""
        if self.runner.state == "failed":
            raise ValueError(f"The image engine didn't start: {self.runner.error}")
        with self._lock:
            if any(p.cid == cid and p.chat_id == chat_id for p in self._pictures.values()):
                raise ChatBusy("A picture of this chat is already on its way")
            req = self.chats.scene(cid, chat_id, source=source)
            self._pictures.setdefault(req.id, Picture(cid, chat_id, req.id, source))
        return req

    def pending(self, cid: str, chat_id: str) -> List[Picture]:
        """The pictures of this chat on their way (copies)."""
        with self._lock:
            return [dataclasses.replace(p) for p in self._pictures.values() if p.cid == cid and p.chat_id == chat_id]

    def cancel(self, cid: str, chat_id: str) -> None:
        """Stop this chat's pictures: a queued scene request is dropped, an image job cancelled."""
        with self._lock:
            mine = [p for p in self._pictures.values() if p.cid == cid and p.chat_id == chat_id]
        for p in mine:
            if p.job_id:
                self.runner.cancel_job(p.job_id)
            else:
                self.chats.cancel(p.request_id)

    def stop(self) -> None:
        for u in self._unsubscribe:
            u()
        self._inbox.put(None)
        self._thread.join(timeout=2)

    # ---------------------------------------------------------------- own thread
    def _run(self) -> None:
        retries: List[tuple] = []            # (when, first try, picture)
        while True:
            wait = max(0.0, min(w for w, _, _ in retries) - time.monotonic()) if retries else None
            try:
                ev = self._inbox.get(timeout=wait)
            except queue.Empty:
                ev = {"type": "_retry"}
            if ev is None:
                return
            try:
                if ev["type"] == "_retry":
                    now = time.monotonic()
                    due = [r for r in retries if r[0] <= now]
                    retries = [r for r in retries if r[0] > now]
                    for _, first, p in due:
                        if not self._attach(p) and now - first < RETRY_FOR:
                            retries.append((now + RETRY_SECONDS, first, p))
                        elif now - first >= RETRY_FOR:
                            self._finish(p, "done", "The chat stayed busy: the picture is in the gallery", False)
                    continue
                p = self._handle(ev)
                if p is not None and not self._attach(p):
                    retries.append((time.monotonic() + RETRY_SECONDS, time.monotonic(), p))
            except Exception:
                logging.exception("scene picture: %s failed", ev.get("type"))

    def _find_job(self, job_id: str) -> Optional[Picture]:
        with self._lock:
            return next((p for p in self._pictures.values() if p.job_id == job_id), None)

    def _handle(self, ev: dict) -> Optional[Picture]:
        """One event. Returns a picture that is ready to attach."""
        t = ev["type"]
        if t == "chat_done" and ev["request"].kind == SCENE:
            r = ev["request"]
            with self._lock:
                p = self._pictures.get(r.id)
            if p is None:   # asked through Chats.scene directly: not ours to draw
                return None
            if ev["outcome"] == "done" and isinstance(ev["result"], Scene):
                self._queue_job(p, ev["result"])
            else:   # a failure was told in chat_error, with its hint
                self._finish(p, "failed" if ev["outcome"] == "done" else ev["outcome"], ev["text"], False)
        elif t == "chat_dropped":
            for r in ev["requests"]:
                with self._lock:
                    p = self._pictures.get(r.id)
                if p is not None:
                    self._finish(p, "cancelled", "Cancelled", False)
        elif t == "job_started":
            p = self._find_job(ev["job"].id)
            if p is not None:
                p.stage = "drawing"
                self._emit("picture_started", p, job_id=p.job_id)
        elif t == "error":
            p = self._find_job(ev["job"].id) if ev.get("job") is not None else None
            if p is not None:
                p.error = ev["message"]
        elif t == "image_saved":
            p = self._find_job(ev["job"].id)
            if p is not None and p.path is None:
                p.path = Path(ev["path"])
        elif t == "jobs_dropped":
            for job in ev["jobs"]:
                p = self._find_job(job.id)
                if p is not None:
                    self._finish(p, "cancelled", "Cancelled", False)
        elif t == "job_finished":
            p = self._find_job(ev["job"].id)
            if p is not None:
                if ev["outcome"] == "done":
                    if p.path is not None:
                        return p
                    self._finish(p, "failed", "No image was saved", False)
                else:
                    self._finish(p, ev["outcome"], p.error or ev["message"], False)
        return None

    def _queue_job(self, p: Picture, scene: Scene) -> None:
        folder = self.library.characters_dir()
        try:
            char = characters.load(folder / p.cid / characters.FILE)
        except (OSError, ValueError):
            char = None
        if char is None:
            self._finish(p, "failed", "The character was deleted: there's no one to draw", False)
            return
        if scene.outfit == characters.NO_OUTFIT:
            outfit = None
        else:
            outfit = char.outfit(scene.outfit) or char.default()
        s = effective_settings(self.library.settings())
        out_dir = char.output_dir() or self.library.out_dir()
        job = GenerateJob(s, scene.prompt, None, random.randint(0, MAX_SEED), 1, True, False, out_dir,
                          char, outfit, source=JOB_SOURCE)
        p.msg_id, p.caption, p.stage = scene.msg_id, scene.description, "queued"
        p.job_id = self.runner.submit(job)
        self._emit("picture_queued", p, job_id=p.job_id, msg_id=p.msg_id)

    def _attach(self, p: Picture) -> bool:
        """Put the picture on its reply. False if the chat is busy (try again later)."""
        try:
            self.chats.add_picture(p.cid, p.chat_id, p.msg_id, p.path, p.caption, source=p.source)
        except ChatBusy:
            return False
        except LookupError:
            self._finish(p, "done", "The reply was deleted or replaced: the picture is in the gallery", False)
            return True
        except (OSError, ValueError) as e:
            self._finish(p, "done", f"The picture couldn't go in the chat ({e}); it's in the gallery", False)
            return True
        self._finish(p, "done", "Done", True)
        return True

    def _finish(self, p: Picture, outcome: str, message: str, attached: bool) -> None:
        with self._lock:
            self._pictures.pop(p.request_id, None)
        self._emit("picture_done", p, job_id=p.job_id, outcome=outcome, message=message, stage=p.stage,
                   path=p.path, attached=attached)

    def _emit(self, type_: str, p: Picture, **data: Any) -> None:
        self.chats.events.emit(type_, cid=p.cid, chat_id=p.chat_id, request_id=p.request_id,
                              source=p.source, **data)
