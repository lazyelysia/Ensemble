"""Recently deleted: images and chats sent to the trash wait in one folder until they are
restored or deleted for good.

    trash/
      nyx_20261202-101500_123.png    an image, moved here (a ``-1``, ``-2``, ... suffix on clashes)
      20261215-1930-a1b2/            a chat's whole folder (chat.json, memory, images)
      trash.json                     {name in the trash: {"original": path, "deleted": unix time}}

A chat's manifest entry also has ``"kind": "chat"``, ``character`` (its id), ``title`` and
``messages`` (count); an entry with no ``kind`` is an image.

An image in the folder that ``trash.json`` doesn't know (the manifest was lost or edited)
is still listed; restoring it puts it in the folder the caller names. A folder holding a
``chat.json`` is listed as a chat the same way, but it can't be restored: where it came from
is only in the manifest.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .settings import PROJECT_DIR

DEFAULT_DIR = PROJECT_DIR / "trash"
MANIFEST = "trash.json"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
IMAGE, CHAT = "image", "chat"
CHAT_FILE = "chat.json"  # what marks a folder in the trash as a chat


@dataclass(frozen=True)
class Entry:
    path: Path                  # the file (image) or folder (chat) in the trash
    original: Optional[Path]    # where it came from (None if unknown)
    deleted: float              # when it was trashed (unix time)
    size: int = 0               # size in bytes (a chat: its whole folder)
    kind: str = IMAGE           # IMAGE or CHAT
    character: str = ""         # a chat's character id
    title: str = ""             # a chat's title
    messages: int = 0           # a chat's message count


def human_size(n: float) -> str:
    """``84.2 MB`` style, in powers of 1000 like file managers."""
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            break
        n /= 1000
    return f"{int(n)} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"


def ago(t: float, now: Optional[float] = None) -> str:
    """``5m ago`` style age of unix time ``t``."""
    s = max(0.0, (now or time.time()) - t)
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)}m ago"
    if s < 86400:
        return f"{int(s // 3600)}h ago"
    return f"{int(s // 86400)}d ago"


def tree_size(path: Path) -> int:
    """Bytes the files under folder ``path`` take (unreadable ones count 0)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _chat_info(folder: Path) -> dict:
    """Title and message count from a trashed chat's own ``chat.json`` (for one the manifest lost)."""
    try:
        data = json.loads((folder / CHAT_FILE).read_text(encoding="utf-8"))
        title, messages = data.get("title"), data.get("messages")
    except (OSError, ValueError, AttributeError):
        return {}
    return {"title": title if isinstance(title, str) else "",
            "messages": len(messages) if isinstance(messages, list) else 0}


def unique_path(path: Path) -> Path:
    """``path``, or ``<stem>-1<suffix>``, ``-2``, ... if that exists."""
    n, out = 1, path
    while out.exists():
        out, n = path.with_name(f"{path.stem}-{n}{path.suffix}"), n + 1
    return out


class Trash:
    def __init__(self, folder: Path = DEFAULT_DIR) -> None:
        self.folder = Path(folder)
        # Library (images) and the chat store (chats) both change the manifest, maybe from
        # different threads: every read-change-write of it holds this.
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ manifest
    def _read(self) -> Dict[str, dict]:
        try:
            data = json.loads((self.folder / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, data: Dict[str, dict]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / f".{MANIFEST}.tmp"
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, self.folder / MANIFEST)

    @staticmethod
    def _entry(path: Path, info: Optional[dict], kind: str = IMAGE) -> Entry:
        info = info if isinstance(info, dict) else {}
        if kind == CHAT and info.get("kind") != CHAT:
            info = {**info, **_chat_info(path)}  # the manifest lost it: no original
            info.pop("original", None)
        original = info.get("original")
        deleted = info.get("deleted")
        try:
            st = path.stat()
            size, mtime = st.st_size, st.st_mtime
        except OSError:
            size, mtime = 0, 0.0
        if kind == CHAT:
            size = tree_size(path)
        if not isinstance(deleted, (int, float)):
            deleted = mtime
        e = Entry(path, Path(original) if isinstance(original, str) and original else None, float(deleted), size)
        if kind != CHAT:
            return e
        character, title, messages = info.get("character"), info.get("title"), info.get("messages")
        return Entry(e.path, e.original, e.deleted, e.size, CHAT,
                     character if isinstance(character, str) else "",
                     title if isinstance(title, str) else "",
                     messages if isinstance(messages, int) and not isinstance(messages, bool) else 0)

    @staticmethod
    def _kind(p: Path) -> Optional[str]:
        """What ``p`` in the trash folder is: IMAGE, CHAT or None (not ours)."""
        if p.name.startswith("."):
            return None
        if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file():
            return IMAGE
        if p.is_dir() and not p.is_symlink() and (p / CHAT_FILE).is_file():
            return CHAT
        return None

    # ------------------------------------------------------------------ queries
    def entries(self, kind: Optional[str] = None) -> List[Entry]:
        """Everything in the trash (only images or only chats with ``kind``), most recently
        deleted first."""
        try:
            found = [(p, k) for p in self.folder.iterdir() for k in [self._kind(p)] if k and kind in (None, k)]
        except OSError:
            return []
        data = self._read()
        return sorted((self._entry(p, data.get(p.name), k) for p, k in found), key=lambda e: e.deleted, reverse=True)

    def total_size(self, kind: Optional[str] = None) -> int:
        """Bytes the trash's entries (of ``kind``) take."""
        return sum(e.size for e in self.entries(kind))

    # ------------------------------------------------------------------ changes
    def move_in(self, paths: List[Path]) -> List[Tuple[Path, Entry]]:
        """Move images into the trash: (path given, its entry) for each. Ones that can't be
        moved are skipped (OSError if none could be)."""
        with self._lock:
            return self._move_in(paths)

    def _move_in(self, paths: List[Path]) -> List[Tuple[Path, Entry]]:
        self.folder.mkdir(parents=True, exist_ok=True)
        data = self._read()
        moved: List[Tuple[Path, Entry]] = []
        error: Optional[OSError] = None
        now = time.time()
        for p in paths:
            dest = unique_path(self.folder / p.name)
            try:
                shutil.move(str(p), str(dest))
            except OSError as e:
                error = e
                continue
            original = p.absolute()
            data[dest.name] = {"original": str(original), "deleted": now}
            try:
                size = dest.stat().st_size
            except OSError:
                size = 0
            moved.append((p, Entry(dest, original, now, size)))
        if moved:
            self._write(data)
        elif error is not None:
            raise error
        return moved

    def move_chat_in(self, folder: Path, character: str, title: str = "", messages: int = 0) -> Entry:
        """Move a chat's whole folder into the trash (OSError if it can't be moved)."""
        folder = Path(folder)
        if not (folder / CHAT_FILE).is_file():
            raise FileNotFoundError(f"{folder} isn't a chat folder")
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            data = self._read()
            dest = unique_path(self.folder / folder.name)
            shutil.move(str(folder), str(dest))
            now = time.time()
            original = folder.absolute()
            data[dest.name] = {"original": str(original), "deleted": now, "kind": CHAT,
                               "character": character, "title": title, "messages": messages}
            self._write(data)
            return Entry(dest, original, now, tree_size(dest), CHAT, character, title, messages)

    def restore(self, entries: List[Entry], fallback: Path) -> List[Tuple[Entry, Path]]:
        """Move images and chats back where they came from, without overwriting anything there
        (a clash gets a ``-N`` suffix): (entry, where it went) for each. An image whose origin is
        unknown goes to ``fallback``; such a chat is skipped. Ones that can't be moved are
        skipped (OSError if none could be)."""
        with self._lock:
            return self._restore(entries, fallback)

    def _restore(self, entries: List[Entry], fallback: Path) -> List[Tuple[Entry, Path]]:
        data = self._read()
        restored: List[Tuple[Entry, Path]] = []
        error: Optional[OSError] = None
        for e in entries:
            if e.original is None and e.kind == CHAT:
                error = FileNotFoundError(f"don't know which character chat {e.path.name} came from")
                continue
            target = e.original if e.original is not None else Path(fallback) / e.path.name
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                dest = unique_path(target)
                shutil.move(str(e.path), str(dest))
            except OSError as err:
                error = err
                continue
            data.pop(e.path.name, None)
            restored.append((e, dest))
        if restored:
            self._write(data)
        elif error is not None:
            raise error
        return restored

    def delete(self, entries: List[Entry]) -> List[Entry]:
        """Delete images and chats for good. Returns the ones that are gone."""
        with self._lock:
            return self._delete(entries)

    def _delete(self, entries: List[Entry]) -> List[Entry]:
        data = self._read()
        gone: List[Entry] = []
        for e in entries:
            try:
                if e.kind == CHAT:
                    if e.path.parent != self.folder:  # never rmtree outside the trash
                        continue
                    if e.path.is_dir() and not e.path.is_symlink():
                        shutil.rmtree(e.path)
                    else:
                        e.path.unlink(missing_ok=True)
                else:
                    e.path.unlink(missing_ok=True)
            except OSError:
                continue
            data.pop(e.path.name, None)
            gone.append(e)
        if gone:
            self._write(data)
        return gone

    def empty(self, older_than: Optional[float] = None, kind: Optional[str] = None) -> List[Entry]:
        """Delete everything (of ``kind``) for good, or only what was trashed more than
        ``older_than`` seconds ago. Returns the ones that are gone."""
        with self._lock:
            entries = self.entries(kind)
            if older_than is not None:
                cutoff = time.time() - older_than
                entries = [e for e in entries if e.deleted < cutoff]
            return self._delete(entries) if entries else []
