"""Recently deleted: images the GUI sends to the trash wait in one folder until they are
restored or deleted for good.

    trash/
      nyx_20261202-101500_123.png    the image, moved here (a ``-1``, ``-2``, ... suffix on clashes)
      trash.json                     {file name: {"original": path, "deleted": unix time}}

An image in the folder that ``trash.json`` doesn't know (the manifest was lost or edited)
is still listed; restoring it puts it in the folder the caller names.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .settings import PROJECT_DIR

DEFAULT_DIR = PROJECT_DIR / "trash"
MANIFEST = "trash.json"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


@dataclass(frozen=True)
class Entry:
    path: Path                  # the file in the trash
    original: Optional[Path]    # where it came from (None if unknown)
    deleted: float              # when it was trashed (unix time)


def unique_path(path: Path) -> Path:
    """``path``, or ``<stem>-1<suffix>``, ``-2``, ... if that exists."""
    n, out = 1, path
    while out.exists():
        out, n = path.with_name(f"{path.stem}-{n}{path.suffix}"), n + 1
    return out


class Trash:
    def __init__(self, folder: Path = DEFAULT_DIR) -> None:
        self.folder = Path(folder)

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
    def _entry(path: Path, info: Optional[dict]) -> Entry:
        info = info if isinstance(info, dict) else {}
        original = info.get("original")
        deleted = info.get("deleted")
        if not isinstance(deleted, (int, float)):
            try:
                deleted = path.stat().st_mtime
            except OSError:
                deleted = 0.0
        return Entry(path, Path(original) if isinstance(original, str) and original else None, float(deleted))

    # ------------------------------------------------------------------ queries
    def entries(self) -> List[Entry]:
        """Every image in the trash, most recently deleted first."""
        try:
            files = [p for p in self.folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
        except OSError:
            return []
        data = self._read()
        return sorted((self._entry(p, data.get(p.name)) for p in files), key=lambda e: e.deleted, reverse=True)

    # ------------------------------------------------------------------ changes
    def move_in(self, paths: List[Path]) -> List[Tuple[Path, Entry]]:
        """Move images into the trash: (path given, its entry) for each. Ones that can't be
        moved are skipped (OSError if none could be)."""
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
            moved.append((p, Entry(dest, original, now)))
        if moved:
            self._write(data)
        elif error is not None:
            raise error
        return moved

    def restore(self, entries: List[Entry], fallback: Path) -> List[Tuple[Entry, Path]]:
        """Move images back where they came from (``fallback`` if that is unknown), without
        overwriting anything there: (entry, where it went) for each. Ones that can't be moved
        are skipped (OSError if none could be)."""
        data = self._read()
        restored: List[Tuple[Entry, Path]] = []
        error: Optional[OSError] = None
        for e in entries:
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
        """Delete images for good. Returns the ones that are gone."""
        data = self._read()
        gone: List[Entry] = []
        for e in entries:
            try:
                e.path.unlink(missing_ok=True)
            except OSError:
                continue
            data.pop(e.path.name, None)
            gone.append(e)
        if gone:
            self._write(data)
        return gone
