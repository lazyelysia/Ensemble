"""The Recently deleted page: images sent to the trash (``trash``), to restore or delete for good.

Changes go through ``service.Library`` (the only writer); the page follows its events. The window
moves images in (``add``, on ``images_trashed``); restored ones go back in its history
(``restored``, on ``images_restored``). Thumbnails come from the window's loader
(``load_thumbs``, answered through ``set_thumb``).
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QModelIndex, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QImage, QPixmap, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QMenu, QMessageBox, QVBoxLayout, QWidget)

from . import theme
from .trash import IMAGE, Entry, ago, human_size
from .widgets import ElidedLabel, PathRole, SeedRole, ThumbDelegate, ThumbGrid, ThumbRole, button, label, set_tone

EntryRole = Qt.ItemDataRole.UserRole + 10  # trash.Entry


class TrashPage(QWidget):
    restored = Signal(list)  # [(path, QPixmap or None)] of images put back
    status = Signal(str)

    def __init__(self, library, events, load_thumbs: Callable[[List[Path]], None],
                 fallback_dir: Callable[[], Path]) -> None:
        """``library``: ``service.Library``; ``events``: its events as a Qt signal (``gui.LibraryEvents``)."""
        super().__init__()
        self.library = library
        self.trash = library.trash
        events.event.connect(self._on_event)
        self._load_thumbs = load_thumbs
        self._fallback_dir = fallback_dir
        self.model = QStandardItemModel(self)
        self.items: Dict[str, QStandardItem] = {}  # trash file path -> item

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        header = QFrame()
        header.setObjectName("galleryHeader")
        top = QHBoxLayout(header)
        top.setContentsMargins(28, 22, 28, 16)
        top.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(4)
        titles.addWidget(label("Recently deleted", 30, weight=QFont.Weight.DemiBold, heading=True))
        self.sub = ElidedLabel("", Qt.TextElideMode.ElideMiddle)
        self.sub.setFont(theme.font(13))
        set_tone(self.sub, "label")
        titles.addWidget(self.sub)
        top.addLayout(titles, 1)
        self.restore_btn = button("Restore", "reset", "accent", icon_color=theme.ACCENT_TEXT)
        self.restore_btn.setToolTip("Put the selected images back where they were")
        self.restore_btn.clicked.connect(lambda: self.restore(self.grid.selected_rows()))
        self.delete_btn = button("Delete", "trash", "danger", icon_color="#fca5a5")
        self.delete_btn.setToolTip("Delete the selected images for good (Delete)")
        self.delete_btn.clicked.connect(lambda: self.delete(self.grid.selected_rows()))
        self.empty_btn = button("Empty trash", "trash", "danger", icon_color="#fca5a5")
        self.empty_btn.setToolTip("Delete every image here for good")
        self.empty_btn.clicked.connect(self.empty)
        for b in (self.restore_btn, self.delete_btn, self.empty_btn):
            top.addWidget(b, 0, Qt.AlignmentFlag.AlignBottom)
        v.addWidget(header)

        self.grid = ThumbGrid()
        self.grid.setObjectName("gallery")
        self.grid.setItemDelegate(ThumbDelegate(QSize(176, 222), badges=True, parent=self.grid, fit_height=True,
                                                action=("reset", theme.ACCENT)))
        self.grid.setUniformItemSizes(False)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.grid.setMouseTracking(True)
        self.grid.setToolTip("Hover an image and click its button to restore it; Ctrl+scroll to zoom")
        self.grid.enable_hires()
        self.grid.setModel(self.model)
        self.grid.make_wall()
        self.grid.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._menu)
        self.grid.action_clicked.connect(lambda idx: self.restore([idx]))
        self.grid.delete_pressed.connect(lambda: self.delete(self.grid.selected_rows()))
        self.grid.selectionModel().selectionChanged.connect(lambda *_: self._update())
        self.empty_label = label("Nothing here.\n\nImages you delete from the Gallery wait here until you "
                                 "restore them or delete them for good.", 13, "muted", wrap=True)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        holder = QWidget()
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(20, 14, 12, 12)
        hl.addWidget(self.grid)
        hl.addWidget(self.empty_label, 1)
        v.addWidget(holder, 1)
        for sig in (self.model.rowsInserted, self.model.rowsRemoved, self.model.modelReset):
            sig.connect(lambda *_: self._update())
        self._update()

    # ------------------------------------------------------------------ contents
    def reload(self) -> None:
        self.model.clear()
        self.items.clear()
        entries = self.trash.entries(IMAGE)  # chats get their own chip in chat step 7
        for e in entries:
            self.model.appendRow(self._item(e))
        self._load_thumbs([e.path for e in entries])

    def add(self, moved: List[Tuple[Entry, Optional[QPixmap]]]) -> None:
        """Images just moved in, with their thumbnails if the window has them."""
        missing = []
        for e, pm in reversed(moved):
            item = self._item(e)
            if pm is not None and not pm.isNull():
                item.setData(pm, ThumbRole)
            else:
                missing.append(e.path)
            self.model.insertRow(0, item)
        self._load_thumbs(missing)

    def has(self, path: str) -> bool:
        return path in self.items

    def set_thumb(self, path: str, image: QImage) -> None:
        item = self.items.get(path)
        if item is not None and not image.isNull():
            item.setData(QPixmap.fromImage(image), ThumbRole)

    def refresh_ages(self) -> None:
        now = time.time()
        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            item.setData(ago(item.data(EntryRole).deleted, now), SeedRole)

    def _item(self, e: Entry) -> QStandardItem:
        item = QStandardItem()
        item.setEditable(False)
        item.setData(str(e.path), PathRole)
        item.setData(e, EntryRole)
        item.setData(ago(e.deleted), SeedRole)
        where = f"From {e.original.parent}" if e.original else "Original folder unknown"
        when = datetime.fromtimestamp(e.deleted).strftime("%Y-%m-%d %H:%M") if e.deleted else "?"
        item.setToolTip(f"{e.path.name} · {human_size(e.size)}\n{where}\nDeleted {when}")
        self.items[str(e.path)] = item
        return item

    def _update(self) -> None:
        n = self.model.rowCount()
        empty = n == 0
        self.grid.setVisible(not empty)
        self.empty_label.setVisible(empty)
        size = human_size(sum(e.size for e in self._entries()))
        self.sub.setText(f"{n} image{'s' if n != 1 else ''} · {size} · {self.trash.folder}")
        has_sel = bool(self.grid.selectionModel().selectedIndexes())
        self.restore_btn.setEnabled(has_sel)
        self.delete_btn.setEnabled(has_sel)
        self.empty_btn.setEnabled(not empty)

    def _entries(self) -> List[Entry]:
        return [self.model.item(r).data(EntryRole) for r in range(self.model.rowCount())]

    def _take(self, entries: List[Entry]) -> None:
        for e in entries:
            item = self.items.pop(str(e.path), None)
            if item is not None:
                self.model.removeRow(item.row())

    # ------------------------------------------------------------------ actions
    def restore(self, rows: List[QModelIndex]) -> None:
        entries = [r.data(EntryRole) for r in rows if r.isValid()]
        if not entries:
            return
        try:
            back = self.library.restore(entries, self._fallback_dir())  # the views follow in _on_event
        except OSError as err:
            QMessageBox.warning(self, "Restore", f"Couldn't restore the image:\n{err}")
            return
        skipped = len(entries) - len(back)
        n = len(back)
        msg = f"Restored {n} image{'s' if n != 1 else ''}"
        self.status.emit(msg + (f"; {skipped} couldn't be moved" if skipped else ""))

    def delete(self, rows: List[QModelIndex]) -> None:
        entries = [r.data(EntryRole) for r in rows if r.isValid()]
        if entries and self._confirm(entries):
            self._deleted(self.library.delete_forever(entries))

    def empty(self) -> None:
        entries = self._entries()
        if entries and self._confirm(entries, everything=True):
            self._deleted(self.library.empty_trash(kind=IMAGE))

    def _on_event(self, ev: dict) -> None:
        """Restores and deletes, made here or by a phone (images moved in come through ``add``)."""
        if ev["type"] == "images_restored":
            back = ev["restored"]
            thumbs = {str(e.path): self.items[str(e.path)].data(ThumbRole) for e, _p in back
                      if str(e.path) in self.items}
            self._take([e for e, _p in back])
            self.restored.emit([(str(p), thumbs.get(str(e.path))) for e, p in back])
        elif ev["type"] == "trash_deleted":
            self._take(ev["entries"])

    def _deleted(self, gone: List[Entry]) -> None:
        n = len(gone)
        self.status.emit(f"Deleted {n} image{'s' if n != 1 else ''} for good, freed "
                         f"{human_size(sum(e.size for e in gone))}")

    def _confirm(self, entries: List[Entry], everything: bool = False) -> bool:
        n = len(entries)
        what = (f"all {n} images" if n > 1 else "the image") if everything else \
            (f"{n} images" if n > 1 else "this image")
        size = human_size(sum(e.size for e in entries))
        box = QMessageBox(QMessageBox.Icon.Warning, "Delete for good",
                          f"Delete {what} for good? This frees {size}.\n\nThis can't be undone.", parent=self)
        ok = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        return box.clickedButton() is ok

    def _menu(self, pos) -> None:
        idx = self.grid.indexAt(pos)
        if not idx.isValid():
            return
        sel = self.grid.selectionModel()
        if not sel.isSelected(idx):
            sel.setCurrentIndex(idx, sel.SelectionFlag.ClearAndSelect)
        rows = self.grid.selected_rows()
        n = len(rows)
        suffix = f" {n} images" if n > 1 else ""
        m = QMenu(self)
        m.addAction(f"Restore{suffix}", lambda: self.restore(rows))
        m.addAction(f"Delete{suffix} for good…", lambda: self.delete(rows))
        m.addSeparator()
        path = idx.data(PathRole)
        m.addAction("Open in image viewer", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
        m.addAction("Open trash folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.trash.folder))))
        m.exec(self.grid.viewport().mapToGlobal(pos))
