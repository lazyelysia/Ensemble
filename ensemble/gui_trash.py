"""The Recently deleted page: images and chats sent to the trash (``trash``), to restore or delete
for good. An Images / Chats chip switches between the two lists; the header's buttons act on the
one shown.

Changes go through ``service.Library`` (the only writer of images and of deleting for good) and,
for restoring chats, ``chat_service.Chats``; the page follows both services' events. The window
moves images in (``add``, on ``images_trashed``); restored ones go back in its history
(``restored``, on ``images_restored``). Thumbnails come from the window's loader
(``load_thumbs``, answered through ``set_thumb``). Chats are listed from the trash itself
(``ChatTrashList``), reloaded on ``chat_trashed`` / ``chat_restored`` / ``trash_deleted``.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QModelIndex, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QImage, QPixmap, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QFrame, QHBoxLayout, QHeaderView, QMenu, QMessageBox,
                               QStackedWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import theme
from .trash import CHAT, IMAGE, Entry, ago, human_size
from .widgets import (ElidedLabel, PathRole, SeedRole, ThumbDelegate, ThumbGrid, ThumbRole, button, icon_button, label,
                      set_tone)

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
        self.chats = None                          # chat_service.Chats (set_chats)
        self.chat_list: Optional[ChatTrashList] = None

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
        self.restore_btn.clicked.connect(lambda: self.restore_chats() if self._on_chats() else
                                         self.restore(self.grid.selected_rows()))
        self.delete_btn = button("Delete", "trash", "danger", icon_color="#fca5a5")
        self.delete_btn.setToolTip("Delete the selected images for good (Delete)")
        self.delete_btn.clicked.connect(lambda: self.delete_chats() if self._on_chats() else
                                        self.delete(self.grid.selected_rows()))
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
        self.chips = QWidget()
        cl = QHBoxLayout(self.chips)
        cl.setContentsMargins(8, 0, 0, 6)
        cl.setSpacing(8)
        self.kind_group = QButtonGroup(self)
        self.images_chip = button("Images", variant="chip")
        self.chats_chip = button("Chats", variant="chip")
        for i, b in enumerate((self.images_chip, self.chats_chip)):
            b.setCheckable(True)
            self.kind_group.addButton(b, i)
            cl.addWidget(b)
        cl.addStretch(1)
        self.images_chip.setChecked(True)
        self.kind_group.idClicked.connect(lambda _i: self._kind_changed())
        self.chips.setVisible(False)
        hl.addWidget(self.chips)
        self.stack = QStackedWidget()
        images = QWidget()
        il = QVBoxLayout(images)
        il.setContentsMargins(0, 0, 0, 0)
        il.addWidget(self.grid)
        il.addWidget(self.empty_label, 1)
        self.stack.addWidget(images)
        hl.addWidget(self.stack, 1)
        v.addWidget(holder, 1)
        for sig in (self.model.rowsInserted, self.model.rowsRemoved, self.model.modelReset):
            sig.connect(lambda *_: self._update())
        self._update()

    # ------------------------------------------------------------------ contents
    def reload(self) -> None:
        self.model.clear()
        self.items.clear()
        entries = self.trash.entries(IMAGE)  # chats: ChatTrashList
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
        if self.chat_list is not None:
            self.chat_list.reload()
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
        self.images_chip.setText(f"Images · {n}")
        if self.chat_list is not None:
            self.chats_chip.setText(f"Chats · {self.chat_list.count()}")
        if self._on_chats():
            c = self.chat_list.count()
            size = human_size(sum(e.size for e in self.chat_list.entries()))
            self.sub.setText(f"{c} chat{'s' if c != 1 else ''} · {size} · {self.trash.folder} · restoring puts a "
                             "chat back under its character, memory and images included")
            has_sel = bool(self.chat_list.selected())
            self.restore_btn.setToolTip("Put the selected chats back under their characters")
            self.delete_btn.setToolTip("Delete the selected chats for good (Delete)")
            self.empty_btn.setToolTip("Delete every chat here for good")
            self.empty_btn.setEnabled(c > 0)
        else:
            size = human_size(sum(e.size for e in self._entries()))
            self.sub.setText(f"{n} image{'s' if n != 1 else ''} · {size} · {self.trash.folder}")
            has_sel = bool(self.grid.selectionModel().selectedIndexes())
            self.restore_btn.setToolTip("Put the selected images back where they were")
            self.delete_btn.setToolTip("Delete the selected images for good (Delete)")
            self.empty_btn.setToolTip("Delete every image here for good")
            self.empty_btn.setEnabled(not empty)
        self.restore_btn.setEnabled(has_sel)
        self.delete_btn.setEnabled(has_sel)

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
        if self._on_chats():
            entries = self.chat_list.entries()
            if entries and self._confirm(entries, everything=True, what="chat"):
                self._deleted(self.library.empty_trash(kind=CHAT), "chat")
            return
        entries = self._entries()
        if entries and self._confirm(entries, everything=True):
            self._deleted(self.library.empty_trash(kind=IMAGE))

    # ------------------------------------------------------------------ chats
    def set_chats(self, chats, events, characters) -> None:
        """Show trashed chats too: ``chats`` is ``chat_service.Chats``, ``events`` its events as a Qt signal,
        ``characters`` the current characters by id (for names)."""
        self.chats = chats
        events.event.connect(self._on_chat_event, Qt.ConnectionType.QueuedConnection)  # see gui_chat.ChatPage
        self.chat_list = ChatTrashList(self.trash, characters, chats)
        self.chat_list.restore.connect(self.restore_chats)
        self.chat_list.delete.connect(self.delete_chats)
        self.chat_list.changed.connect(self._update)
        self.stack.addWidget(self.chat_list)
        self.chips.setVisible(True)
        self.chat_list.reload()
        self._update()

    def _on_chats(self) -> bool:
        return self.chat_list is not None and self.chats_chip.isChecked()

    def show_chats(self) -> None:
        if self.chat_list is not None:
            self.chats_chip.setChecked(True)
            self._kind_changed()

    def _kind_changed(self) -> None:
        self.stack.setCurrentIndex(1 if self._on_chats() else 0)
        self._update()

    def _on_chat_event(self, ev: dict) -> None:
        if ev["type"] in ("chat_trashed", "chat_restored") and self.chat_list is not None:
            self.chat_list.reload()

    def restore_chats(self, entries: Optional[List[Entry]] = None) -> None:
        entries = entries if entries is not None else self.chat_list.selected()
        if not entries or self.chats is None:
            return
        try:
            back = self.chats.restore(entries)  # the list follows in _on_chat_event
        except OSError as err:
            QMessageBox.warning(self, "Restore", f"Couldn't restore the chat:\n{err}")
            return
        n, skipped = len(back), len(entries) - len(back)
        self.status.emit(f"Restored {n} chat{'s' if n != 1 else ''}" + (
            f"; {skipped} couldn't be (the character it belonged to isn't known)" if skipped else ""))

    def delete_chats(self, entries: Optional[List[Entry]] = None) -> None:
        entries = entries if entries is not None else self.chat_list.selected()
        if entries and self._confirm(entries, what="chat"):
            self._deleted(self.library.delete_forever(entries), "chat")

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
            if self.chat_list is not None and any(e.kind == CHAT for e in ev["entries"]):
                self.chat_list.reload()

    def _deleted(self, gone: List[Entry], what: str = "image") -> None:
        n = len(gone)
        self.status.emit(f"Deleted {n} {what}{'s' if n != 1 else ''} for good, freed "
                         f"{human_size(sum(e.size for e in gone))}")

    def _confirm(self, entries: List[Entry], everything: bool = False, what: str = "image") -> bool:
        n = len(entries)
        what = (f"all {n} {what}s" if n > 1 else f"the {what}") if everything else \
            (f"{n} {what}s" if n > 1 else f"this {what}")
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


# ====================================================================== chats
class ChatTrashList(QTreeWidget):
    """Trashed chats: title (and last line), character, messages, size and when, with a restore
    button on each row. Multi-select; Delete deletes for good (after asking)."""

    restore = Signal(list)   # [Entry]
    delete = Signal(list)
    changed = Signal()

    COLUMNS = ("Chat", "Character", "Messages", "Size", "Deleted", "")

    def __init__(self, trash, characters, chats) -> None:
        super().__init__()
        self.trash, self.characters, self.chats = trash, characters, chats
        self.setObjectName("chatTrash")
        self.setColumnCount(len(self.COLUMNS))
        self.setHeaderLabels(self.COLUMNS)
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setIconSize(QSize(36, 36))
        hdr = self.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for i, w in ((1, 200), (2, 90), (3, 90), (4, 100), (5, 48)):
            hdr.setSectionResizeMode(i, QHeaderView.ResizeMode.Fixed)
            self.setColumnWidth(i, w)
        hdr.setStretchLastSection(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemSelectionChanged.connect(self.changed)
        self.empty = label("Nothing here.\n\nChats you delete from the Chat page wait here until you restore them "
                           "or delete them for good.", 13, "muted", wrap=True)

    def entries(self) -> List[Entry]:
        return [self.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole) for i in range(self.topLevelItemCount())]

    def count(self) -> int:  # noqa: A003 (rows, as the chip shows)
        return self.topLevelItemCount()

    def selected(self) -> List[Entry]:
        return [it.data(0, Qt.ItemDataRole.UserRole) for it in self.selectedItems()]

    def reload(self) -> None:
        self.clear()
        from .gui_chat import avatar, gone_avatar
        chars = self.characters()
        now = time.time()
        for e in self.trash.entries(CHAT):
            c = chars.get(e.character)
            last = ""
            try:
                msgs = json.loads((e.path / "chat.json").read_text()).get("messages") or []
                if msgs:
                    last = " ".join(str(msgs[-1].get("content", "")).split())[:140]
            except (OSError, ValueError, AttributeError):
                pass
            if c is not None:
                who, pm = c.name, avatar(c.id, c.name, c.cover_path(), 36, 36, 9)
            else:
                name = e.character or "unknown"
                try:
                    name = self.chats.store().settings(e.character).name or name
                except (OSError, ValueError, LookupError):
                    pass
                who, pm = f"{name} · deleted character", gone_avatar(36, 36, 9)
            it = QTreeWidgetItem([e.title or "Untitled", who, str(e.messages), human_size(e.size), ago(e.deleted, now),
                                  ""])
            it.setData(0, Qt.ItemDataRole.UserRole, e)
            it.setIcon(0, pm)
            it.setFont(0, theme.font(13, QFont.Weight.DemiBold))
            it.setToolTip(0, (e.title or "Untitled") + (f"\n{last}" if last else ""))
            when = datetime.fromtimestamp(e.deleted).strftime("%Y-%m-%d %H:%M") if e.deleted else "?"
            it.setToolTip(4, f"Deleted {when}")
            if c is None:
                it.setForeground(1, QColor(theme.TEXT3))
            for col in (2, 3, 4):
                it.setFont(col, theme.font(12, mono=col != 4))
            self.addTopLevelItem(it)
            b = icon_button("reset", "Restore chat", size=32, icon_size=17, color=theme.ACCENT)
            b.clicked.connect(lambda _=False, e=e: self.restore.emit([e]))
            self.setItemWidget(it, 5, b)
        self.changed.emit()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Delete and self.selected():
            self.delete.emit(self.selected())
            return
        super().keyPressEvent(e)

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if not self.topLevelItemCount():
            from PySide6.QtGui import QPainter
            p = QPainter(self.viewport())
            p.setPen(QColor(theme.MUTED))
            p.setFont(theme.font(13))
            p.drawText(self.viewport().rect().adjusted(40, 0, -40, 0), Qt.AlignmentFlag.AlignCenter |
                       Qt.TextFlag.TextWordWrap, self.empty.text())
            p.end()

    def _menu(self, pos) -> None:
        it = self.itemAt(pos)
        if it is None:
            return
        if not it.isSelected():
            self.setCurrentItem(it)
        rows = self.selected()
        n = len(rows)
        suffix = f" {n} chats" if n > 1 else ""
        m = QMenu(self)
        m.addAction(f"Restore{suffix}", lambda: self.restore.emit(rows))
        m.addAction(f"Delete{suffix} for good…", lambda: self.delete.emit(rows))
        m.addSeparator()
        m.addAction("Open trash folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.trash.folder))))
        m.exec(self.viewport().mapToGlobal(pos))
