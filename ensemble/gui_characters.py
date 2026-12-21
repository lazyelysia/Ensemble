"""The Characters page: a roster of characters (cards), the selected character's sheet
(base prompt to copy, negative, LoRAs, outfits, its images, notes) and the editor dialog
(with ``OutfitsEditor`` for the character's outfits and, given ``chats``, the Chat section,
``gui_chat.ChatSettingsEditor``, saved to the character's ``chat/settings.toml``).
Double-clicking a card (or Enter) opens that character's gallery (``open_gallery``, shown by the window).

Characters are folders in the characters folder (see ``characters``); this page reads them
there and writes them through ``service.Library`` (the only writer), so the CLI's
``--character`` sees the same ones. The roster follows the library's events, so a change made
by a phone shows up too.
"""

from __future__ import annotations

import dataclasses
import html
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from PySide6.QtCore import QModelIndex, QRectF, QSize, QSortFilterProxyModel, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QGuiApplication, QImageReader, QKeySequence, QLinearGradient,
                           QPainter, QPainterPath, QPen, QPixmap, QShortcut, QStandardItem, QStandardItemModel)
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QMenu, QMessageBox,
                               QPlainTextEdit,
                               QScrollArea, QSplitter, QStyle, QStyledItemDelegate, QStyleOptionViewItem,
                               QVBoxLayout, QWidget)

from . import characters as chars
from . import theme
from .characters import Character, Outfit
from .settings import merge_chain, split_chain
from .widgets import (CharacterImages, CharacterRole, ElidedButton, ElidedLabel, LoraChain, PathRole, Switch,
                      ThumbDelegate, ThumbRole, button, display_name, field, icon_button, label, section_label,
                      set_tone)

IdRole = Qt.ItemDataRole.UserRole
CoverRole = Qt.ItemDataRole.UserRole + 1     # QPixmap or None
TaglineRole = Qt.ItemDataRole.UserRole + 2
CountRole = Qt.ItemDataRole.UserRole + 3     # images made with it
LoraRole = Qt.ItemDataRole.UserRole + 4      # has LoRAs
SearchRole = Qt.ItemDataRole.UserRole + 5


def load_cover(path: Optional[Path], size: int = 480) -> Optional[QPixmap]:
    if path is None:
        return None
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    s = reader.size()
    if s.isValid():
        reader.setScaledSize(s.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatioByExpanding))
    img = reader.read()
    return None if img.isNull() else QPixmap.fromImage(img)


def placeholder_cover(cid: str, name: str, w: int, h: int) -> QPixmap:
    """A gradient with the character's initial, its hue taken from the id."""
    dpr = 2.0
    pm = QPixmap(int(w * dpr), int(h * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    hue = zlib.crc32(cid.encode()) % 360
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    g = QLinearGradient(0, 0, w * 0.6, h)
    g.setColorAt(0, QColor.fromHsl(hue, 70, 78))
    g.setColorAt(1, QColor.fromHsl((hue + 35) % 360, 80, 30))
    p.fillRect(QRectF(0, 0, w, h), g)
    p.setPen(QColor(230, 235, 241, 150))
    p.setFont(theme.font(int(min(w, h) * 0.42), QFont.Weight.DemiBold, heading=True))
    p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, (name or "?")[:1].upper())
    p.end()
    return pm


def draw_cover(p: QPainter, r: QRectF, pm: QPixmap) -> None:
    pw, ph = pm.width() / pm.devicePixelRatio(), pm.height() / pm.devicePixelRatio()
    ta = r.width() / r.height()
    sw, sh = (ph * ta, ph) if pw / ph > ta else (pw, pw / ta)
    dpr = pm.devicePixelRatio()
    src = QRectF((pw - sw) / 2 * dpr, (ph - sh) / 2 * dpr, sw * dpr, sh * dpr)
    p.drawPixmap(r, pm, src)


class CharacterDelegate(QStyledItemDelegate):
    """Roster card: cover (4:5), name and tagline, image count and a LoRA badge."""

    SIZE = QSize(204, 316)

    def sizeHint(self, option, index) -> QSize:
        return self.SIZE

    def paint(self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(option.rect).adjusted(6, 6, -6, -6)
        card = QPainterPath()
        card.addRoundedRect(r, 14, 14)
        p.fillPath(card, QColor(theme.CARD))
        cover = QRectF(r.left(), r.top(), r.width(), r.width() * 5 / 4)
        p.setClipPath(card)
        pm = index.data(CoverRole)
        cid, name = index.data(IdRole) or "", index.data(Qt.ItemDataRole.DisplayRole) or ""
        draw_cover(p, cover, pm if pm is not None else placeholder_cover(cid, name, int(cover.width()),
                                                                          int(cover.height())))
        p.setClipping(False)

        count = index.data(CountRole) or 0
        self._badge(p, QRectF(cover.left() + 8, cover.bottom() - 26, 0, 18),
                    f"{count} image{'s' if count != 1 else ''}", False)
        if index.data(LoraRole):
            self._badge(p, QRectF(cover.right() - 8, cover.top() + 8, 0, 18), "LoRA", True)

        text = QRectF(r.left() + 12, cover.bottom() + 10, r.width() - 24, r.bottom() - cover.bottom() - 16)
        p.setPen(QColor(theme.TEXT))
        p.setFont(theme.font(16, QFont.Weight.DemiBold, heading=True))
        fm = p.fontMetrics()
        p.drawText(QRectF(text.left(), text.top(), text.width(), 22), Qt.AlignmentFlag.AlignLeft,
                   fm.elidedText(name, Qt.TextElideMode.ElideRight, int(text.width())))
        p.setPen(QColor(theme.MUTED))
        p.setFont(theme.font(12))
        fm = p.fontMetrics()
        p.drawText(QRectF(text.left(), text.top() + 26, text.width(), 18), Qt.AlignmentFlag.AlignLeft,
                   fm.elidedText(index.data(TaglineRole) or "", Qt.TextElideMode.ElideRight, int(text.width())))

        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if selected:
            p.setPen(QPen(QColor(45, 212, 191, 50), 6))
            p.drawPath(card)
            p.setPen(QPen(QColor(theme.ACCENT), 2))
        else:
            p.setPen(QPen(QColor("#3a4656" if hover else theme.CARD_BORDER), 1))
        p.drawPath(card)
        p.restore()

    @staticmethod
    def _badge(p: QPainter, at: QRectF, text: str, accent: bool) -> None:
        p.setFont(theme.font(10, QFont.Weight.DemiBold if accent else QFont.Weight.Medium, mono=not accent))
        w = p.fontMetrics().horizontalAdvance(text) + 12
        box = QRectF(at.left() - (w if accent else 0), at.top(), w, at.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT) if accent else QColor(11, 14, 18, 190))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(QColor(theme.ON_ACCENT if accent else theme.TEXT_BODY))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class RosterFilter(QSortFilterProxyModel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.words: List[str] = []
        self.lora_only = False

    def update(self, words: Optional[List[str]] = None, lora_only: Optional[bool] = None) -> None:
        def change() -> None:
            if words is not None:
                self.words = words
            if lora_only is not None:
                self.lora_only = lora_only
        if hasattr(self, "beginFilterChange"):  # Qt 6.10+
            self.beginFilterChange()
            change()
            self.endFilterChange(QSortFilterProxyModel.Direction.Rows)
        else:
            change()
            self.invalidateFilter()

    def filterAcceptsRow(self, row: int, parent: QModelIndex) -> bool:  # noqa: N802 (Qt API)
        idx = self.sourceModel().index(row, 0, parent)
        if self.lora_only and not idx.data(LoraRole):
            return False
        hay = idx.data(SearchRole) or ""
        return all(w in hay for w in self.words)


def code_label() -> QLabel:
    lab = QLabel()
    lab.setObjectName("code")
    lab.setFont(theme.font(12, mono=True))
    lab.setWordWrap(True)
    lab.setMinimumWidth(1)   # a long unbroken token must not widen the sheet past the window
    lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


# ====================================================================== page
class CharactersPage(QWidget):
    generate_with = Signal(str)   # character id
    generate_outfit = Signal(str, str)  # character id, outfit id
    open_gallery = Signal(str)    # character id
    open_image = Signal(str)      # image path
    open_chat = Signal(str)       # character id: the Chat page, on its newest chat
    status = Signal(str)
    changed = Signal()            # characters added, edited or removed

    def __init__(self, history: QStandardItemModel, current_image: Callable[[], Optional[str]], library,
                 events) -> None:
        """``library``: ``service.Library``; ``events``: its events as a Qt signal (``gui.LibraryEvents``)."""
        super().__init__()
        self.library = library
        events.event.connect(self._on_event)
        self.history = history
        self.current_image = current_image
        self.folder = Path("characters")
        self.chars: Dict[str, Character] = {}
        self.items: Dict[str, QStandardItem] = {}
        self.template: Optional[str] = None
        self.lora_names: List[str] = []
        self.selected: Optional[str] = None
        self.chats = None             # chat_service.Chats, set by the window: the editor's Chat section
        self.model = QStandardItemModel(self)
        self.proxy = RosterFilter(self)
        self.proxy.setSourceModel(self.model)
        self._counts_timer = QTimer(self, singleShot=True, interval=300)
        self._counts_timer.timeout.connect(self._refresh_counts)
        history.rowsInserted.connect(self.history_changed)
        history.rowsRemoved.connect(self.history_changed)
        history.dataChanged.connect(lambda *_: self.history_changed())

        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        # The sheet's width is the user's: drag the line between it and the roster (saved on exit).
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self._build_roster())
        self.split.addWidget(self._build_sheet())
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.setSizes([900, 390])
        h.addWidget(self.split)

    # ------------------------------------------------------------------ layout
    def _build_roster(self) -> QWidget:
        main = QWidget()
        mv = QVBoxLayout(main)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(0)
        header = QFrame()
        header.setObjectName("galleryHeader")
        hv = QVBoxLayout(header)
        hv.setContentsMargins(28, 22, 28, 16)
        hv.setSpacing(16)
        top = QHBoxLayout()
        top.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(4)
        titles.addWidget(label("Characters", 30, weight=QFont.Weight.DemiBold, heading=True))
        self.sub = ElidedLabel("", Qt.TextElideMode.ElideMiddle)
        self.sub.setFont(theme.font(13))
        set_tone(self.sub, "label")
        titles.addWidget(self.sub)
        top.addLayout(titles, 1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search names, tags, prompts")
        self.search.addAction(theme.icon("search", theme.TEXT3, size=16), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(280)
        self.search.setAccessibleName("Search characters")
        self.search.textChanged.connect(lambda t: self.proxy.update(words=t.lower().split()))
        new = button("New character", "plus", "primary", icon_color=theme.ON_ACCENT)
        new.clicked.connect(lambda: self.new_character())
        top.addWidget(self.search, 0, Qt.AlignmentFlag.AlignBottom)
        top.addWidget(new, 0, Qt.AlignmentFlag.AlignBottom)
        hv.addLayout(top)
        chips = QHBoxLayout()
        chips.setSpacing(8)
        self.chip_all = button("All", variant="chip")
        self.chip_lora = button("With LoRA", variant="chip")
        for b in (self.chip_all, self.chip_lora):
            b.setCheckable(True)
            b.setAutoExclusive(True)
            chips.addWidget(b)
        self.chip_all.setChecked(True)
        self.chip_lora.toggled.connect(lambda on: self.proxy.update(lora_only=on))
        chips.addStretch(1)
        hv.addLayout(chips)
        mv.addWidget(header)

        self.roster = QListView()
        self.roster.setObjectName("roster")
        self.roster.setModel(self.proxy)
        self.roster.setItemDelegate(CharacterDelegate(self.roster))
        self.roster.setViewMode(QListView.ViewMode.IconMode)
        self.roster.setResizeMode(QListView.ResizeMode.Adjust)
        self.roster.setMovement(QListView.Movement.Static)
        self.roster.setUniformItemSizes(True)
        self.roster.setSpacing(4)
        self.roster.setMouseTracking(True)
        self.roster.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.roster.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.roster.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.roster.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.roster.customContextMenuRequested.connect(self._roster_menu)
        self.roster.selectionModel().currentChanged.connect(
            lambda cur, _prev: self.select(cur.data(IdRole) if cur.isValid() else None, sync=False))
        # A single click only selects (showing the sheet); double-click or Enter opens the gallery.
        # Not `activated`: some styles fire it on a single click.
        self.roster.doubleClicked.connect(lambda idx: self.open_gallery.emit(idx.data(IdRole)))
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            QShortcut(QKeySequence(key), self.roster, self._open_current_gallery,
                      context=Qt.ShortcutContext.WidgetShortcut)
        self.roster.setToolTip("Click a character to select it; double-click to open its gallery")
        self.roster_empty = label("No characters yet.\n\nCreate one with New character, or right-click an image "
                                  "and choose New character from image.", 13, "muted", wrap=True)
        self.roster_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        holder = QWidget()
        gh = QVBoxLayout(holder)
        gh.setContentsMargins(20, 14, 12, 12)
        gh.addWidget(self.roster)
        gh.addWidget(self.roster_empty, 1)
        mv.addWidget(holder, 1)
        return main

    def _open_current_gallery(self) -> None:
        idx = self.roster.currentIndex()
        if idx.isValid():
            self.open_gallery.emit(idx.data(IdRole))

    def _build_sheet(self) -> QFrame:
        drawer = QFrame()
        drawer.setObjectName("panel")
        drawer.setMinimumWidth(320)
        drawer.setMaximumWidth(820)
        dv = QVBoxLayout(drawer)
        dv.setContentsMargins(0, 0, 0, 0)
        dv.setSpacing(0)
        dh = QFrame()
        dh.setObjectName("drawerHeader")
        dhl = QHBoxLayout(dh)
        dhl.setContentsMargins(16, 10, 10, 10)
        dhl.setSpacing(2)
        self.file_label = ElidedLabel("", Qt.TextElideMode.ElideMiddle)
        self.file_label.setFont(theme.font(12, mono=True))
        set_tone(self.file_label, "label")
        self.edit_btn = icon_button("edit", "Edit character")
        self.edit_btn.clicked.connect(lambda: self.edit(self.selected))
        self.more_btn = icon_button("more", "More actions")
        self.more_btn.clicked.connect(lambda: self._sheet_menu(self.more_btn.mapToGlobal(self.more_btn.rect().bottomLeft())))
        dhl.addWidget(self.file_label, 1)
        dhl.addWidget(self.edit_btn)
        dhl.addWidget(self.more_btn)
        dv.addWidget(dh)

        body = QWidget()
        body.setObjectName("form")
        bv = QVBoxLayout(body)
        bv.setContentsMargins(16, 16, 16, 16)
        bv.setSpacing(18)
        self.sheet_empty = label("Select a character to see its prompt, LoRAs and images.", 12, "muted", wrap=True)
        bv.addWidget(self.sheet_empty)
        self.sheet = QWidget()
        sv = QVBoxLayout(self.sheet)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(18)

        head = QHBoxLayout()
        head.setSpacing(14)
        self.cover = QLabel()
        self.cover.setObjectName("cover")
        self.cover.setFixedSize(112, 150)
        self.cover.setAlignment(Qt.AlignmentFlag.AlignCenter)
        head.addWidget(self.cover, 0, Qt.AlignmentFlag.AlignBottom)
        names = QVBoxLayout()
        names.setSpacing(6)
        names.addStretch(1)
        self.name = label("", 24, weight=QFont.Weight.DemiBold, heading=True, wrap=True)
        self.desc = label("", 12, "secondary", wrap=True)
        self.tags = label("", 11, "label", wrap=True)
        for lab in (self.name, self.desc, self.tags):
            lab.setMinimumWidth(1)   # wrap, but never hold the sheet wider than its splitter share
        names.addWidget(self.name)
        names.addWidget(self.desc)
        names.addWidget(self.tags)
        head.addLayout(names, 1)
        sv.addLayout(head)

        acts = QHBoxLayout()
        acts.setSpacing(8)
        self.gen_btn = ElidedButton("Generate with")
        self.gen_btn.setIcon(theme.icon("sparkles", theme.ON_ACCENT, size=16))
        self.gen_btn.setIconSize(QSize(16, 16))
        self.gen_btn.setProperty("variant", "primary")
        self.gen_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.gen_btn.setToolTip("Make this the active character and go to Generate")
        self.gen_btn.clicked.connect(lambda: self.selected and self.generate_with.emit(self.selected))
        full = button("Full prompt", "copy")
        full.setToolTip("Copy the base prompt (and the default outfit's) with the quality template appended, "
                        "ready to paste elsewhere")
        full.clicked.connect(self._copy_full)
        chat = button("Chat", "chat")
        chat.setToolTip("Open this character's newest chat, or a new one if it has none")
        chat.clicked.connect(lambda: self.selected and self.open_chat.emit(self.selected))
        acts.addWidget(self.gen_btn, 1)
        acts.addWidget(chat)
        acts.addWidget(full)
        sv.addLayout(acts)

        def section(title: str, copy_tip: Optional[str], fn=None):
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(8)
            row = QHBoxLayout()
            row.addWidget(section_label(title))
            row.addStretch(1)
            if copy_tip:
                b = icon_button("copy", copy_tip, size=30, icon_size=15)
                b.clicked.connect(fn)
                row.addWidget(b)
            v.addLayout(row)
            sv.addWidget(box)
            return box, v

        _, v = section("Base prompt", "Copy base prompt", lambda: self._copy("prompt", "base prompt"))
        self.prompt = code_label()
        v.addWidget(self.prompt)
        self.neg_box, v = section("Negative additions", "Copy negative additions",
                                  lambda: self._copy("negative", "negative additions"))
        self.negative = code_label()
        set_tone(self.negative, "secondary")
        v.addWidget(self.negative)
        self.lora_box, v = section("LoRAs", None)
        self.loras = QLabel()
        self.loras.setObjectName("code")
        self.loras.setFont(theme.font(12, mono=True))
        self.loras.setTextFormat(Qt.TextFormat.RichText)
        self.loras.setWordWrap(True)
        self.loras.setMinimumWidth(1)
        v.addWidget(self.loras)
        v.addWidget(label("Added to the front of the LoRA chain while this is the active character.", 12,
                          "muted", wrap=True))
        self.outfits_box, v = section("Outfits", None)
        self.outfits_title = self.outfits_box.findChild(QLabel)
        self.outfit_list = QVBoxLayout()
        self.outfit_list.setSpacing(8)
        v.addLayout(self.outfit_list)
        self.outfits_empty = label("No outfits yet. Add one per look (clothing, accessories) to pick it when "
                                   "generating.", 12, "muted", wrap=True)
        v.addWidget(self.outfits_empty)
        self.outfit_add_btn = button("Add outfit", "plus", "small")
        self.outfit_add_btn.setToolTip("Open the editor with a new outfit")
        self.outfit_add_btn.clicked.connect(lambda: self.edit(self.selected, add_outfit=True))
        v.addWidget(self.outfit_add_btn, 0, Qt.AlignmentFlag.AlignLeft)

        imgs, v = section("Images", None)
        self.images_title = imgs.findChild(QLabel)
        self.images = QListView()
        self.images.setObjectName("charImages")
        self.image_proxy = CharacterImages(self)
        self.image_proxy.setSourceModel(self.history)
        self.images.setModel(self.image_proxy)
        self.images.setItemDelegate(ThumbDelegate(QSize(86, 108), parent=self.images))
        self.images.setViewMode(QListView.ViewMode.IconMode)
        self.images.setResizeMode(QListView.ResizeMode.Adjust)
        self.images.setMovement(QListView.Movement.Static)
        self.images.setUniformItemSizes(True)
        self.images.setFixedHeight(232)
        self.images.setMouseTracking(True)
        self.images.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.images.setToolTip("Click to open in the viewer")
        self.images.clicked.connect(lambda idx: self.open_image.emit(idx.data(PathRole)))
        self.images_empty = label("No images yet. Images made with this character show up here.", 12, "muted",
                                  wrap=True)
        v.addWidget(self.images)
        v.addWidget(self.images_empty)
        self.gallery_btn = button("Open gallery", "grid", "small")
        self.gallery_btn.setToolTip("All of this character's images, refined ones first (or double-click its card)")
        self.gallery_btn.clicked.connect(lambda: self.selected and self.open_gallery.emit(self.selected))
        v.addWidget(self.gallery_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.notes_box, v = section("Notes", None)
        self.notes = label("", 13, "secondary", wrap=True)
        self.notes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.notes)
        bv.addWidget(self.sheet)
        bv.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        dv.addWidget(scroll, 1)
        return drawer

    # ------------------------------------------------------------------ data
    def set_folder(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.reload()

    def set_template(self, template: Optional[str]) -> None:
        self.template = template

    def set_lora_names(self, names: List[str]) -> None:
        self.lora_names = list(names)

    def all(self) -> List[Character]:
        return sorted(self.chars.values(), key=lambda c: c.name.lower())

    def get(self, cid: Optional[str]) -> Optional[Character]:
        return self.chars.get(cid) if cid else None

    def reload(self, select: Optional[str] = None) -> None:
        found, errors = chars.load_all(self.folder)
        self.chars = {c.id: c for c in found}
        keep = select or self.selected
        self.model.clear()
        self.items = {}
        for c in found:
            item = QStandardItem(c.name)
            item.setEditable(False)
            item.setData(c.id, IdRole)
            item.setData(c.description or c.prompt, TaglineRole)
            item.setData(bool(c.loras), LoraRole)
            item.setData(c.search_text(), SearchRole)
            item.setData(load_cover(c.cover_path()), CoverRole)
            item.setToolTip(f"{c.name}\n{c.prompt}")
            self.model.appendRow(item)
            self.items[c.id] = item
        n = len(found)
        self.sub.setText(f"{n} character{'s' if n != 1 else ''} in {self.folder} · "
                         f"use from the CLI with --character")
        self.roster.setVisible(bool(found))
        self.roster_empty.setVisible(not found)
        self._refresh_counts()
        self.select(keep if keep in self.chars else (found[0].id if found else None))
        if errors:
            self.status.emit("Couldn't read: " + "; ".join(errors))
        self.changed.emit()

    def history_changed(self) -> None:
        self._counts_timer.start()

    def _refresh_counts(self) -> None:
        counts: Dict[str, int] = {}
        latest: Dict[str, QPixmap] = {}
        for row in range(self.history.rowCount()):
            idx = self.history.index(row, 0)
            cid = idx.data(CharacterRole)
            if cid:
                counts[cid] = counts.get(cid, 0) + 1
                pm = idx.data(ThumbRole)
                if cid not in latest and pm is not None:
                    latest[cid] = pm
        for cid, item in self.items.items():
            item.setData(counts.get(cid, 0), CountRole)
            c = self.chars[cid]
            if c.cover_path() is None:  # no cover set: show its newest image
                item.setData(latest.get(cid), CoverRole)
        if self.selected:
            n = counts.get(self.selected, 0)
            self.images_title.setText(f"IMAGES · {n}" if n else "IMAGES")
            self.images.setVisible(bool(n))
            self.images_empty.setVisible(not n)
            self._show_cover(self.chars.get(self.selected))

    # ------------------------------------------------------------------ selection
    def select(self, cid: Optional[str], sync: bool = True) -> None:
        self.selected = cid if cid in self.chars else None
        c = self.get(self.selected)
        if sync:
            item = self.items.get(self.selected) if self.selected else None
            idx = self.proxy.mapFromSource(item.index()) if item else QModelIndex()
            sel = self.roster.selectionModel()
            sel.blockSignals(True)
            if idx.isValid():
                self.roster.setCurrentIndex(idx)
                self.roster.scrollTo(idx)
            else:
                sel.clear()
            sel.blockSignals(False)
            self.roster.viewport().update()
        self.sheet.setVisible(c is not None)
        self.sheet_empty.setVisible(c is None)
        for b in (self.edit_btn, self.more_btn):
            b.setEnabled(c is not None)
        self.image_proxy.set_character(self.selected)
        if c is None:
            self.file_label.setText("")
            return
        self.file_label.setText(str(c.path) if c.path else "")
        self.name.setText(c.name)
        self.desc.setText(c.description)
        self.desc.setVisible(bool(c.description))
        self.tags.setText("  ·  ".join(c.tags))
        self.tags.setVisible(bool(c.tags))
        self.name.setToolTip(c.name)
        self.gen_btn.setText(f"Generate with {c.name}")
        self.prompt.setText(c.prompt or "(empty)")
        self.negative.setText(c.negative)
        self.neg_box.setVisible(bool(c.negative))
        self.loras.setText("<br>".join(
            f"{html.escape(display_name(n))} &nbsp;<span style='color:{theme.ACCENT_TEXT}'>{w:.2f}</span>" if on else
            f"<span style='color:{theme.DISABLED}'>{html.escape(display_name(n))} &nbsp;{w:.2f} &nbsp;off</span>"
            for n, w, on in merge_chain(c.loras, c.disabled_loras)))
        self.lora_box.setVisible(bool(c.loras or c.disabled_loras))
        self._show_outfits(c)
        self.notes.setText(c.notes)
        self.notes_box.setVisible(bool(c.notes))
        self._refresh_counts()

    def _show_outfits(self, c: Character) -> None:
        while self.outfit_list.count():
            w = self.outfit_list.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        self.outfits_empty.setVisible(not c.outfits)
        self.outfits_title.setText(f"OUTFITS · {len(c.outfits)}" if c.outfits else "OUTFITS")
        for o in c.outfits:
            row = QFrame()
            row.setObjectName("loraRow")
            rv = QVBoxLayout(row)
            rv.setContentsMargins(12, 8, 6, 10)
            rv.setSpacing(4)
            top = QHBoxLayout()
            top.setSpacing(6)
            name = ElidedLabel(o.name)
            name.setFont(theme.font(13, QFont.Weight.DemiBold))
            set_tone(name, "strong")
            top.addWidget(name, 1)
            if o.id == c.default_outfit:
                badge = label("default", 11, weight=QFont.Weight.DemiBold)
                badge.setObjectName("badge")
                top.addWidget(badge)
            cp = icon_button("copy", f"Copy the {o.name} prompt", size=28, icon_size=14)
            cp.clicked.connect(lambda _=False, o=o: (QGuiApplication.clipboard().setText(o.prompt),
                                                     self.status.emit(f"Copied the {o.name} outfit prompt")))
            gen = icon_button("sparkles", f"Generate with {c.name} in {o.name}", size=28, icon_size=14)
            gen.clicked.connect(lambda _=False, oid=o.id: self.generate_outfit.emit(c.id, oid))
            top.addWidget(cp)
            top.addWidget(gen)
            rv.addLayout(top)
            text = label(o.prompt or "(no prompt)", 12, "secondary", wrap=True, mono=True)
            text.setMinimumWidth(1)
            text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            rv.addWidget(text)
            extra = []
            if o.negative:
                extra.append(f"negative: {html.escape(o.negative)}")
            on = [f"{html.escape(display_name(n))} <span style='color:{theme.ACCENT_TEXT}'>{w:.2f}</span>"
                  for n, w in o.loras]
            if on:
                extra.append("LoRAs: " + ", ".join(on))
            if extra:
                more = label("", 11, "muted", wrap=True, mono=True)
                more.setTextFormat(Qt.TextFormat.RichText)
                more.setText("<br>".join(extra))
                more.setMinimumWidth(1)
                rv.addWidget(more)
            self.outfit_list.addWidget(row)

    def _show_cover(self, c: Optional[Character]) -> None:
        if c is None:
            return
        w, h = self.cover.width(), self.cover.height()
        pm = self.items[c.id].data(CoverRole) if c.id in self.items else None
        if pm is None:
            pm = placeholder_cover(c.id, c.name, w, h)
        out = QPixmap(int(w * 2), int(h * 2))
        out.setDevicePixelRatio(2.0)
        out.fill(Qt.GlobalColor.transparent)
        p = QPainter(out)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, w, h), 12, 12)
        p.setClipPath(path)
        draw_cover(p, QRectF(0, 0, w, h), pm)
        p.end()
        self.cover.setPixmap(out)

    # ------------------------------------------------------------------ actions
    def _copy(self, attr: str, what: str) -> None:
        c = self.get(self.selected)
        if c and getattr(c, attr):
            QGuiApplication.clipboard().setText(getattr(c, attr))
            self.status.emit(f"Copied {c.name}'s {what}")

    def _copy_full(self) -> None:
        c = self.get(self.selected)
        if c:
            QGuiApplication.clipboard().setText(c.full_prompt(self.template, c.default()))
            what = [w for w, on in ((f"the {c.default().name} outfit" if c.default() else "", True),
                                    ("the quality template", bool(self.template))) if on and w]
            self.status.emit(f"Copied {c.name}'s full prompt" + (f" (with {' and '.join(what)})" if what else ""))

    def new_character(self, prefill: Optional[Character] = None, cover_from: Optional[str] = None) -> None:
        base = prefill or Character(id="", name="")
        dlg = CharacterDialog(self, base, self.lora_names, self.current_image, cover_from=cover_from, new=True,
                              chats=self.chats, characters=self.all())
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._save(dlg)

    def edit(self, cid: Optional[str], add_outfit: bool = False, chat: bool = False) -> None:
        """Open the editor; ``add_outfit`` starts it on a new outfit, scrolled to the Outfits section;
        ``chat`` scrolls it to the Chat section."""
        c = self.get(cid)
        if c is None:
            return
        dlg = CharacterDialog(self, c, self.lora_names, self.current_image, add_outfit=add_outfit,
                              chats=self.chats, show_chat=chat, characters=self.all())
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._save(dlg)

    def _save(self, dlg: "CharacterDialog") -> None:
        c = dlg.result_character()
        try:  # the roster reloads (and selects it) in _on_event
            c = self.library.save_character(c, self.folder, cover_source=dlg.cover_source or None,
                                            remove_cover=dlg.cover_removed)
        except OSError as e:
            QMessageBox.warning(self, "Save character", f"Couldn't save {c.name}:\n{e}")
            return
        ed = dlg.chat_editor
        if ed is not None and self.chats is not None:
            try:  # saved when edited, or to keep the copy of the name in step
                old = self.chats.settings(c.id) if self.chats.store().has_settings(c.id) else None
                if ed.touched() or (old is not None and old.name != c.name):
                    self.chats.save_settings(c.id, dataclasses.replace(ed.result(), name=c.name))
                    self.changed.emit()   # after the character's own event: an open chat shows the new settings
            except (OSError, ValueError, LookupError) as e:
                QMessageBox.warning(self, "Save chat settings", f"Couldn't save {c.name}'s chat settings:\n{e}")
        self.status.emit(f"Saved {c.name} to {c.path}")

    def _on_event(self, ev: dict) -> None:
        """A character saved or deleted, here (the saved one gets selected) or by a phone."""
        if ev["type"] == "character_saved":
            self.reload(select=ev["character"].id if ev["source"] == "desktop" else None)
        elif ev["type"] == "character_deleted":
            if ev["source"] == "desktop" or self.selected == ev["character"].id:
                self.selected = None
            self.reload()

    def delete(self, cid: Optional[str]) -> None:
        c = self.get(cid)
        if c is None:
            return
        box = QMessageBox(QMessageBox.Icon.Question, "Delete character",
                          f"Delete {c.name}?\n\nThis removes {c.id}/{chars.FILE} and its cover. Images made "
                          f"with it are kept (in {c.id}/{chars.OUTPUT}).", parent=self)
        box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.buttonRole(box.clickedButton()) != QMessageBox.ButtonRole.DestructiveRole:
            return
        try:
            self.library.delete_character(c)  # the roster reloads in _on_event
        except OSError as e:
            QMessageBox.warning(self, "Delete character", str(e))
            return
        self.status.emit(f"Deleted {c.name}")

    def duplicate(self, cid: Optional[str]) -> None:
        c = self.get(cid)
        if c is None:
            return
        copy = dataclasses.replace(c, id="", name=f"{c.name} (copy)", path=None, cover=None)
        self.new_character(copy, cover_from=str(c.cover_path()) if c.cover_path() else None)

    def set_cover_from(self, cid: Optional[str], image: Optional[str]) -> None:
        c = self.get(cid)
        if c is None or not image:
            return
        try:
            c = self.library.set_cover(c, Path(image), self.folder)  # the roster reloads in _on_event
        except OSError as e:
            QMessageBox.warning(self, "Set cover", str(e))
            return
        self.status.emit(f"{c.name}'s cover set to {Path(image).name}")

    def _sheet_menu(self, pos, cid: Optional[str] = None) -> None:
        cid = cid or self.selected
        c = self.get(cid)
        if c is None:
            return
        m = QMenu(self)
        m.addAction("Open gallery", lambda: self.open_gallery.emit(c.id))
        m.addAction("Generate with", lambda: self.generate_with.emit(c.id))
        m.addAction("Chat", lambda: self.open_chat.emit(c.id))
        if c.outfits:
            sub = m.addMenu("Generate in outfit")
            for o in c.outfits:
                sub.addAction(o.name, lambda oid=o.id: self.generate_outfit.emit(c.id, oid))
        m.addAction("Edit…", lambda: self.edit(c.id))
        if self.chats is not None:
            m.addAction("Chat settings…", lambda: self.edit(c.id, chat=True))
        m.addAction("Duplicate…", lambda: self.duplicate(c.id))
        img = self.current_image()
        a = m.addAction(f"Use {Path(img).name if img else 'the selected image'} as cover",
                        lambda: self.set_cover_from(c.id, img))
        a.setEnabled(bool(img))
        m.addSeparator()
        m.addAction("Copy base prompt", lambda: (QGuiApplication.clipboard().setText(c.prompt),
                                                 self.status.emit(f"Copied {c.name}'s base prompt")))
        m.addAction("Copy full prompt", lambda: (QGuiApplication.clipboard().setText(c.full_prompt(self.template,
                                                                                                c.default())),
                                                 self.status.emit(f"Copied {c.name}'s full prompt")))
        m.addAction("Copy CLI flag", lambda: (QGuiApplication.clipboard().setText(f"--character {c.id}"),
                                              self.status.emit("Copied --character " + c.id)))
        if c.path:
            m.addAction("Open file", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(c.path))))
            m.addAction("Open folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(c.folder))))
        m.addSeparator()
        m.addAction("Delete…", lambda: self.delete(c.id))
        m.exec(pos)

    def _roster_menu(self, pos) -> None:
        idx = self.roster.indexAt(pos)
        if idx.isValid():
            self.select(idx.data(IdRole))
            self._sheet_menu(self.roster.viewport().mapToGlobal(pos))
        else:
            m = QMenu(self)
            m.addAction("New character…", lambda: self.new_character())
            m.addAction("Open characters folder",
                        lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))))
            m.addAction("Reload", lambda: self.reload())
            m.exec(self.roster.viewport().mapToGlobal(pos))


# ====================================================================== editor
class CharacterDialog(QDialog):
    def __init__(self, parent: QWidget, char: Character, lora_names: List[str],
                 current_image: Callable[[], Optional[str]], cover_from: Optional[str] = None,
                 new: bool = False, add_outfit: bool = False, chats=None, show_chat: bool = False,
                 characters: Sequence[Character] = ()) -> None:
        super().__init__(parent)
        self.char = char
        self.current_image = current_image
        self.cover_source: Optional[str] = cover_from  # image to copy in as the cover
        self.cover_removed = False
        self.setWindowTitle("New character" if new else f"Edit {char.name}")
        self.resize(720, 880)

        form = QWidget()
        form.setObjectName("form")
        v = QVBoxLayout(form)
        v.setContentsMargins(22, 20, 22, 12)
        v.setSpacing(14)

        top = QHBoxLayout()
        top.setSpacing(16)
        cover_col = QVBoxLayout()
        cover_col.setSpacing(6)
        self.cover = QLabel()
        self.cover.setObjectName("cover")
        self.cover.setFixedSize(132, 176)
        self.cover.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cover_col.addWidget(self.cover)
        cov_btn = button("Cover", "image", "small")
        cov_menu = QMenu(cov_btn)
        cov_menu.aboutToShow.connect(lambda: self._fill_cover_menu(cov_menu))
        cov_btn.setMenu(cov_menu)
        cover_col.addWidget(cov_btn)
        cover_col.addStretch(1)
        top.addLayout(cover_col)
        fields_col = QVBoxLayout()
        fields_col.setSpacing(12)
        self.name = QLineEdit(char.name)
        self.name.setPlaceholderText("Nyx")
        self.name.textChanged.connect(lambda _t: self._update_cover())
        self.desc = QLineEdit(char.description)
        self.desc.setPlaceholderText("One line, shown on the card")
        self.tags = QLineEdit(", ".join(char.tags))
        self.tags.setPlaceholderText("original, urban")
        fields_col.addWidget(field("Name", self.name))
        fields_col.addWidget(field("Description", self.desc))
        fields_col.addWidget(field("Tags", self.tags))
        fields_col.addStretch(1)
        top.addLayout(fields_col, 1)
        v.addLayout(top)

        self.prompt = QPlainTextEdit(char.prompt)
        self.prompt.setPlaceholderText("1girl, silver hair, red eyes")
        self.prompt.setFixedHeight(110)
        self.prompt.setFont(theme.font(13, mono=True))
        v.addWidget(field("Base prompt (goes before the outfit and scene prompts; clothing goes in outfits)",
                          self.prompt))
        self.negative = QPlainTextEdit(char.negative)
        self.negative.setPlaceholderText("Optional: added to the negative prompt, e.g. blonde hair, blue eyes")
        self.negative.setFixedHeight(64)
        self.negative.setFont(theme.font(13, mono=True))
        v.addWidget(field("Negative additions", self.negative))
        self.loras = LoraChain("LoRAs", "No LoRAs. A character LoRA goes first in the chain.")
        self.loras.set_names(lora_names)
        self.loras.set_full_chain(merge_chain(char.loras, char.disabled_loras))
        v.addWidget(self.loras)
        self.outfits = OutfitsEditor(char.outfits, char.default_outfit, lora_names)
        v.addWidget(self.outfits)
        self.notes = QPlainTextEdit(char.notes)
        self.notes.setPlaceholderText("Anything worth remembering: strengths that work, references")
        self.notes.setFixedHeight(80)
        v.addWidget(field("Notes", self.notes))
        self.chat_editor = None
        if chats is not None:
            from .gui_chat import ChatSettingsEditor  # gui_chat imports this module
            try:
                cs = chats.settings(char.id) if char.id else None
            except (OSError, ValueError, LookupError):
                cs = None
            from .chat import ChatSettings
            self.chat_editor = ChatSettingsEditor(cs or ChatSettings(name=char.name), chats.config(), char.id,
                                                  characters)
            v.addWidget(self.chat_editor)
        v.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setProperty("variant", "primary")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(scroll, 1)
        bl = QHBoxLayout()
        bl.setContentsMargins(22, 12, 22, 18)
        bl.addWidget(buttons)
        outer.addLayout(bl)
        self._update_cover()
        self.name.setFocus()
        if add_outfit:
            self.outfits._add()
            QTimer.singleShot(0, lambda: scroll.ensureWidgetVisible(self.outfits, 0, 40))
        if show_chat and self.chat_editor is not None:
            QTimer.singleShot(0, lambda: scroll.verticalScrollBar().setValue(self.chat_editor.y() - 12))
            QTimer.singleShot(0, self.chat_editor.prompt.setFocus)

    def _fill_cover_menu(self, m: QMenu) -> None:
        m.clear()
        img = self.current_image()
        a = m.addAction(f"Use the selected image ({Path(img).name})" if img else "Use the selected image",
                        lambda: self._set_cover(img))
        a.setEnabled(bool(img))
        m.addAction("Choose a file…", self._choose_cover)
        r = m.addAction("Remove cover", self._remove_cover)
        r.setEnabled(bool(self.cover_source or (self.char.cover_path() and not self.cover_removed)))

    def _set_cover(self, path: Optional[str]) -> None:
        if path:
            self.cover_source, self.cover_removed = path, False
            self._update_cover()

    def _choose_cover(self) -> None:
        start = str(Path(self.current_image()).parent) if self.current_image() else ""
        f, _ = QFileDialog.getOpenFileName(self, "Cover image", start, "Images (*.png *.jpg *.jpeg *.webp)")
        self._set_cover(f)

    def _remove_cover(self) -> None:
        self.cover_source, self.cover_removed = None, True
        self._update_cover()

    def _update_cover(self) -> None:
        w, h = self.cover.width(), self.cover.height()
        src = Path(self.cover_source) if self.cover_source else (None if self.cover_removed else self.char.cover_path())
        pm = load_cover(src) if src else None
        if pm is None:
            pm = placeholder_cover(self.char.id or self.name.text() or "new", self.name.text(), w, h)
        out = QPixmap(w * 2, h * 2)
        out.setDevicePixelRatio(2.0)
        out.fill(Qt.GlobalColor.transparent)
        p = QPainter(out)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, w, h), 12, 12)
        p.setClipPath(path)
        draw_cover(p, QRectF(0, 0, w, h), pm)
        p.end()
        self.cover.setPixmap(out)

    def _accept(self) -> None:
        if not self.name.text().strip():
            self.name.setFocus()
            self.name.setPlaceholderText("A name is required")
            return
        self.accept()

    def result_character(self) -> Character:
        loras, disabled = split_chain(self.loras.full_chain())
        outfits, default = self.outfits.result()
        return dataclasses.replace(
            self.char, name=self.name.text().strip(), description=self.desc.text().strip(),
            tags=[t.strip() for t in self.tags.text().split(",") if t.strip()],
            prompt=" ".join(self.prompt.toPlainText().split()), negative=" ".join(self.negative.toPlainText().split()),
            loras=loras, disabled_loras=disabled, notes=self.notes.toPlainText().strip(),
            outfits=outfits, default_outfit=default)


class OutfitsEditor(QWidget):
    """The character editor's Outfits section: a list of outfits (add, duplicate, remove) and
    the selected one's name, default switch, prompt, negative and LoRA chain. ``result()`` gives
    the edited outfits; new ones get an id from their name then, existing ones keep theirs."""

    def __init__(self, outfits: List[Outfit], default: Optional[str], lora_names: List[str]) -> None:
        super().__init__()
        self.outfits: List[Outfit] = [dataclasses.replace(o) for o in outfits]
        self.default = next((i for i, o in enumerate(self.outfits) if o.id == default), None)  # index
        self.row = -1  # the outfit shown in the editor
        self._loading = False

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(label("Outfits (each adds to the base prompt; pick one when generating)", 12, "secondary",
                             QFont.Weight.Medium))
        head.addStretch(1)
        add = button("Add outfit", "plus", "small")
        add.clicked.connect(self._add)
        head.addWidget(add)
        v.addLayout(head)

        self.empty = label("No outfits. Add one per look (clothing, accessories), and keep those tags out of "
                           "the base prompt.", 12, "muted", wrap=True)
        v.addWidget(self.empty)
        self.body = QWidget()
        h = QHBoxLayout(self.body)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(12)
        col = QVBoxLayout()
        col.setSpacing(6)
        self.list = QListWidget()
        self.list.setObjectName("outfitList")
        self.list.setFixedWidth(180)
        self.list.setMinimumHeight(150)
        self.list.setAccessibleName("Outfits")
        self.list.currentRowChanged.connect(self._show)
        col.addWidget(self.list, 1)
        acts = QHBoxLayout()
        acts.setSpacing(4)
        self.dup_btn = icon_button("copy", "Duplicate outfit", size=30, icon_size=15)
        self.dup_btn.clicked.connect(self._duplicate)
        self.del_btn = icon_button("trash", "Remove outfit", size=30, icon_size=15)
        self.del_btn.clicked.connect(self._remove)
        acts.addWidget(self.dup_btn)
        acts.addWidget(self.del_btn)
        acts.addStretch(1)
        col.addLayout(acts)
        h.addLayout(col)

        ed = QVBoxLayout()
        ed.setSpacing(10)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Courier")
        self.name.textEdited.connect(self._renamed)
        self.is_default = Switch("Default")
        self.is_default.setToolTip("The outfit this character starts in when picked on the Generate page "
                                   "or with --character")
        self.is_default.toggled.connect(self._default_toggled)
        ed.addWidget(field("Name", self.name, self.is_default))
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("black bomber jacket, cargo pants, fingerless gloves")
        self.prompt.setFixedHeight(76)
        self.prompt.setFont(theme.font(13, mono=True))
        ed.addWidget(field("Outfit prompt (after the base prompt)", self.prompt))
        self.negative = QPlainTextEdit()
        self.negative.setPlaceholderText("Optional, e.g. skirt")
        self.negative.setFixedHeight(48)
        self.negative.setFont(theme.font(13, mono=True))
        ed.addWidget(field("Negative additions", self.negative))
        self.loras = LoraChain("Outfit LoRAs", "No LoRAs. They go after the character's in the chain.")
        self.loras.set_names(lora_names)
        ed.addWidget(self.loras)
        h.addLayout(ed, 1)
        v.addWidget(self.body)

        for o in self.outfits:
            self.list.addItem(QListWidgetItem())
        self._relabel()
        self.list.setCurrentRow(self.default if self.default is not None else 0)
        self._sync()

    def _relabel(self) -> None:
        for i, o in enumerate(self.outfits):
            item = self.list.item(i)
            item.setText((o.name or "Untitled") + (" · default" if i == self.default else ""))
            item.setToolTip(o.prompt)

    def _sync(self) -> None:
        has = bool(self.outfits)
        self.body.setVisible(has)
        self.empty.setVisible(not has)

    def _commit(self) -> None:
        """Copy the editor into the outfit it shows."""
        if 0 <= self.row < len(self.outfits):
            loras, disabled = split_chain(self.loras.full_chain())
            self.outfits[self.row] = dataclasses.replace(
                self.outfits[self.row], name=self.name.text().strip(),
                prompt=" ".join(self.prompt.toPlainText().split()),
                negative=" ".join(self.negative.toPlainText().split()), loras=loras, disabled_loras=disabled)

    def _show(self, row: int) -> None:
        self._commit()
        self._relabel()
        self.row = row
        o = self.outfits[row] if 0 <= row < len(self.outfits) else Outfit("", "")
        self._loading = True
        self.name.setText(o.name)
        self.prompt.setPlainText(o.prompt)
        self.negative.setPlainText(o.negative)
        self.loras.set_full_chain(merge_chain(o.loras, o.disabled_loras))
        self.is_default.setChecked(row == self.default)
        self._loading = False
        self.del_btn.setEnabled(row >= 0)
        self.dup_btn.setEnabled(row >= 0)

    def _renamed(self, text: str) -> None:
        item = self.list.item(self.row)
        if item is not None:
            item.setText((text.strip() or "Untitled") + (" · default" if self.row == self.default else ""))

    def _default_toggled(self, on: bool) -> None:
        if self._loading or self.row < 0:
            return
        self.default = self.row if on else (None if self.default == self.row else self.default)
        self._commit()
        self._relabel()

    def _insert(self, outfit: Outfit) -> None:
        self._commit()
        self.outfits.append(outfit)
        self.list.addItem(QListWidgetItem())
        self._relabel()
        self._sync()
        self.list.setCurrentRow(len(self.outfits) - 1)
        self.name.setFocus()
        self.name.selectAll()

    def _add(self) -> None:
        self._insert(Outfit("", f"Outfit {len(self.outfits) + 1}"))
        if len(self.outfits) == 1:  # the first outfit is the default until another is picked
            self.default = 0
            self.is_default.setChecked(True)
            self._relabel()

    def _duplicate(self) -> None:
        self._commit()
        if 0 <= self.row < len(self.outfits):
            o = self.outfits[self.row]
            self._insert(dataclasses.replace(o, id="", name=f"{o.name} (copy)"))

    def _remove(self) -> None:
        row = self.row
        if not 0 <= row < len(self.outfits):
            return
        self.row = -1  # nothing to commit: it's going
        del self.outfits[row]
        if self.default == row:
            self.default = None
        elif self.default is not None and self.default > row:
            self.default -= 1
        self.list.blockSignals(True)
        self.list.takeItem(row)
        self.list.blockSignals(False)
        self._relabel()
        self._sync()
        if self.outfits:
            self.list.setCurrentRow(-1)
            self.list.setCurrentRow(min(row, len(self.outfits) - 1))
        else:
            self._show(-1)

    def result(self) -> tuple:
        """(outfits, default outfit id or None)."""
        self._commit()
        out: List[Outfit] = []
        for i, o in enumerate(self.outfits):
            name = o.name or f"Outfit {i + 1}"
            oid = o.id or chars.new_outfit_id(out + [x for x in self.outfits if x.id], name)
            out.append(dataclasses.replace(o, id=oid, name=name))
        return out, (out[self.default].id if self.default is not None else None)
