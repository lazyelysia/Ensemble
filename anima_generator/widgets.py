"""Widgets of the GUI: switches, cards, the image canvas, the progress card, history
thumbnails (delegate + filter), the image details panel and the LoRA chain editor."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, QSortFilterProxyModel, Qt, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox,
                               QStyle, QStyledItemDelegate, QStyleOptionViewItem, QToolButton, QVBoxLayout, QWidget)

from . import theme
from .pipeline import find_installed

PathRole = Qt.ItemDataRole.UserRole
ThumbRole = Qt.ItemDataRole.UserRole + 1    # QPixmap
ParamsRole = Qt.ItemDataRole.UserRole + 2   # A1111 "parameters" text ("" if none)
SeedRole = Qt.ItemDataRole.UserRole + 3     # str or None
BadgeRole = Qt.ItemDataRole.UserRole + 4    # "1.25×" / "Refined" / None


# ====================================================================== helpers
def parse_parameters(text: Optional[str]) -> dict:
    """Split A1111 ``parameters`` text into positive (without ``<lora:>`` tags), negative,
    loras ``[(name, strength)]`` and the ``details`` line as a dict."""
    out: dict = {"positive": None, "negative": None, "loras": [], "details": {}}
    if not text or not text.strip():
        return out
    lines = text.strip().split("\n")
    details = lines.pop() if lines and lines[-1].startswith("Steps: ") else ""
    neg_at = next((i for i, line in enumerate(lines) if line.startswith("Negative prompt: ")), None)
    pos = "\n".join(lines if neg_at is None else lines[:neg_at])
    out["loras"] = [(n.strip(), float(w)) for n, w in re.findall(r"<lora:([^:>]+):(-?\d+(?:\.\d+)?)>", pos)]
    out["positive"] = re.sub(r"\s*<lora:[^>]+>", "", pos).strip() or None
    if neg_at is not None:
        out["negative"] = "\n".join(lines[neg_at:])[len("Negative prompt: "):].strip() or None
    details = details.split(", Hashes: ", 1)[0]
    for m in re.finditer(r'(?:^|, )([A-Za-z][\w ]*?): ("(?:[^"\\]|\\.)*"|[^,]*)', details):
        out["details"][m.group(1)] = m.group(2).strip().strip('"')
    return out


def is_refined(path: str, details: dict) -> bool:
    return "Denoising strength" in details or re.search(r"_up(-\d+)?$", Path(path).stem) is not None


def item_badges(path: str, params: str) -> Tuple[Optional[str], Optional[str]]:
    """(seed, refine badge) shown on a gallery tile."""
    d = parse_parameters(params)["details"]
    badge = None
    if d.get("Hires upscale"):
        badge = f"{d['Hires upscale']}×"
    elif is_refined(path, d):
        badge = "Refined"
    return d.get("Seed"), badge


def display_name(filename: str) -> str:
    """A model file name without its extension, for combo boxes (the data keeps it)."""
    return re.sub(r"\.(safetensors|sft|ckpt|pt|pth|bin|gguf)$", "", filename, flags=re.IGNORECASE)


def set_tone(label: QLabel, tone: str) -> QLabel:
    label.setProperty("tone", tone)
    label.style().unpolish(label)
    label.style().polish(label)
    return label


def label(text: str = "", px: int = 13, tone: Optional[str] = None, weight: QFont.Weight = QFont.Weight.Normal,
          *, mono: bool = False, heading: bool = False, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setFont(theme.font(px, weight, mono=mono, heading=heading))
    if tone:
        lab.setProperty("tone", tone)
    lab.setWordWrap(wrap)
    return lab


def section_label(text: str) -> QLabel:
    lab = label(text.upper(), 11, "label", QFont.Weight.DemiBold)
    f = lab.font()
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
    lab.setFont(f)
    return lab


def field(text: str, widget: QWidget, trailing: Optional[QWidget] = None) -> QWidget:
    """A small label above ``widget`` (optionally with ``trailing`` at the label's right)."""
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(6)
    lab = label(text, 12, "secondary", QFont.Weight.Medium)
    lab.setBuddy(widget)
    if trailing is None:
        v.addWidget(lab)
    else:
        row = QHBoxLayout()
        row.addWidget(lab)
        row.addStretch(1)
        row.addWidget(trailing)
        v.addLayout(row)
    v.addWidget(widget)
    return w


def icon_button(name: str, tip: str, *, outlined: bool = False, size: int = 36, icon_size: int = 18,
                color: str = theme.TEXT2) -> QToolButton:
    b = QToolButton()
    b.setIcon(theme.icon(name, color, size=icon_size))
    b.setIconSize(QSize(icon_size, icon_size))
    b.setFixedSize(size, size)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if outlined:
        b.setProperty("outlined", True)
    return b


def button(text: str, icon_name: Optional[str] = None, variant: Optional[str] = None,
           icon_color: str = theme.TEXT_STRONG) -> QPushButton:
    b = QPushButton(text)
    if icon_name:
        b.setIcon(theme.icon(icon_name, icon_color, size=16))
        b.setIconSize(QSize(16, 16))
    if variant:
        b.setProperty("variant", variant)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def no_buttons(spin: QAbstractSpinBox) -> QAbstractSpinBox:
    spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    spin.setFont(theme.font(13, mono=True))
    return spin


def hline() -> QFrame:
    f = QFrame()
    f.setObjectName("vline")
    f.setFixedHeight(1)
    return f


def vline(height: int = 22) -> QFrame:
    f = QFrame()
    f.setObjectName("vline")
    f.setFixedSize(1, height)
    return f


# ====================================================================== basic widgets
class Switch(QCheckBox):
    """A checkbox drawn as a pill switch, with its text on the left."""

    TRACK_W, TRACK_H = 34, 20

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.setFont(theme.font(12))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        w = self.TRACK_W + (fm.horizontalAdvance(self.text()) + 8 if self.text() else 0)
        return QSize(w, max(self.TRACK_H + 2, fm.height()))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, enabled = self.isChecked(), self.isEnabled()
        track = QRectF(self.width() - self.TRACK_W, (self.height() - self.TRACK_H) / 2, self.TRACK_W, self.TRACK_H)
        if self.text():
            p.setPen(QColor(theme.TEXT2 if enabled else theme.DISABLED))
            p.drawText(QRectF(0, 0, track.left() - 8, self.height()),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
        if not enabled:
            p.setOpacity(0.45)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT if on else "#2a3340"))
        p.drawRoundedRect(track, self.TRACK_H / 2, self.TRACK_H / 2)
        x = track.right() - 17 if on else track.left() + 3
        p.setBrush(QColor("#06201d" if on else theme.TEXT2))
        p.drawEllipse(QRectF(x, track.top() + 3, 14, 14))
        if self.hasFocus():
            p.setOpacity(1)
            p.setPen(QPen(QColor(45, 212, 191, 90), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(track.adjusted(-2, -2, 2, 2), self.TRACK_H / 2 + 2, self.TRACK_H / 2 + 2)


class ElidedLabel(QLabel):
    """One line of text, shortened with "…" to the space it gets."""

    def __init__(self, text: str = "", mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight) -> None:
        super().__init__()
        self._full = ""
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        self._full = text or ""
        self.setToolTip(self._full if self._full else "")
        self._elide()

    def full_text(self) -> str:
        return self._full

    def sizeHint(self) -> QSize:
        return QSize(self.fontMetrics().horizontalAdvance(self._full) + 4, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(40, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == event.Type.FontChange:
            self._elide()

    def _elide(self) -> None:
        super().setText(self.fontMetrics().elidedText(self._full, self._mode, max(0, self.width())))


class Card(QFrame):
    """A rounded panel section: an uppercase title row (with optional widgets on the
    right) above its content. Add content to ``card.lay``."""

    def __init__(self, title: str = "", *trailing: QWidget) -> None:
        super().__init__()
        self.setObjectName("card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(14, 14, 14, 14)
        self.lay.setSpacing(10)
        self.head = QHBoxLayout()
        self.head.setSpacing(8)
        if title:
            self.title = section_label(title)
            self.head.addWidget(self.title)
        self.head.addStretch(1)
        for w in trailing:
            self.head.addWidget(w)
        self.lay.addLayout(self.head)


class Stepper(QFrame):
    """[−] number [+] around a QSpinBox (``.spin``)."""

    def __init__(self, lo: int, hi: int, height: int = 48) -> None:
        super().__init__()
        self.setObjectName("stepper")
        self.setFixedHeight(height)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(0)
        self.spin = QSpinBox()
        self.spin.setRange(lo, hi)
        no_buttons(self.spin)
        self.spin.setFont(theme.font(15, QFont.Weight.Medium, mono=True))
        self.spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin.setFixedWidth(34)
        minus = icon_button("minus", "Fewer", size=30, icon_size=14)
        plus = icon_button("plus", "More", size=30, icon_size=14)
        minus.clicked.connect(lambda: self.spin.stepBy(-1))
        plus.clicked.connect(lambda: self.spin.stepBy(1))
        lay.addWidget(minus)
        lay.addWidget(self.spin)
        lay.addWidget(plus)


class Tile(QFrame):
    """A small stat tile: caption above a monospace value."""

    def __init__(self, caption: str) -> None:
        super().__init__()
        self.setObjectName("tile")
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(4)
        v.addWidget(label(caption, 11, "secondary", QFont.Weight.Medium))
        self.value = ElidedLabel("—")
        self.value.setFont(theme.font(13, mono=True))
        v.addWidget(self.value)

    def set_value(self, text: Optional[str]) -> None:
        self.value.setText(text or "—")


def synced_slider(spin: QDoubleSpinBox, lo: float, hi: float) -> QSlider:
    """A slider over ``lo``–``hi`` kept in step with ``spin`` (the spin box holds the value)."""
    scale = 100
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(round(lo * scale), round(hi * scale))
    s.setCursor(Qt.CursorShape.PointingHandCursor)

    def from_spin(v: float) -> None:
        s.blockSignals(True)
        s.setValue(round(min(max(v, lo), hi) * scale))
        s.blockSignals(False)

    spin.valueChanged.connect(from_spin)
    s.valueChanged.connect(lambda v: spin.setValue(v / scale))
    from_spin(spin.value())
    return s


# ====================================================================== image canvas
class ImageCanvas(QWidget):
    """Shows one image scaled to fit with rounded corners. ``dots`` draws the dotted
    workspace background and leaves a margin. An overlay widget (the progress card)
    is kept at the bottom centre."""

    def __init__(self, dots: bool = True, placeholder: str = "No image yet") -> None:
        super().__init__()
        self._dots = dots
        self._pm: Optional[QPixmap] = None
        self._scaled: Optional[QPixmap] = None
        self._text = placeholder
        self._overlay: Optional[QWidget] = None
        self.path: Optional[str] = None
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def clear_image(self, text: str = "No image yet") -> None:
        self._pm = self._scaled = None
        self.path = None
        self._text = text
        self.update()

    def set_image(self, image: QImage, path: Optional[str]) -> None:
        self._pm = QPixmap.fromImage(image)
        self._scaled = None
        self.path = path
        self.update()

    def pixmap(self) -> Optional[QPixmap]:
        return self._pm

    def set_overlay(self, w: QWidget) -> None:
        self._overlay = w
        w.setParent(self)
        self._place_overlay()

    def _place_overlay(self) -> None:
        w = self._overlay
        if w is None:
            return
        width = min(480, self.width() - 40)
        h = w.sizeHint().height()
        w.setGeometry((self.width() - width) // 2, self.height() - h - 20, width, h)

    def _target(self) -> QRect:
        pad = 28 if self._dots else 0
        avail = self.rect().adjusted(pad, pad, -pad, -pad)
        size = self._pm.size().scaled(avail.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(avail.x() + (avail.width() - size.width()) // 2,
                     avail.y() + (avail.height() - size.height()) // 2, size.width(), size.height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._scaled = None
        self._place_overlay()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._dots:
            p.fillRect(self.rect(), QBrush(theme.dot_tile()))
        if self._pm is None or self._pm.isNull():
            self._paint_placeholder(p)
            return
        tgt = self._target()
        if tgt.width() <= 0 or tgt.height() <= 0:
            return
        dpr = self.devicePixelRatioF()
        if self._scaled is None or self._scaled.size() != tgt.size() * dpr:
            self._scaled = self._pm.scaled(tgt.size() * dpr, Qt.AspectRatioMode.IgnoreAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
            self._scaled.setDevicePixelRatio(dpr)
        r = QRectF(tgt)
        if self._dots:  # soft shadow
            p.setPen(Qt.PenStyle.NoPen)
            for k in range(1, 9):
                p.setBrush(QColor(0, 0, 0, 16))
                p.drawRoundedRect(r.adjusted(-k, -k + 8, k, k + 12), 10 + k, 10 + k)
        path = QPainterPath()
        path.addRoundedRect(r, 10, 10)
        p.setClipPath(path)
        p.drawPixmap(tgt.topLeft(), self._scaled)
        p.setClipping(False)
        p.setPen(QPen(QColor(theme.RAISED_BORDER), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

    def _paint_placeholder(self, p: QPainter) -> None:
        icon = theme.pixmap("image", theme.MUTED, 40, 1.3)
        c = self.rect().center()
        p.drawPixmap(c.x() - 20, c.y() - 36, icon)
        p.setPen(QColor(theme.MUTED))
        p.setFont(theme.font(12))
        p.drawText(QRect(0, c.y() + 12, self.width(), 20), Qt.AlignmentFlag.AlignHCenter, self._text)

    def mouseDoubleClickEvent(self, event) -> None:
        if self.path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.path))


class ProgressCard(QFrame):
    """Floating card over the viewer while jobs run: status, step count, bar, queue, Cancel."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("progressCard")
        h = QHBoxLayout(self)
        h.setContentsMargins(14, 12, 14, 12)
        h.setSpacing(14)
        v = QVBoxLayout()
        v.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.title = ElidedLabel("Working…")
        self.title.setFont(theme.font(12, QFont.Weight.DemiBold))
        set_tone(self.title, "strong")
        self.steps = label("", 12, "accent", mono=True)
        top.addWidget(self.title, 1)
        top.addWidget(self.steps)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 0)
        self.sub = label("", 11, "label")
        v.addLayout(top)
        v.addWidget(self.bar)
        v.addWidget(self.sub)
        h.addLayout(v, 1)
        self.cancel_btn = button("Cancel", "x", "danger", icon_color="#fca5a5")
        self.cancel_btn.setToolTip("Esc. Stops the running job and clears the queue.")
        h.addWidget(self.cancel_btn)

    def set_status(self, text: str) -> None:
        self.title.setText(text)

    def set_progress(self, value: int, maximum: int) -> None:
        self.bar.setRange(0, maximum)
        self.bar.setValue(value)
        self.steps.setText(f"{value} / {maximum}" if maximum > 0 else "")

    def set_queued(self, n: int) -> None:
        self.sub.setText(f"{n} job{'s' if n != 1 else ''} queued after this one" if n
                         else "Esc cancels")


# ====================================================================== history thumbnails
class ThumbDelegate(QStyledItemDelegate):
    """Rounded, cover-cropped thumbnails with a teal ring when selected. ``badges``
    adds the seed (bottom left) and refine badge (top right)."""

    def __init__(self, size: QSize, badges: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.size = size
        self.badges = badges

    def sizeHint(self, option, index) -> QSize:
        return self.size

    def paint(self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(option.rect).adjusted(4, 4, -4, -4)
        path = QPainterPath()
        path.addRoundedRect(r, 10, 10)
        p.fillPath(path, QColor(theme.CARD))
        pm: Optional[QPixmap] = index.data(ThumbRole)
        if pm is not None and not pm.isNull():
            # crop the pixmap to the tile's aspect ratio (cover)
            pw, ph = pm.width(), pm.height()
            ta = r.width() / r.height()
            if pw / ph > ta:
                sw, sh = ph * ta, ph
            else:
                sw, sh = pw, pw / ta
            src = QRectF((pw - sw) / 2, (ph - sh) / 2, sw, sh)
            p.setClipPath(path)
            p.drawPixmap(r, pm, src)
            p.setClipping(False)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected:
            p.setPen(QPen(QColor(45, 212, 191, 50), 6))
            p.drawPath(path)
            p.setPen(QPen(QColor(theme.ACCENT), 2))
        else:
            p.setPen(QPen(QColor("#3a4656" if hover else theme.RAISED_BORDER), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if self.badges:
            seed, badge = index.data(SeedRole), index.data(BadgeRole)
            if seed:
                self._badge(p, r, seed, bottom=True)
            if badge:
                self._badge(p, r, badge, bottom=False)
        p.restore()

    @staticmethod
    def _badge(p: QPainter, r: QRectF, text: str, bottom: bool) -> None:
        f = theme.font(10, QFont.Weight.Medium if bottom else QFont.Weight.DemiBold, mono=bottom)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 12
        h = 18
        box = QRectF(r.left() + 8, r.bottom() - 8 - h, w, h) if bottom else QRectF(r.right() - 8 - w, r.top() + 8, w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(11, 14, 18, 190) if bottom else QColor(theme.ACCENT))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(QColor(theme.TEXT_BODY if bottom else theme.ON_ACCENT))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class HistoryFilter(QSortFilterProxyModel):
    """Gallery filter: search words (all must appear in the file name or its stored
    parameters) and a mode: 0 all, 1 txt2img, 2 refined, 3 with LoRAs."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._words: List[str] = []
        self._mode = 0

    def set_query(self, text: str) -> None:
        self._refilter(lambda: setattr(self, "_words", text.lower().split()))

    def set_mode(self, mode: int) -> None:
        self._refilter(lambda: setattr(self, "_mode", mode))

    def _refilter(self, change) -> None:
        if hasattr(self, "beginFilterChange"):  # Qt 6.10+
            self.beginFilterChange()
            change()
            self.endFilterChange(QSortFilterProxyModel.Direction.Rows)
        else:
            change()
            self.invalidateFilter()

    def filterAcceptsRow(self, row: int, parent: QModelIndex) -> bool:  # noqa: N802 (Qt API)
        idx = self.sourceModel().index(row, 0, parent)
        path = idx.data(PathRole) or ""
        params = idx.data(ParamsRole) or ""
        if self._mode:
            refined = "Denoising strength:" in params or is_refined(path, {})
            if self._mode == 1 and refined or self._mode == 2 and not refined:
                return False
            if self._mode == 3 and "<lora:" not in params:
                return False
        if self._words:
            hay = f"{Path(path).name}\n{params}".lower()
            return all(w in hay for w in self._words)
        return True


# ====================================================================== details panel
class DetailsPanel(QWidget):
    """How the selected image was made: prompt, stat tiles and a key/value list."""

    copy_prompt = Signal()

    ROWS = ("Model", "Sampler", "VAE", "Denoise", "Upscaler", "LoRAs")

    def __init__(self) -> None:
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(16)

        self.empty = label("Select an image to see how it was made.", 12, "muted", wrap=True)
        v.addWidget(self.empty)

        self.body = QWidget()
        b = QVBoxLayout(self.body)
        b.setContentsMargins(0, 0, 0, 0)
        b.setSpacing(16)
        head = QHBoxLayout()
        head.addWidget(section_label("Prompt"))
        head.addStretch(1)
        copy = icon_button("copy", "Copy prompt", size=30, icon_size=15)
        copy.clicked.connect(self.copy_prompt)
        head.addWidget(copy)
        b.addLayout(head)
        self.prompt = label("", 13, "body", wrap=True)
        self.prompt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.negative = label("", 12, "muted", wrap=True)
        self.negative.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        pv = QVBoxLayout()
        pv.setSpacing(6)
        pv.addWidget(self.prompt)
        pv.addWidget(self.negative)
        b.addLayout(pv)

        grid = QGridLayout()
        grid.setSpacing(8)
        self.tiles: Dict[str, Tile] = {}
        for i, name in enumerate(("Seed", "Size", "Steps · CFG", "Type")):
            t = Tile(name)
            self.tiles[name] = t
            grid.addWidget(t, i // 2, i % 2)
        b.addLayout(grid)

        kv = QVBoxLayout()
        kv.setSpacing(0)
        kv.addWidget(hline())
        self.rows: Dict[str, Tuple[QFrame, QLabel]] = {}
        for name in self.ROWS:
            row = QFrame()
            row.setObjectName("kvRow")
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 10, 0, 10)
            h.setSpacing(12)
            key = label(name, 12, "label")
            key.setAlignment(Qt.AlignmentFlag.AlignTop)
            val = label("", 12, "strong", mono=True, wrap=True)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            h.addWidget(key)
            h.addWidget(val, 1)
            kv.addWidget(row)
            self.rows[name] = (row, val)
        b.addLayout(kv)
        v.addWidget(self.body)
        v.addStretch(1)
        self.clear()

    def clear(self, text: str = "Select an image to see how it was made.") -> None:
        self.empty.setText(text)
        self.empty.show()
        self.body.hide()

    def show_info(self, path: str, size: QSize, params: str) -> None:
        p = parse_parameters(params)
        d = p["details"]
        self.empty.hide()
        self.body.show()
        if not params:
            self.prompt.setText(f"No generation info stored in {Path(path).name}.")
            set_tone(self.prompt, "muted")
        else:
            self.prompt.setText(p["positive"] or "(empty prompt)")
            set_tone(self.prompt, "body")
        neg = p["negative"]
        self.negative.setVisible(bool(neg))
        if neg:
            self.negative.setText("Negative: " + (neg if len(neg) <= 240 else neg[:240].rstrip() + "…"))
        steps = " · ".join(x for x in (d.get("Steps"), d.get("CFG scale")) if x)
        self.tiles["Seed"].set_value(d.get("Seed"))
        self.tiles["Size"].set_value(f"{size.width()}×{size.height()}")
        self.tiles["Steps · CFG"].set_value(steps)
        self.tiles["Type"].set_value(("Refine" if is_refined(path, d) else "txt2img") if params else None)
        sampler = " · ".join(x for x in (d.get("Sampler"), d.get("Schedule type")) if x)
        upscaler = d.get("Hires upscaler")
        if upscaler and d.get("Hires upscale"):
            upscaler += f" · {d['Hires upscale']}×"
        loras = "<br>".join(f"{html.escape(n)} <span style='color:{theme.ACCENT_TEXT}'>{w:g}</span>"
                            for n, w in p["loras"])
        values = {"Model": d.get("Model"), "Sampler": sampler, "VAE": d.get("VAE"),
                  "Denoise": d.get("Denoising strength"), "Upscaler": upscaler,
                  "LoRAs": loras or ("none" if params else None)}
        for name, (row, val) in self.rows.items():
            text = values.get(name)
            row.setVisible(bool(text))
            if text:
                val.setTextFormat(Qt.TextFormat.RichText if name == "LoRAs" else Qt.TextFormat.PlainText)
                val.setText(text)


# ====================================================================== LoRA chain
class LoraChain(Card):
    """Ordered (LoRA, strength) rows. Override off = keep the workflow's LoRA nodes;
    on and empty = remove all LoRAs."""

    def __init__(self) -> None:
        self.enable = Switch("Override")
        self.enable.setToolTip("Off: keep the workflow's own LoRA nodes.\n"
                               "On: apply this chain in order (empty removes all LoRAs).")
        self.add_btn = button("Add", "plus", "small")
        super().__init__("LoRA chain", self.enable, self.add_btn)
        self.badge = label("0", 11, weight=QFont.Weight.DemiBold)
        self.badge.setObjectName("badge")
        self.head.insertWidget(1, self.badge)
        self._names: List[str] = []
        self._rows: List[QFrame] = []
        self._box = QVBoxLayout()
        self._box.setSpacing(8)
        self.lay.addLayout(self._box)
        self._empty = label("", 12, "muted", wrap=True)
        self._box.addWidget(self._empty)
        self.add_btn.clicked.connect(lambda: self.add_row(self._names[0] if self._names else "", 1.0))
        self.enable.toggled.connect(self._sync)
        self._sync()

    # Same interface as the old checkable group box.
    def isChecked(self) -> bool:  # noqa: N802
        return self.enable.isChecked()

    def setChecked(self, on: bool) -> None:  # noqa: N802
        self.enable.setChecked(on)
        self._sync()

    def _sync(self) -> None:
        on = self.enable.isChecked()
        for r in self._rows:
            r.setEnabled(on)
        self.add_btn.setEnabled(on)
        self.badge.setText(str(len(self._rows)) if on else "off")
        if not on:
            self._empty.setText("Using the workflow's own LoRAs.")
        else:
            self._empty.setText("No LoRAs: the workflow's are removed.")
        self._empty.setVisible(not on or not self._rows)

    def set_names(self, names: List[str]) -> None:
        self._names = list(names)
        for row in self._rows:
            self._fill(row.combo, row.combo.currentData())

    def _fill(self, combo: QComboBox, current: Optional[str]) -> None:
        combo.blockSignals(True)
        combo.clear()
        for n in self._names:
            combo.addItem(display_name(n), n)
            combo.setItemData(combo.count() - 1, n, Qt.ItemDataRole.ToolTipRole)
        if current:
            found = find_installed(current, self._names) if self._names else None
            idx = combo.findData(found) if found else -1
            if idx < 0:
                combo.addItem(f"{current} (not found)", current)
                idx = combo.count() - 1
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def add_row(self, name: str, strength: float) -> None:
        row = QFrame()
        row.setObjectName("loraRow")
        v = QVBoxLayout(row)
        v.setContentsMargins(10, 8, 6, 10)
        v.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(2)
        row.combo = QComboBox()
        row.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row.combo.setMinimumContentsLength(10)
        row.combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row.combo.setFont(theme.font(12, mono=True))
        self._fill(row.combo, name)
        top.addWidget(row.combo, 1)
        top.addSpacing(4)
        for icon_name, tip, fn in (("up", "Move up", lambda: self._move(row, -1)),
                                   ("down", "Move down", lambda: self._move(row, 1)),
                                   ("x", "Remove", lambda: self._remove(row))):
            b = icon_button(icon_name, tip, size=28, icon_size=14)
            b.clicked.connect(fn)
            top.addWidget(b)
        v.addLayout(top)
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        row.strength = QDoubleSpinBox()
        row.strength.setRange(-5.0, 5.0)
        row.strength.setSingleStep(0.05)
        row.strength.setDecimals(2)
        row.strength.setValue(strength)
        no_buttons(row.strength)
        row.strength.setFont(theme.font(12, mono=True))
        row.strength.setFixedWidth(64)
        row.strength.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.strength.setToolTip("Strength")
        slider = synced_slider(row.strength, 0.0, 2.0)
        slider.setAccessibleName("Strength")
        bottom.addWidget(slider, 1)
        bottom.addWidget(row.strength)
        v.addLayout(bottom)
        self._rows.append(row)
        self._box.addWidget(row)
        self._sync()

    def _move(self, row: QFrame, delta: int) -> None:
        i = self._rows.index(row)
        j = i + delta
        if 0 <= j < len(self._rows):
            self._rows[i], self._rows[j] = self._rows[j], self._rows[i]
            self._box.removeWidget(row)
            self._box.insertWidget(j + 1, row)  # +1: the hint label is item 0

    def _remove(self, row: QFrame) -> None:
        self._rows.remove(row)
        self._box.removeWidget(row)
        row.deleteLater()
        self._sync()

    def set_chain(self, loras: Optional[List[Tuple[str, float]]]) -> None:
        for row in list(self._rows):
            self._remove(row)
        self.setChecked(loras is not None)
        for name, strength in loras or []:
            self.add_row(name, strength)

    def chain(self) -> Optional[List[Tuple[str, float]]]:
        if not self.isChecked():
            return None
        return [(r.combo.currentData(), r.strength.value()) for r in self._rows if r.combo.currentData()]
