"""Widgets of the GUI: switches, cards, the image canvas, the progress card, history
thumbnails (delegate + filter), the image details panel and the LoRA chain editor."""

from __future__ import annotations

import html
import math
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import (QEvent, QItemSelection, QItemSelectionModel, QModelIndex, QObject, QPersistentModelIndex,
                            QPoint, QPointF, QRect, QRectF, QSize, QSortFilterProxyModel, Qt, QThreadPool, QTimer,
                            Signal)
from PySide6.QtGui import QAction, QActionGroup, QBrush, QColor, QFont, QImage, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGraphicsOpacityEffect,
                               QGridLayout,
                               QHBoxLayout, QLabel, QListView, QMenu, QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox,
                               QStyle, QStyledItemDelegate, QStyleOptionViewItem, QToolButton, QVBoxLayout, QWidget)

from . import theme
from .pipeline import find_installed

PathRole = Qt.ItemDataRole.UserRole
ThumbRole = Qt.ItemDataRole.UserRole + 1    # QPixmap
ParamsRole = Qt.ItemDataRole.UserRole + 2   # A1111 "parameters" text ("" if none)
SeedRole = Qt.ItemDataRole.UserRole + 3     # str or None
BadgeRole = Qt.ItemDataRole.UserRole + 4    # "1.25×" / "Refined" / None
CharacterRole = Qt.ItemDataRole.UserRole + 5  # character id stored in the image, or None
OutfitRole = Qt.ItemDataRole.UserRole + 6     # outfit id stored in the image, or None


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


class ElidedButton(QPushButton):
    """A push button whose text is shortened with "…" to the width it gets, so a long text
    (a character's name) never forces its layout wider than the window."""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self._full = ""
        # QPushButton's default (Minimum) treats the full text's width as a floor; let it shrink.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        self._full = text or ""
        self._elide()
        self.updateGeometry()

    def full_text(self) -> str:
        return self._full

    def _chrome(self) -> int:
        """Width the button takes beyond its text: padding, border and icon."""
        shown = super().text().replace("&&", "&")
        return super().sizeHint().width() - self.fontMetrics().horizontalAdvance(shown)

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(self._chrome() + self.fontMetrics().horizontalAdvance(self._full) + 2, hint.height())

    def minimumSizeHint(self) -> QSize:
        return QSize(self._chrome() + self.fontMetrics().horizontalAdvance("Gen…"), super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._elide()

    def _elide(self) -> None:
        room = max(0, self.width() - self._chrome() - 2)
        text = self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight, room)
        if text.replace("&&", "&") != super().text().replace("&&", "&"):
            super().setText(text.replace("&", "&&"))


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
ZOOM_PRESETS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
_ZOOM_STEPS = (0.05, 0.1, 0.125, 0.25, 1 / 3, 0.5, 2 / 3, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)


def zoom_text(z: float) -> str:
    pct = z * 100
    return f"{pct:.1f}%" if pct < 10 else f"{round(pct)}%"


class ImageCanvas(QWidget):
    """Shows one image, scaled to fit with rounded corners until zoomed. ``dots`` draws
    the dotted workspace background and leaves a margin; ``fullscreen`` is the black,
    borderless top-level viewer. An overlay widget (the progress card) is kept at the
    bottom centre.

    Zoom is in device pixels per image pixel, so 100% shows every image pixel as one
    screen pixel on any display scale. Scroll zooms about the cursor, drag pans, middle
    click toggles fit / 100%, double-click asks for fullscreen (or leaves it). Keys:
    + / - zoom, 0 fit, 1 actual pixels, Left / Right step through the history."""

    zoom_changed = Signal()
    fullscreen_requested = Signal()
    step_requested = Signal(int)

    MAX_ZOOM = 32.0

    def __init__(self, dots: bool = True, placeholder: str = "No image yet", fullscreen: bool = False) -> None:
        super().__init__()
        self._dots = dots and not fullscreen
        self._fullscreen = fullscreen
        self._pm: Optional[QPixmap] = None
        self._scaled: Optional[QPixmap] = None
        self._text = placeholder
        self._overlay: Optional[QWidget] = None
        self.path: Optional[str] = None
        self._fit = True
        self._zoom = 1.0                 # used when not fitting
        self._pan = QPointF()            # image centre minus widget centre, logical px
        self._drag: Optional[QPointF] = None
        self._drag_pan = QPointF()
        self._hud = ""
        self._hud_timer = QTimer(self)
        self._hud_timer.setSingleShot(True)
        self._hud_timer.timeout.connect(self._hide_hud)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus if fullscreen else Qt.FocusPolicy.ClickFocus)

    # ---------------------------------------------------------- image
    def clear_image(self, text: str = "No image yet") -> None:
        self._pm = self._scaled = None
        self.path = None
        self._text = text
        self._fit, self._pan = True, QPointF()
        self._update_cursor()
        self.update()
        self.zoom_changed.emit()

    def set_image(self, image: QImage, path: Optional[str]) -> None:
        self.set_pixmap(QPixmap.fromImage(image), path)

    def set_pixmap(self, pm: QPixmap, path: Optional[str]) -> None:
        """A new path starts fitted; the same path keeps the zoom."""
        if path != self.path or self._pm is None or pm.size() != self._pm.size():
            self._fit, self._pan = True, QPointF()
        self._pm = pm
        self._scaled = None
        self.path = path
        self._clamp_pan()
        self._update_cursor()
        self.update()
        self.zoom_changed.emit()

    def pixmap(self) -> Optional[QPixmap]:
        return self._pm

    def _has_image(self) -> bool:
        return self._pm is not None and not self._pm.isNull()

    def image_rect(self) -> QRectF:
        """Where the image is drawn, in widget coordinates (empty with no image)."""
        return self._image_rect() if self._has_image() else QRectF()

    # ---------------------------------------------------------- overlay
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

    # ---------------------------------------------------------- zoom state
    def is_fit(self) -> bool:
        return self._fit

    def zoom(self) -> float:
        """Current zoom: device pixels per image pixel (1.0 = actual pixels)."""
        return self._fit_zoom() if self._fit else self._zoom

    def zoom_label(self) -> str:
        if not self._has_image():
            return "Fit"
        return f"Fit · {zoom_text(self.zoom())}" if self._fit else zoom_text(self._zoom)

    def _fit_zoom(self) -> float:
        if not self._has_image():
            return 1.0
        return self._target().width() / self._pm.width() * self.devicePixelRatioF()

    def fit_to_view(self) -> None:
        if not self._has_image():
            return
        self._fit, self._pan = True, QPointF()
        self._changed()

    def set_zoom(self, z: float, anchor: Optional[QPointF] = None) -> None:
        """Zoom to ``z`` keeping the image point under ``anchor`` (default: the centre) still."""
        if not self._has_image():
            return
        z = max(0.01, min(self.MAX_ZOOM, z))
        anchor = QRectF(self.rect()).center() if anchor is None else anchor
        old = self._image_rect()
        dpr = self.devicePixelRatioF()
        u = (anchor - old.topLeft()) / (self.zoom() / dpr)   # image point under the anchor
        scale = z / dpr
        top_left = anchor - u * scale
        size = QPointF(self._pm.width(), self._pm.height()) * scale
        self._pan = top_left + size / 2 - QRectF(self.rect()).center()
        self._fit, self._zoom = False, z
        self._clamp_pan()
        self._changed()

    def zoom_in(self, anchor: Optional[QPointF] = None) -> None:
        cur = self.zoom()
        self._zoom_to(next((s for s in _ZOOM_STEPS if s > cur * 1.001), self.MAX_ZOOM), anchor)

    def zoom_out(self, anchor: Optional[QPointF] = None) -> None:
        cur = self.zoom()
        self._zoom_to(next((s for s in reversed(_ZOOM_STEPS) if s < cur / 1.001), 0.0), anchor)

    def _zoom_to(self, z: float, anchor: Optional[QPointF], snaps: bool = False) -> None:
        """Step / wheel zoom: never smaller than fit (or 100% for small images); reaching
        the fit size goes back to fitting. With ``snaps``, crossing 100% or fit stops there."""
        if not self._has_image():
            return
        fz, cur = self._fit_zoom(), self.zoom()
        if snaps:
            for mark in sorted((1.0, fz), key=lambda m: abs(m - cur)):
                if min(cur, z) < mark < max(cur, z):
                    z = mark
                    break
        z = max(min(fz, 1.0), min(self.MAX_ZOOM, z))
        if abs(z - fz) <= fz * 1e-4:
            self.fit_to_view()
        else:
            self.set_zoom(z, anchor)

    def _changed(self) -> None:
        self._update_cursor()
        self._hud = self.zoom_label()
        self._hud_timer.start(1200)
        self.update()
        self.zoom_changed.emit()

    def _hide_hud(self) -> None:
        self._hud = ""
        self.update()

    # ---------------------------------------------------------- geometry
    def _target(self) -> QRect:
        """The fitted image rect."""
        pad = 28 if self._dots else 0
        avail = self.rect().adjusted(pad, pad, -pad, -pad)
        size = self._pm.size().scaled(avail.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(avail.x() + (avail.width() - size.width()) // 2,
                     avail.y() + (avail.height() - size.height()) // 2, size.width(), size.height())

    def _image_rect(self) -> QRectF:
        if self._fit:
            return QRectF(self._target())
        dpr = self.devicePixelRatioF()
        w, h = self._pm.width() * self._zoom / dpr, self._pm.height() * self._zoom / dpr
        c = QRectF(self.rect()).center() + self._pan
        # whole device pixels, so 100% is sharp
        x, y = round((c.x() - w / 2) * dpr) / dpr, round((c.y() - h / 2) * dpr) / dpr
        return QRectF(x, y, w, h)

    def _clamp_pan(self) -> None:
        """Centre an axis that fits; otherwise keep the image edges at or past the widget's."""
        if self._fit or not self._has_image():
            self._pan = QPointF()
            return
        dpr = self.devicePixelRatioF()
        ex = (self._pm.width() * self._zoom / dpr - self.width()) / 2
        ey = (self._pm.height() * self._zoom / dpr - self.height()) / 2
        self._pan = QPointF(max(-ex, min(ex, self._pan.x())) if ex > 0 else 0.0,
                            max(-ey, min(ey, self._pan.y())) if ey > 0 else 0.0)

    def _pannable(self) -> bool:
        if self._fit or not self._has_image():
            return False
        r = self._image_rect()
        return r.width() > self.width() or r.height() > self.height()

    def _update_cursor(self) -> None:
        if self._drag is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._pannable():
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._scaled = None
        self._clamp_pan()
        self._update_cursor()
        self._place_overlay()
        self.zoom_changed.emit()

    # ---------------------------------------------------------- painting
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._fullscreen:
            p.fillRect(self.rect(), QColor("#000000"))
        elif self._dots:
            p.fillRect(self.rect(), QBrush(theme.dot_tile()))
        if not self._has_image():
            self._paint_placeholder(p)
            return
        r = self._image_rect()
        if r.width() <= 0 or r.height() <= 0:
            return
        dpr = self.devicePixelRatioF()
        view = QRectF(self.rect())
        covers = r.contains(view)        # zoomed past every edge: no corners or shadow to draw
        rounded = not self._fullscreen and not covers
        if self._dots and view.contains(r):  # soft shadow
            p.setPen(Qt.PenStyle.NoPen)
            for k in range(1, 9):
                p.setBrush(QColor(0, 0, 0, 16))
                p.drawRoundedRect(r.adjusted(-k, -k + 8, k, k + 12), 10 + k, 10 + k)
        path = QPainterPath()
        path.addRoundedRect(r, 10, 10)
        if rounded:
            p.setClipPath(path)
        if self._fit or self.zoom() < 1.0:
            # Fitted or downscaled: a smooth pre-scaled copy looks far better than on-the-fly sampling.
            size = QSize(round(r.width() * dpr), round(r.height() * dpr))
            if self._scaled is None or self._scaled.size() != size:
                self._scaled = self._pm.scaled(size, Qt.AspectRatioMode.IgnoreAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation)
                self._scaled.setDevicePixelRatio(dpr)
            p.drawPixmap(r.topLeft(), self._scaled)
        else:
            # 100% and up: draw only the visible part, interpolated (bilinear) so in-between zooms
            # don't stair-step. Exactly 100% maps pixel to pixel and needs no filtering.
            self._scaled = None
            vis = r.intersected(view)
            s = r.width() / self._pm.width()
            src = QRectF((vis.x() - r.x()) / s, (vis.y() - r.y()) / s, vis.width() / s, vis.height() / s)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, abs(self.zoom() - 1.0) > 1e-6)
            p.drawPixmap(vis, self._pm, src)
        p.setClipping(False)
        if rounded:
            p.setPen(QPen(QColor(theme.RAISED_BORDER), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        if self._hud:
            self._paint_hud(p)

    def _paint_hud(self, p: QPainter) -> None:
        p.setFont(theme.font(12, QFont.Weight.DemiBold, mono=True))
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(self._hud) + 24, fm.height() + 12
        box = QRectF((self.width() - w) / 2, 14, w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(11, 14, 18, 215))
        p.drawRoundedRect(box, h / 2, h / 2)
        p.setPen(QColor(theme.TEXT))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, self._hud)

    def _paint_placeholder(self, p: QPainter) -> None:
        icon = theme.pixmap("image", theme.MUTED, 40, 1.3)
        c = self.rect().center()
        p.drawPixmap(c.x() - 20, c.y() - 36, icon)
        p.setPen(QColor(theme.MUTED))
        p.setFont(theme.font(12))
        p.drawText(QRect(0, c.y() + 12, self.width(), 20), Qt.AlignmentFlag.AlignHCenter, self._text)

    # ---------------------------------------------------------- input
    def wheelEvent(self, event) -> None:
        dy = event.angleDelta().y()
        if not self._has_image() or dy == 0:
            event.ignore()
            return
        self._zoom_to(self.zoom() * 1.2 ** (dy / 120), event.position(), snaps=True)
        event.accept()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pannable():
            self._drag, self._drag_pan = event.position(), QPointF(self._pan)
            self._update_cursor()
        elif event.button() == Qt.MouseButton.MiddleButton and self._has_image():
            if self._fit:
                self.set_zoom(1.0, event.position())
            else:
                self.fit_to_view()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self._pan = self._drag_pan + (event.position() - self._drag)
            self._clamp_pan()
            self.update()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self._update_cursor()
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._fullscreen:
            self.close()
        elif self._has_image():
            self.fullscreen_requested.emit()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_in()
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.zoom_out()
        elif key == Qt.Key.Key_0:
            self.fit_to_view()
        elif key == Qt.Key.Key_1:
            self.set_zoom(1.0)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.step_requested.emit(-1 if key == Qt.Key.Key_Left else 1)
        elif self._fullscreen and key in (Qt.Key.Key_Escape, Qt.Key.Key_F, Qt.Key.Key_F11,
                                          Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.close()
        else:
            super().keyPressEvent(event)


class Lightbox(QWidget):
    """The Gallery's in-window viewer: darkens the whole window and shows one image fitted
    (scroll zooms and drag pans, as in ImageCanvas) between previous / next arrows, with
    its file name and position below. Left / Right or the arrows step; Escape, the close
    button or a click on the dark backdrop closes it. It covers its parent and follows its size."""

    step_requested = Signal(int)
    closed = Signal()

    SIDE = 96     # room for the arrows either side of the image
    TOP = 64
    BOTTOM = 72   # room for the caption

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("lightbox")
        self.canvas = ImageCanvas(dots=False, placeholder="")
        self.canvas.setParent(self)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.canvas.step_requested.connect(self.step_requested)
        self.prev_btn = self._button("left", "Previous image (Left)", 56, 26)
        self.prev_btn.clicked.connect(lambda: self.step_requested.emit(-1))
        self.next_btn = self._button("right", "Next image (Right)", 56, 26)
        self.next_btn.clicked.connect(lambda: self.step_requested.emit(1))
        self.close_btn = self._button("x", "Close (Esc)", 40, 18)
        self.close_btn.clicked.connect(self.close_box)
        self.caption = QWidget(self)
        cl = QHBoxLayout(self.caption)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(12)
        self.name = ElidedLabel("", Qt.TextElideMode.ElideMiddle)
        self.name.setFont(theme.font(13, mono=True))
        set_tone(self.name, "strong")
        self.counter = label("", 12, "muted", mono=True)
        cl.addStretch(1)
        cl.addWidget(self.name)
        cl.addWidget(self.counter)
        cl.addStretch(1)
        parent.installEventFilter(self)
        self.hide()

    def _button(self, name: str, tip: str, size: int, icon_size: int) -> QToolButton:
        b = icon_button(name, tip, size=size, icon_size=icon_size, color=theme.TEXT)
        b.setParent(self)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keep the keys on the canvas
        b.setStyleSheet(f"border-radius: {size // 2}px;")
        return b

    # ---------------------------------------------------------- state
    def open_box(self) -> None:
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()
        self.canvas.setFocus()

    def close_box(self) -> None:
        if self.isVisible():
            self.hide()
            self.closed.emit()

    def set_pixmap(self, pm: QPixmap, path: str, row: int, count: int) -> None:
        """Show ``path``, the ``row``-th of ``count`` images (row -1: not in the list)."""
        self.canvas.set_pixmap(pm, path)
        self._caption(Path(path).name, row, count)

    def set_unreadable(self, path: str, row: int, count: int) -> None:
        name = Path(path).name
        self.canvas.clear_image(f"Can't read {name}")
        self._caption(name, row, count)

    def _caption(self, name: str, row: int, count: int) -> None:
        self.name.setText(name)
        self.counter.setText(f"{row + 1} / {count}" if row >= 0 else "")
        self.prev_btn.setEnabled(row > 0)
        self.next_btn.setEnabled(0 <= row < count - 1)
        self._layout()

    # ---------------------------------------------------------- layout and painting
    def _layout(self) -> None:
        w, h = self.width(), self.height()
        self.canvas.setGeometry(self.SIDE, self.TOP, max(1, w - 2 * self.SIDE), max(1, h - self.TOP - self.BOTTOM))
        for b, x in ((self.prev_btn, 24), (self.next_btn, w - 24 - self.next_btn.width())):
            b.move(x, (h - b.height()) // 2)
        self.close_btn.move(w - 20 - self.close_btn.width(), 16)
        self.name.setMaximumWidth(max(80, w - 2 * self.SIDE - 120))
        ch = self.caption.sizeHint().height()
        self.caption.setGeometry(self.SIDE, h - (self.BOTTOM + ch) // 2, max(1, w - 2 * self.SIDE), ch)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._layout()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt API)
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize and self.isVisible():
            self.setGeometry(obj.rect())
        return False

    def paintEvent(self, event) -> None:
        QPainter(self).fillRect(self.rect(), QColor(4, 6, 9, 222))

    # ---------------------------------------------------------- input
    def event(self, event) -> bool:
        # Escape and the arrows belong to the lightbox while it is open, not to the
        # window's shortcuts (Escape there cancels the running job).
        if event.type() == QEvent.Type.ShortcutOverride and event.key() in (
                Qt.Key.Key_Escape, Qt.Key.Key_Left, Qt.Key.Key_Right):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close_box()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.step_requested.emit(-1 if key == Qt.Key.Key_Left else 1)
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:
        # presses the canvas doesn't use arrive here; one on the image itself does nothing
        pos = event.position().toPoint()
        on_image = (self.canvas.geometry().contains(pos)
                    and self.canvas.image_rect().contains(QPointF(self.canvas.mapFrom(self, pos))))
        if event.button() == Qt.MouseButton.LeftButton and not on_image:
            self.close_box()
        event.accept()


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
class HiResCache(QObject):
    """Sharp pixmaps for tiles drawn bigger than their thumbnail. ``get`` returns what is
    cached and, when that is too small, loads the image off the GUI thread at the size it
    is drawn at (never past its own size); ``on_loaded`` runs when one arrives. The latest
    request loads first, so scrolling past images doesn't hold up the ones in view, and the
    least recently used pixmaps go once they pass ``BUDGET`` bytes."""

    BUDGET = 384 * 2**20
    QUEUE = 48   # most requests waiting at once; older ones are dropped
    STEP = 128   # sizes are rounded up to this, so a zoom doesn't reload at every notch
    _done = Signal(str, QImage, bool)

    def __init__(self, on_loaded, parent=None) -> None:
        super().__init__(parent)
        self._on_loaded = on_loaded
        self._cache: "OrderedDict[str, QPixmap]" = OrderedDict()
        self._full: set = set()      # paths whose cached pixmap is the whole image
        self._bytes = 0
        self._lock = threading.Lock()
        self._pending: "OrderedDict[str, QSize]" = OrderedDict()
        self._loading: Dict[str, QSize] = {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._done.connect(self._store)

    def get(self, path: Optional[str], need: QSize) -> Optional[QPixmap]:
        if not path:
            return None
        pm = self._cache.get(path)
        if pm is not None:
            self._cache.move_to_end(path)
            if path in self._full or (pm.width() >= need.width() and pm.height() >= need.height()):
                return pm
        size = QSize(math.ceil(need.width() / self.STEP) * self.STEP, math.ceil(need.height() / self.STEP) * self.STEP)
        with self._lock:
            for queued in (self._loading.get(path), self._pending.get(path)):
                if queued is not None and queued.width() >= size.width() and queued.height() >= size.height():
                    if path in self._pending:
                        self._pending.move_to_end(path)
                    return pm
            self._pending[path] = size
            self._pending.move_to_end(path)
            while len(self._pending) > self.QUEUE:
                self._pending.popitem(last=False)
        self._pool.start(self._load)
        return pm

    def _load(self) -> None:
        """Worker thread: load the newest request."""
        with self._lock:
            if not self._pending:
                return
            path, size = self._pending.popitem(last=True)
            self._loading[path] = size
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        own = reader.size()
        full = True
        if own.isValid():
            target = own.scaled(size, Qt.AspectRatioMode.KeepAspectRatioByExpanding)
            if target.width() < own.width():
                reader.setScaledSize(target)
                full = False
        image = reader.read()
        with self._lock:
            self._loading.pop(path, None)
        self._done.emit(path, image, full)

    def _store(self, path: str, image: QImage, full: bool) -> None:
        if image.isNull():
            return
        old = self._cache.get(path)
        if old is not None and old.width() >= image.width() and not full:
            return  # a bigger load finished first
        if old is not None:
            self._bytes -= old.width() * old.height() * 4
        pm = QPixmap.fromImage(image)
        self._cache[path] = pm
        self._cache.move_to_end(path)
        self._bytes += pm.width() * pm.height() * 4
        (self._full.add if full else self._full.discard)(path)
        while self._bytes > self.BUDGET and len(self._cache) > 1:
            gone, old = self._cache.popitem(last=False)
            self._full.discard(gone)
            self._bytes -= old.width() * old.height() * 4
        self._on_loaded()

    def shutdown(self) -> None:
        """Drop the queue and wait for loads in progress (call before the app quits)."""
        with self._lock:
            self._pending.clear()
        self._pool.waitForDone()


class ThumbDelegate(QStyledItemDelegate):
    """Rounded, cover-cropped thumbnails with a teal ring when selected. ``badges``
    adds the seed (bottom left) and refine badge (top right). With ``fit_height`` a tile
    is ``size``'s height times ``zoom`` and as wide as the image's own aspect ratio needs,
    so the whole image shows (``size`` is used until the thumbnail has loaded); with
    ``feed_width`` set too, every tile is that wide and as tall as its image needs.
    Given a ``hires`` cache, tiles bigger than their thumbnail draw a sharp copy. With an
    ``action`` (icon name, colour), a hovered tile shows that icon as a button in its
    bottom right corner (``ThumbGrid`` handles the click)."""

    PAD = 4  # gap between a tile's cell and its rounded frame
    ACTION = 30  # the hover button's size

    def __init__(self, size: QSize, badges: bool = False, parent=None, fit_height: bool = False,
                 action: Optional[Tuple[str, str]] = None) -> None:
        super().__init__(parent)
        self.size = size
        self.badges = badges
        self.fit_height = fit_height
        self.zoom = 1.0
        self.feed_width = 0
        self.hires: Optional[HiResCache] = None
        self.action = action
        self.hot = QPersistentModelIndex()  # the tile whose hover button the cursor is on

    def action_rect(self, cell: QRect) -> QRectF:
        """The hover button of the tile in ``cell`` (empty without an ``action``)."""
        if self.action is None:
            return QRectF()
        r = QRectF(cell).adjusted(self.PAD, self.PAD, -self.PAD, -self.PAD)
        s = min(self.ACTION, r.width() - 12, r.height() - 12)
        if s < 16:
            return QRectF()
        m = 8 if s >= 24 else 4
        return QRectF(r.right() - m - s, r.bottom() - m - s, s, s)

    def sizeHint(self, option, index) -> QSize:
        pm: Optional[QPixmap] = index.data(ThumbRole) if self.fit_height else None
        aspect = (pm.width() / pm.height() if pm is not None and not pm.isNull()
                  else self.size.width() / self.size.height())
        if self.fit_height and self.feed_width:
            inner = self.feed_width - 2 * self.PAD
            return QSize(self.feed_width, max(1, round(inner / aspect)) + 2 * self.PAD)
        h = round(self.size.height() * self.zoom)
        if pm is None or pm.isNull():
            return QSize(round(self.size.width() * self.zoom), h)
        inner = h - 2 * self.PAD
        return QSize(max(1, round(inner * aspect)) + 2 * self.PAD, h)

    def paint(self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(option.rect).adjusted(self.PAD, self.PAD, -self.PAD, -self.PAD)
        path = QPainterPath()
        path.addRoundedRect(r, 10, 10)
        p.fillPath(path, QColor(theme.CARD))
        pm: Optional[QPixmap] = index.data(ThumbRole)
        if pm is not None and not pm.isNull():
            if self.hires is not None:
                dpr = p.device().devicePixelRatioF()
                need = QSize(math.ceil(r.width() * dpr), math.ceil(r.height() * dpr))
                if pm.width() < need.width() or pm.height() < need.height():
                    sharp = self.hires.get(index.data(PathRole), need)
                    if sharp is not None and sharp.width() > pm.width():
                        pm = sharp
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
            p.setClipPath(path)  # a narrow (tall) image's tile can be thinner than its badges
            if seed:
                self._badge(p, r, seed, bottom=True)
            if badge:
                self._badge(p, r, badge, bottom=False)
            p.setClipping(False)
        if self.action is not None and hover:
            self._action_button(p, self.action_rect(option.rect), self.hot == index)
        p.restore()

    def _action_button(self, p: QPainter, box: QRectF, hot: bool) -> None:
        if box.isEmpty():
            return
        name, color = self.action
        c = QColor(color)
        p.setPen(QPen(c, 1) if hot else Qt.PenStyle.NoPen)
        p.setBrush(QColor(c.red(), c.green(), c.blue(), 60) if hot else QColor(11, 14, 18, 205))
        p.drawRoundedRect(box, 8, 8)
        px = max(12, round(box.width() * 0.56))
        pm = theme.pixmap(name, color, px, 2.0)
        p.drawPixmap(QRectF(box.center().x() - px / 2, box.center().y() - px / 2, px, px), pm, QRectF(pm.rect()))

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


class ThumbGrid(QListView):
    """A list view of ``ThumbDelegate`` tiles that Ctrl+scroll zooms (when its delegate
    has ``fit_height``), keeping the tile under the cursor in place. Its tiles take
    each image's width, so they are laid out again whenever a thumbnail arrives. Zoomed
    in until a 1152×896 image fills the width, it becomes a feed: one image per row,
    every one the view's width.

    With extended selection, Shift+click and Shift+arrows select a run of tiles in list
    order from the last one picked (Qt's icon mode would select a screen rectangle), and
    Ctrl+Shift adds the run to the selection."""

    ZOOM_MIN = 0.5
    FEED = 100.0              # zoom setting that means "feed", however wide the view is
    FEED_ASPECT = 1152 / 896  # the image shape whose filling the width starts the feed
    SCROLL_STEP = 40          # px per scroll step (a wheel notch is usually 3 steps)
    zoom_changed = Signal(float)
    action_clicked = Signal(QModelIndex)  # a tile's hover button (see ThumbDelegate.action)
    delete_pressed = Signal()             # the Delete key

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pressed_action = QPersistentModelIndex()
        self._action_clicked_at = 0.0  # monotonic time, so the click's double-click doesn't open the next tile
        self._swallow_release = False
        self._anchor = QPersistentModelIndex()  # where a Shift range starts: the last tile picked
        self._ranging = False

    def currentChanged(self, current, previous) -> None:  # noqa: N802 (Qt API)
        super().currentChanged(current, previous)
        if not self._ranging:
            self._anchor = QPersistentModelIndex(current)

    def _select_range(self, to: QModelIndex, keep: bool) -> None:
        anchor = QModelIndex(self._anchor) if self._anchor.isValid() else to
        lo, hi = sorted((anchor.row(), to.row()))
        m, sel = self.model(), self.selectionModel()
        flags = QItemSelectionModel.SelectionFlag
        self._ranging = True
        try:
            sel.select(QItemSelection(m.index(lo, 0, to.parent()), m.index(hi, 0, to.parent())),
                       flags.Select if keep else flags.ClearAndSelect)
            sel.setCurrentIndex(to, flags.NoUpdate)
        finally:
            self._ranging = False
        self.scrollTo(to)

    def _extended(self) -> bool:
        return self.selectionMode() == QListView.SelectionMode.ExtendedSelection

    def _action_at(self, pos: QPoint) -> QModelIndex:
        """The tile whose hover button is under ``pos`` (invalid if none)."""
        idx = self.indexAt(pos)
        if idx.isValid() and self.itemDelegate().action_rect(self.visualRect(idx)).contains(QPointF(pos)):
            return idx
        return QModelIndex()

    def _set_hot(self, idx: QModelIndex) -> None:
        d = self.itemDelegate()
        if QPersistentModelIndex(idx) == d.hot:
            return
        for old in (d.hot, idx):
            if old.isValid():
                self.viewport().update(self.visualRect(QModelIndex(old)))
        d.hot = QPersistentModelIndex(idx)
        if idx.isValid():
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.viewport().unsetCursor()

    def mouseMoveEvent(self, event) -> None:
        if self.itemDelegate().action is not None:
            self._set_hot(self._action_at(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._set_hot(QModelIndex())
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        idx = self._action_at(event.position().toPoint()) if event.button() == Qt.MouseButton.LeftButton else None
        if idx is not None and idx.isValid():
            self._pressed_action = QPersistentModelIndex(idx)
            event.accept()
            return
        mods = event.modifiers()
        idx = self.indexAt(event.position().toPoint())
        if (event.button() == Qt.MouseButton.LeftButton and idx.isValid() and self._extended()
                and mods & Qt.KeyboardModifier.ShiftModifier):
            event.accept()
            self._select_range(idx, keep=bool(mods & Qt.KeyboardModifier.ControlModifier))
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        pressed, self._pressed_action = self._pressed_action, QPersistentModelIndex()
        swallow, self._swallow_release = self._swallow_release, False
        if pressed.isValid() or swallow:
            event.accept()
            if pressed.isValid() and QPersistentModelIndex(self._action_at(event.position().toPoint())) == pressed:
                self._action_clicked_at = time.monotonic()
                self._set_hot(QModelIndex())
                self.action_clicked.emit(QModelIndex(pressed))
            return
        super().mouseReleaseEvent(event)

    def _just_clicked_action(self) -> bool:
        return time.monotonic() - self._action_clicked_at < QApplication.doubleClickInterval() / 1000

    def mouseDoubleClickEvent(self, event) -> None:
        if self._action_at(event.position().toPoint()).isValid() or self._just_clicked_action():
            event.accept()
            self._swallow_release = True
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Delete and not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            event.accept()
            self.delete_pressed.emit()
            return
        mods = event.modifiers()
        move = self._MOVES.get(event.key())
        if move is not None and self._extended() and mods & Qt.KeyboardModifier.ShiftModifier:
            to = self.moveCursor(move, mods)
            if to.isValid():
                event.accept()
                self._select_range(to, keep=bool(mods & Qt.KeyboardModifier.ControlModifier))
                return
        super().keyPressEvent(event)

    _MOVES = {Qt.Key.Key_Left: QListView.CursorAction.MoveLeft, Qt.Key.Key_Right: QListView.CursorAction.MoveRight,
              Qt.Key.Key_Up: QListView.CursorAction.MoveUp, Qt.Key.Key_Down: QListView.CursorAction.MoveDown,
              Qt.Key.Key_Home: QListView.CursorAction.MoveHome, Qt.Key.Key_End: QListView.CursorAction.MoveEnd,
              Qt.Key.Key_PageUp: QListView.CursorAction.MovePageUp,
              Qt.Key.Key_PageDown: QListView.CursorAction.MovePageDown}

    def selected_rows(self) -> List[QModelIndex]:
        """The selected tiles in view order, or the current one if none is selected."""
        rows = sorted(self.selectionModel().selectedIndexes(), key=lambda i: i.row())
        if not rows and self.currentIndex().isValid():
            rows = [self.currentIndex()]
        return rows

    def make_wall(self) -> None:
        """Lay the tiles out in wrapping rows that scroll vertically by pixel (the Gallery grid)."""
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setWrapping(True)
        self.setSpacing(4)
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def enable_hires(self) -> None:
        """Draw tiles bigger than their thumbnails from sharp copies of the images."""
        self.itemDelegate().hires = HiResCache(self.viewport().update, self)

    def shutdown(self) -> None:
        hires = self.itemDelegate().hires
        if hires is not None:
            hires.shutdown()

    def is_feed(self) -> bool:
        return self.itemDelegate().zoom >= self.feed_zoom()

    def feed_zoom(self) -> float:
        """The zoom at which a 1152×896 tile fills the width. Measured as if the scroll bar
        showed, so it showing or hiding doesn't flip the view in and out of the feed."""
        d = self.itemDelegate()
        sb = self.verticalScrollBar()
        width = self.viewport().width() - (0 if sb.isVisible() else sb.sizeHint().width()) - 2 * self.spacing()
        inner = width - 2 * d.PAD
        return max(self.ZOOM_MIN, (inner / self.FEED_ASPECT + 2 * d.PAD) / d.size.height())

    def zoom(self) -> float:
        """The tiles' zoom as it shows now (the feed's own zoom while in the feed)."""
        return min(self.itemDelegate().zoom, self.feed_zoom())

    def zoom_setting(self) -> float:
        """The zoom to remember: ``FEED`` for the feed, so it stays one at any width."""
        return self.itemDelegate().zoom

    def restore_zoom(self, z: float) -> None:
        self.itemDelegate().zoom = max(self.ZOOM_MIN, min(self.FEED, z))
        self._sync_feed()
        self.doItemsLayout()

    def _sync_feed(self) -> None:
        d = self.itemDelegate()
        d.feed_width = max(1, self.viewport().width() - 2 * self.spacing()) if d.fit_height and self.is_feed() else 0

    def set_zoom(self, z: float, anchor: Optional[QPoint] = None) -> None:
        d = self.itemDelegate()
        z = max(self.ZOOM_MIN, z)
        if z >= self.feed_zoom() - 1e-3:
            z = self.FEED
        if abs(z - d.zoom) < 1e-3 or (z == self.FEED and self.is_feed()):
            return
        idx = self.indexAt(anchor) if anchor is not None else QModelIndex()
        if idx.isValid():
            r = self.visualRect(idx)
            fy = (anchor.y() - r.top()) / max(1, r.height())
        d.zoom = z
        self._sync_feed()
        self.doItemsLayout()
        if idx.isValid():
            r = self.visualRect(idx)
            sb = self.verticalScrollBar()
            sb.setValue(sb.value() + round(r.top() + fy * r.height() - anchor.y()))
        self.zoom_changed.emit(self.zoom())

    def resizeEvent(self, event) -> None:
        was = self.itemDelegate().feed_width
        self._sync_feed()
        super().resizeEvent(event)
        if bool(was) != bool(self.itemDelegate().feed_width):
            self.doItemsLayout()
            self.zoom_changed.emit(self.zoom())

    def wheelEvent(self, event) -> None:
        if not (event.modifiers() & Qt.KeyboardModifier.ControlModifier) or not self.itemDelegate().fit_height:
            super().wheelEvent(event)
            return
        event.accept()
        steps = event.angleDelta().y() / 120  # touchpads send fractions of a notch
        if steps:
            self.set_zoom(self.zoom() * 1.12 ** steps, event.position().toPoint())

    def updateGeometries(self) -> None:  # noqa: N802 (Qt API)
        # Qt makes a scroll step one tile tall, so a wheel notch jumps further the bigger
        # the tiles; keep it a fixed distance at any zoom instead.
        super().updateGeometries()
        self.verticalScrollBar().setSingleStep(self.SCROLL_STEP)

    def dataChanged(self, top_left, bottom_right, roles=()) -> None:  # noqa: N802 (Qt API)
        super().dataChanged(top_left, bottom_right, roles)
        if self.itemDelegate().fit_height and (not roles or int(ThumbRole) in [int(r) for r in roles]):
            self.scheduleDelayedItemsLayout()


class HistoryFilter(QSortFilterProxyModel):
    """Gallery filter: search words (all must appear in the file name or its stored
    parameters), a mode (0 all, 1 txt2img, 2 refined, 3 with LoRAs) and optionally a
    character (only images made with it) and, with a character, an outfit (``NO_OUTFIT``:
    images that record none)."""

    NO_OUTFIT = "none"

    ALL, TXT2IMG, REFINED, WITH_LORAS = range(4)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._words: List[str] = []
        self._mode = 0
        self._character: Optional[str] = None
        self._outfit: Optional[str] = None

    def set_query(self, text: str) -> None:
        self._refilter(lambda: setattr(self, "_words", text.lower().split()))

    def set_mode(self, mode: int) -> None:
        self._refilter(lambda: setattr(self, "_mode", mode))

    def set_character(self, cid: Optional[str]) -> None:
        self._refilter(lambda: setattr(self, "_character", cid))

    def set_outfit(self, oid: Optional[str]) -> None:
        """Only images with outfit ``oid`` (None: any). Applies only while a character is set."""
        self._refilter(lambda: setattr(self, "_outfit", oid))

    @property
    def mode(self) -> int:
        return self._mode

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
        if self._character is not None:
            if idx.data(CharacterRole) != self._character:
                return False
            if self._outfit is not None and (idx.data(OutfitRole) or self.NO_OUTFIT) != self._outfit:
                return False
        path = idx.data(PathRole) or ""
        params = idx.data(ParamsRole) or ""
        if self._mode:
            refined = "Denoising strength:" in params or is_refined(path, {})
            if self._mode == 1 and refined or self._mode == 2 and not refined:
                return False
            if self._mode == 3 and "<lora:" not in params:
                return False
        if self._words:
            char = self.character_names.get(idx.data(CharacterRole) or "", idx.data(CharacterRole) or "")
            hay = f"{Path(path).name}\n{params}\n{char}".lower()
            return all(w in hay for w in self._words)
        return True

    character_names: Dict[str, str] = {}  # id -> name, so a search for a character's name finds its images


class CharacterImages(QSortFilterProxyModel):
    """History items made with one character."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._id: Optional[str] = None

    def set_character(self, cid: Optional[str]) -> None:
        if hasattr(self, "beginFilterChange"):  # Qt 6.10+
            self.beginFilterChange()
            self._id = cid
            self.endFilterChange(QSortFilterProxyModel.Direction.Rows)
        else:
            self._id = cid
            self.invalidateFilter()

    def filterAcceptsRow(self, row: int, parent: QModelIndex) -> bool:  # noqa: N802 (Qt API)
        return self._id is not None and self.sourceModel().index(row, 0, parent).data(CharacterRole) == self._id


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
class FolderCombo(QComboBox):
    """A combo whose popup is a cascading menu: items whose data is a path ("a/b/x.safetensors")
    sit in a submenu per folder, each folder with a › that opens it to the side. Folders come
    before files, both in name order. The closed combo still shows the item's full text."""

    def showPopup(self) -> None:
        menu = QMenu(self)
        menu.setMinimumWidth(self.width())
        group = QActionGroup(menu)
        tree: dict = {}  # folder name -> subtree; "" -> [(leaf text, index)]
        loose = []       # items that aren't installed files ("x (not found)"): listed first
        for i in range(self.count()):
            data = self.itemData(i)
            if not isinstance(data, str) or self.itemText(i).endswith("(not found)"):
                loose.append((self.itemText(i), i))
                continue
            *folders, leaf = re.split(r"[\\/]", data)
            node = tree
            for folder in folders:
                node = node.setdefault(folder, {})
            node.setdefault("", []).append((display_name(leaf), i))
        folder_icon = theme.icon("folder", theme.TEXT2, size=16)

        def add_item(m: QMenu, text: str, i: int) -> None:
            a = QAction(text, m, checkable=True, checked=i == self.currentIndex())
            a.setToolTip(str(self.itemData(i, Qt.ItemDataRole.ToolTipRole) or ""))
            a.triggered.connect(lambda _=False, i=i: self.setCurrentIndex(i))
            group.addAction(a)
            m.addAction(a)

        def build(m: QMenu, node: dict) -> None:
            m.setFont(self.font())
            m.setToolTipsVisible(True)
            for folder in sorted((k for k in node if k), key=str.casefold):
                build(m.addMenu(folder_icon, folder), node[folder])
            for text, i in sorted(node.get("", []), key=lambda t: t[0].casefold()):
                add_item(m, text, i)

        for text, i in loose:
            add_item(menu, text, i)
        if loose and tree:
            menu.addSeparator()
        build(menu, tree)
        if menu.isEmpty():
            menu.addAction("No LoRAs installed").setEnabled(False)
        menu.exec(self.mapToGlobal(QPoint(0, self.height() + 2)))


class LoraChain(Card):
    """Ordered (LoRA, strength) rows, each with an on/off switch. A switched-off row keeps
    its place and strength but isn't applied: ``chain()`` is what's applied, ``full_chain()``
    includes the off rows. ``changed`` fires on any edit."""

    OFF_OPACITY = 0.4

    changed = Signal()

    def __init__(self, title: str = "LoRA chain", empty_text: str = "No LoRAs.") -> None:
        self.add_btn = button("Add", "plus", "small")
        super().__init__(title, self.add_btn)
        self._empty_text = empty_text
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
        self.add_btn.clicked.connect(self._add_clicked)
        self._sync()

    def _add_clicked(self) -> None:
        self.add_row(self._names[0] if self._names else "", 1.0)
        self.changed.emit()

    def _sync(self) -> None:
        on = sum(r.switch.isChecked() for r in self._rows)
        self.badge.setText(str(on) if on == len(self._rows) else f"{on}/{len(self._rows)}")
        self.badge.setToolTip(f"{on} of {len(self._rows)} applied")
        self._empty.setText(self._empty_text)
        self._empty.setVisible(not self._rows)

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

    def add_row(self, name: str, strength: float, enabled: bool = True) -> None:
        row = QFrame()
        row.setObjectName("loraRow")
        v = QVBoxLayout(row)
        v.setContentsMargins(10, 8, 6, 10)
        v.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(2)
        row.switch = Switch()
        row.switch.setChecked(enabled)
        row.switch.setToolTip("Apply this LoRA (off: kept in the chain but not applied)")
        row.switch.setAccessibleName("Apply this LoRA")
        row.switch.toggled.connect(lambda _on: self._toggled(row))
        top.addWidget(row.switch)
        top.addSpacing(6)
        row.combo = FolderCombo()
        row.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row.combo.setMinimumContentsLength(10)
        row.combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row.combo.setFont(theme.font(12, mono=True))
        self._fill(row.combo, name)
        row.combo.currentIndexChanged.connect(self.changed)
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
        row.strength.valueChanged.connect(self.changed)
        slider = synced_slider(row.strength, 0.0, 2.0)
        slider.setAccessibleName("Strength")
        bottom.addWidget(slider, 1)
        bottom.addWidget(row.strength)
        v.addLayout(bottom)
        row.dim = []  # the combo and strength widgets, dimmed while the row is off
        for w in (row.combo, slider, row.strength):
            effect = QGraphicsOpacityEffect(w)
            w.setGraphicsEffect(effect)
            row.dim.append(effect)
        self._rows.append(row)
        self._box.addWidget(row)
        self._show_state(row)
        self._sync()

    def _show_state(self, row: QFrame) -> None:
        on = row.switch.isChecked()
        for effect in row.dim:
            effect.setOpacity(1.0 if on else self.OFF_OPACITY)
            effect.setEnabled(not on)  # an idle effect still renders off-screen: skip it when on
        row.setProperty("off", not on)
        row.style().unpolish(row)
        row.style().polish(row)

    def _toggled(self, row: QFrame) -> None:
        self._show_state(row)
        self._sync()
        self.changed.emit()

    def _move(self, row: QFrame, delta: int) -> None:
        i = self._rows.index(row)
        j = i + delta
        if 0 <= j < len(self._rows):
            self._rows[i], self._rows[j] = self._rows[j], self._rows[i]
            self._box.removeWidget(row)
            self._box.insertWidget(j + 1, row)  # +1: the hint label is item 0
            self.changed.emit()

    def _remove(self, row: QFrame, notify: bool = True) -> None:
        self._rows.remove(row)
        self._box.removeWidget(row)
        row.hide()
        row.deleteLater()
        self._sync()
        if notify:
            self.changed.emit()

    def set_chain(self, loras: Optional[List[Tuple[str, float]]]) -> None:
        """Show ``loras`` (None: none), all switched on. Doesn't fire ``changed``."""
        self.set_full_chain([(n, w, True) for n, w in loras or []])

    def set_full_chain(self, full: Optional[List[Tuple[str, float, bool]]]) -> None:
        """Show ``full`` (name, strength, enabled) rows. Doesn't fire ``changed``."""
        self.blockSignals(True)
        try:
            for row in list(self._rows):
                self._remove(row, notify=False)
            for name, strength, enabled in full or []:
                self.add_row(name, strength, enabled)
        finally:
            self.blockSignals(False)

    def chain(self) -> List[Tuple[str, float]]:
        """The applied LoRAs, in order."""
        return [(n, w) for n, w, on in self.full_chain() if on]

    def full_chain(self) -> List[Tuple[str, float, bool]]:
        """Every row, switched off ones included: (name, strength, enabled)."""
        return [(r.combo.currentData(), r.strength.value(), r.switch.isChecked())
                for r in self._rows if r.combo.currentData()]
