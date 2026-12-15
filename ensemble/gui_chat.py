"""The Chat page: chat with characters through Ollama (``chat_service.Chats``).

Three panes: the characters (those with chat set up, then "Deleted character" for chats whose
character is gone, then "Set up chat" for the rest), that character's chats, and the open chat's
transcript with its composer. Every change goes through ``Chats``, the only writer of chat files.
The page follows its events, which reach the window's thread through a ``gui.LibraryEvents``
bridge, always queued: model requests run on the service's worker thread, and ``Chats`` raises
some events while it holds a chat's lock, so a handler that read the chat back at once would deadlock.

The transcript is rebuilt from the saved chat after each change. Widgets whose content didn't
change are kept (keyed by message id), so a long chat re-renders cheaply. A streamed reply has
its own row until its request is done. Meanwhile the reply it replaces (Regenerate) or extends
(Continue) is hidden, and so is a new reply saved before ``chat_done`` arrives.

Also here: the memory panel (``MemoryDialog``, with Condense's before/after), the character
editor's Chat section (``ChatSettingsEditor``), the Settings page's Chat card
(``ChatSettingsCard``) and "Send to chat…" (``SendToChatDialog``). Requests to Ollama made for
the GUI itself (the model list, the connection check) run on a plain thread (``run_async``).
"""

from __future__ import annotations

import dataclasses
import html
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from PySide6.QtCore import QBuffer, QByteArray, QEvent, QObject, QPoint, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QDoubleValidator, QFont, QFontMetrics, QGuiApplication, QImage,
                           QIcon, QImageReader, QIntValidator, QPainter, QPainterPath, QPen, QPixmap)
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QTextEdit, QToolButton, QVBoxLayout, QWidget)

from . import chat_memory as CM
from . import theme
from .characters import NO_OUTFIT, Character
from .chat import (CHATS_DIR, ChatConfig, ChatSettings, Message, ModelInfo, OllamaClient, OllamaError,
                   Summary, fetch_models)
from .chat_service import (CONDENSE, CONTINUE, MEMORY, REBUILD, REGENERATE, REPLY, REPLY_KINDS, SCENE, SUMMARISE,
                           ChatBusy)
from .chat_session import CHARS_PER_TOKEN, Notice, Usage, num, worn_outfit
from .gui_characters import draw_cover, load_cover, placeholder_cover
from .service import IMAGE_SUFFIXES
from .widgets import ElidedLabel, Lightbox, Switch, button, field, hline, icon_button, label, section_label, set_tone

Key = Tuple[str, str]
MAX_BUBBLE = 680          # widest a message bubble gets
IMAGE_W, IMAGE_H = 400, 340   # a message's lone picture: at most this, in its own shape
IMAGE_ROW_H = 180             # several: rows of this height, as many to a row as fit
IMAGE_GAP = 6
STATUS_TEXT = {"generating": "{name} is replying", "summarising": "Summarising earlier messages…",
               "captioning": "Describing images…", "rebuilding": "Rebuilding a summary…",
               "merging": "Merging old summaries…", "memory": "Updating memory…",
               "scene": "Picturing the scene: writing the prompt…"}
KIND_TEXT = {REPLY: "replying", CONTINUE: "continuing", REGENERATE: "replying again", SUMMARISE: "summarising",
             REBUILD: "rebuilding a summary", MEMORY: "updating memory", CONDENSE: "condensing memory",
             SCENE: "the picture"}
PICTURE_TEXT = {"scene": "Picturing the scene: writing the prompt…",
                "queued": "Picturing the scene: waiting for the image queue…",
                "drawing": "Picturing the scene: drawing…"}
TESTED_HINT = "Tested beside the image model: 16 layers, 8192. More may not fit."


# ====================================================================== helpers
class _Call(QObject):
    """Runs ``fn`` on a thread and hands (result, error) to ``callback`` on the GUI thread."""

    finished = Signal(object, object)

    def __init__(self, fn: Callable[[], Any], callback: Callable[[Any, Optional[Exception]], None],
                 parent: QObject) -> None:
        super().__init__(parent)
        self._callback = callback
        self.finished.connect(self._deliver)
        threading.Thread(target=self._run, args=(fn,), daemon=True, name="chat-gui").start()

    def _run(self, fn: Callable[[], Any]) -> None:
        try:
            result, error = fn(), None
        except Exception as e:  # handed to the callback
            result, error = None, e
        try:
            self.finished.emit(result, error)
        except RuntimeError:  # the parent (a closed dialog) is gone
            pass

    def _deliver(self, result: Any, error: Optional[Exception]) -> None:
        try:
            self._callback(result, error)
        finally:
            self.deleteLater()


def run_async(parent: QObject, fn: Callable[[], Any], callback: Callable[[Any, Optional[Exception]], None]) -> None:
    _Call(fn, callback, parent)


_AVATARS: Dict[tuple, QPixmap] = {}


def avatar(cid: str, name: str, cover: Optional[Path], w: int, h: int, radius: float = 8.0) -> QPixmap:
    """The character's cover (or its placeholder), cropped to ``w``×``h`` with rounded corners."""
    try:
        mtime = cover.stat().st_mtime if cover else 0.0
    except OSError:
        cover, mtime = None, 0.0
    key = (cid, name, str(cover), mtime, w, h, radius)
    pm = _AVATARS.get(key)
    if pm is None:
        src = load_cover(cover) if cover else None
        if src is None:
            src = placeholder_cover(cid, name or cid, w, h)
        pm = QPixmap(w * 2, h * 2)
        pm.setDevicePixelRatio(2.0)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, w, h), radius, radius)
        p.setClipPath(path)
        draw_cover(p, QRectF(0, 0, w, h), src)
        p.end()
        _AVATARS[key] = pm
    return pm


def gone_avatar(w: int, h: int, radius: float = 8.0) -> QPixmap:
    """A deleted character: a dashed outline with a person in it."""
    pm = QPixmap(w * 2, h * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#151a21"))
    p.setPen(QPen(QColor(theme.RAISED_BORDER), 1, Qt.PenStyle.DashLine))
    p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), radius, radius)
    icon = theme.pixmap("user", "#5b6676", min(w, h) // 2)
    p.drawPixmap(int((w - icon.width() / icon.devicePixelRatio()) / 2),
                 int((h - icon.height() / icon.devicePixelRatio()) / 2), icon)
    p.end()
    return pm


_THUMBS: Dict[tuple, QPixmap] = {}


def thumb(path: Path, max_w: int, max_h: int) -> Optional[QPixmap]:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    key = (str(path), mtime, max_w, max_h)
    if key not in _THUMBS:
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid():
            size.scale(max_w * 2, max_h * 2, Qt.AspectRatioMode.KeepAspectRatio)
            reader.setScaledSize(size)
        img = reader.read()
        if img.isNull():
            return None
        pm = QPixmap.fromImage(img)
        pm.setDevicePixelRatio(2.0)
        _THUMBS[key] = pm
    return _THUMBS[key]


_PICTURES: Dict[tuple, Tuple[QPixmap, QSize]] = {}


def picture(path: Path, max_w: int, max_h: int) -> Optional[Tuple[QPixmap, QSize]]:
    """A picture for the transcript: the size it's shown at (its own shape, fit in max_w × max_h,
    never enlarged) and its pixels at up to twice that, so it stays sharp on a HiDPI screen."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    key = (str(path), mtime, max_w, max_h)
    if key not in _PICTURES:
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        img = reader.read()
        if img.isNull():
            return None
        shown = img.size()
        if shown.width() > max_w or shown.height() > max_h:
            shown = shown.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio)
        shown = QSize(max(1, shown.width()), max(1, shown.height()))
        if img.width() > shown.width() * 2:
            img = img.scaled(shown * 2, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        if len(_PICTURES) >= 96:   # a long chat's pictures: drop the oldest
            del _PICTURES[next(iter(_PICTURES))]
        _PICTURES[key] = (QPixmap.fromImage(img), shown)
    return _PICTURES[key]


_BOLD = re.compile(r"\*\*([^*\n]+)\*\*")
_ITALIC = re.compile(r"\*([^*\n]+)\*")


def rich(text: str, caret: bool = False) -> str:
    """A message as rich text: ``*actions*`` in italics, ``**bold**`` bold, line breaks kept."""
    t = html.escape(text or "")
    t = _BOLD.sub(r"<b>\1</b>", t)
    t = _ITALIC.sub(lambda m: f"<i style='color:{theme.TEXT2}'>{m.group(1)}</i>", t)
    t = t.replace("\n", "<br>")
    if caret:
        t += f"<span style='color:{theme.ACCENT_TEXT}'>▍</span>"
    return f"<div style='line-height:145%'>{t}</div>"


def fmt_when(ts: str, now: Optional[datetime] = None) -> str:
    """``19:31`` today, ``Yesterday``, else ``3 Dec`` (``3 Dec 2025`` in another year)."""
    try:
        dt = datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return ""
    now = now or datetime.now(dt.tzinfo)
    if dt.date() == now.date():
        return dt.strftime("%H:%M")
    if (now.date() - dt.date()).days == 1:
        return "Yesterday"
    return f"{dt.day} {dt.strftime('%b')}" + ("" if dt.year == now.year else f" {dt.year}")


def fmt_time(ts: str) -> str:
    """A message's time: ``19:31`` today, else ``3 Dec 19:31``."""
    try:
        dt = datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return ""
    day = fmt_when(ts)
    return dt.strftime("%H:%M") if ":" in day else f"{day} {dt.strftime('%H:%M')}"


def k(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def plural(n: int, word: str, many: Optional[str] = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"


def _scroll(widget: QWidget) -> QScrollArea:
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setFrameShape(QFrame.Shape.NoFrame)
    s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    s.setWidget(widget)
    return s


class CentredText(QLabel):
    """Wrapped text centred in a panel. A word-wrapped label added with an alignment flag gets a
    guessed width and too little height (its lines are cut off), so this one has a fixed width and
    the height that width needs."""

    def __init__(self, text: str = "", px: int = 13, width: int = 400) -> None:
        super().__init__()
        self.setFont(theme.font(px))
        self.setProperty("tone", "muted")
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedWidth(width)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        super().setText(text)
        self.setFixedHeight(self.heightForWidth(self.width()))


def _clear(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()   # deleted later: don't let it paint meanwhile
            w.deleteLater()
        elif item.layout() is not None:
            _clear(item.layout())


def _busy_message(parent: QWidget) -> None:
    QMessageBox.information(parent, "Chat is busy", "The model is working on this chat. Wait for it to finish, "
                                                    "or press Stop.")


def _invalidate(layout) -> None:
    """Drop the cached sizes of a layout, its nested layouts and its widgets' layouts, as Qt's own
    activation does, so a height-for-width asked for before the next layout pass is current."""
    layout.invalidate()
    for i in range(layout.count()):
        item = layout.itemAt(i)
        sub = item.layout() or (item.widget().layout() if item.widget() is not None else None)
        if sub is not None:
            _invalidate(sub)


# ====================================================================== small widgets
class Row(QWidget):
    """A transcript row whose height is exactly what its width needs. Without it, a wrapped label
    asks for its narrow-width height as a minimum, and the transcript grows a gap at the bottom."""

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.fit_height()

    def fit_height(self) -> None:
        lay = self.layout()
        if lay is None or self.width() <= 0 or not lay.hasHeightForWidth():
            return   # nothing wraps: its minimum height is right as it is
        _invalidate(lay)   # layouts cache height-for-width per width: a new text at the same width is stale
        h = lay.totalHeightForWidth(self.width())
        if h > 0 and h != self.maximumHeight():
            self.setFixedHeight(h)


class Clickable(QFrame):
    """A row that can be clicked (and right-clicked), highlighted while ``current``."""

    clicked = Signal()
    menu = Signal(object)    # global position

    def __init__(self, name: str = "chatRow") -> None:
        super().__init__()
        self.setObjectName(name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hover: List[QWidget] = []   # shown only while the mouse is over the row

    def set_current(self, on: bool) -> None:
        self.setProperty("current", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(e)

    def contextMenuEvent(self, e) -> None:
        self.menu.emit(e.globalPos())

    def enterEvent(self, e) -> None:
        for w in self.hover:
            w.setVisible(True)
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        for w in self.hover:
            w.setVisible(False)
        super().leaveEvent(e)


class ContextMeter(QWidget):
    """Tokens the next send uses, of the context window, with a tick where summarising starts."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(150, 30)
        self.used, self.total, self.soft, self.hard = 0, 0, 0.75, 0.90

    def set_usage(self, used: int, total: int, soft: float, hard: float, tip: str) -> None:
        self.used, self.total, self.soft, self.hard = used, total, soft, hard
        self.setToolTip(tip)
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(theme.font(11))
        p.setPen(QColor(theme.TEXT2))
        p.drawText(QRectF(0, 0, 70, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "Context")
        p.setFont(theme.font(11, mono=True))
        txt = f"{k(self.used)} / {k(self.total)}" if self.total else "–"
        p.drawText(QRectF(0, 0, self.width(), 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, txt)
        bar = QRectF(0, 21, self.width(), 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RAISED))
        p.drawRoundedRect(bar, 3, 3)
        if self.total:
            frac = min(1.0, self.used / self.total)
            color = theme.RED if frac > self.hard else theme.AMBER if frac > self.soft else theme.ACCENT
            p.setBrush(QColor(color))
            p.drawRoundedRect(QRectF(bar.x(), bar.y(), bar.width() * frac, bar.height()), 3, 3)
            p.setBrush(QColor(theme.TEXT3))
            p.drawRect(QRectF(bar.width() * self.soft, bar.y(), 1, bar.height()))
        p.end()


class Banner(QFrame):
    """A notice in the transcript: an error (red), a warning (amber) or information."""

    def __init__(self, kind: str, title: str, body: str = "", command: str = "",
                 actions: Sequence[Tuple[str, Callable[[], None]]] = (), on_close: Optional[Callable[[], None]] = None,
                 status: Optional[Callable[[str], None]] = None) -> None:
        super().__init__()
        self.setObjectName("banner")
        self.setProperty("kind", kind)
        self.setMaximumWidth(MAX_BUBBLE)
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 12, 10, 12)
        v.setSpacing(8)
        head = QHBoxLayout()
        if title:
            head.addWidget(label(title, 13, weight=QFont.Weight.DemiBold, wrap=True), 1)
        if on_close:
            x = icon_button("x", "Dismiss", size=24, icon_size=13)
            x.clicked.connect(on_close)
            head.addWidget(x, 0, Qt.AlignmentFlag.AlignTop)
        if head.count():
            v.addLayout(head)
        if body:
            b = label(body, 13, wrap=True)
            b.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v.addWidget(b)
        if command:
            row = QHBoxLayout()
            cmd = QLabel(command)
            cmd.setObjectName("command")
            cmd.setFont(theme.font(12, mono=True))
            cmd.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            copy = button("Copy", variant="small")

            def do_copy() -> None:
                QGuiApplication.clipboard().setText(command)
                if status:
                    status(f"Copied: {command}")
            copy.clicked.connect(do_copy)
            row.addWidget(cmd, 1)
            row.addWidget(copy)
            v.addLayout(row)
        if actions:
            row = QHBoxLayout()
            row.setSpacing(8)
            for text, fn in actions:
                b = button(text, variant="small")
                b.clicked.connect(fn)
                row.addWidget(b)
            row.addStretch(1)
            v.addLayout(row)


def centred(w: QWidget, stretch: int = 10) -> QWidget:
    """``w`` in the middle of the transcript's width (up to its maximum width)."""
    holder = Row()
    h = QHBoxLayout(holder)
    h.setContentsMargins(0, 0, 0, 0)
    h.addStretch(1)
    h.addWidget(w, stretch)
    h.addStretch(1)
    return holder


def pill(text: str, spinner: bool = False) -> QWidget:
    lab = QLabel(("◌  " if spinner else "") + text)
    lab.setObjectName("pill")
    lab.setFont(theme.font(12))
    holder = Row()
    h = QHBoxLayout(holder)
    h.setContentsMargins(0, 0, 0, 0)
    h.addStretch(1)
    h.addWidget(lab)
    h.addStretch(1)
    holder.text_label = lab  # type: ignore[attr-defined]
    return holder


class Composer(QTextEdit):
    """The message box: Enter sends, Shift+Enter is a new line; grows to a few lines. Pasted or
    dropped images go to ``images`` instead of the text."""

    submit = Signal()
    images = Signal(list)   # [Path or bytes]

    MIN_H, MAX_H = 46, 180

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("composerEdit")
        self.setAcceptRichText(False)
        self.setFont(theme.font(14))
        self.setTabChangesFocus(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().contentsChanged.connect(self._grow)
        self.setFixedHeight(self.MIN_H)

    def text(self) -> str:
        return self.toPlainText()

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
                e.modifiers() & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.AltModifier)):
            self.submit.emit()
            return
        super().keyPressEvent(e)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._grow()

    def _grow(self) -> None:
        h = int(self.document().size().height()) + 2 * self.frameWidth() + 8
        self.setFixedHeight(max(self.MIN_H, min(self.MAX_H, h)))

    def canInsertFromMimeData(self, source) -> bool:
        return source.hasImage() or source.hasUrls() or super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source) -> None:
        if source.hasImage():
            img = QImage(source.imageData())
            if not img.isNull():
                self.images.emit([image_bytes(img)])
                return
        if source.hasUrls():
            paths = [Path(u.toLocalFile()) for u in source.urls() if u.isLocalFile()]
            paths = [p for p in paths if p.suffix.lower() in IMAGE_SUFFIXES]
            if paths:
                self.images.emit(paths)
                return
        self.insertPlainText(source.text())


def image_bytes(img: QImage) -> bytes:
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QBuffer.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(data.data())


@dataclass
class Attachment:
    source: Union[Path, bytes]
    pixmap: Optional[QPixmap]
    name: str


# ====================================================================== transcript rows
class ImageBubble(QWidget):
    """A message's picture as a bubble of its own, the picture's shape with rounded corners (as a
    messaging app shows a sent picture). Click, or Enter when focused, to view it. A picture of the
    scene (``deletable``) has a delete button on hover, and Delete picture in its menu."""
    clicked = Signal(str)
    delete_requested = Signal(str)
    RADIUS = 12.0

    def __init__(self, path: Path, caption: str, max_w: int, max_h: int, deletable: bool = False) -> None:
        super().__init__()
        self.path = path
        self.deletable = deletable
        got = picture(path, max_w, max_h)
        self.pm = got[0] if got else None
        self.natural = got[1] if got else QSize(min(max_w, 220), min(max_h, 160))
        self._hover = self._keyboard = False
        self.setToolTip(caption or path.name)
        self.setAccessibleName("Open attached image")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.trash: Optional[QToolButton] = None
        if deletable:
            self.trash = icon_button("trash", "Delete this picture (the reply stays)", size=28, icon_size=14,
                                     color=theme.TEXT)
            self.trash.setParent(self)
            self.trash.setStyleSheet("QToolButton { background: rgba(8, 10, 14, 200); border: none; border-radius: 14px; }"
                                     "QToolButton:hover { background: rgba(127, 29, 29, 230); }")
            self.trash.clicked.connect(lambda: self.delete_requested.emit(str(self.path)))
            self.trash.hide()
        self.setFixedSize(self.natural)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self.trash is not None:
            self.trash.move(self.width() - self.trash.width() - 6, 6)

    def contextMenuEvent(self, e) -> None:
        m = QMenu(self)
        m.addAction("View", lambda: self.clicked.emit(str(self.path)))
        m.addAction("Open in another app", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path))))
        if self.deletable:
            m.addSeparator()
            m.addAction(theme.icon("trash", theme.RED, size=16), "Delete picture",
                        lambda: self.delete_requested.emit(str(self.path)))
        m.exec(e.globalPos())

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        shape = QPainterPath()
        shape.addRoundedRect(r, self.RADIUS, self.RADIUS)
        if self.pm is not None:
            p.setClipPath(shape)
            p.drawPixmap(self.rect(), self.pm)
            p.setClipping(False)
        else:
            p.fillPath(shape, QColor(theme.PANEL))
            p.setPen(QColor(theme.MUTED))
            p.setFont(theme.font(12))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "image missing")
        ring = self._keyboard and self.hasFocus()   # tabbed to: the accent ring, as buttons have
        p.setPen(QPen(QColor(theme.ACCENT if ring else theme.RAISED_BORDER if self._hover else theme.CARD_BORDER),
                      1.5 if ring else 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(shape)
        p.end()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit(str(self.path))
        super().mouseReleaseEvent(e)

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit(str(self.path))
            return
        if e.key() == Qt.Key.Key_Delete and self.deletable:
            self.delete_requested.emit(str(self.path))
            return
        super().keyPressEvent(e)

    def enterEvent(self, e) -> None:
        self._hover = True
        if self.trash is not None:
            self.trash.show()
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        self._hover = False
        if self.trash is not None:
            self.trash.hide()
        self.update()
        super().leaveEvent(e)

    def focusInEvent(self, e) -> None:
        self._keyboard = e.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
        self.update()
        super().focusInEvent(e)

    def focusOutEvent(self, e) -> None:
        self.update()
        super().focusOutEvent(e)


class Pictures(QWidget):
    """A message's pictures, under its text: a lone one large, several in rows of one height (as
    many to a row as fit). Each keeps its own shape; a row too wide for the window shrinks."""
    clicked = Signal(str)
    delete_requested = Signal(str)

    def __init__(self, images: Sequence[Tuple[Path, str]], right: bool, deletable: bool = False) -> None:
        super().__init__()
        self.right = right
        lone = len(images) == 1
        self.pics: List[ImageBubble] = []
        for path, caption in images:
            pic = ImageBubble(path, caption, IMAGE_W, IMAGE_H if lone else IMAGE_ROW_H, deletable)
            pic.setParent(self)
            pic.clicked.connect(self.clicked)
            pic.delete_requested.connect(self.delete_requested)
            self.pics.append(pic)
        self.arrange(MAX_BUBBLE)

    def arrange(self, max_w: int) -> int:
        """Lay the pictures out at most ``max_w`` wide; returns the width they take."""
        if len(self.pics) == 1:
            want = [self.pics[0].natural]
        else:   # each at the row height, its width from its shape
            want = [QSize(max(1, round(p.natural.width() * IMAGE_ROW_H / p.natural.height())), IMAGE_ROW_H)
                    for p in self.pics]
        rows: List[List[Tuple[ImageBubble, QSize]]] = [[]]
        used = 0
        for pic, s in zip(self.pics, want):
            if rows[-1] and used + IMAGE_GAP + s.width() > max_w:
                rows.append([])
                used = 0
            used += (IMAGE_GAP if rows[-1] else 0) + s.width()
            rows[-1].append((pic, s))
        laid = []
        for row in rows:
            gaps = IMAGE_GAP * (len(row) - 1)
            total = sum(s.width() for _p, s in row)
            k = min(1.0, (max_w - gaps) / total) if total and max_w > gaps else 1.0
            sized = [(p, QSize(max(1, round(s.width() * k)), max(1, round(s.height() * k)))) for p, s in row]
            laid.append((sized, sum(s.width() for _p, s in sized) + gaps))
        width = max(w for _r, w in laid)
        y = 0
        for sized, w in laid:
            x = width - w if self.right else 0
            for pic, s in sized:
                pic.setFixedSize(s)
                pic.move(x, y)
                x += s.width() + IMAGE_GAP
            y += max(s.height() for _p, s in sized) + IMAGE_GAP
        self.setFixedSize(width, y - IMAGE_GAP)
        return width


class ChatViewer(Lightbox):
    """The Gallery's in-window viewer, for a chat's pictures: every picture in the chat, oldest
    first, its time and caption below. A picture of the scene can be deleted here (the trash
    button, Delete, or the menu); the reply stays."""
    delete_requested = Signal(str)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.name.setFont(theme.font(13))
        self.items: List[Tuple[Path, str, bool]] = []   # path, caption line, deletable
        self.index = -1
        self.step_requested.connect(self._step)
        self.canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self._menu)
        self.trash_btn = self._button("trash", "Delete this picture (Delete). The reply stays.", 40, 18)
        self.trash_btn.clicked.connect(self._delete)

    def current(self) -> Optional[Tuple[Path, str, bool]]:
        return self.items[self.index] if 0 <= self.index < len(self.items) else None

    def show_items(self, items: List[Tuple[Path, str, bool]], path: Path) -> None:
        self.items = items
        self.index = next((i for i, it in enumerate(items) if it[0] == path), 0 if items else -1)
        self._show()

    def set_items(self, items: List[Tuple[Path, str, bool]]) -> None:
        """The chat changed: keep the picture on show, or show the one now in its place."""
        cur = self.current()
        self.items = items
        if not items:
            self.close_box()
            return
        i = next((i for i, it in enumerate(items) if cur is not None and it[0] == cur[0]), None)
        if i is not None:   # still there: only its place and caption may have changed (keep the zoom)
            self.index = i
            self._caption(cur[0].name, i, len(items))
            self._label()
            return
        self.index = max(0, min(self.index, len(items) - 1))
        self._show()

    def _show(self) -> None:
        cur = self.current()
        if cur is None:
            return
        reader = QImageReader(str(cur[0]))
        reader.setAutoTransform(True)
        img = reader.read()
        if img.isNull():
            self.set_unreadable(str(cur[0]), self.index, len(self.items))
        else:
            self.set_pixmap(QPixmap.fromImage(img), str(cur[0]), self.index, len(self.items))
        self._label()

    def _label(self) -> None:
        cur = self.current()
        self.name.setText(cur[1] if cur else "")
        self.name.setToolTip(cur[1] if cur else "")
        self.trash_btn.setVisible(bool(cur and cur[2]))

    def _step(self, delta: int) -> None:
        if 0 <= self.index + delta < len(self.items):
            self.index += delta
            self._show()

    def _delete(self) -> None:
        cur = self.current()
        if cur is not None and cur[2]:
            self.delete_requested.emit(str(cur[0]))

    def _menu(self, pos: QPoint) -> None:
        cur = self.current()
        if cur is None:
            return
        m = QMenu(self)
        m.addAction("Open in another app", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(cur[0]))))
        if cur[2]:
            m.addSeparator()
            a = m.addAction(theme.icon("trash", theme.RED, size=16), "Delete picture", self._delete)
            a.setShortcut(Qt.Key.Key_Delete)
            a.setShortcutVisibleInContextMenu(True)
        m.exec(self.canvas.mapToGlobal(pos))

    def _layout(self) -> None:
        super()._layout()
        if hasattr(self, "trash_btn"):
            self.trash_btn.move(self.close_btn.x() - 10 - self.trash_btn.width(), 16)

    def event(self, event) -> bool:
        # Delete is this viewer's while it's open, not a window shortcut's
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Delete:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Delete:
            self._delete()
        else:
            super().keyPressEvent(event)


class Bubble(QFrame):
    def __init__(self, mine: bool, text: str, pending: bool = False) -> None:
        super().__init__()
        self.setObjectName("bubblePending" if pending else "bubbleMe" if mine else "bubbleThem")
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(10)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        self.text.setFont(theme.font(14))
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        v.addWidget(self.text)
        self.raw = ""
        self.set_text(text)

    def set_text(self, text: str, caret: bool = False) -> None:
        self.raw = text
        self.text.setText(rich(text, caret))
        self.text.setVisible(bool(text) or caret)

    def natural(self) -> int:
        fm = QFontMetrics(self.text.font())
        widest = max((fm.horizontalAdvance(line) for line in self.raw.split("\n")), default=0)
        return max(widest + 12, 40) + 30


class MessageRow(Row):
    """One message: its bubble (left for the character, right for the user), then a line with its
    time and, on hover, Copy / Edit / Delete. The last reply also has Regenerate and Continue. In
    edit mode the bubble is a text box with Save (and, for the user's message, Save and resend)."""

    action = Signal(str, str)        # action, message id
    image_clicked = Signal(str)
    picture_delete = Signal(str)     # a picture of the scene's path

    def __init__(self, m: Message, speaker: str, images: Sequence[Tuple[Path, str]], *, last_reply: bool = False,
                 can_regenerate: bool = False, editing: bool = False, later: int = 0, stream: bool = False,
                 pending: bool = False, you: str = "") -> None:
        super().__init__()
        self.mid = m.id
        self.mine = m.role == "user"
        self.bubble: Optional[Bubble] = None
        self.pictures: Optional[Pictures] = None
        self.editor: Optional[QPlainTextEdit] = None
        self.tools: List[QWidget] = []
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.col = QWidget()
        cv = QVBoxLayout(self.col)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(4)
        if editing:
            self.editor = QPlainTextEdit(m.content)
            self.editor.setFont(theme.font(14))
            self.editor.setMinimumHeight(120)
            cv.addWidget(self.editor)
            row = QHBoxLayout()
            row.setSpacing(8)
            row.addStretch(1)
            cancel = button("Cancel", variant="small")
            cancel.clicked.connect(lambda: self.action.emit("cancel_edit", self.mid))
            save = button("Save", variant="small")
            save.clicked.connect(lambda: self.action.emit("save", self.mid))
            row.addWidget(cancel)
            row.addWidget(save)
            if self.mine:
                resend = button("Save and resend", "send", "primary", icon_color=theme.ON_ACCENT)
                resend.setToolTip(f"Ask for a new reply to it. The {plural(later, 'message')} after it are deleted."
                                  if later else "Ask for a reply to it")
                resend.clicked.connect(lambda: self.action.emit("save_resend", self.mid))
                row.addWidget(resend)
            cv.addLayout(row)
        else:
            self.bubble = Bubble(self.mine, m.content, pending=pending)
            if stream:
                self.bubble.set_text(m.content, caret=True)
            # a message that's only pictures has no text bubble, just theirs
            self.bubble.setVisible(bool(m.content) or stream or pending or not images)
            # A row with a stretch, not an alignment flag: an aligned widget gets its size-hint width
            # but the column's height-for-width is worked out at the full width, so a wrapped bubble
            # narrower than its column was cut off. _fit gives the bubble a fixed width.
            brow = QHBoxLayout()
            brow.setContentsMargins(0, 0, 0, 0)
            brow.setSpacing(0)
            if self.mine:
                brow.addStretch(1)
            brow.addWidget(self.bubble)
            if not self.mine:
                brow.addStretch(1)
            cv.addLayout(brow)
            if images:
                # each picture a bubble of its own under the text, in the picture's own shape
                # a reply's pictures are of the scene: each can go on its own, the reply staying
                self.pictures = Pictures(images, right=self.mine, deletable=not self.mine)
                self.pictures.clicked.connect(self.image_clicked)
                self.pictures.delete_requested.connect(self.picture_delete)
                irow = QHBoxLayout()
                irow.setContentsMargins(0, 0, 0, 0)
                if self.mine:
                    irow.addStretch(1)
                irow.addWidget(self.pictures)
                if not self.mine:
                    irow.addStretch(1)
                if not self.bubble.isHidden():
                    cv.addSpacing(2)
                cv.addLayout(irow)
            meta = QHBoxLayout()
            meta.setSpacing(2)
            self.meta = label("", 11, "accent" if stream else "muted")
            if pending:
                self.meta.setText("Waits for the model to finish, then sends")
            elif not stream:
                # chatting as another character: their name, marked as you, so it's clear who's who
                bits = [(f"{you} (you)" if you else "You") if self.mine else speaker, fmt_time(m.ts)]
                if m.images:
                    bits.append(plural(len(m.images), "image"))
                self.meta.setText(" · ".join(b for b in bits if b))
                if m.model:
                    self.meta.setToolTip(f"{m.model} · {m.tokens} tokens" if m.tokens else m.model)
                elif self.mine and you:
                    self.meta.setToolTip(f"You, chatting as {you} (Chat settings › Chat as)")
            if not stream and not pending:
                for name, tip, act in (("copy", "Copy", "copy"),
                                       ("edit", "Edit and resend" if self.mine else "Edit", "edit"),
                                       ("trash", "Delete message", "delete")):
                    b = icon_button(name, tip, size=28, icon_size=14)
                    b.clicked.connect(lambda _=False, a=act: self.action.emit(a, self.mid))
                    b.setVisible(False)
                    self.tools.append(b)
            extra: List[QWidget] = []
            if last_reply:
                if can_regenerate:
                    r = button("Regenerate", "refresh", "small")
                    r.setToolTip("Replace this reply with a new one")
                    r.clicked.connect(lambda: self.action.emit("regenerate", self.mid))
                    extra.append(r)
                c = button("Continue", "right", "small")
                c.setToolTip("Make this reply longer")
                c.clicked.connect(lambda: self.action.emit("continue", self.mid))
                extra.append(c)
            if self.mine:
                meta.addStretch(1)
                for w in self.tools + extra:
                    meta.addWidget(w)
                meta.addSpacing(6)
                meta.addWidget(self.meta)
            else:
                meta.addWidget(self.meta)
                meta.addSpacing(6)
                for w in extra + self.tools:
                    meta.addWidget(w)
                meta.addStretch(1)
            holder = QWidget()
            holder.setFixedHeight(30)
            holder.setLayout(meta)
            meta.setContentsMargins(0, 0, 0, 0)
            cv.addWidget(holder)
            self._meta_min = self.meta.sizeHint().width() + 32 * len(self.tools) + sum(
                w.sizeHint().width() + 4 for w in extra) + 12
        if self.mine:
            outer.addStretch(1)
            outer.addWidget(self.col)
        else:
            outer.addWidget(self.col)
            outer.addStretch(1)
        self._fit()

    def set_stream(self, text: str, meta: str) -> None:
        if self.bubble is not None:
            self.bubble.set_text(text, caret=True)
        self.meta.setText(meta)
        self._fit()

    def _fit(self) -> None:
        avail = self.width() or 900
        widest = min(MAX_BUBBLE, max(220, avail - 56))
        if self.editor is not None or self.bubble is None:
            self.col.setFixedWidth(widest)
        else:
            w = min(widest, self.bubble.natural())
            self.bubble.setFixedWidth(w)
            if self.bubble.isHidden():
                w = 0
            if self.pictures is not None:
                w = max(w, self.pictures.arrange(widest))
            self.col.setFixedWidth(min(widest, max(w, self._meta_min)))
        self.fit_height()

    def resizeEvent(self, e) -> None:
        QWidget.resizeEvent(self, e)
        self._fit()

    def enterEvent(self, e) -> None:
        for w in self.tools:
            w.setVisible(True)
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        for w in self.tools:
            w.setVisible(False)
        super().leaveEvent(e)


class SummaryRow(Row):
    """A divider where a summary chunk ends ("Messages 1–40 summarised"); click it for the
    summary, with Edit, Rebuild and (for a merged chunk) Unmerge."""

    action = Signal(str, int)        # toggle / edit / rebuild / unmerge, chunk index

    def __init__(self, index: int, s: Summary, expanded: bool) -> None:
        super().__init__()
        self.index = index
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(10)
        a, b = num(s.from_id), num(s.through)
        text = f"Messages {a}–{b} summarised" if a != b else f"Message {a} summarised"
        if s.stale:
            text += " · rebuilt before the next send"
        toggle = QPushButton(text)
        toggle.setObjectName("divider")
        toggle.setIcon(theme.icon("down" if expanded else "right", theme.TEXT2, size=14))
        toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        toggle.setToolTip("Hide the summary" if expanded else "Show the summary sent instead of these messages")
        toggle.clicked.connect(lambda: self.action.emit("toggle", self.index))
        # aligned, or the lines' 1 px maximum height would squash the whole row
        row.addWidget(hline(), 1, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(toggle)
        row.addWidget(hline(), 1, Qt.AlignmentFlag.AlignVCenter)
        v.addLayout(row)
        if expanded:
            box = QFrame()
            box.setObjectName("summaryBox")
            box.setMaximumWidth(MAX_BUBBLE)
            bv = QVBoxLayout(box)
            bv.setContentsMargins(14, 12, 14, 12)
            bv.setSpacing(10)
            body = label(s.text, 13, "body", wrap=True)
            body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            bv.addWidget(body)
            foot = QHBoxLayout()
            foot.setSpacing(8)
            if s.stale:
                hint = "A message in it was edited or deleted: it's rebuilt from the transcript before the next send"
            elif s.parts:
                hint = "Merged from two older summaries, which are kept"
            else:
                hint = "Written once from the transcript, never rewritten"
            foot.addWidget(label(hint, 12, "muted", wrap=True), 1)
            acts = [("Edit", "edit"), ("Rebuild", "rebuild")] + ([("Unmerge", "unmerge")] if s.parts else [])
            for t, act in acts:
                btn = button(t, variant="small")
                btn.clicked.connect(lambda _=False, a=act: self.action.emit(a, self.index))
                foot.addWidget(btn)
            bv.addLayout(foot)
            v.addWidget(centred(box))


# ====================================================================== the page
class ChatPage(QWidget):
    status = Signal(str)             # for the status bar
    activity = Signal(str)           # what the chat worker is doing ("" when idle)
    edit_settings = Signal(str)      # character id: open its editor at the Chat section

    def __init__(self, chats, events, characters: Callable[[], Dict[str, Character]]) -> None:
        """``chats``: ``chat_service.Chats``; ``events``: its events as a Qt signal (``gui.LibraryEvents``);
        ``characters``: the current characters by id."""
        super().__init__()
        self.chats = chats
        self.characters = characters
        # Queued even for events raised on this thread: Chats raises some while it holds a chat's lock, and
        # the handlers read the chat back through it.
        events.event.connect(self._on_event, Qt.ConnectionType.QueuedConnection)
        self.cid: Optional[str] = None
        self.chat_id: Optional[str] = None
        self.chat = None                                  # the open chat as saved (chat.Chat)
        self.usage: Optional[Usage] = None
        self.streams: Dict[Key, dict] = {}                # a reply being streamed, per chat
        self.state: Dict[Key, str] = {}                   # the running request's status, per chat
        self.errors: Dict[Key, Tuple[str, str, str]] = {}  # (request kind, message, hint)
        self.notices: Dict[Key, List[Notice]] = {}
        self.drafts: Dict[Key, Tuple[str, List[Attachment]]] = {}
        self.expanded: Dict[Key, set] = {}
        self.attachments: List[Attachment] = []
        self.editing: Optional[str] = None
        self.memory_dialog: Optional[MemoryDialog] = None
        self.pictures = None                              # chat_pictures.ScenePictures, once the engine exists
        self.viewer: Optional[ChatViewer] = None          # the chat's pictures over the window, once opened
        self._rows: Dict[tuple, Tuple[tuple, QWidget]] = {}
        self._char_rows: Dict[str, Clickable] = {}
        self._chat_rows: Dict[str, Clickable] = {}
        self.setAcceptDrops(True)

        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(self._build_characters())
        h.addWidget(self._build_chat_list())
        self.right = QStackedWidget()
        self.right.addWidget(self._build_empty())        # 0: nothing picked
        self.right.addWidget(self._build_setup())        # 1: a character without chat set up
        self.right.addWidget(self._build_no_chats())     # 2: set up, no chats yet
        self.right.addWidget(self._build_chat_view())    # 3: a chat
        h.addWidget(self.right, 1)

    # ------------------------------------------------------------------ building
    def _build_characters(self) -> QFrame:
        p = QFrame()
        p.setObjectName("chatChars")
        p.setFixedWidth(228)
        v = QVBoxLayout(p)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        title = label("Chat", 30, weight=QFont.Weight.DemiBold, heading=True)
        title.setContentsMargins(16, 22, 16, 12)
        v.addWidget(title)
        box = QWidget()
        box.setObjectName("form")
        self.char_box = QVBoxLayout(box)
        self.char_box.setContentsMargins(10, 0, 10, 16)
        self.char_box.setSpacing(2)
        v.addWidget(_scroll(box), 1)
        return p

    def _build_chat_list(self) -> QFrame:
        p = QFrame()
        p.setObjectName("chatList")
        p.setFixedWidth(290)
        v = QVBoxLayout(p)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(14, 26, 14, 12)
        head.setSpacing(8)
        names = QVBoxLayout()
        names.setSpacing(2)
        self.list_name = ElidedLabel("")
        self.list_name.setFont(theme.font(15, QFont.Weight.DemiBold))
        self.list_sub = label("", 11, "muted")
        names.addWidget(self.list_name)
        names.addWidget(self.list_sub)
        head.addLayout(names, 1)
        self.new_btn = button("New chat", "plus", "accent", icon_color=theme.ACCENT_TEXT)
        self.new_btn.setToolTip("Start a new chat with this character. Each chat has its own memory.")
        self.new_btn.clicked.connect(lambda: self.new_chat())
        head.addWidget(self.new_btn)
        v.addLayout(head)
        box = QWidget()
        box.setObjectName("form")
        self.chat_box = QVBoxLayout(box)
        self.chat_box.setContentsMargins(8, 0, 8, 16)
        self.chat_box.setSpacing(4)
        v.addWidget(_scroll(box), 1)
        self._fill_chats()
        return p

    def _build_empty(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addStretch(1)
        lab = CentredText("Pick a character to chat with.\n\nEach chat is stored, with its own memory. Set up a "
                          "character's model and system prompt in its editor (Chat section).", 13, 420)
        v.addWidget(lab, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addStretch(2)
        return w

    def _build_setup(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(14)
        v.addStretch(1)
        self.setup_cover = QLabel()
        self.setup_cover.setFixedSize(64, 84)
        self.setup_title = label("", 20, weight=QFont.Weight.DemiBold, heading=True)
        self.setup_hint = CentredText("", 12, 380)
        setup = button("Set up chat…", variant="primary")
        setup.setToolTip("Opens the character editor at its Chat section")
        setup.clicked.connect(lambda: self.cid and self.edit_settings.emit(self.cid))
        self.setup_start = button("Start a chat with the default model")
        self.setup_start.clicked.connect(lambda: self.new_chat())
        for x in (self.setup_cover, self.setup_title, self.setup_hint, setup, self.setup_start):
            v.addWidget(x, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addStretch(2)
        return w

    def _build_no_chats(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(14)
        v.addStretch(1)
        self.none_label = CentredText("", 13, 420)
        b = button("New chat", "plus", "primary", icon_color=theme.ON_ACCENT)
        b.clicked.connect(lambda: self.new_chat())
        v.addWidget(self.none_label, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(b, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addStretch(2)
        return w

    def _build_chat_view(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        header = QFrame()
        header.setObjectName("chatHeader")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 12, 14, 12)
        hl.setSpacing(12)
        self.head_cover = QLabel()
        self.head_cover.setFixedSize(40, 52)
        hl.addWidget(self.head_cover)
        names = QVBoxLayout()
        names.setSpacing(3)
        self.head_title = ElidedLabel("")
        self.head_title.setFont(theme.font(16, QFont.Weight.DemiBold))
        self.head_sub = ElidedLabel("")
        self.head_sub.setFont(theme.font(12))
        set_tone(self.head_sub, "secondary")
        names.addWidget(self.head_title)
        names.addWidget(self.head_sub)
        hl.addLayout(names, 1)
        self.meter = ContextMeter()
        hl.addWidget(self.meter)
        hl.addSpacing(6)
        self.memory_btn = button("Memory", "bookmark")
        self.memory_btn.setToolTip("This chat's memory: what the character remembers, and every change to it")
        self.memory_btn.clicked.connect(self.open_memory)
        hl.addWidget(self.memory_btn)
        more = icon_button("more", "More: summarise now, update memory, rename, delete")
        more.clicked.connect(lambda: self._chat_menu(more.mapToGlobal(more.rect().bottomLeft())))
        hl.addWidget(more)
        v.addWidget(header)

        box = QWidget()
        box.setObjectName("form")
        self.tlay = QVBoxLayout(box)
        self.tlay.setContentsMargins(28, 18, 28, 18)
        self.tlay.setSpacing(14)
        self.tscroll = _scroll(box)
        v.addWidget(self.tscroll, 1)

        comp = QFrame()
        comp.setObjectName("composer")
        cv = QVBoxLayout(comp)
        cv.setContentsMargins(20, 12, 20, 16)
        cv.setSpacing(8)
        self.attach_row = QWidget()
        self.attach_lay = QHBoxLayout(self.attach_row)
        self.attach_lay.setContentsMargins(0, 6, 0, 0)
        self.attach_lay.setSpacing(10)
        self.attach_row.setVisible(False)
        cv.addWidget(self.attach_row)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.menu_btn = icon_button("menu", "Attach an image, picture the scene, change the outfit", size=42,
                                    icon_size=19)
        self.menu_btn.clicked.connect(self._composer_menu)
        self.input = Composer()
        self.input.submit.connect(self.send)
        self.input.images.connect(self.add_attachments)
        self.input.textChanged.connect(self._update_composer)
        self.send_btn = QPushButton()
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.setMinimumHeight(46)
        self.send_btn.clicked.connect(self._send_or_stop)
        row.addWidget(self.menu_btn, 0, Qt.AlignmentFlag.AlignBottom)
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn, 0, Qt.AlignmentFlag.AlignBottom)
        cv.addLayout(row)
        v.addWidget(comp)
        self._update_composer()
        return w

    # ------------------------------------------------------------------ data
    @property
    def key(self) -> Optional[Key]:
        return (self.cid, self.chat_id) if self.cid and self.chat_id else None

    def _store(self):
        return self.chats.store()

    def _name(self, cid: Optional[str]) -> str:
        if not cid:
            return ""
        c = self.characters().get(cid)
        if c is not None:
            return c.name
        try:
            return self._store().settings(cid).name or cid
        except (OSError, ValueError, LookupError):
            return cid

    def _count(self, cid: str) -> int:
        try:
            folder = self._store().root(cid) / CHATS_DIR
        except LookupError:
            return 0
        if not folder.is_dir():
            return 0
        return sum(1 for d in folder.iterdir() if (d / "chat.json").is_file())

    def _has_settings(self, cid: str) -> bool:
        try:
            return self._store().has_settings(cid)
        except LookupError:
            return False

    def _settings(self, cid: str) -> ChatSettings:
        try:
            return self._store().settings(cid)
        except (OSError, ValueError, LookupError):
            return ChatSettings()

    def _persona(self, cid: Optional[str]) -> Optional[Character]:
        """The character the user chats as with ``cid``, if set and still there."""
        pid = self._settings(cid).persona if cid else ""
        return self.characters().get(pid) if pid and pid != cid else None

    def _reqs(self, key: Optional[Key] = None) -> List[Tuple[Any, bool]]:
        key = key or self.key
        return [(r, run) for r, run in self.chats.requests() if r.key == key and not r.cancelled]

    def _avatar(self, cid: str, w: int, h: int, radius: float = 8.0) -> QPixmap:
        c = self.characters().get(cid)
        if c is None:
            return gone_avatar(w, h, radius)
        return avatar(cid, c.name, c.cover_path(), w, h, radius)

    # ------------------------------------------------------------------ pane 1: characters
    def reload(self) -> None:
        """Characters or the folder changed: rebuild the lists (and drop a chat that's gone)."""
        self._fill_characters()
        self._fill_chats()
        if self.key:
            try:
                self.chats.load(*self.key)
            except (LookupError, OSError, ValueError):
                self._close_view()
        if self.key and self.chat is not None:   # its settings may have changed (model, Chat as...)
            self._update_header()
            self._update_meter()
            self._render()
        self._show_right()

    def _fill_characters(self) -> None:
        _clear(self.char_box)
        self._char_rows.clear()
        chars = self.characters()
        try:
            with_dir = set(self._store().character_ids())
        except OSError:
            with_dir = set()
        setup, rest, gone = [], [], []
        for cid, c in sorted(chars.items(), key=lambda kv: kv[1].name.lower()):
            n = self._count(cid) if cid in with_dir else 0
            (setup if n or self._has_settings(cid) else rest).append((cid, c.name, n))
        for cid in sorted(with_dir - set(chars)):
            n = self._count(cid)
            if n:
                gone.append((cid, self._name(cid), n))
        for cid, name, n in setup:
            self._char_row(cid, name, plural(n, "chat") if n else "No chats yet", 32)
        if gone:
            self.char_box.addWidget(self._group_label("Deleted character"))
            for cid, name, n in gone:
                self._char_row(cid, name, f"{plural(n, 'chat')} · character deleted", 32)
        if rest:
            self.char_box.addWidget(self._group_label("Set up chat"))
            for cid, name, _n in rest:
                self._char_row(cid, name, "", 24)
        if not (setup or gone or rest):
            self.char_box.addWidget(label("No characters yet. Make one on the Characters page.", 12, "muted",
                                          wrap=True))
        self.char_box.addStretch(1)
        if self.cid in self._char_rows:
            self._char_rows[self.cid].set_current(True)

    @staticmethod
    def _group_label(text: str) -> QLabel:
        lab = section_label(text)
        lab.setContentsMargins(10, 16, 10, 6)
        return lab

    def _char_row(self, cid: str, name: str, sub: str, size: int) -> None:
        row = Clickable()
        h = QHBoxLayout(row)
        h.setContentsMargins(10, 8 if sub else 6, 10, 8 if sub else 6)
        h.setSpacing(10)
        av = QLabel()
        av.setPixmap(self._avatar(cid, size, size, 8 if size > 24 else 6))
        av.setFixedSize(size, size)
        h.addWidget(av)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        n = ElidedLabel(name)
        n.setFont(theme.font(13, QFont.Weight.DemiBold if sub else QFont.Weight.Medium))
        if not sub:
            set_tone(n, "secondary")
        texts.addWidget(n)
        if sub:
            texts.addWidget(label(sub, 11, "muted"))
        h.addLayout(texts, 1)
        if not sub:
            plus = QLabel()
            plus.setPixmap(theme.pixmap("plus", theme.TEXT3, 14))
            h.addWidget(plus)
            row.setToolTip(f"Set up chat with {name}")
        row.clicked.connect(lambda: self.select_character(cid))
        self._char_rows[cid] = row
        self.char_box.addWidget(row)

    def select_character(self, cid: str, open_newest: bool = True) -> None:
        if cid != self.cid:
            self._close_view()
        self.cid = cid
        for c, row in self._char_rows.items():
            row.set_current(c == cid)
        self._fill_chats()
        if open_newest and not self.chat_id:
            infos = self._infos(cid)
            if infos:
                self.open_chat(cid, infos[0].id)
                return
        self._show_right()

    def _infos(self, cid: Optional[str]):
        if not cid:
            return []
        try:
            return self._store().chats(cid)
        except (OSError, LookupError):
            return []

    # ------------------------------------------------------------------ pane 2: the character's chats
    def _fill_chats(self) -> None:
        _clear(self.chat_box)
        self._chat_rows.clear()
        cid = self.cid
        exists = bool(cid) and cid in self.characters()
        self.new_btn.setEnabled(exists)
        self.new_btn.setToolTip("Start a new chat with this character. Each chat has its own memory." if exists
                                else "The character was deleted: its chats can be read, continued or deleted")
        if not cid:
            self.list_name.setText("")
            self.list_sub.setText("")
            self.new_btn.setVisible(False)
            self.chat_box.addStretch(1)
            return
        self.new_btn.setVisible(True)
        infos = self._infos(cid)
        self.list_name.setText(self._name(cid))
        self.list_sub.setText(plural(len(infos), 'chat') if infos else "No chats yet" if exists else
                              "Character deleted")
        self.list_sub.setToolTip("Each chat has its own memory")
        for info in infos:
            row = Clickable()
            row.setToolTip(info.title or "Untitled")
            v = QVBoxLayout(row)
            v.setContentsMargins(12, 10, 12, 10)
            v.setSpacing(4)
            top = QHBoxLayout()
            t = ElidedLabel(info.title or "Untitled")
            t.setFont(theme.font(13, QFont.Weight.DemiBold))
            top.addWidget(t, 1)
            top.addWidget(label(fmt_when(info.updated), 11, "muted"))
            v.addLayout(top)
            last = label(info.last or "No messages yet", 12, "label", wrap=True)
            last.setMaximumHeight(QFontMetrics(last.font()).lineSpacing() * 2 + 2)
            last.setMinimumWidth(1)
            v.addWidget(last)
            bottom = QHBoxLayout()
            bottom.addWidget(label(plural(info.messages, "message"), 11, "muted"), 1)
            for name, tip, fn in (("edit", "Rename chat", lambda _=False, i=info.id: self.rename(cid, i)),
                                  ("trash", "Move chat to Recently deleted", lambda _=False, i=info.id:
                                   self.trash_chat(cid, i))):
                b = icon_button(name, tip, size=26, icon_size=13)
                b.clicked.connect(fn)
                b.setVisible(False)
                row.hover.append(b)
                bottom.addWidget(b)
            v.addLayout(bottom)
            row.clicked.connect(lambda i=info.id: self.open_chat(cid, i))
            row.menu.connect(lambda pos, i=info.id: self._chat_menu(pos, cid, i))
            row.set_current(info.id == self.chat_id)
            self._chat_rows[info.id] = row
            self.chat_box.addWidget(row)
        self.chat_box.addStretch(1)

    def new_chat(self, cid: Optional[str] = None) -> Optional[str]:
        cid = cid or self.cid
        c = self.characters().get(cid) if cid else None
        if c is None:
            return None
        try:
            if not self._has_settings(cid):   # keeps the chats labelled if the character is deleted later
                self.chats.save_settings(cid, ChatSettings(name=c.name))
            chat = self.chats.new_chat(cid)
        except (OSError, ValueError, LookupError) as e:
            QMessageBox.warning(self, "New chat", f"Couldn't start a chat with {c.name}:\n{e}")
            return None
        self.cid = cid
        self._fill_chats()
        self.open_chat(cid, chat.id)
        self.input.setFocus()
        return chat.id

    def rename(self, cid: str, chat_id: str) -> None:
        try:
            old = self.chats.load(cid, chat_id).title
        except (LookupError, OSError, ValueError):
            return
        title, ok = QInputDialog.getText(self, "Rename chat", "Title", text=old)
        if ok and title.strip():
            try:
                self.chats.rename(cid, chat_id, title.strip())
            except ChatBusy:
                _busy_message(self)

    def trash_chat(self, cid: str, chat_id: str) -> None:
        try:
            title = self.chats.load(cid, chat_id).title or "Untitled"
        except (LookupError, OSError, ValueError):
            title = chat_id
        try:
            self.chats.trash_chat(cid, chat_id)
        except ChatBusy:
            _busy_message(self)
            return
        except OSError as e:
            QMessageBox.warning(self, "Delete chat", f"Couldn't move the chat to the trash:\n{e}")
            return
        self.status.emit(f"Moved “{title}” to Recently deleted")

    # ------------------------------------------------------------------ pane 3
    def _show_right(self) -> None:
        cid = self.cid
        if self.key and self.chat is not None:
            self.right.setCurrentIndex(3)
        elif not cid:
            self.right.setCurrentIndex(0)
        elif cid in self.characters() and not self._has_settings(cid) and not self._count(cid):
            c = self.characters()[cid]
            self.setup_cover.setPixmap(avatar(cid, c.name, c.cover_path(), 64, 84, 10))
            self.setup_title.setText(f"Chat with {c.name}")
            default = self.chats.config().default_model
            self.setup_hint.setText("Pick a model and write how they act. " + (
                f"With the default model ({default}) an empty prompt works too." if default else
                "Or set a default model in Settings › Chat."))
            self.setup_start.setVisible(bool(default))
            self.right.setCurrentIndex(1)
        else:
            exists = cid in self.characters()
            self.none_label.setText(f"No chats with {self._name(cid)} yet." if exists else
                                    f"{self._name(cid)} was deleted, and has no chats left.")
            self.right.setCurrentIndex(2)

    def open_character(self, cid: str) -> None:
        """The character sheet's Chat button: its newest chat, or a new one if it has none (when a
        model is set), else its set-up panel."""
        self._fill_characters()
        infos = self._infos(cid)
        if infos:
            self.select_character(cid, open_newest=False)
            self.open_chat(cid, infos[0].id)
        elif cid in self.characters() and (self._has_settings(cid) or self.chats.config().default_model):
            self.select_character(cid, open_newest=False)
            self.new_chat(cid)
        else:
            self.select_character(cid)

    def open_chat(self, cid: str, chat_id: str) -> None:
        if (cid, chat_id) == self.key and self.chat is not None:
            return
        try:
            chat = self.chats.load(cid, chat_id)
        except (LookupError, OSError, ValueError) as e:
            self.status.emit(f"Couldn't open the chat: {e}")
            return
        self._close_view()
        if cid != self.cid:
            self.cid = cid
            for c, row in self._char_rows.items():
                row.set_current(c == cid)
            self._fill_chats()
        self.chat_id, self.chat = chat_id, chat
        for i, row in self._chat_rows.items():
            row.set_current(i == chat_id)
        text, atts = self.drafts.pop(self.key, ("", []))
        self.input.setPlainText(text)
        self.attachments = atts
        self._show_attachments()
        self.editing = None
        for _k, (_s, w) in self._rows.items():
            w.hide()
            w.deleteLater()
        self._rows.clear()
        self._update_header()
        self._update_meter()
        self._render(scroll_end=True)
        self._update_composer()
        self._show_right()
        if self.memory_dialog is not None:
            self.memory_dialog.set_chat(cid, chat_id)

    def hideEvent(self, e) -> None:
        self._close_viewer()   # another page: the chat's pictures don't stay over it
        super().hideEvent(e)

    def _close_view(self) -> None:
        """Leave the open chat: keep its draft, and let the service update its memory."""
        self._close_viewer()
        key = self.key
        if key is None:
            self.chat_id, self.chat = None, None
            return
        if self.input.text().strip() or self.attachments:
            self.drafts[key] = (self.input.text(), self.attachments)
        self.input.clear()
        self.attachments = []
        self._show_attachments()
        try:
            self.chats.close(*key)
        except LookupError:
            pass
        self.chat_id, self.chat = None, None

    def shutdown(self) -> None:
        self._close_view()

    def settings_changed(self) -> None:
        """``[CHAT]`` changed (default model, context size...): the header, meter and set-up panel use it."""
        if self.key and self.chat is not None:
            self._update_header()
            self._update_meter()
            self._render()
        else:
            self._show_right()

    def _reload_chat(self) -> None:
        key = self.key
        if key is None:
            return
        try:
            self.chat = self.chats.load(*key)
        except (LookupError, OSError, ValueError):
            self._close_view()
            self._fill_chats()
            self._show_right()
            return
        if self.editing and self.chat.find(self.editing) is None:
            self.editing = None
        if self.viewer is not None and self.viewer.isVisible():
            self.viewer.set_items(self._viewer_items())
        self._update_header()
        self._update_meter()
        self._render()
        self._update_composer()

    def _update_header(self) -> None:
        if not self.key or self.chat is None:
            return
        cid = self.cid
        s = self._settings(cid)
        cfg = self.chats.config()
        self.head_cover.setPixmap(self._avatar(cid, 40, 52, 8))
        self.head_title.setText(self.chat.title or "New chat")
        model = s.resolved_model(cfg) or "no model set"
        bits = [self._name(cid) + ("" if cid in self.characters() else " (deleted)"), model]
        persona = self._persona(cid)
        covers = [c for c in (self.characters().get(cid), persona) if c is not None and c.cover_path()]
        if s.show_cover and covers:
            bits.append("sees the covers" if len(covers) > 1 else "sees the cover")
        if persona is not None:
            bits.append(f"you're {persona.name}")
        self.head_sub.setText(" · ".join(bits))
        try:
            mem = self.chats.memory(*self.key)
            n = len(mem.pinned) + len(mem.remembered)
        except (OSError, LookupError):
            n = 0
        self.memory_btn.setText(f"Memory · {n}" if n else "Memory")

    def _worn(self) -> Tuple[Optional[Character], Optional[Any]]:
        """(the open chat's character, the outfit it wears in this chat)."""
        char = self.characters().get(self.cid) if self.cid else None
        return char, (worn_outfit(char, self.chat.outfit) if self.chat is not None else None)

    def _picture_state(self) -> Tuple[bool, str]:
        """Whether "Picture the scene" can run now, and its tooltip (why not, or what it does)."""
        key, name = self.key, self._name(self.cid)
        has_reply = self.chat is not None and any(m.role == "assistant" for m in self.chat.messages)
        busy = bool(key and self.pictures is not None and self.pictures.pending(*key))
        if self.pictures is None:
            return False, "The image engine isn't set up yet"
        if self.cid and self.cid not in self.characters():
            return False, "The character was deleted: there's no one to draw"
        if busy:
            return False, "A picture of this chat is on its way"
        if not has_reply:
            return False, f"Nothing to picture yet: {name} hasn't replied"
        return bool(key), (f"Draw {name} as they are in the last reply: the chat model writes the scene, the image "
                           f"model draws it with {name}'s prompt and outfit, and the picture goes on that reply (and "
                           f"in the gallery). {name} sees it too.")

    def _composer_menu(self) -> None:
        """The ☰ by the message box: attach, picture the scene, and the outfit, as one list."""
        m = self.composer_menu()
        if m is not None:
            m.exec(self.menu_btn.mapToGlobal(QPoint(0, -m.sizeHint().height() - 6)))

    def composer_menu(self) -> Optional[QMenu]:
        """The ☰ menu for the open chat, built fresh (None without a chat)."""
        if self.key is None:
            return None
        m = QMenu(self)
        m.setToolTipsVisible(True)
        a = m.addAction(theme.icon("clip", theme.TEXT2, size=16), "Attach an image…", self._choose_images)
        a.setToolTip("Or paste one, or drop it on the chat")
        a.setEnabled(len(self.attachments) < 8)
        ok, tip = self._picture_state()
        busy = bool(self.pictures is not None and self.pictures.pending(*self.key))
        a = m.addAction(theme.icon("image", theme.TEXT2, size=16),
                        "Picturing the scene…" if busy else "Picture the scene", self.picture)
        a.setEnabled(ok)
        a.setToolTip(tip)
        char, worn = self._worn()
        if char is not None and char.outfits:
            m.addSeparator()
            head = m.addAction(theme.icon("shirt", theme.TEXT3, size=16), f"Outfit: {worn.name if worn else 'none'}")
            head.setEnabled(False)
            head.setToolTip(f"What {char.name} is wearing in this chat. {char.name} is told so, and pictures of the "
                            "scene draw it (the scene only adds pose, action, place and framing).")
            for o in char.outfits:
                a = m.addAction(o.name + ("  (usual)" if o.id == char.default_outfit else ""),
                                lambda oid=o.id: self.set_outfit(oid))
                a.setCheckable(True)
                a.setChecked(worn is not None and worn.id == o.id)
                if o.prompt.strip():
                    a.setToolTip(o.prompt.strip())
            a = m.addAction("No outfit (base prompt only)", lambda: self.set_outfit(NO_OUTFIT))
            a.setCheckable(True)
            a.setChecked(worn is None)
        return m

    def set_outfit(self, outfit: str) -> None:
        if self.key is None or self.chat is None or outfit == self.chat.outfit:
            return
        try:
            self.chats.set_outfit(*self.key, outfit)
        except ChatBusy as e:
            self.status.emit(f"{e}: wait for it to finish, or press Stop")
            return
        except (OSError, ValueError, LookupError) as e:
            QMessageBox.warning(self, "Outfit", str(e))
            return
        self._reload_chat()
        worn = self._worn()[1]
        self.status.emit(f"{self._name(self.cid)} is now wearing: {worn.name if worn else 'no outfit'}")

    def set_pictures(self, pictures) -> None:
        """``chat_pictures.ScenePictures``: made once the window has its image engine."""
        self.pictures = pictures

    def picture(self) -> None:
        """Picture the scene at the last reply."""
        key = self.key
        if key is None or self.pictures is None:
            return
        try:
            self.pictures.request(*key)
        except ChatBusy as e:
            self.status.emit(str(e))
            return
        except (OSError, ValueError, LookupError) as e:
            QMessageBox.warning(self, "Picture", str(e))
            return
        self.errors.pop(key, None)
        self._render()

    def _update_meter(self) -> None:
        if not self.key:
            return
        cfg = self.chats.config()
        try:
            u = self.chats.usage(*self.key)
        except Exception as e:  # no model set, a broken settings file: the meter just shows nothing
            self.usage = None
            self.meter.set_usage(0, 0, cfg.summarise_at, cfg.summarise_hard, f"Context unknown: {e}")
            return
        self.usage = u
        tip = (f"About {u.tokens} of {u.num_ctx} tokens for the next message (its reply included). "
               f"From {int(cfg.summarise_at * 100)}% older messages are summarised in the background; "
               f"at {int(cfg.summarise_hard * 100)}% the next send waits for it.")
        if u.last:
            tip += f"\nLast reply: {u.last} tokens in all (Ollama's count)."
        self.meter.set_usage(u.tokens, u.num_ctx, cfg.summarise_at, cfg.summarise_hard, tip)

    # ------------------------------------------------------------------ transcript
    def _render(self, scroll_end: bool = False) -> None:
        chat, key = self.chat, self.key
        if chat is None or key is None:
            return
        bar = self.tscroll.verticalScrollBar()
        stick = scroll_end or bar.value() >= bar.maximum() - 80
        cid = self.cid
        name = self._name(cid)
        you = p.name if (p := self._persona(cid)) is not None else ""
        st = self.streams.get(key)
        reqs = self._reqs()
        running = next((r for r, run in reqs if run), None)
        idle = not reqs
        expanded = self.expanded.setdefault(key, set())
        store = self._store()

        def hidden(m: Message) -> bool:
            return bool(st) and (m.id == st["hide"] or (m.role == "assistant" and m.id not in st["known"]))

        msgs = [m for m in chat.messages if not hidden(m)]
        nums = [num(m.id) for m in msgs]

        def slot(n: int) -> int:   # index of the last shown message numbered n or lower (-1: before all)
            i = -1
            for j, x in enumerate(nums):
                if x <= n:
                    i = j
            return i

        after: Dict[int, List[tuple]] = {}
        for i, s in enumerate(chat.summaries):
            after.setdefault(slot(num(s.through)), []).append(("sum", i, s))
        try:
            log = store.memory_log(*key)
        except (OSError, LookupError):
            log = []
        for n, e in enumerate(log):
            if e.get("kind") == "auto" and e.get("ops") and e.get("through"):
                after.setdefault(slot(num(e["through"])), []).append(("mem", n, len(e["ops"])))
        last_reply = msgs[-1].id if msgs and msgs[-1].role == "assistant" and idle else None
        can_regen = any(m.role == "user" for m in msgs)
        index = {m.id: i for i, m in enumerate(chat.messages)}

        items: List[Tuple[tuple, tuple, Callable[[], QWidget]]] = []

        def extras(i: int) -> None:
            for x in after.get(i, []):
                if x[0] == "sum":
                    _, si, s = x
                    sig = (s.from_id, s.through, s.text, s.stale, len(s.parts), si in expanded)
                    items.append((("sum", si), sig, lambda si=si, s=s: self._make_summary(si, s, si in expanded)))
                else:
                    _, n, count = x
                    items.append((("mem", n), (count,), lambda count=count: self._make_memory_note(count)))

        extras(-1)
        for i, m in enumerate(msgs):
            editing = self.editing == m.id
            later = len(chat.messages) - index[m.id] - 1
            images = tuple((r.file, r.caption) for r in m.images)
            sig = (m.role, m.content, images, m.ts, m.model, m.id == last_reply, can_regen, editing,
                   later if editing else 0, name, you)
            items.append((("msg", m.id), sig, lambda m=m, e=editing, lt=later: self._make_message(
                m, name, last_reply=m.id == last_reply, can_regenerate=can_regen, editing=e, later=lt, you=you)))
            extras(i)
        for r, run in reqs:
            if not run and r.kind == REPLY and (r.text or r.images):
                items.append((("pending", r.id), (r.text, len(r.images)), lambda r=r: self._make_pending(r)))
        if st:
            items.append((("stream", st["req"].id), (), lambda: self._make_stream(name)))
        elif running is not None:
            text = self._status_text(running, name)
            items.append((("status",), (text,), lambda t=text: pill(t, spinner=True)))
        elif reqs:
            other = next((r for r, run in self.chats.requests() if run), None)
            text = "Waiting: the model is busy with another chat" if other else "Waiting for the model…"
            items.append((("status",), (text,), lambda t=text: pill(t, spinner=True)))
        for p in self.pictures.pending(*key) if self.pictures is not None else ():
            if p.stage == "scene" and any(r.id == p.request_id for r, _run in reqs):
                continue   # the request's own status line says so
            text = PICTURE_TEXT.get(p.stage, PICTURE_TEXT["scene"])
            items.append((("picture", p.request_id), (text,), lambda t=text: pill(t, spinner=True)))
        err = self.errors.get(key)
        if err:
            items.append((("error",), err, lambda: self._make_error(*err)))
        for n in self.notices.get(key, []):
            items.append((("notice", id(n)), (n.kind, n.message), lambda n=n: self._make_notice(n)))
        if self.usage is not None and self.usage.memory_cut:
            items.append((("memcut",), (), self._make_memory_cut))

        keep: Dict[tuple, Tuple[tuple, QWidget]] = {}
        order = []
        for k_, sig, make in items:
            old = self._rows.pop(k_, None)
            if old is not None and old[0] == sig:
                w = old[1]
            else:
                if old is not None:
                    old[1].hide()
                    old[1].deleteLater()
                w = make()
            keep[k_] = (sig, w)
            order.append(w)
        for _sig, w in self._rows.values():
            w.hide()
            w.deleteLater()
        self._rows = keep
        while self.tlay.count():
            self.tlay.takeAt(0)
        for w in order:
            self.tlay.addWidget(w)
        self.tlay.addStretch(1)
        if st:
            self._update_stream()
        if stick:
            QTimer.singleShot(0, self._scroll_end)
            QTimer.singleShot(60, self._scroll_end)

    def _scroll_end(self) -> None:
        bar = self.tscroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _status_text(self, req, name: str) -> str:
        s = self.state.get(req.key)
        if s and s in STATUS_TEXT:
            return STATUS_TEXT[s].format(name=name)
        return {SUMMARISE: "Summarising earlier messages…", REBUILD: "Rebuilding a summary…",
                MEMORY: "Updating memory…", CONDENSE: "Condensing memory…"}.get(req.kind, "Working…")

    def _image_paths(self, m: Message) -> List[Tuple[Path, str]]:
        out = []
        for ref in m.images:
            try:
                out.append((self._store().image_path(self.cid, self.chat_id, ref.file), ref.caption))
            except LookupError:
                pass
        return out

    def _make_message(self, m: Message, name: str, **kw) -> QWidget:
        row = MessageRow(m, name, self._image_paths(m), **kw)
        row.action.connect(self._message_action)
        row.image_clicked.connect(self._open_image)
        row.picture_delete.connect(self._delete_picture)
        if row.editor is not None:
            QTimer.singleShot(0, row.editor.setFocus)
        return row

    def _make_pending(self, req) -> QWidget:
        m = Message("pending", "user", req.text)
        return MessageRow(m, "", [], pending=True)

    def _make_stream(self, name: str) -> QWidget:
        return MessageRow(Message("stream", "assistant", ""), name, [], stream=True)

    def _make_summary(self, index: int, s: Summary, expanded: bool) -> QWidget:
        row = SummaryRow(index, s, expanded)
        row.action.connect(self._summary_action)
        return row

    def _make_memory_note(self, count: int) -> QWidget:
        b = QPushButton(f"Memory updated ({count})")
        b.setObjectName("pill")
        b.setIcon(theme.icon("bookmark", theme.TEXT3, size=13))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setToolTip("Open this chat's memory, where every change can be undone")
        b.clicked.connect(self.open_memory)
        holder = Row()
        h = QHBoxLayout(holder)
        h.setContentsMargins(0, 0, 0, 0)
        h.addStretch(1)
        h.addWidget(b)
        h.addStretch(1)
        return holder

    def _make_error(self, kind: str, message: str, hint: str) -> QWidget:
        key = self.key
        url = self.chats.config().url
        close = lambda: self._dismiss_error(key)  # noqa: E731
        retry = ("Retry", lambda: self._retry(kind))
        if "ollama serve" in hint:
            b = Banner("error", "Ollama isn't running", f"Nothing answered at {url}. Start it, then retry. "
                       "Your message is kept.", "ollama serve", [retry], close, self.status.emit)
        elif hint.startswith("ollama pull"):
            b = Banner("error", "Model not pulled", message + ".", hint, [retry], close, self.status.emit)
        elif "GPU" in hint:
            b = Banner("error", "Out of GPU memory", "The chat model and the image model didn't both fit. "
                       f"{hint} in {self._name(self.cid)}'s Chat settings.",
                       actions=[("Open Chat settings", lambda: self.edit_settings.emit(self.cid)), retry],
                       on_close=close)
        elif message.startswith("No chat model"):
            b = Banner("error", "No chat model set", hint + ".",
                       actions=[("Chat settings…", lambda: self.edit_settings.emit(self.cid)), retry], on_close=close)
        else:
            b = Banner("error", f"Couldn't finish {KIND_TEXT.get(kind, 'the request')}", message + (
                f"\n{hint}" if hint else ""), actions=[retry], on_close=close)
        return centred(b)

    def _make_notice(self, n: Notice) -> QWidget:
        key = self.key
        acts: List[Tuple[str, Callable[[], None]]] = []
        if n.text:
            acts.append(("See output", lambda: self._show_text("What the model wrote", n.text, n.reasons)))
        if n.kind == "summary":
            acts.append(("Try again", lambda: self._request(self.chats.summarise)))
        title = {"summary": "Summary refused, messages kept as they are",
                 "merge": "Old summaries not merged", "rebuild": "Summary not rebuilt",
                 "caption": "Image not described", "context": "Over the context window"}.get(n.kind, "")
        body = n.message + ("" if not n.reasons or n.text else "\n" + "; ".join(n.reasons))
        return centred(Banner("warn" if n.kind != "context" else "error", title, body, actions=acts,
                              on_close=lambda: self._dismiss_notice(key, n)))

    def _make_memory_cut(self) -> QWidget:
        return centred(Banner("info", "", "Memory is larger than it can send. The newest lines that fit are sent, "
                                          "with Pinned first.", actions=[("Condense…", self.condense)]))

    def _dismiss_error(self, key: Optional[Key]) -> None:
        self.errors.pop(key, None)
        self._render()

    def _dismiss_notice(self, key: Optional[Key], n: Notice) -> None:
        lst = self.notices.get(key, [])
        if n in lst:
            lst.remove(n)
        self._render()

    def _show_text(self, title: str, text: str, reasons: Sequence[str] = ()) -> None:
        box = QMessageBox(QMessageBox.Icon.Information, title, ("Rejected: " + "; ".join(reasons)) if reasons
                          else "Rejected", parent=self)
        box.setDetailedText(text)
        box.exec()

    def _update_stream(self) -> None:
        key = self.key
        st = self.streams.get(key) if key else None
        if not st:
            return
        row = self._rows.get(("stream", st["req"].id))
        if row is None:
            return
        name = self._name(self.cid)
        if st["text"]:
            meta = f"{name} is replying · {plural(st['tokens'], 'token')}"
        else:
            meta = STATUS_TEXT.get(st["status"] or "generating", "Working…").format(name=name)
        bar = self.tscroll.verticalScrollBar()
        stick = bar.value() >= bar.maximum() - 80
        row[1].set_stream(st["prefix"] + st["text"], meta)
        if stick:
            QTimer.singleShot(0, self._scroll_end)

    def _viewer_items(self) -> List[Tuple[Path, str, bool]]:
        """Every picture in the open chat, oldest first: (path, its time and caption, deletable)."""
        out = []
        for m in self.chat.messages if self.chat is not None else []:
            scene = m.role == "assistant"
            for path, caption in self._image_paths(m):
                what = caption or ("Picture of the scene" if scene else "Attached image")
                out.append((path, " · ".join(b for b in (fmt_time(m.ts), what) if b), scene))
        return out

    def _open_image(self, path: str) -> None:
        """The chat's pictures in the Gallery's viewer, over the whole window."""
        if self.viewer is None:
            self.viewer = ChatViewer(self.window())
            self.viewer.delete_requested.connect(self._delete_picture)
            self.viewer.closed.connect(lambda: self.input.setFocus())
        self.viewer.show_items(self._viewer_items(), Path(path))
        self.viewer.open_box()

    def _close_viewer(self) -> None:
        if self.viewer is not None:
            self.viewer.close_box()

    def _delete_picture(self, path: str) -> None:
        """Delete a picture of the scene; the reply it pictured stays."""
        box = QMessageBox(QMessageBox.Icon.Question, "Delete picture",
                          "Delete this picture of the scene? The reply stays, and so does the picture in the "
                          "gallery.", parent=self.window())
        ok = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is ok:
            self._request(self.chats.remove_picture, Path(path).name)

    # ------------------------------------------------------------------ actions
    def _request(self, fn: Callable[..., Any], *args) -> Optional[Any]:
        """Run a Chats call on the open chat; ChatBusy and errors become messages."""
        if not self.key:
            return None
        try:
            return fn(*self.key, *args)
        except ChatBusy as e:
            self.status.emit(f"{e}: wait for it to finish, or press Stop")
        except (OSError, ValueError, LookupError) as e:
            QMessageBox.warning(self, "Chat", str(e))
        return None

    def _message_action(self, act: str, mid: str) -> None:
        key = self.key
        if key is None or self.chat is None:
            return
        m = self.chat.find(mid)
        if act == "copy" and m is not None:
            QGuiApplication.clipboard().setText(m.content)
            self.status.emit("Copied the message")
        elif act == "edit":
            self.editing = mid
            self._render()
        elif act == "cancel_edit":
            self.editing = None
            self._render()
        elif act in ("save", "save_resend"):
            row = self._rows.get(("msg", mid))
            editor = row[1].editor if row else None
            if editor is None:
                return
            text = editor.toPlainText().strip()
            if not text and not (m and m.images):
                return
            try:
                if m is None or text != m.content:
                    self.chats.edit(*key, mid, text)
                if act == "save_resend":
                    self.chats.truncate_after(*key, mid)
                    self.chats.reply(*key)
            except ChatBusy:
                _busy_message(self)
                return
            except (OSError, ValueError, LookupError) as e:
                QMessageBox.warning(self, "Edit message", str(e))
                return
            self.editing = None
            self.errors.pop(key, None)
            self._reload_chat()
        elif act == "delete":
            box = QMessageBox(QMessageBox.Icon.Question, "Delete message",
                              "Delete this message? It can't be restored.", parent=self)
            ok = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is ok:
                self._request(self.chats.delete_message, mid)
        elif act == "regenerate":
            self.errors.pop(key, None)
            self._request(self.chats.regenerate)
        elif act == "continue":
            self.errors.pop(key, None)
            self._request(self.chats.continue_reply)

    def _summary_action(self, act: str, index: int) -> None:
        key = self.key
        if key is None or self.chat is None or not 0 <= index < len(self.chat.summaries):
            return
        if act == "toggle":
            ex = self.expanded.setdefault(key, set())
            ex.symmetric_difference_update({index})
            self._render()
        elif act == "edit":
            s = self.chat.summaries[index]
            text, ok = QInputDialog.getMultiLineText(self, "Edit summary", "What the model is sent instead of "
                                                     f"messages {num(s.from_id)}–{num(s.through)}:", s.text)
            if ok and text.strip() and text.strip() != s.text:
                self._request(self.chats.edit_summary, index, text.strip())
        elif act == "rebuild":
            self._request(self.chats.rebuild, index)
        elif act == "unmerge":
            self._request(self.chats.unmerge, index)

    def _retry(self, kind: str) -> None:
        key = self.key
        if key is None or self.chat is None:
            return
        self.errors.pop(key, None)
        msgs = self.chat.messages
        if kind == CONTINUE and msgs and msgs[-1].role == "assistant":
            self._request(self.chats.continue_reply)
        elif kind in REPLY_KINDS:
            if msgs and msgs[-1].role == "user":
                self._request(self.chats.reply)
            elif any(m.role == "user" for m in msgs):
                self._request(self.chats.regenerate)
            else:
                self._render()
        elif kind == SUMMARISE:
            self._request(self.chats.summarise)
        elif kind == MEMORY:
            self._request(self.chats.update_memory)
        elif kind == CONDENSE:
            self.condense()
        elif kind == SCENE:
            self.picture()
        else:
            self._render()

    def _chat_menu(self, pos, cid: Optional[str] = None, chat_id: Optional[str] = None) -> None:
        cid, chat_id = cid or self.cid, chat_id or self.chat_id
        if not cid or not chat_id:
            return
        m = QMenu(self)
        if (cid, chat_id) == self.key:
            m.addAction("Summarise now", lambda: self._request(self.chats.summarise)).setToolTip(
                "Summarise everything but the last few messages")
            m.addAction("Update memory", lambda: self._request(self.chats.update_memory))
            m.addAction("Memory…", self.open_memory)
            m.addSeparator()
        else:
            m.addAction("Open", lambda: self.open_chat(cid, chat_id))
        m.addAction("Rename…", lambda: self.rename(cid, chat_id))
        if cid in self.characters():
            m.addAction("Chat settings…", lambda: self.edit_settings.emit(cid))
        try:
            folder = self._store().chat_dir(cid, chat_id)
            m.addAction("Open chat folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))))
        except LookupError:
            pass
        m.addSeparator()
        m.addAction(theme.icon("trash", theme.RED, size=16), "Move to Recently deleted",
                    lambda: self.trash_chat(cid, chat_id))
        m.exec(pos)

    # ------------------------------------------------------------------ composer
    def _update_composer(self, *_a) -> None:
        if not hasattr(self, "send_btn"):
            return
        key = self.key
        replying = bool(key) and any(r.kind in REPLY_KINDS for r, _run in self._reqs(key))
        has_input = bool(self.input.text().strip() or self.attachments)
        self.input.setEnabled(bool(key))
        if replying:
            self.send_btn.setText("Stop")
            self.send_btn.setIcon(theme.icon("stop", "#fca5a5", size=14))
            self.send_btn.setProperty("variant", "danger")
            self.send_btn.setToolTip("Stop the reply (the text so far is kept)")
            self.send_btn.setEnabled(True)
        else:
            self.send_btn.setText("Send")
            self.send_btn.setIcon(theme.icon("send", theme.ON_ACCENT, size=16))
            self.send_btn.setProperty("variant", "primary")
            self.send_btn.setToolTip("Send (Enter). Shift+Enter for a new line")
            self.send_btn.setEnabled(bool(key) and has_input)
        self.send_btn.style().unpolish(self.send_btn)
        self.send_btn.style().polish(self.send_btn)
        name = self._name(self.cid)
        self.input.setPlaceholderText(f"Message {name} · Enter sends, Shift+Enter for a new line" if key else "")

    def _send_or_stop(self) -> None:
        if self.send_btn.text() == "Stop":
            self.stop()
        else:
            self.send()

    def stop(self) -> None:
        if self.key:
            self.chats.cancel_chat(*self.key)

    def send(self) -> None:
        key = self.key
        if key is None:
            return
        text = self.input.text().strip()
        if not text and not self.attachments:
            return
        if any(r.kind in REPLY_KINDS for r, _run in self._reqs(key)):
            self.status.emit("A reply is already on its way: wait for it, or press Stop")
            return
        try:
            self.chats.send(*key, text, [a.source for a in self.attachments])
        except ChatBusy as e:
            self.status.emit(str(e))
            return
        except (OSError, ValueError, LookupError) as e:
            QMessageBox.warning(self, "Send", f"Couldn't send the message:\n{e}")
            return
        self.errors.pop(key, None)
        self.input.clear()
        self.attachments = []
        self._show_attachments()
        self._reload_chat()   # the message shows at once (its chat_changed arrives queued)
        self._render(scroll_end=True)
        self._update_composer()

    def _choose_images(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        files, _ = QFileDialog.getOpenFileNames(self, "Attach images", "", "Images (*.png *.jpg *.jpeg *.webp)")
        self.add_attachments([Path(f) for f in files])

    def add_attachments(self, items: Sequence[Union[Path, bytes]]) -> None:
        for src in items:
            if isinstance(src, bytes):
                img = QImage.fromData(src)
                pm = QPixmap.fromImage(img.scaled(88, 88, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                                  Qt.TransformationMode.SmoothTransformation)) if not img.isNull() else None
                self.attachments.append(Attachment(src, pm, "pasted image"))
            else:
                self.attachments.append(Attachment(Path(src), thumb(Path(src), 88, 88), Path(src).name))
        self._show_attachments()
        self._update_composer()

    def attach(self, cid: str, chat_id: Optional[str], path: Path) -> None:
        """"Send to chat…" from the Gallery: open the chat (a new one if ``chat_id`` is None) with the
        image in the composer."""
        if chat_id is None:
            self.select_character(cid, open_newest=False)
            chat_id = self.new_chat(cid)
            if chat_id is None:
                return
        else:
            self.open_chat(cid, chat_id)
        if self.key == (cid, chat_id):
            self.add_attachments([path])
            self.input.setFocus()

    def _show_attachments(self) -> None:
        _clear(self.attach_lay)
        for i, a in enumerate(self.attachments):
            chip = QFrame()
            chip.setObjectName("attachment")
            chip.setFixedSize(46, 46)
            pic = QLabel(chip)
            pic.setGeometry(1, 1, 44, 44)
            if a.pixmap is not None:
                pic.setPixmap(a.pixmap.scaled(88, 88, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                              Qt.TransformationMode.SmoothTransformation).copy(0, 0, 88, 88))
                pic.pixmap().setDevicePixelRatio(2.0)
                pic.setScaledContents(True)
            chip.setToolTip(a.name)
            x = QToolButton(chip)
            x.setIcon(theme.icon("x", theme.TEXT_STRONG, size=10))
            x.setFixedSize(18, 18)
            x.move(30, -2)
            x.setStyleSheet(f"QToolButton {{ background: {theme.RAISED_BORDER}; border-radius: 9px; }}")
            x.setToolTip("Remove")
            x.clicked.connect(lambda _=False, i=i: self._remove_attachment(i))
            self.attach_lay.addWidget(chip)
        if self.attachments:
            keep = self.chats.config().keep_recent
            self.attach_lay.addWidget(label(f"{plural(len(self.attachments), 'image')} · sent as pixels while it's "
                                            f"in the last {keep} messages, then as its caption", 12, "muted"))
        self.attach_lay.addStretch(1)
        self.attach_row.setVisible(bool(self.attachments))

    def _remove_attachment(self, i: int) -> None:
        if 0 <= i < len(self.attachments):
            del self.attachments[i]
        self._show_attachments()
        self._update_composer()

    def dragEnterEvent(self, e) -> None:
        if self.key and e.mimeData().hasUrls() and any(
                Path(u.toLocalFile()).suffix.lower() in IMAGE_SUFFIXES for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        paths = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        self.add_attachments([p for p in paths if p.suffix.lower() in IMAGE_SUFFIXES])
        e.acceptProposedAction()

    # ------------------------------------------------------------------ memory
    def open_memory(self) -> None:
        if not self.key:
            return
        if self.memory_dialog is None:
            self.memory_dialog = MemoryDialog(self)
            self.memory_dialog.finished.connect(lambda _r: setattr(self, "memory_dialog", None))
        self.memory_dialog.set_chat(*self.key)
        self.memory_dialog.show()
        self.memory_dialog.raise_()
        self.memory_dialog.activateWindow()

    def condense(self) -> None:
        if self._request(self.chats.condense) is not None:
            self.status.emit("Condensing memory… you'll see the result before anything changes")

    def _show_condensed(self, req, c: CM.Condensed) -> None:
        if c.after == c.before:
            self.status.emit("Nothing to condense")
            return
        parent = self.memory_dialog if self.memory_dialog is not None else self
        dlg = CondenseDialog(parent, c, self._name(req.cid))
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.chats.apply_condense(req.cid, req.chat_id, c, force=bool(c.problems))
        except ChatBusy:
            _busy_message(self)
        except (ValueError, OSError, LookupError) as e:
            QMessageBox.warning(self, "Condense memory", f"Not applied: {e}")
        else:
            self.status.emit("Memory condensed. Undo it in the change history if you change your mind")

    # ------------------------------------------------------------------ events
    def _on_event(self, ev: dict) -> None:
        t = ev["type"]
        key = self.key
        if t == "chat_state":
            self._activity()
        elif t in ("chat_queued", "chat_dropped"):
            reqs = [ev["request"]] if t == "chat_queued" else ev["requests"]
            if key and any(r.key == key for r in reqs):
                self._render()
                self._update_composer()
        elif t == "chat_started":
            r = ev["request"]
            if r.kind in REPLY_KINDS:
                try:
                    chat = self.chats.load(*r.key)
                except (LookupError, OSError, ValueError):
                    chat = None
                msgs = chat.messages if chat else []
                last = msgs[-1] if msgs and msgs[-1].role == "assistant" else None
                hide = last.id if last is not None and r.kind in (REGENERATE, CONTINUE) else None
                self.streams[r.key] = {"req": r, "text": "", "tokens": 0, "status": "",
                                       "known": {m.id for m in msgs}, "hide": hide,
                                       "prefix": last.content if last is not None and r.kind == CONTINUE else ""}
                self.errors.pop(r.key, None)
            if r.key == key:
                self._render()
                self._update_composer()
        elif t == "chat_status":
            r = ev["request"]
            self.state[r.key] = ev["status"]
            st = self.streams.get(r.key)
            if st is not None and st["req"] is r:
                st["status"] = ev["status"]
                if r.key == key:
                    self._update_stream()
            elif r.key == key:
                self._render()
            self._activity()
        elif t == "chat_token":
            r = ev["request"]
            st = self.streams.get(r.key)
            if st is not None and st["req"] is r:
                st["text"] += ev["text"]
                st["tokens"] += 1
                if r.key == key:
                    self._update_stream()
        elif t == "chat_error":
            r = ev["request"]
            if not r.background:
                self.errors[r.key] = (r.kind, ev["message"], ev.get("hint") or "")
            else:
                self.status.emit(f"Chat: {KIND_TEXT.get(r.kind, r.kind)} failed: {ev['message']}")
        elif t == "chat_done":
            r = ev["request"]
            st = self.streams.get(r.key)
            if st is not None and st["req"] is r:
                del self.streams[r.key]
            self.state.pop(r.key, None)
            if r.key == key:
                self._reload_chat()
            self._done(r, ev)
            self._activity()
        elif t == "chat_notice":
            n = ev["notice"]
            if n.kind != "memory":   # "Memory updated" notes come from the memory log
                self.notices.setdefault((ev["cid"], ev["chat_id"]), []).append(n)
                if (ev["cid"], ev["chat_id"]) == key:
                    self._render()
        elif t == "chat_changed":
            if (ev["cid"], ev["chat_id"]) == key:
                self._reload_chat()
            if ev["cid"] == self.cid:
                self._fill_chats()
        elif t == "memory_changed":
            if (ev["cid"], ev["chat_id"]) == key:
                self._update_header()
                self._update_meter()
                self._render()
            if self.memory_dialog is not None and self.memory_dialog.key == (ev["cid"], ev["chat_id"]):
                self.memory_dialog.refresh()
        elif t in ("chat_created", "chat_trashed", "chat_restored"):
            if t == "chat_trashed" and (ev["cid"], ev["chat_id"]) == key:
                self.chat_id, self.chat = None, None
                if self.memory_dialog is not None:
                    self.memory_dialog.close()
            self._fill_characters()
            self._fill_chats()
            self._show_right()
        elif t in ("picture_queued", "picture_started", "picture_done"):
            pkey = (ev["cid"], ev["chat_id"])
            if t == "picture_done":
                if ev["outcome"] == "failed" and ev["stage"] != "scene":   # a scene's failure came as chat_error
                    self.errors[pkey] = (SCENE, ev["message"], "")
                elif ev["outcome"] == "done":
                    self.status.emit("Picture added to the chat" if ev["attached"] else ev["message"])
            if pkey == key:
                self._render()
        elif t == "chat_settings_saved":
            self._fill_characters()
            if ev["cid"] == self.cid:
                self._fill_chats()
                self._update_header()
                self._update_meter()
                self._show_right()
            if self.memory_dialog is not None:
                self.memory_dialog.refresh()

    def _done(self, r, ev: dict) -> None:
        outcome, result = ev["outcome"], ev["result"]
        if outcome != "done":
            return
        if r.kind == CONDENSE and isinstance(result, CM.Condensed):
            self._show_condensed(r, result)
        elif r.kind == SUMMARISE and not r.background:
            self.status.emit(f"Summarised: {plural(len(result), 'new summary', 'new summaries')}" if result
                             else "Nothing to summarise yet: the last messages are always sent word for word")
        elif r.kind == MEMORY and not r.background:
            self.status.emit(f"Memory updated ({result})" if result else "Memory: nothing new to remember")
        elif r.kind == REBUILD:
            self.status.emit("Summary rebuilt from the transcript" if result else "The summary wasn't rebuilt")

    def _activity(self) -> None:
        reqs = self.chats.requests()
        running = next((r for r, run in reqs if run), None)
        if running is None:
            self.activity.emit("")
            return
        name = self._name(running.cid)
        s = self.state.get(running.key)
        what = STATUS_TEXT[s].format(name=name) if s in STATUS_TEXT else f"{name}: {KIND_TEXT.get(running.kind, '')}"
        waiting = len(reqs) - 1
        self.activity.emit(what + (f" · {waiting} waiting" if waiting else ""))


# ====================================================================== memory
class MemoryDialog(QDialog):
    """A chat's memory: Pinned (the user's) and Remembered (the model's) lines, the automatic
    memory switch, and the change history with Undo. Edits go through ``Chats``."""

    def __init__(self, page: ChatPage) -> None:
        super().__init__(page)
        self.page = page
        self.chats = page.chats
        self.key: Optional[Key] = None
        self.setWindowTitle("Memory")
        self.resize(560, 780)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        head = QFrame()
        head.setObjectName("drawerHeader")
        hl = QVBoxLayout(head)
        hl.setContentsMargins(18, 16, 18, 14)
        hl.setSpacing(4)
        hl.addWidget(label("Memory", 22, weight=QFont.Weight.DemiBold, heading=True))
        self.sub = label("", 12, "muted", wrap=True)
        hl.addWidget(self.sub)
        v.addWidget(head)
        body = QWidget()
        body.setObjectName("form")
        self.lay = QVBoxLayout(body)
        self.lay.setContentsMargins(18, 14, 18, 18)
        self.lay.setSpacing(16)
        v.addWidget(_scroll(body), 1)

    def set_chat(self, cid: str, chat_id: str) -> None:
        self.key = (cid, chat_id)
        self.refresh()

    def refresh(self) -> None:
        if not self.key:
            return
        cid, chat_id = self.key
        try:
            chat = self.chats.load(cid, chat_id)
            mem = self.chats.memory(cid, chat_id)
            hist = self.chats.memory_history(cid, chat_id)
        except (LookupError, OSError, ValueError):
            self.close()
            return
        name = self.page._name(cid)
        settings = self.page._settings(cid)
        cfg = self.chats.config()
        self.setWindowTitle(f"Memory · {chat.title or 'New chat'}")
        self.sub.setText(f"“{chat.title or 'New chat'}” with {name} only. Other chats keep their own.")
        _clear(self.lay)

        # automatic memory (a character setting)
        row = QHBoxLayout()
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label("Update memory automatically", 13, "strong", QFont.Weight.Medium))
        texts.addWidget(label(f"{name}'s setting, for all their chats: after each summary, when a chat goes idle, "
                              "and on Update now", 12, "muted", wrap=True))
        row.addLayout(texts, 1)
        sw = Switch()
        sw.setChecked(settings.auto_memory)
        sw.setEnabled(cid in self.page.characters())
        sw.toggled.connect(lambda on: self._set_auto(on))
        row.addWidget(sw, 0, Qt.AlignmentFlag.AlignTop)
        self.lay.addLayout(row)

        # what's sent
        ctx = settings.num_ctx or cfg.num_ctx
        budget = int(cfg.memory_budget * ctx)
        text = "\n".join(f"- {x}" for x in mem.pinned + mem.remembered)
        used = int(len(text) / CHARS_PER_TOKEN * chat.calib) if text else 0
        meter = QWidget()
        mv = QVBoxLayout(meter)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(label("Sent with every message", 11, "secondary"), 1)
        top.addWidget(label(f"~{used:,} / {budget:,} tokens", 11, "secondary", mono=True))
        mv.addLayout(top)
        bar = QFrame()
        bar.setFixedHeight(6)
        frac = min(1.0, used / budget) if budget else 0
        color = theme.AMBER if used > budget else theme.ACCENT
        bar.setStyleSheet(f"QFrame {{ border-radius: 3px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
                          f"stop:0 {color}, stop:{frac:.3f} {color}, stop:{min(1.0, frac + 0.001):.3f} {theme.RAISED}, "
                          f"stop:1 {theme.RAISED}); }}")
        mv.addWidget(bar)
        if used > budget:
            mv.addWidget(label("Larger than it can send: the newest lines that fit are sent. Condense to make room.",
                               12, "muted", wrap=True))
        self.lay.addWidget(meter)

        # pinned
        add = button("Add", "plus", "small")
        add.clicked.connect(self._add_pinned)
        self.lay.addLayout(self._section("Pinned · by you", "The model never changes these", [add]))
        for i, line in enumerate(mem.pinned):
            self.lay.addWidget(self._line(line, "pin", lambda i=i: self._edit("pinned", i),
                                          lambda i=i: self._delete("pinned", i)))
        if not mem.pinned:
            self.lay.addWidget(label("Nothing pinned. Pin what must never be forgotten or changed.", 12, "muted",
                                     wrap=True))

        # remembered
        upd = button("Update now", variant="small")
        upd.setToolTip("Read the messages memory hasn't seen yet and add what's worth remembering")
        upd.clicked.connect(lambda: self.page._request(self.chats.update_memory))
        cond = button("Condense…", variant="small")
        cond.setToolTip("Ask the model to merge duplicates and shorten. You see the result before it's applied.")
        cond.clicked.connect(self.page.condense)
        cond.setEnabled(len(mem.remembered) > 1)
        added = {op.get("line") for h in hist[:1] if not h.undone for op in h.entry.get("ops") or []
                 if op.get("op") == "add"}
        self.lay.addLayout(self._section(f"Remembered · by {name}",
                                         f"{plural(len(mem.remembered), 'line')}. Edit or delete any of them",
                                         [upd, cond]))
        for i, line in enumerate(mem.remembered):
            self.lay.addWidget(self._line(line, "", lambda i=i: self._edit("remembered", i),
                                          lambda i=i: self._delete("remembered", i), line in added))
        if not mem.remembered:
            self.lay.addWidget(label(f"{name} hasn't written anything down yet.", 12, "muted", wrap=True))

        # history
        self.lay.addLayout(self._section("Change history", "Every automatic change, newest first. Undo is logged "
                                                           "too, so it can be redone.", []))
        for h in hist:
            self.lay.addWidget(self._change(h))
        if not hist:
            self.lay.addWidget(label("No changes yet.", 12, "muted"))
        self.lay.addStretch(1)

    @staticmethod
    def _section(title: str, hint: str, buttons: List[QWidget]) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(section_label(title))
        texts.addWidget(label(hint, 12, "muted", wrap=True))
        row.addLayout(texts, 1)
        for b in buttons:
            row.addWidget(b, 0, Qt.AlignmentFlag.AlignBottom)
        return row

    @staticmethod
    def _line(text: str, icon: str, edit: Callable[[], None], delete: Callable[[], None],
              added: bool = False) -> QFrame:
        f = QFrame()
        f.setObjectName("memLine")
        f.setProperty("added", added)
        h = QHBoxLayout(f)
        h.setContentsMargins(10, 6, 4, 6)
        h.setSpacing(6)
        if icon:
            pin = QLabel()
            pin.setPixmap(theme.pixmap(icon, theme.ACCENT_TEXT, 14))
            h.addWidget(pin, 0, Qt.AlignmentFlag.AlignTop)
        lab = label(text, 13, "body", wrap=True)
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lab.setMinimumWidth(1)
        if added:
            lab.setToolTip("Added in the latest change")
        h.addWidget(lab, 1)
        for name, tip, fn in (("edit", "Edit line", edit), ("trash", "Delete line", delete)):
            b = icon_button(name, tip, size=26, icon_size=13)
            # not connect(fn): clicked passes `checked`, which fills fn's `i=i` default (always line 0)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            h.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        return f

    def _change(self, h: CM.HistoryItem) -> QFrame:
        e = h.entry
        f = QFrame()
        f.setObjectName("memChange")
        v = QVBoxLayout(f)
        v.setContentsMargins(0, 8, 0, 10)
        v.setSpacing(4)
        ops = e.get("ops") or []
        kind = e.get("kind")
        counts = {o: sum(1 for x in ops if x.get("op") == o) for o in ("add", "update", "remove")}
        parts = [f"{w} {plural(counts[o], 'line')}" for o, w in (("add", "Added"), ("update", "Changed"),
                                                                 ("remove", "Removed")) if counts[o]]
        if kind == "condense":
            head = "Condensed memory"
        elif kind == "undo":
            head = f"Undid change {e.get('of', '?') + 1 if isinstance(e.get('of'), int) else '?'}"
        elif kind == "failed":
            head = "Memory update failed, nothing changed"
        elif ops:
            head = ", ".join(p if i == 0 else p[0].lower() + p[1:] for i, p in enumerate(parts))
        elif e.get("rejected"):
            head = f"Rejected {plural(len(e['rejected']), 'change')}"
        else:
            head = "No change"
        when = fmt_time(e.get("ts", ""))
        if e.get("from") and e.get("through"):
            a, b = num(e["from"]), num(e["through"])
            when += f" · messages {a}–{b}" if a != b else f" · message {a}"
        top = QHBoxLayout()
        top.setSpacing(8)
        title = label(f"{h.n + 1}. {head}", 12, "strong", QFont.Weight.DemiBold)
        if h.undone:
            title.setText(title.text() + " (undone)")
            set_tone(title, "muted")
        top.addWidget(title, 1)
        top.addWidget(label(when, 11, "muted"))
        if ops:
            undo = button("Undo", variant="small")
            undo.setEnabled(h.can_undo)
            undo.setToolTip("Put memory back as it was before this change" if h.can_undo else
                            f"Can't undo: {h.reason}")
            undo.clicked.connect(lambda: self._undo(h.n))
            top.addWidget(undo)
        v.addLayout(top)
        for op in ops[:12]:
            o = op.get("op")
            if o == "add":
                v.addWidget(self._op_line("+ " + str(op.get("line", "")), theme.GREEN))
            elif o == "remove":
                v.addWidget(self._op_line("− " + str(op.get("line", "")), "#fca5a5", strike=True))
            elif o == "update":
                v.addWidget(self._op_line("− " + str(op.get("old", "")), "#fca5a5", strike=True))
                v.addWidget(self._op_line("+ " + str(op.get("new", "")), theme.GREEN))
        if len(ops) > 12:
            v.addWidget(label(f"+ {len(ops) - 12} more", 12, "muted"))
        for rej in (e.get("rejected") or [])[:6]:
            what = rej.get("line") or rej.get("new") or rej.get("old") or ""
            v.addWidget(self._op_line(f"~ {what}", theme.TEXT3))
            v.addWidget(label(f"Not applied: {rej.get('reason', '')}", 12, "muted", wrap=True))
        if kind == "failed":
            v.addWidget(label("; ".join(e.get("reasons") or []), 12, "muted", wrap=True))
        return f

    @staticmethod
    def _op_line(text: str, color: str, strike: bool = False) -> QLabel:
        lab = label(text, 12, wrap=True)
        lab.setStyleSheet(f"color: {color};" + (" text-decoration: line-through;" if strike else ""))
        lab.setMinimumWidth(1)
        return lab

    # actions
    def _set_auto(self, on: bool) -> None:
        cid = self.key[0] if self.key else None
        if not cid or cid not in self.page.characters():
            return
        s = self.page._settings(cid)
        if s.auto_memory != on:
            try:
                self.chats.save_settings(cid, dataclasses.replace(s, auto_memory=on, name=self.page._name(cid)))
            except (OSError, LookupError) as e:
                QMessageBox.warning(self, "Memory", str(e))

    def _lists(self) -> Tuple[List[str], List[str]]:
        mem = self.chats.memory(*self.key)
        return list(mem.pinned), list(mem.remembered)

    def _save(self, pinned: List[str], remembered: List[str]) -> None:
        try:
            self.chats.set_memory(*self.key, pinned, remembered)
        except ChatBusy:
            _busy_message(self)
        except (OSError, LookupError, ValueError) as e:
            QMessageBox.warning(self, "Memory", str(e))

    def _add_pinned(self) -> None:
        text, ok = QInputDialog.getMultiLineText(self, "Pin a line", "One fact the model always gets and never "
                                                                     "changes ({{user}} and {{char}} work):")
        text = " ".join(text.split())
        if ok and text:
            pinned, rem = self._lists()
            self._save(pinned + [text], rem)

    def _edit(self, which: str, i: int) -> None:
        pinned, rem = self._lists()
        lst = pinned if which == "pinned" else rem
        if not 0 <= i < len(lst):
            return
        text, ok = QInputDialog.getMultiLineText(self, "Edit line", "Edit the line (empty deletes it):", lst[i])
        if not ok:
            return
        text = " ".join(text.split())
        if text:
            lst[i] = text
        else:
            del lst[i]
        self._save(pinned, rem)

    def _delete(self, which: str, i: int) -> None:
        pinned, rem = self._lists()
        lst = pinned if which == "pinned" else rem
        if 0 <= i < len(lst):
            del lst[i]
            self._save(pinned, rem)

    def _undo(self, n: int) -> None:
        try:
            self.chats.undo_memory(*self.key, n)
        except ChatBusy:
            _busy_message(self)
        except (OSError, LookupError, ValueError) as e:
            QMessageBox.warning(self, "Undo", f"Couldn't undo it: {e}")


class CondenseDialog(QDialog):
    """Condense's proposal: the Remembered lines now and after, to apply as one change (or not)."""

    def __init__(self, parent: QWidget, c: CM.Condensed, name: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Condense memory")
        self.resize(760, 620)
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 20, 22, 18)
        v.setSpacing(14)
        v.addWidget(label("Condense memory?", 20, weight=QFont.Weight.DemiBold, heading=True))
        v.addWidget(label(f"{name} merged duplicates and shortened Remembered. Nothing changes until you apply it, "
                          "and it goes in the history as one change you can undo. Pinned lines are left alone.",
                          12, "muted", wrap=True))
        cols = QHBoxLayout()
        cols.setSpacing(12)
        for title, lines in ((f"Now · {plural(len(c.before), 'line')}", c.before),
                             (f"After · {plural(len(c.after), 'line')}", c.after)):
            box = QWidget()
            box.setObjectName("form")
            bv = QVBoxLayout(box)
            bv.setContentsMargins(0, 0, 0, 0)
            bv.setSpacing(6)
            bv.addWidget(section_label(title))
            for line in lines:
                f = QFrame()
                f.setObjectName("memLine")
                fl = QHBoxLayout(f)
                fl.setContentsMargins(10, 6, 10, 6)
                lab = label(line, 12, "body", wrap=True)
                lab.setMinimumWidth(1)
                fl.addWidget(lab)
                bv.addWidget(f)
            bv.addStretch(1)
            cols.addWidget(_scroll(box), 1)
        v.addLayout(cols, 1)
        if c.problems:
            warn = Banner("warn", "", "Check it before applying: " + "; ".join(c.problems) + ".")
            warn.setMaximumWidth(16777215)
            v.addWidget(warn)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.addButton("Apply anyway" if c.problems else "Apply as one change",
                                  QDialogButtonBox.ButtonRole.AcceptRole)
        apply.setProperty("variant", "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)


# ====================================================================== send to chat
class SendToChatDialog(QDialog):
    """Pick a chat for an image from the Gallery: the newest chats, or a new one with the active
    character. ``choice`` is (character id, chat id or None for a new chat)."""

    def __init__(self, parent: QWidget, page: ChatPage, image: Path, active: Optional[str]) -> None:
        super().__init__(parent)
        self.setWindowTitle("Send to chat")
        self.resize(460, 520)
        self.choice: Optional[Tuple[str, Optional[str]]] = None
        self._rows: List[Tuple[Clickable, Tuple[str, Optional[str]]]] = []
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 18, 20, 16)
        v.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(12)
        pic = QLabel()
        pm = thumb(image, 54, 70)
        if pm is not None:
            pic.setPixmap(pm)
        top.addWidget(pic)
        texts = QVBoxLayout()
        texts.addWidget(label("Send to chat", 15, weight=QFont.Weight.DemiBold))
        size = page.chats.config().image_size
        texts.addWidget(label(f"A copy goes in the chat, at most {size} px. It stays even if you delete the "
                              "original. You can add words before sending.", 12, "muted", wrap=True))
        top.addLayout(texts, 1)
        v.addLayout(top)
        box = QWidget()
        box.setObjectName("form")
        lst = QVBoxLayout(box)
        lst.setContentsMargins(0, 0, 0, 0)
        lst.setSpacing(2)
        chars = page.characters()
        found = []
        for cid in chars:
            for info in page._infos(cid)[:6]:
                found.append((info.updated, cid, info))
        found.sort(key=lambda x: x[0], reverse=True)
        for _u, cid, info in found[:10]:
            self._row(lst, page, cid, info.title or "Untitled", f"{chars[cid].name} · {fmt_when(info.updated)}",
                      (cid, info.id))
        for cid in [active] if active in chars else []:
            self._row(lst, page, cid, f"New chat with {chars[cid].name}", "Starts with the greeting, if there is one",
                      (cid, None), faded=True)
        if not self._rows:
            lst.addWidget(label("No chats yet. Pick a character on the Generate page to start one here, or start "
                                "one on the Chat page.", 12, "muted", wrap=True))
        lst.addStretch(1)
        v.addWidget(_scroll(box), 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.ok = buttons.addButton("Send", QDialogButtonBox.ButtonRole.AcceptRole)
        self.ok.setProperty("variant", "primary")
        self.ok.setEnabled(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)
        if self._rows:
            self._pick(0)

    def _row(self, lst, page: ChatPage, cid: str, title: str, sub: str, choice, faded: bool = False) -> None:
        row = Clickable("pickRow")
        h = QHBoxLayout(row)
        h.setContentsMargins(10, 8, 10, 8)
        h.setSpacing(10)
        av = QLabel()
        av.setPixmap(page._avatar(cid, 30, 30, 8))
        if faded:
            av.setEnabled(False)
        h.addWidget(av)
        texts = QVBoxLayout()
        texts.setSpacing(1)
        t = ElidedLabel(title)
        t.setFont(theme.font(13, QFont.Weight.DemiBold))
        texts.addWidget(t)
        texts.addWidget(label(sub, 11, "muted"))
        h.addLayout(texts, 1)
        i = len(self._rows)
        row.clicked.connect(lambda: self._pick(i))
        self._rows.append((row, choice))
        lst.addWidget(row)

    def _pick(self, i: int) -> None:
        for j, (row, choice) in enumerate(self._rows):
            row.set_current(i == j)
            if i == j:
                self.choice = choice
        self.ok.setEnabled(self.choice is not None)


# ====================================================================== the editor's Chat section
def _num_edit(placeholder: str, value: Optional[float], decimals: bool = False) -> QLineEdit:
    e = QLineEdit("" if value is None else (f"{value:g}" if decimals else str(value)))
    e.setPlaceholderText(placeholder)
    e.setFont(theme.font(13, mono=True))
    v = QDoubleValidator(0.0, 100000.0, 3) if decimals else QIntValidator(0, 10 ** 7)
    if decimals:
        v.setNotation(QDoubleValidator.Notation.StandardNotation)
    e.setValidator(v)
    return e


def _num(e: QLineEdit, cast: Callable[[str], Any]) -> Any:
    t = e.text().strip().replace(",", ".")
    if not t:
        return None
    try:
        return cast(t)
    except ValueError:
        return None


def toggle_row(title: str, hint: str, switch: Switch) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(16)
    texts = QVBoxLayout()
    texts.setSpacing(3)
    texts.addWidget(label(title, 13, "strong", QFont.Weight.Medium))
    if hint:
        texts.addWidget(label(hint, 12, "muted", wrap=True))
    row.addLayout(texts, 1)
    row.addWidget(switch, 0, Qt.AlignmentFlag.AlignTop)
    return row


class ChatSettingsEditor(QFrame):
    """The character editor's Chat section: ``chat/settings.toml``'s model, system prompt,
    greeting, who the user chats as, switches and the advanced model options. ``result()`` is the
    edited settings; ``touched()`` says whether anything changed. ``characters`` are the ones the
    user can chat as (this one is left out)."""

    def __init__(self, s: ChatSettings, cfg: ChatConfig, cid: str = "", characters: Sequence[Character] = ()) -> None:
        super().__init__()
        self.setObjectName("card")
        self._initial = s
        self.cfg = cfg
        self.cid = cid
        self.models: Dict[str, ModelInfo] = {}
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(14)
        v.addWidget(label("Chat", 15, weight=QFont.Weight.DemiBold))
        where = f"characters/{cid}/chat/settings.toml" if cid else "the character's chat/settings.toml"
        v.addWidget(label(f"Saved to {where}, not character.toml, so phone edits never clash with it. Applies to "
                          "every chat from its next message.", 12, "muted", wrap=True))

        self.model = QComboBox()
        self.model.setFont(theme.font(12, mono=True))
        self.model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.model.setMinimumContentsLength(12)
        self.model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model.currentIndexChanged.connect(lambda _i: self._check_vision())
        self.model_hint = label("Loading Ollama's models…", 12, "muted", wrap=True)
        mv = QVBoxLayout()
        mv.setSpacing(6)
        mv.addWidget(field("Model", self.model))
        mv.addWidget(self.model_hint)
        v.addLayout(mv)
        self._fill_models([])
        run_async(self, lambda: fetch_models(cfg.url), self._models_loaded)

        self.prompt = QPlainTextEdit(s.system_prompt)
        self.prompt.setPlaceholderText("You are {{char}}, … Talk to {{user}} the way you would …")
        self.prompt.setMinimumHeight(150)
        v.addWidget(field("System prompt", self.prompt, label("{{char}} and {{user}} are filled in", 11, "muted",
                                                              mono=True)))
        self.greeting = QLineEdit(s.greeting)
        self.greeting.setPlaceholderText("Optional, e.g. Hey {{user}}. Long night?")
        v.addWidget(field("Greeting, the first message of each new chat (optional)", self.greeting))

        # who the user is in these chats: themselves, or another character
        self.persona = QComboBox()
        self.persona.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.persona.setIconSize(QSize(20, 20))
        self.persona.addItem("Yourself", "")
        self._personas = {c.id for c in characters if c.id and c.id != cid}
        for c in sorted(characters, key=lambda c: c.name.lower()):
            if c.id in self._personas:
                self.persona.addItem(QIcon(avatar(c.id, c.name, c.cover_path(), 20, 20, 4)), c.name, c.id)
        if s.persona and self.persona.findData(s.persona) < 0:
            self.persona.addItem(f"{s.persona} (not found: chats use your own name)", s.persona)
        self.persona.setCurrentIndex(max(0, self.persona.findData(s.persona)))
        self.persona_hint = label("", 12, "muted", wrap=True)
        pv = QVBoxLayout()
        pv.setSpacing(6)
        pv.addWidget(field("Chat as", self.persona))
        pv.addWidget(self.persona_hint)
        v.addLayout(pv)

        self.include = Switch()
        self.include.setChecked(s.include_description)
        self.cover = Switch()
        self.cover.setChecked(s.show_cover)
        self.cover.toggled.connect(lambda _on: self._check_vision())
        self.auto = Switch()
        self.auto.setChecked(s.auto_memory)
        v.addLayout(toggle_row("Include description and notes", "Adds character.toml's description and notes to "
                               "what the model reads", self.include))
        v.addLayout(toggle_row("Sees the cover", "Sent once at the start of the context, so it's never summarised "
                               "away. The Chat as character's cover goes too", self.cover))
        v.addLayout(toggle_row("Update memory automatically", "Each chat's memory panel can still undo any change",
                               self.auto))

        adv_btn = QPushButton("Advanced")
        adv_btn.setObjectName("divider")
        adv_btn.setCheckable(True)
        adv_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        v.addWidget(hline())
        v.addWidget(adv_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.advanced = QWidget()
        av = QVBoxLayout(self.advanced)
        av.setContentsMargins(0, 0, 0, 0)
        av.setSpacing(12)
        self.user = QLineEdit(s.user_name)
        self.user.setPlaceholderText(f"{cfg.user_name} (from Settings)")
        av.addWidget(field("Your name in these chats ({{user}})", self.user))
        self.persona.currentIndexChanged.connect(lambda _i: self._persona_changed())
        self._persona_changed()
        g = QHBoxLayout()
        g.setSpacing(12)
        self.ctx = _num_edit(str(cfg.num_ctx), s.num_ctx)
        self.gpu = _num_edit(str(cfg.num_gpu), s.num_gpu)
        self.predict = _num_edit("512", s.num_predict if s.num_predict != 512 else None)
        for title, w in (("Context size", self.ctx), ("GPU layers", self.gpu), ("Reply length", self.predict)):
            g.addWidget(field(title, w), 1)
        av.addLayout(g)
        warn = label("⚠  " + TESTED_HINT, 12)
        warn.setStyleSheet("color: #fcd34d;")
        av.addWidget(warn)
        self.think = Switch()
        self.think.setChecked(s.think)
        av.addLayout(toggle_row("Thinking", "Off in the tested setup. Thinking text is never stored or sent back",
                                self.think))
        g = QHBoxLayout()
        g.setSpacing(10)
        self.temperature = _num_edit("model", s.temperature, True)
        self.top_p = _num_edit("model", s.top_p, True)
        self.top_k = _num_edit("model", s.top_k)
        self.presence = _num_edit("model", s.presence_penalty, True)
        for title, w in (("Temperature", self.temperature), ("Top p", self.top_p), ("Top k", self.top_k),
                         ("Presence", self.presence)):
            g.addWidget(field(title, w), 1)
        av.addLayout(g)
        av.addWidget(label("Empty sends nothing, so the model's own defaults apply.", 12, "muted"))
        self.advanced.setVisible(False)
        adv_btn.toggled.connect(self.advanced.setVisible)
        adv_btn.toggled.connect(lambda on: adv_btn.setIcon(theme.icon("down" if on else "right", theme.TEXT2,
                                                                      size=14)))
        adv_btn.setIcon(theme.icon("right", theme.TEXT2, size=14))
        if any(x is not None for x in (s.num_ctx, s.num_gpu, s.temperature, s.top_p, s.top_k, s.presence_penalty)) \
                or s.think or s.user_name or s.num_predict != 512:
            adv_btn.setChecked(True)
        v.addWidget(self.advanced)

    def _persona_changed(self) -> None:
        pid = self.persona.currentData() or ""
        known = pid in self._personas
        name = self.persona.currentText()
        char = self._initial.name or "the character"
        if not pid:
            self.persona_hint.setText("You chat as yourself: {{user}} is your name (under Advanced, or from "
                                      "Settings).")
        elif known:
            self.persona_hint.setText(f"You chat as {name}: {{{{user}}}} is {name}, and {name}'s description, "
                                      f"notes and cover (if it sees covers) are added to what the model reads, so "
                                      f"{char} knows who you are. Your messages are labelled {name} (you).")
        else:
            self.persona_hint.setText("That character is gone, so these chats use your own name. Pick another, "
                                      "or Yourself.")
        self.user.setEnabled(not known)
        self.user.setPlaceholderText(f"{name} (you chat as them)" if known else
                                     f"{self.cfg.user_name} (from Settings)")

    def _fill_models(self, models: List[ModelInfo]) -> None:
        cur = self.model.currentData() if self.model.count() else self._initial.model
        self.model.blockSignals(True)
        self.model.clear()
        default = self.cfg.default_model
        self.model.addItem(f"Default from Settings ({default})" if default else "Default from Settings (none set)", "")
        for m in models:
            self.model.addItem(m.text(), m.name)
        if cur and self.model.findData(cur) < 0:
            self.model.addItem(f"{cur} (not in Ollama's list)" if models else cur, cur)
        self.model.setCurrentIndex(max(0, self.model.findData(cur or "")))
        self.model.blockSignals(False)

    def _models_loaded(self, models: Optional[List[ModelInfo]], error: Optional[Exception]) -> None:
        if error is not None:
            hint = getattr(error, "hint", "")
            self.model_hint.setText(f"Couldn't list Ollama's models: {error}" + (f" ({hint})" if hint else ""))
            return
        self.models = {m.name: m for m in models or []}
        self._fill_models(models or [])
        self._check_vision()

    def _check_vision(self) -> None:
        if not self.models:
            return
        name = self.model.currentData() or self.cfg.default_model
        info = self.models.get(name)
        if info is None:
            self.model_hint.setText(f"{name} isn't pulled: ollama pull {name}" if name else
                                    "No model: pick one, or set a default in Settings › Chat.")
        elif self.cover.isChecked() and "vision" not in info.caps:
            self.model_hint.setText(f"⚠  {name} has no vision, so it can't see the cover or attached images.")
        else:
            self.model_hint.setText("From Ollama's pulled models.")

    def result(self) -> ChatSettings:
        predict = _num(self.predict, int)
        return dataclasses.replace(
            self._initial, model=self.model.currentData() or "", system_prompt=self.prompt.toPlainText().strip(),
            greeting=self.greeting.text().strip(), user_name=self.user.text().strip(),
            persona=self.persona.currentData() or "",
            include_description=self.include.isChecked(), show_cover=self.cover.isChecked(),
            auto_memory=self.auto.isChecked(), num_ctx=_num(self.ctx, int), num_gpu=_num(self.gpu, int),
            num_predict=predict if predict else 512, think=self.think.isChecked(),
            temperature=_num(self.temperature, float), top_p=_num(self.top_p, float), top_k=_num(self.top_k, int),
            presence_penalty=_num(self.presence, float))

    def touched(self) -> bool:
        return self.result() != self._initial


# ====================================================================== the Settings page's Chat card
class ThresholdBar(QWidget):
    """Where memory, the background summary and the waiting summary sit in the context window."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(30)
        self.memory, self.soft, self.hard = 0.15, 0.75, 0.90

    def set_values(self, memory: float, soft: float, hard: float) -> None:
        self.memory, self.soft, self.hard = memory, soft, hard
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        bar = QRectF(0, 0, w, 10)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RAISED))
        p.drawRoundedRect(bar, 5, 5)
        p.setBrush(QColor("#1f4a43"))
        p.drawRoundedRect(QRectF(0, 0, w * min(1.0, self.soft), 10), 5, 5)
        p.setBrush(QColor(theme.ACCENT))
        p.drawRoundedRect(QRectF(0, 0, w * min(1.0, self.memory), 10), 5, 5)
        for x, c in ((self.soft, "#fcd34d"), (self.hard, "#fca5a5")):
            p.setBrush(QColor(c))
            p.drawRect(QRectF(w * min(1.0, x) - 1, 0, 2, 10))
        p.setFont(theme.font(11))
        p.setPen(QColor(theme.TEXT3))
        p.drawText(QRectF(0, 14, w, 16), Qt.AlignmentFlag.AlignLeft, f"memory {self.memory:.0%}")
        p.drawText(QRectF(0, 14, w, 16), Qt.AlignmentFlag.AlignRight,
                   f"summarise in background {self.soft:.0%} · wait {self.hard:.0%}")
        p.end()


class ChatSettingsCard(QFrame):
    """``[CHAT]`` in the config: the Ollama URL (with a check), the default model, the user's name,
    the VRAM split, summaries and memory. Emits ``changed({Settings field: value})``; an empty field
    is ``None`` (the default)."""

    changed = Signal(dict)

    INTS = ("chat_num_ctx", "chat_num_gpu", "chat_keep_recent", "chat_image_size")
    FLOATS = ("chat_summarise_at", "chat_summarise_hard", "chat_memory_budget")

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("settingsCard")
        self._loading = False
        d = ChatConfig()
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 18, 20, 20)
        v.setSpacing(14)
        heads = QVBoxLayout()
        heads.setSpacing(4)
        heads.addWidget(label("Chat", 15, weight=QFont.Weight.DemiBold))
        heads.addWidget(label("Defaults for every character's chat. A character's own Chat section overrides them.  "
                              "[CHAT]", 12, "muted", wrap=True))
        v.addLayout(heads)

        self.url = QLineEdit()
        self.url.setFont(theme.font(12, mono=True))
        self.url.setPlaceholderText(d.url)
        check = button("Check")
        check.clicked.connect(self.check)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.url, 1)
        row.addWidget(check)
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        v.addWidget(field("Ollama URL", holder))
        self.conn = label("", 12, "muted", wrap=True)
        v.addWidget(self.conn)
        self.url.editingFinished.connect(lambda: self._emit_text("chat_url", self.url))

        g = QHBoxLayout()
        g.setSpacing(12)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setFont(theme.font(12, mono=True))
        self.model.lineEdit().setPlaceholderText("none set")
        self.model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.model.setMinimumContentsLength(10)
        self.model.lineEdit().editingFinished.connect(self._model_changed)
        self.model.activated.connect(lambda _i: self._model_changed())
        self.user = QLineEdit()
        self.user.setPlaceholderText(d.user_name)
        self.user.editingFinished.connect(lambda: self._emit_text("chat_user_name", self.user))
        g.addWidget(field("Default model", self.model), 1)
        g.addWidget(field("Your name in chats", self.user), 1)
        v.addLayout(g)

        self.nums: Dict[str, QLineEdit] = {}
        g = QHBoxLayout()
        g.setSpacing(12)
        for fname, title, default in (("chat_num_ctx", "Context size", d.num_ctx),
                                      ("chat_num_gpu", "GPU layers", d.num_gpu)):
            e = _num_edit(str(default), None)
            self.nums[fname] = e
            g.addWidget(field(title, e), 1)
        self.keep = QLineEdit()
        self.keep.setFont(theme.font(13, mono=True))
        self.keep.setPlaceholderText(d.keep_alive)
        self.keep.setToolTip("How long Ollama keeps the model loaded after a message, e.g. 30m, 1h, 0")
        self.keep.editingFinished.connect(lambda: self._emit_text("chat_keep_alive", self.keep))
        g.addWidget(field("Keep loaded", self.keep), 1)
        v.addLayout(g)
        warn = label("⚠  " + TESTED_HINT, 12)
        warn.setStyleSheet("color: #fcd34d;")
        v.addWidget(warn)

        v.addWidget(hline())
        v.addWidget(label("Summaries and memory", 13, "strong", QFont.Weight.Medium))
        self.bar = ThresholdBar()
        v.addWidget(self.bar)
        g = QHBoxLayout()
        g.setSpacing(10)
        for fname, title, default, dec in (("chat_summarise_at", "Summarise at", d.summarise_at, True),
                                           ("chat_summarise_hard", "Wait at", d.summarise_hard, True),
                                           ("chat_keep_recent", "Keep recent", d.keep_recent, False),
                                           ("chat_memory_budget", "Memory", d.memory_budget, True)):
            e = _num_edit(f"{default:g}" if dec else str(default), None, dec)
            self.nums[fname] = e
            g.addWidget(field(title, e), 1)
        v.addLayout(g)
        v.addWidget(label("Fractions of the context size. Keep recent: the last messages always sent word for word, "
                          "images as pixels.", 12, "muted", wrap=True))
        e = _num_edit(str(d.image_size), None)
        self.nums["chat_image_size"] = e
        size = field("Image size sent (long side, px)", e)
        size.setMaximumWidth(240)
        v.addWidget(size)
        for fname, e in self.nums.items():
            e.editingFinished.connect(lambda f=fname, e=e: self._emit_num(f, e))

    def _emit(self, changes: Dict[str, Any]) -> None:
        if not self._loading:
            self.changed.emit(changes)

    def _emit_text(self, fname: str, e: QLineEdit) -> None:
        self._emit({fname: e.text().strip() or None})

    def _emit_num(self, fname: str, e: QLineEdit) -> None:
        value = _num(e, int if fname in self.INTS else float)
        if fname in self.FLOATS and value is not None and not 0 < value <= 1:
            e.setText("")
            value = None
        self._emit({fname: value})
        self._update_bar()

    def _model_changed(self) -> None:
        text = self.model.currentText().strip()
        name = self.model.currentData() if self.model.currentIndex() >= 0 and \
            self.model.itemText(self.model.currentIndex()) == text else None
        self._emit({"chat_default_model": (name or text.split(" · ")[0].strip()) or None})

    def _update_bar(self) -> None:
        d = ChatConfig()
        val = lambda f, dv: _num(self.nums[f], float) or dv  # noqa: E731
        self.bar.set_values(val("chat_memory_budget", d.memory_budget), val("chat_summarise_at", d.summarise_at),
                            val("chat_summarise_hard", d.summarise_hard))

    def set_values(self, s) -> None:
        """Show ``s`` (``settings.Settings``: the config's values; unset ones show their default)."""
        self._loading = True
        try:
            for e, value in ((self.url, s.chat_url), (self.user, s.chat_user_name), (self.keep, s.chat_keep_alive)):
                if not e.hasFocus():
                    e.setText(value or "")
            if not self.model.lineEdit().hasFocus():
                self.model.setEditText(s.chat_default_model or "")
            for fname, e in self.nums.items():
                if not e.hasFocus():
                    value = getattr(s, fname)
                    e.setText("" if value is None else f"{value:g}" if fname in self.FLOATS else str(value))
            self._update_bar()
        finally:
            self._loading = False

    def check(self) -> None:
        url = self.url.text().strip() or self.url.placeholderText()
        self.conn.setText("Checking…")

        def probe():
            client = OllamaClient(url, timeout=3.0, read_timeout=10.0)
            return client.version(), fetch_models(url)

        run_async(self, probe, self._checked)

    def _checked(self, result, error: Optional[Exception]) -> None:
        if error is not None:
            hint = getattr(error, "hint", "")
            self.conn.setText(f"<span style='color:#fca5a5'>●</span> Not running: {error}"
                              + (f" · {hint}" if hint else ""))
            return
        version, models = result
        self.conn.setText(f"<span style='color:{theme.GREEN}'>●</span> Running · Ollama {version} · "
                          f"{plural(len(models), 'model')} pulled")
        cur = self.model.currentText()
        self._loading = True
        try:
            self.model.clear()
            for m in models:
                self.model.addItem(m.text(), m.name)
            self.model.setEditText(cur)
        finally:
            self._loading = False
