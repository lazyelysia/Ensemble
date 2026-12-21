"""Look of the GUI: a dark workspace with a teal accent.

Colours, fonts, stroke icons (inline SVG, tinted at runtime) and the application style
sheet. ``apply(app)`` installs it all; widgets pick variants through dynamic properties
(``variant``, ``tone``) and object names that the style sheet matches.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QPainter, QPalette, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

ASSETS = Path(__file__).resolve().parent / "assets"

# ---------------------------------------------------------------- colours
BG = "#0b0e12"
RAIL = "#0b0d11"
BAR = "#0e1116"
PANEL = "#12161c"
CARD = "#171c24"
CARD_BORDER = "#212833"
INPUT = "#0f1318"
INPUT_BORDER = "#273040"
LINE = "#1a2029"
DIVIDER = "#1f2630"
RAISED = "#1b212a"
RAISED_BORDER = "#2a3340"
HOVER = "#222a35"

TEXT = "#e6ebf1"
TEXT_STRONG = "#dce3ea"
TEXT_BODY = "#c9d2dc"
TEXT2 = "#9aa6b5"
TEXT3 = "#8b97a8"
MUTED = "#7c8899"
DISABLED = "#566170"
PLACEHOLDER = "#6f7b8c"

ACCENT = "#2dd4bf"
ACCENT_HOVER = "#5eead4"
ACCENT_TEXT = "#5eead4"
ON_ACCENT = "#04201c"
AMBER = "#f5b14a"
GREEN = "#34d399"
RED = "#f87171"

UI_FAMILIES = ["Inter", "Noto Sans", "Cantarell", "DejaVu Sans", "sans-serif"]
HEADING_FAMILIES = ["Space Grotesk", "Inter", "Noto Sans", "DejaVu Sans", "sans-serif"]
MONO_FAMILIES = ["JetBrains Mono", "Noto Sans Mono", "DejaVu Sans Mono", "monospace"]


def font(px: int = 13, weight: QFont.Weight = QFont.Weight.Normal, *, mono: bool = False,
         heading: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(MONO_FAMILIES if mono else HEADING_FAMILIES if heading else UI_FAMILIES)
    if mono:
        f.setStyleHint(QFont.StyleHint.TypeWriter)
    f.setPixelSize(px)
    f.setWeight(weight)
    return f


# ---------------------------------------------------------------- icons
# 24×24 stroke paths; drawn with the requested colour.
ICONS = {
    "sparkles": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15v4M21 17h-4"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/>'
            '<rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "sliders": '<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/><circle cx="15" cy="6" r="2"/>'
               '<circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>',
    "swap": '<path d="M7 4L3 8l4 4M3 8h14M17 20l4-4-4-4M21 16H7"/>',
    "dice": '<rect x="4" y="4" width="16" height="16" rx="3"/><circle cx="9" cy="9" r="1.1" fill="currentColor"/>'
            '<circle cx="15" cy="9" r="1.1" fill="currentColor"/><circle cx="9" cy="15" r="1.1" fill="currentColor"/>'
            '<circle cx="15" cy="15" r="1.1" fill="currentColor"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "minus": '<path d="M5 12h14"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "copy": '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h8"/>',
    "maximize": '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
    "upscale": '<path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/>',
    "load": '<path d="M12 3v12M7 10l5 5 5-5M5 21h14"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>',
    "refresh": '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    "reset": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    "back": '<path d="M19 12H5M11 6l-6 6 6 6"/>',
    "up": '<path d="M6 15l6-6 6 6"/>',
    "left": '<path d="M15 6l-6 6 6 6"/>',
    "right": '<path d="M9 6l6 6-6 6"/>',
    "down": '<path d="M6 9l6 6 6-6"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
    "phone": '<rect x="6" y="2" width="12" height="20" rx="2.5"/><path d="M11 18h2"/>',
    "qr": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/>'
          '<rect x="3" y="14" width="7" height="7" rx="1"/><path d="M14 14h3v3M21 14v.01M14 21h7v-4"/>',
    "edit": '<path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M13.5 6.5l4 4"/>',
    "more": '<circle cx="5" cy="12" r="1.4" fill="currentColor"/><circle cx="12" cy="12" r="1.4" fill="currentColor"/>'
            '<circle cx="19" cy="12" r="1.4" fill="currentColor"/>',
    "menu": '<path d="M4 7h16M4 12h16M4 17h16"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    "check": '<path d="M5 12l5 5 9-10"/>',
    "external": '<path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
    "shirt": '<path d="M9 3a3 3 0 0 0 6 0l5 2.5-1.5 4.5H16v11H8V10H5.5L4 5.5z"/>',
    "chat": '<path d="M20 12a8 8 0 0 1-11.6 7.1L4 20l1-4A8 8 0 1 1 20 12z"/>',
    "bookmark": '<path d="M6 3h12v18l-6-4-6 4z"/>',
    "clip": '<path d="M20 12l-8.5 8.5a5 5 0 0 1-7-7L13 5a3.5 3.5 0 0 1 5 5l-8.5 8.5a2 2 0 0 1-3-3L14 8"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor"/>',
    "send": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "pin": '<path d="M12 17v5M8 3h8l-1 6 3 4H6l3-4z"/>',
}


def _dpr() -> float:
    screen = QGuiApplication.primaryScreen()
    return max(2.0, screen.devicePixelRatio() if screen else 1.0)


@lru_cache(maxsize=None)
def pixmap(name: str, color: str, px: int = 18, stroke: float = 1.8) -> QPixmap:
    body = ICONS[name].replace("currentColor", color)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')
    dpr = _dpr()
    pm = QPixmap(round(px * dpr), round(px * dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    QSvgRenderer(QByteArray(svg.encode())).render(p)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def icon(name: str, color: str = TEXT2, *, on: str | None = None, size: int = 18) -> QIcon:
    """``on``: colour when the button is checked."""
    ic = QIcon()
    for mode in (QIcon.Mode.Normal, QIcon.Mode.Active, QIcon.Mode.Selected):
        ic.addPixmap(pixmap(name, color, size), mode, QIcon.State.Off)
        ic.addPixmap(pixmap(name, on or color, size), mode, QIcon.State.On)
    ic.addPixmap(pixmap(name, DISABLED, size), QIcon.Mode.Disabled, QIcon.State.Off)
    ic.addPixmap(pixmap(name, DISABLED, size), QIcon.Mode.Disabled, QIcon.State.On)
    return ic


def aspect_icon(w: int, h: int, size: int = 20) -> QIcon:
    """A rectangle outline of aspect ``w:h``: TEXT2, accent when checked."""
    def draw(color: str) -> QPixmap:
        dpr = _dpr()
        pm = QPixmap(round(size * dpr), round(size * dpr))
        pm.fill(Qt.GlobalColor.transparent)
        pm.setDevicePixelRatio(dpr)
        s = (size - 3) / max(w, h)
        rw, rh = w * s, h * s
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(color), 1.5))
        p.drawRoundedRect(QRectF((size - rw) / 2, (size - rh) / 2, rw, rh), 2, 2)
        p.end()
        return pm
    ic = QIcon()
    ic.addPixmap(draw(TEXT2), QIcon.Mode.Normal, QIcon.State.Off)
    ic.addPixmap(draw(ACCENT_TEXT), QIcon.Mode.Normal, QIcon.State.On)
    ic.addPixmap(draw(DISABLED), QIcon.Mode.Disabled, QIcon.State.Off)
    return ic


@lru_cache(maxsize=1)
def dot_tile() -> QPixmap:
    """18 px tile with one dot: the viewer's background texture."""
    dpr = _dpr()
    pm = QPixmap(round(18 * dpr), round(18 * dpr))
    pm.fill(QColor(BG))
    pm.setDevicePixelRatio(dpr)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#1c232d"))
    p.drawEllipse(QRectF(8, 8, 2, 2))
    p.end()
    return pm


# ---------------------------------------------------------------- style sheet
QSS = """
QToolTip { background: @RAISED; color: @TEXT; border: 1px solid @RAISED_BORDER; padding: 6px 8px; border-radius: 6px; }

QWidget#root, QStackedWidget { background: @BG; }
QFrame#rail { background: @RAIL; border: none; border-right: 1px solid @LINE; }
QFrame#rail QToolButton { border: none; border-radius: 10px; background: transparent; }
QFrame#rail QToolButton:hover { background: #161b22; }
QFrame#rail QToolButton:checked { background: rgba(45, 212, 191, 31); }
QFrame#rail QToolButton::menu-indicator { image: none; width: 0; }
QLabel#logo { background: @ACCENT; color: @ON_ACCENT; border-radius: 10px; }

QFrame#panel { background: @PANEL; border: none; }
QFrame#panelFooter { background: @PANEL; border: none; border-top: 1px solid @DIVIDER; }
QFrame#toolbar { background: @BAR; border: none; border-top: 1px solid @LINE; }
QFrame#filmstripBar { background: @BAR; border: none; border-top: 1px solid @LINE; }
QFrame#galleryHeader { background: @BG; border: none; border-bottom: 1px solid @LINE; }
QFrame#drawerHeader { background: @PANEL; border: none; border-bottom: 1px solid @DIVIDER; }
QFrame#vline { background: #262e39; border: none; }

QFrame#card { background: @CARD; border: 1px solid @CARD_BORDER; border-radius: 12px; }
QFrame#tile { background: @CARD; border: 1px solid @CARD_BORDER; border-radius: 10px; }
QFrame#loraRow { background: @PANEL; border: 1px solid #222a35; border-radius: 10px; }
QFrame#loraRow[off="true"] { background: transparent; border: 1px dashed #222a35; }
QFrame#queueRow { background: @CARD; border: 1px solid @CARD_BORDER; border-radius: 10px; }
QFrame#kvRow { background: transparent; border: none; border-bottom: 1px solid @DIVIDER; }
QFrame#charPicker { background: @PANEL; border: 1px solid @RAISED_BORDER; border-radius: 10px; }
QFrame#charPicker:hover { border-color: #3a4656; }
QFrame#settingsCard { background: @CARD; border: 1px solid @CARD_BORDER; border-radius: 14px; }
QLabel#code { background: @INPUT; border: 1px solid #222a35; border-radius: 10px; padding: 10px 12px; color: @TEXT_BODY; }
QLabel#tag { color: @TEXT2; background: @RAISED; border: 1px solid #262e39; border-radius: 6px; padding: 2px 8px; }
QLabel#cover { background: @CARD; border: 1px solid @RAISED_BORDER; border-radius: 12px; }
QFrame#phoneStatus { background: #12161c; border: 1px solid @DIVIDER; border-radius: 10px; }
QFrame#phoneStatus[state="on"] { background: rgba(52, 211, 153, 18); border-color: rgba(52, 211, 153, 46); }
QFrame#phoneStatus[state="error"] { background: rgba(248, 113, 113, 18); border-color: rgba(248, 113, 113, 46); }
QLabel#saved { color: #6ee7b7; background: rgba(52, 211, 153, 26); border-radius: 13px; padding: 0 10px; }
QLabel#saved[state="error"] { color: #fca5a5; background: rgba(248, 113, 113, 26); }
QFrame#templateHint { background: rgba(45, 212, 191, 15); border: 1px dashed rgba(45, 212, 191, 71); border-radius: 8px; }
QFrame#progressCard { background: rgba(20, 25, 32, 238); border: 1px solid @RAISED_BORDER; border-radius: 12px; }
QFrame#stepper { background: @INPUT; border: 1px solid @INPUT_BORDER; border-radius: 10px; }
QFrame#stepper QSpinBox { background: transparent; border: none; padding: 0; min-height: 0; }

QLabel { background: transparent; color: @TEXT; }
QLabel[tone="strong"] { color: @TEXT_STRONG; }
QLabel[tone="body"] { color: @TEXT_BODY; }
QLabel[tone="secondary"] { color: @TEXT2; }
QLabel[tone="label"] { color: @TEXT3; }
QLabel[tone="muted"] { color: @MUTED; }
QLabel[tone="accent"] { color: @ACCENT_TEXT; }
QLabel:disabled { color: @DISABLED; }
QLabel#chip { color: @TEXT2; background: @RAISED; border: 1px solid #262e39; border-radius: 6px; padding: 1px 7px; }
QLabel#badge { color: @ACCENT_TEXT; background: rgba(45, 212, 191, 31); border-radius: 9px; padding: 0 7px; }

QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: @INPUT; color: @TEXT; border: 1px solid @INPUT_BORDER; border-radius: 8px;
    selection-background-color: rgba(45, 212, 191, 89); selection-color: @TEXT;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { min-height: 34px; padding: 0 10px; }
QPlainTextEdit { padding: 6px 6px; border-radius: 10px; }
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: @ACCENT; }
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: @DISABLED; border-color: #1f2630; }
QLineEdit[readOnly="true"] { color: @TEXT3; }
QComboBox { padding-right: 28px; }
QComboBox::drop-down { border: none; width: 28px; subcontrol-origin: padding; subcontrol-position: center right; }
QComboBox::down-arrow { image: url("@ASSETS/chevron-down.svg"); width: 14px; height: 14px; }
QComboBox QAbstractItemView { background: @CARD; color: @TEXT; border: 1px solid @RAISED_BORDER; outline: none; padding: 4px;
    selection-background-color: @HOVER; selection-color: @TEXT; }

QCheckBox { color: @TEXT2; spacing: 10px; background: transparent; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid @INPUT_BORDER; border-radius: 4px; background: @INPUT; }
QCheckBox::indicator:checked { background: @ACCENT; border-color: @ACCENT; image: url("@ASSETS/check.svg"); }
QCheckBox::indicator:disabled { border-color: #1f2630; background: #12161c; }

QSlider { background: transparent; min-height: 20px; }
QSlider::groove:horizontal { height: 4px; background: #232b36; border-radius: 2px; }
QSlider::sub-page:horizontal { background: @ACCENT; border-radius: 2px; }
QSlider::handle:horizontal { background: @TEXT; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QSlider::handle:horizontal:hover { background: #ffffff; }
QSlider::sub-page:horizontal:disabled { background: #2a3340; }
QSlider::handle:horizontal:disabled { background: @DISABLED; }

QPushButton { background: @RAISED; color: @TEXT_STRONG; border: 1px solid @RAISED_BORDER; border-radius: 8px;
    padding: 0 14px; min-height: 34px; font-weight: 600; }
QPushButton:hover { background: @HOVER; }
QPushButton:pressed { background: #1a2029; }
QPushButton:disabled { color: @DISABLED; background: #151a21; border-color: #1f2630; }
QPushButton[variant="primary"] { background: @ACCENT; color: @ON_ACCENT; border: none; border-radius: 10px; }
QPushButton[variant="primary"]:hover { background: @ACCENT_HOVER; }
QPushButton[variant="primary"]:pressed { background: #22b8a5; }
QPushButton[variant="primary"]:disabled { background: #173a37; color: #4b6b67; }
QPushButton[variant="accent"] { background: rgba(45, 212, 191, 20); color: @ACCENT_TEXT; border-color: rgba(45, 212, 191, 115); }
QPushButton[variant="accent"]:hover { background: rgba(45, 212, 191, 38); }
QPushButton[variant="accent"]:disabled { background: #151a21; color: @DISABLED; border-color: #1f2630; }
QPushButton[variant="danger"] { background: #241a1d; color: #fca5a5; border-color: #4a2a2e; }
QPushButton[variant="danger"]:hover { background: #2f1f23; }
QPushButton[variant="danger"]:disabled { background: #151a21; color: @DISABLED; border-color: #1f2630; }
QPushButton[variant="small"] { min-height: 28px; padding: 0 10px; font-size: 12px; }
QPushButton[variant="chip"] { background: transparent; color: @TEXT2; border: 1px solid @INPUT_BORDER; border-radius: 15px;
    min-height: 30px; padding: 0 12px; font-size: 12px; }
QPushButton[variant="chip"]:hover { background: #161b22; }
QPushButton[variant="chip"]:checked { border-color: @ACCENT; background: rgba(45, 212, 191, 26); color: @ACCENT_TEXT; }

QToolButton { background: transparent; border: 1px solid transparent; border-radius: 8px; color: @TEXT2; }
QToolButton:hover { background: #1f2630; }
QToolButton:pressed { background: #1a2029; }
QToolButton[outlined="true"] { border-color: @INPUT_BORDER; }
QWidget#lightbox QToolButton { background: rgba(23, 28, 36, 200); border: 1px solid @RAISED_BORDER; }
QWidget#lightbox QToolButton:hover { background: @HOVER; border-color: #3a4554; }
QWidget#lightbox QToolButton:pressed { background: @RAISED; }
QWidget#lightbox QToolButton:disabled { background: rgba(23, 28, 36, 110); border-color: @LINE; }
QToolButton#zoomButton { border-color: @INPUT_BORDER; padding: 0 10px; color: @TEXT2; }
QToolButton#zoomButton::menu-indicator { image: none; width: 0; }
QToolButton[variant="aspect"] { background: @PANEL; border: 1px solid @INPUT_BORDER; border-radius: 8px; color: @TEXT2;
    font-size: 11px; font-weight: 600; padding: 4px 0; }
QToolButton[variant="aspect"]:hover { background: #161b22; }
QToolButton[variant="aspect"]:checked { border-color: @ACCENT; background: rgba(45, 212, 191, 26); color: @ACCENT_TEXT; }

QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget#qt_scrollarea_viewport, QWidget#form { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle { background: #262e39; border-radius: 3px; margin: 2px; }
QScrollBar::handle:hover { background: #313b48; }
QScrollBar::handle:vertical { min-height: 32px; }
QScrollBar::handle:horizontal { min-width: 32px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }

QSplitter::handle { background: @LINE; }
QSplitter::handle:horizontal { width: 1px; }
QSplitter::handle:hover { background: @ACCENT; }

QTabWidget::pane { border: none; border-top: 1px solid @DIVIDER; top: -1px; }
QTabWidget::tab-bar { left: 10px; }
QTabBar { background: transparent; }
QTabBar::tab { background: transparent; color: @TEXT3; border: none; border-bottom: 2px solid transparent;
    padding: 12px 12px 10px; margin-right: 4px; font-weight: 600; }
QTabBar::tab:hover { color: @TEXT_STRONG; }
QTabBar::tab:selected { color: @TEXT; border-bottom-color: @ACCENT; }

QProgressBar { background: #232b36; border: none; border-radius: 3px; min-height: 6px; max-height: 6px; }
QProgressBar::chunk { background: @ACCENT; border-radius: 3px; }

QListView#filmstrip, QListView#gallery, QListView#roster, QListView#charImages { background: transparent; border: none; outline: none; }
QListWidget#packList, QListWidget#outfitList { background: @PANEL; color: @TEXT; border: 1px solid #222a35; border-radius: 10px; outline: none; padding: 6px; }
QListWidget#packList::item, QListWidget#outfitList::item { padding: 8px 10px; border-radius: 6px; }
QListWidget#packList::item:hover, QListWidget#outfitList::item:hover { background: @HOVER; }
QListWidget#packList::item:selected, QListWidget#outfitList::item:selected { background: @HOVER; color: @TEXT_STRONG; }
QDialog { background: @PANEL; }

QStatusBar { background: @RAIL; color: @TEXT3; border-top: 1px solid @LINE; min-height: 26px; }
QStatusBar::item { border: none; }
QStatusBar QLabel { color: @TEXT3; padding: 0 8px; }

QMenu { background: @CARD; color: @TEXT; border: 1px solid @RAISED_BORDER; border-radius: 8px; padding: 6px; }
QMenu::item { padding: 7px 18px 7px 12px; border-radius: 6px; }
QMenu::item:selected { background: @HOVER; }
QMenu::item:disabled { color: @DISABLED; }
QMenu::right-arrow { image: url("@ASSETS/chevron-right.svg"); width: 14px; height: 14px; margin-right: 4px; }
QMenu::separator { height: 1px; background: #262e39; margin: 5px 8px; }

QMessageBox { background: @PANEL; }

QFrame#chatChars { background: #0e1216; border: none; border-right: 1px solid @LINE; }
QFrame#chatList { background: #11151b; border: none; border-right: 1px solid @LINE; }
QFrame#chatHeader { background: @BG; border: none; border-bottom: 1px solid @LINE; }
QFrame#composer { background: @BG; border: none; border-top: 1px solid @LINE; }
QFrame#chatRow { background: transparent; border: 1px solid transparent; border-radius: 10px; }
QFrame#chatRow:hover { background: #151a21; }
QFrame#chatRow[current="true"] { background: rgba(45, 212, 191, 26); border-color: rgba(45, 212, 191, 77); }
QFrame#bubbleThem { background: @CARD; border: 1px solid @CARD_BORDER; border-radius: 14px; border-top-left-radius: 4px; }
QFrame#bubbleMe { background: #13302c; border: 1px solid #1f4a43; border-radius: 14px; border-top-right-radius: 4px; }
QFrame#bubblePending { background: transparent; border: 1px dashed #1f4a43; border-radius: 14px; border-top-right-radius: 4px; }
QFrame#summaryBox { background: @INPUT; border: 1px dashed @RAISED_BORDER; border-radius: 12px; }
QFrame#banner { background: @INPUT; border: 1px solid @INPUT_BORDER; border-radius: 12px; }
QFrame#banner[kind="error"] { background: #1d1517; border-color: #4a2a2e; }
QFrame#banner[kind="warn"] { background: rgba(251, 191, 36, 15); border-color: rgba(251, 191, 36, 64); }
QFrame#banner QLabel { color: @TEXT_BODY; }
QFrame#banner[kind="error"] QLabel { color: #fecaca; }
QFrame#banner[kind="warn"] QLabel { color: #fde68a; }
QLabel#command { background: @BG; border: 1px solid @INPUT_BORDER; border-radius: 8px; padding: 6px 10px; color: @TEXT; }
QLabel#pill { color: @TEXT3; border: 1px solid @CARD_BORDER; border-radius: 12px; padding: 3px 10px; }
QPushButton#pill { color: @TEXT3; background: transparent; border: 1px solid @CARD_BORDER; border-radius: 12px;
    padding: 0 10px; min-height: 24px; font-size: 12px; font-weight: 500; }
QPushButton#pill:hover { color: @TEXT_STRONG; background: #151a21; }
QPushButton#divider { color: @TEXT2; background: transparent; border: none; padding: 4px 6px; min-height: 0; font-size: 12px; }
QPushButton#divider:hover { color: @TEXT_STRONG; }
QTextEdit#composerEdit { background: @INPUT; color: @TEXT; border: 1px solid @INPUT_BORDER; border-radius: 12px;
    padding: 4px 6px; selection-background-color: rgba(45, 212, 191, 89); selection-color: @TEXT; }
QTextEdit#composerEdit:focus { border-color: @ACCENT; }
QTextEdit#composerEdit:disabled { color: @DISABLED; border-color: #1f2630; }
QFrame#attachment { background: @CARD; border: 1px solid @RAISED_BORDER; border-radius: 8px; }
QFrame#memLine { background: @PANEL; border: 1px solid #222a35; border-radius: 10px; }
QFrame#memLine[added="true"] { border-color: rgba(45, 212, 191, 90); }
QFrame#memChange { background: transparent; border: none; border-bottom: 1px solid @DIVIDER; }
QFrame#pickRow { background: transparent; border: 1px solid transparent; border-radius: 10px; }
QFrame#pickRow:hover { background: @CARD; }
QFrame#pickRow[current="true"] { background: rgba(45, 212, 191, 26); border-color: rgba(45, 212, 191, 77); }
QTreeWidget#chatTrash { background: transparent; color: @TEXT; border: none; outline: none; }
QTreeWidget#chatTrash::item { padding: 8px 4px; border-bottom: 1px solid @DIVIDER; }
QTreeWidget#chatTrash::item:hover { background: #12161c; }
QTreeWidget#chatTrash::item:selected { background: rgba(45, 212, 191, 26); color: @TEXT; }
QHeaderView::section { background: transparent; color: @MUTED; border: none; padding: 4px; font-weight: 600; font-size: 11px; }
"""


def style_sheet() -> str:
    tokens = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, str)}
    tokens["ASSETS"] = ASSETS.as_posix()
    out = QSS
    for k in sorted(tokens, key=len, reverse=True):  # @TEXT2 before @TEXT
        out = out.replace("@" + k, tokens[k])
    return out


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in ((QPalette.ColorRole.Window, BG), (QPalette.ColorRole.WindowText, TEXT),
                        (QPalette.ColorRole.Base, INPUT), (QPalette.ColorRole.AlternateBase, CARD),
                        (QPalette.ColorRole.ToolTipBase, RAISED), (QPalette.ColorRole.ToolTipText, TEXT),
                        (QPalette.ColorRole.Text, TEXT), (QPalette.ColorRole.Button, RAISED),
                        (QPalette.ColorRole.ButtonText, TEXT_STRONG), (QPalette.ColorRole.BrightText, "#ffffff"),
                        (QPalette.ColorRole.Highlight, "#1d4e49"), (QPalette.ColorRole.HighlightedText, TEXT),
                        (QPalette.ColorRole.Link, ACCENT_TEXT), (QPalette.ColorRole.PlaceholderText, PLACEHOLDER),
                        (QPalette.ColorRole.Mid, RAISED_BORDER), (QPalette.ColorRole.Dark, RAIL),
                        (QPalette.ColorRole.Light, HOVER)):
        pal.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(DISABLED))
    app.setPalette(pal)
    app.setFont(font(13))
    app.setStyleSheet(style_sheet())
