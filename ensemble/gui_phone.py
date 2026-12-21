"""The phone server inside the window: ``PhoneHost`` runs ``server.Server`` on the window's own
engine and library, ``PhoneCard`` is the Settings page's Phone section, ``PairDialog`` shows the
pairing QR code.

The server shares the window's ``JobRunner`` (one engine per PC), its ``Library`` (so phone edits
show up in the window at once) and an ``ImageIndex`` that is scanned when the server starts and
then every 5 s, so images made by the CLI meanwhile reach the phone. ``[SERVER] enabled`` and
``port`` in the config file say whether it runs and where; it is off by default.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from typing import List, Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QSpinBox, QVBoxLayout, QWidget)

from . import server, theme
from .service import ImageIndex, JobRunner, Library
from .trash import ago
from .widgets import Switch, button, label, no_buttons

SCAN_EVERY_MS = 5000


class PhoneHost(QObject):
    """Starts and stops the phone server for the window. Signals arrive on the window's thread."""

    changed = Signal()            # started, stopped, a device paired / connected / unpaired
    code_changed = Signal(str)    # a new pairing code
    paired = Signal(str)          # name of a device that just paired

    def __init__(self, library: Library, runner: JobRunner, parent: Optional[QObject] = None, chats=None,
                 pictures=None) -> None:
        super().__init__(parent)
        self.library = library
        self.runner = runner
        self.chats = chats            # the window's chat_service.Chats: phone chats go through it too
        self.pictures = pictures      # ... and its chat_pictures.ScenePictures
        self.index: Optional[ImageIndex] = None
        self.hub: Optional[server.Hub] = None
        self.server: Optional[server.Server] = None
        self.host = ""
        self.error = ""
        self._scanning = threading.Lock()
        self._connected: List[str] = []
        self._timer = QTimer(self, interval=SCAN_EVERY_MS)
        self._timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ lifetime
    @property
    def running(self) -> bool:
        return self.server is not None

    def start(self, port: int) -> bool:
        """Start listening on this PC's LAN address and 127.0.0.1. False (``error`` says why) if it can't."""
        if self.server is not None:
            if self.server.port == port:
                return True
            self.stop()
        if self.hub is None:  # one hub and index for the window's life: they subscribe to the runner
            self.index = ImageIndex(self.library)
            self.hub = server.Hub(self.library, self.index, self.runner, self.chats, self.pictures)
        self.host = server.lan_address()
        hosts = [self.host] if self.host == "127.0.0.1" else [self.host, "127.0.0.1"]
        try:
            srv = server.Server(self.hub, hosts, port, on_new_code=self.code_changed.emit,
                                on_paired=lambda d: self.paired.emit(d["name"]))
            srv.start()
        except ImportError as e:
            self.error = f"{e} (the server needs aiohttp and cryptography in ComfyUI's venv)"
        except OSError as e:
            self.error = f"can't listen on port {port}: {e.strerror or e}"
        else:
            self.server, self.error = srv, ""
            self._timer.start()
            self._scan()
        self.changed.emit()
        return self.server is not None

    def stop(self) -> None:
        self._timer.stop()
        if self.server is not None:
            srv, self.server = self.server, None
            srv.stop()
        self._connected = []
        self.changed.emit()

    def _tick(self) -> None:
        self._scan()
        now = self.server.connected() if self.server else []
        if now != self._connected:
            self._connected = now
            self.changed.emit()

    def _scan(self) -> None:
        """Rescan the image folders on a thread of its own (never two at once)."""
        if self.index is None or not self._scanning.acquire(blocking=False):
            return

        def run() -> None:
            try:
                self.index.scan()
            except Exception:
                import logging
                logging.exception("rescanning the image folders failed")
            finally:
                self._scanning.release()
        threading.Thread(target=run, name="index-scan", daemon=True).start()

    # ------------------------------------------------------------------ what the UI shows
    @property
    def address(self) -> str:
        return f"{self.host}:{self.server.port}" if self.server else ""

    def connected(self) -> List[str]:
        return list(self._connected)

    def devices(self) -> List[dict]:
        """Paired devices, newest first, each with ``connected``."""
        if self.server is None:
            return []
        on = self.server.connected_ids()
        out = [dict(d, connected=d["id"] in on) for d in self.server.devices.list()]
        return sorted(out, key=lambda d: d.get("paired", 0), reverse=True)

    def unpair(self, device_id: str) -> None:
        if self.server is not None:
            self.server.revoke(device_id)
            self.changed.emit()


class PhoneCard(QFrame):
    """Settings › Phone: on/off, port, status, Pair a phone…, paired devices with Unpair."""

    changed = Signal(dict)  # {"server_enabled": bool} / {"server_port": int}, for the config file

    def __init__(self, host: PhoneHost) -> None:
        super().__init__()
        self.host = host
        self.setObjectName("settingsCard")
        self._loading = False
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 18, 20, 20)
        v.setSpacing(14)
        heads = QVBoxLayout()
        heads.setSpacing(4)
        heads.addWidget(label("Phone", 15, weight=QFont.Weight.DemiBold))
        heads.addWidget(label("The phone app drives this PC over your local network: it shares the queue, the "
                              "gallery and your characters.  [SERVER]", 12, "muted", wrap=True))
        v.addLayout(heads)

        row = QHBoxLayout()
        texts = QVBoxLayout()
        texts.setSpacing(4)
        texts.addWidget(label("Allow phone connections", 13, "strong", QFont.Weight.Medium))
        texts.addWidget(label("HTTPS on this network only; only paired phones get in. Off by default.", 12,
                              "muted", wrap=True))
        self.enabled = Switch()
        self.enabled.setAccessibleName("Allow phone connections")
        self.enabled.toggled.connect(self._toggled)
        row.addLayout(texts, 1)
        row.addWidget(self.enabled, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(row)

        prow = QHBoxLayout()
        prow.setSpacing(12)
        plabel = label("Port", 12, "secondary", QFont.Weight.Medium)
        plabel.setFixedWidth(120)
        self.port = QSpinBox()
        self.port.setRange(1024, 65535)
        self.port.setValue(server.DEFAULT_PORT)
        self.port.setFixedWidth(110)
        self.port.setAccessibleName("Port")
        no_buttons(self.port)
        self.port.editingFinished.connect(self._port_edited)
        plabel.setBuddy(self.port)
        prow.addWidget(plabel)
        prow.addWidget(self.port)
        prow.addStretch(1)
        v.addLayout(prow)

        self.status_box = QFrame()
        self.status_box.setObjectName("phoneStatus")
        sb = QHBoxLayout(self.status_box)
        sb.setContentsMargins(12, 8, 8, 8)
        sb.setSpacing(12)
        self.status = QLabel()
        self.status.setFont(theme.font(12))
        self.status.setTextFormat(Qt.TextFormat.RichText)
        self.status.setWordWrap(True)
        self.pair_btn = button("Pair a phone…", "qr", "primary", icon_color=theme.ON_ACCENT)
        self.pair_btn.clicked.connect(self.open_pairing)
        sb.addWidget(self.status, 1)
        sb.addWidget(self.pair_btn)
        v.addWidget(self.status_box)

        self.devices_title = label("PAIRED PHONES", 11, "label", QFont.Weight.DemiBold)
        v.addWidget(self.devices_title)
        self.devices_box = QVBoxLayout()
        self.devices_box.setSpacing(8)
        v.addLayout(self.devices_box)

        host.changed.connect(self.refresh)
        host.paired.connect(lambda _n: self.refresh())
        self._ages = QTimer(self, interval=30000)  # "last seen 3m ago" stays current
        self._ages.timeout.connect(self.refresh)
        self._ages.start()
        self.refresh()

    # ------------------------------------------------------------------ config
    def set_values(self, enabled: bool, port: int) -> None:
        self._loading = True
        try:
            self.enabled.setChecked(enabled)
            self.port.setValue(port)
        finally:
            self._loading = False

    def _toggled(self, on: bool) -> None:
        if not self._loading:
            self.changed.emit({"server_enabled": on})

    def _port_edited(self) -> None:
        if not self._loading:
            self.changed.emit({"server_port": self.port.value()})

    # ------------------------------------------------------------------ state
    def refresh(self) -> None:
        h = self.host
        if h.running:
            n = len(h.connected())
            who = f"{n} phone{'s' if n != 1 else ''} connected" if n else "no phone connected"
            self.status.setText(f"<span style='color:{theme.GREEN}'>●</span>&nbsp; Listening on "
                                f"<span style='font-family:monospace'>{h.address}</span> · {who}")
        elif h.error:
            self.status.setText(f"<span style='color:{theme.RED}'>●</span>&nbsp; Couldn't start: {h.error}")
        else:
            self.status.setText(f"<span style='color:{theme.DISABLED}'>●</span>&nbsp; Off")
        self.status_box.setProperty("state", "on" if h.running else ("error" if h.error else "off"))
        self.status_box.style().unpolish(self.status_box)
        self.status_box.style().polish(self.status_box)
        self.pair_btn.setEnabled(h.running)

        while self.devices_box.count():
            item = self.devices_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        devices = h.devices()
        self.devices_title.setVisible(bool(devices))
        now = time.time()
        for d in devices:
            self.devices_box.addWidget(self._device_row(d, now))

    def _device_row(self, d: dict, now: float) -> QWidget:
        row = QFrame()
        row.setObjectName("queueRow")
        hl = QHBoxLayout(row)
        hl.setContentsMargins(12, 8, 8, 8)
        hl.setSpacing(10)
        icon = QLabel()
        icon.setPixmap(theme.icon("phone", theme.TEXT2).pixmap(18, 18))
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label(d["name"], 13, "strong", QFont.Weight.DemiBold))
        paired = datetime.fromtimestamp(d.get("paired", now)).strftime("%b %-d")
        seen = "Connected now" if d.get("connected") else f"Last seen {ago(d.get('last_seen', now), now)}"
        texts.addWidget(label(f"{seen} · paired {paired}", 11, "label"))
        unpair = button("Unpair", variant="danger")
        unpair.setToolTip(f"{d['name']} can't connect again until it pairs anew")
        unpair.clicked.connect(lambda _=False, dev=d: self._unpair(dev))
        hl.addWidget(icon)
        hl.addLayout(texts, 1)
        hl.addWidget(unpair)
        return row

    def _unpair(self, d: dict) -> None:
        r = QMessageBox.question(self, "Unpair phone", f"Unpair {d['name']}? It can't connect again until it pairs "
                                 "anew.", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                 QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Yes:
            self.host.unpair(d["id"])

    def open_pairing(self) -> None:
        if self.host.running:
            PairDialog(self.host, self.window()).exec()


def qr_pixmap(data: str, size: int = 240) -> Optional[QPixmap]:
    """``data`` as a QR code (black on white), if segno is installed."""
    try:
        import segno
    except ImportError:
        return None
    import io
    qr = segno.make(data, error="m")
    modules = qr.symbol_size(scale=1, border=2)[0]
    buf = io.BytesIO()
    qr.save(buf, kind="png", scale=max(2, size // modules), border=2)  # whole pixels per module: scans reliably
    pm = QPixmap()
    pm.loadFromData(buf.getvalue(), "PNG")
    return pm


class PairDialog(QDialog):
    """The pairing QR code, the code to type instead, its countdown, and New code."""

    def __init__(self, host: PhoneHost, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.host = host
        self.setWindowTitle("Pair a phone")
        self.setModal(True)
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 18, 22, 18)
        v.setSpacing(14)
        v.addWidget(label("Pair a phone", 16, "strong", QFont.Weight.DemiBold, heading=True))
        v.addWidget(label("In the phone app, scan this code. It works once, for 10 minutes.", 12, "muted", wrap=True))
        self.qr = QLabel()
        self.qr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.qr.setMinimumSize(256, 256)
        self.qr.setAccessibleName("Pairing QR code")
        v.addWidget(self.qr, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(label("OR ENTER BY HAND", 11, "label", QFont.Weight.DemiBold), 0, Qt.AlignmentFlag.AlignHCenter)
        self.code = label("", 26, "strong", QFont.Weight.Medium, mono=True)
        self.code.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.code, 0, Qt.AlignmentFlag.AlignHCenter)
        self.addr = label("", 12, "secondary", mono=True)
        self.addr.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.addr, 0, Qt.AlignmentFlag.AlignHCenter)
        self.expiry = label("", 12, "label")
        v.addWidget(self.expiry, 0, Qt.AlignmentFlag.AlignHCenter)
        self.done_label = label("", 13, weight=QFont.Weight.DemiBold)
        self.done_label.setStyleSheet(f"color: {theme.GREEN};")
        self.done_label.setVisible(False)
        v.addWidget(self.done_label, 0, Qt.AlignmentFlag.AlignHCenter)
        buttons = QHBoxLayout()
        new = button("New code", "refresh")
        new.clicked.connect(self._new_code)
        close = button("Close")
        close.clicked.connect(self.accept)
        buttons.addWidget(new)
        buttons.addStretch(1)
        buttons.addWidget(close)
        v.addLayout(buttons)

        host.code_changed.connect(self._show)
        host.paired.connect(self._paired)
        self.finished.connect(self._disconnect)
        self._timer = QTimer(self, interval=1000)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._show()

    def _disconnect(self, _result: int = 0) -> None:
        for sig, slot in ((self.host.code_changed, self._show), (self.host.paired, self._paired)):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _show(self, *_args) -> None:
        srv = self.host.server
        if srv is None:
            self.reject()
            return
        code = srv.pairing.current()
        link = srv.link(self.host.host)
        pm = qr_pixmap(link)
        if pm is not None:
            self.qr.setPixmap(pm)
            self.qr.setToolTip(link)
        else:
            self.qr.setText("Install segno for a QR code here:\n<python> -m pip install --target deps segno\n\n"
                            "Or enter the code below in the app.")
        self.code.setText(code)
        fp = srv.fingerprint
        self.addr.setText(f"{self.host.address}  ·  certificate {':'.join(fp[i:i + 2] for i in range(0, 12, 2))}…")
        self._tick()

    def _tick(self) -> None:
        srv = self.host.server
        if srv is None:
            return
        left = int(srv.pairing.expires - time.time())
        if left <= 0:
            srv.pairing.current()  # renews it; code_changed shows the new one
            return
        self.expiry.setText(f"Expires in {left // 60}:{left % 60:02d}")

    def _new_code(self) -> None:
        if self.host.server is not None:
            self.host.server.pairing.new_code()

    def _paired(self, name: str) -> None:
        self.done_label.setText(f"✓  Paired: {name}")
        self.done_label.setVisible(True)

