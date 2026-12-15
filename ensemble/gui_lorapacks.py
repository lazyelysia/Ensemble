"""LoRA packs in the GUI: the "Packs" menu on a LoRA chain card and the Manage packs dialog.

Packs are the TOML files ``lorapacks`` reads and writes, so the CLI's ``--lora-pack`` sees the
same ones. Loading a pack replaces the chain (switched-off LoRAs come back switched off).
The pack last loaded or saved is the *current* one: the card says so under its title, marks
it "edited" once the chain differs, and Packs › Update writes the chain back to it.

Packs are written through ``service.Library`` (the only writer); the menu and the dialog follow its
events, so a pack changed by a phone shows up too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QObject, QSettings, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMenu, QMessageBox, QVBoxLayout, QWidget)

from . import lorapacks, theme
from .lorapacks import Pack
from .pipeline import find_installed
from .settings import ChainEntry, format_chain_items
from .widgets import LoraChain, button, display_name, field, label

QS_KEY = "loraPack"  # id of the current pack


def count_text(chain: List[ChainEntry]) -> str:
    """"3", or "2/3" when some are switched off."""
    on = sum(1 for *_x, enabled in chain if enabled)
    return str(on) if on == len(chain) else f"{on}/{len(chain)}"


class PackMenu(QObject):
    """Adds a "Packs" menu button to ``chain``'s header and a "Pack: …" line under it.
    ``folder`` gives the packs folder (it follows the config)."""

    def __init__(self, chain: LoraChain, folder: Callable[[], Path], qs: QSettings,
                 status: Callable[[str], None], library, events) -> None:
        """``library``: ``service.Library``; ``events``: its events as a Qt signal (``gui.LibraryEvents``)."""
        super().__init__(chain)
        self.library = library
        self.events = events
        events.event.connect(self._on_event)
        self.chain = chain
        self.folder = folder
        self.qs = qs
        self.status = status
        self.current: Optional[Pack] = None

        self.btn = button("Packs", "layers", "small")
        self.btn.setToolTip("Save the chain as a LoRA pack, or load one")
        self.menu = QMenu(self.btn)
        self.menu.aboutToShow.connect(self._fill_menu)
        self.btn.setMenu(self.menu)
        chain.head.insertWidget(chain.head.indexOf(chain.add_btn), self.btn)

        self.line = QLabel()
        self.line.setFont(theme.font(11))
        self.line.setTextFormat(Qt.TextFormat.RichText)
        self.line.setVisible(False)
        chain.lay.insertWidget(1, self.line)
        chain.changed.connect(self.refresh)

    # ------------------------------------------------------------------ state
    def restore(self) -> None:
        """Pick the current pack back up (by id) once the chain shows the config's LoRAs."""
        pid = self.qs.value(QS_KEY, "") or ""
        self.current = None
        if pid:
            try:
                self.current = lorapacks.load(lorapacks_path(self.folder(), pid))
            except (OSError, ValueError):
                pass
        self.refresh()

    def _set_current(self, pack: Optional[Pack]) -> None:
        self.current = pack
        self.qs.setValue(QS_KEY, pack.id if pack else "")
        self.refresh()

    def _norm(self, chain: List[ChainEntry]) -> List[Tuple[str, float, bool]]:
        """``chain`` as the card would show it: installed names, strengths to 2 places."""
        names = self.chain._names
        return [((find_installed(n, names) if names else None) or n, round(w, 2), bool(on)) for n, w, on in chain]

    def edited(self) -> bool:
        return bool(self.current) and self._norm(self.chain.full_chain()) != self._norm(self.current.chain)

    def refresh(self) -> None:
        """Update the \"Pack: …\" line (call after setting the chain without ``changed``)."""
        if not self.current:
            self.line.setVisible(False)
            return
        edited = f' <span style="color:{theme.AMBER}">· edited</span>' if self.edited() else ""
        self.line.setText(f'<span style="color:{theme.TEXT3}">Pack:</span> '
                          f'<span style="color:{theme.TEXT_STRONG}">{_esc(self.current.name)}</span>{edited}')
        self.line.setToolTip(self.current.description or "")
        self.line.setVisible(True)

    # ------------------------------------------------------------------ menu
    def _fill_menu(self) -> None:
        m = self.menu
        m.clear()
        packs, errors = lorapacks.load_all(self.folder())
        if self.current:  # pick up edits made elsewhere (CLI, an editor, the dialog)
            self.current = next((p for p in packs if p.id == self.current.id), None)
            if not self.current:
                self.qs.setValue(QS_KEY, "")
            self.refresh()
        save = m.addAction(theme.icon("plus"), "Save chain as pack…", self.save_as)
        save.setEnabled(bool(self.chain.full_chain()))
        if self.current:
            up = m.addAction(theme.icon("reset"), f"Update “{self.current.name}”", self.update_current)
            up.setEnabled(self.edited())
            up.setToolTip("Write the chain back to this pack")
        m.addSeparator()
        if packs:
            head = m.addAction("Load (replaces the chain)")
            head.setEnabled(False)
            for p in packs:
                a = m.addAction(f"{p.name}    {count_text(p.chain)}", lambda p=p: self.load(p))
                a.setCheckable(True)
                a.setChecked(bool(self.current and p.id == self.current.id))
                a.setToolTip(_pack_tip(p))
        else:
            none = m.addAction("No packs yet")
            none.setEnabled(False)
        if errors:
            bad = m.addAction(f"{len(errors)} file(s) couldn't be read")
            bad.setEnabled(False)
            bad.setToolTip("\n".join(errors))
        m.setToolTipsVisible(True)
        m.addSeparator()
        m.addAction(theme.icon("menu"), "Manage packs…", self.manage)
        m.addAction(theme.icon("folder"), "Open packs folder", self.open_folder)

    # ------------------------------------------------------------------ actions
    def load(self, pack: Pack) -> None:
        if not self._may_replace(pack):
            return
        self.chain.set_full_chain(pack.chain)
        self._set_current(pack)
        self.chain.changed.emit()  # saves the chain to the config
        missing = [n for n, *_x in pack.chain if not (self.chain._names and find_installed(n, self.chain._names))]
        extra = f" ({len(missing)} not installed: {', '.join(missing)})" if missing else ""
        self.status(f"Loaded LoRA pack “{pack.name}”{extra}")

    def _may_replace(self, pack: Pack) -> bool:
        """Ask before throwing away a chain that isn't saved in any pack."""
        cur = self._norm(self.chain.full_chain())
        if not cur or cur == self._norm(pack.chain):
            return True
        if self.current and not self.edited():
            return True
        packs, _ = lorapacks.load_all(self.folder())
        if any(self._norm(p.chain) == cur for p in packs):
            return True
        what = f"Your edits to “{self.current.name}” aren't saved." if self.current else \
            "The current chain isn't saved in a pack."
        r = QMessageBox.question(self.chain.window(), "Replace the LoRA chain?",
                                 f"{what}\n\nLoad “{pack.name}” anyway?",
                                 QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                 QMessageBox.StandardButton.Cancel)
        return r == QMessageBox.StandardButton.Yes

    def _on_event(self, ev: dict) -> None:
        """The current pack saved (renamed, updated) or deleted, here or by a phone."""
        t = ev["type"]
        if t not in ("pack_saved", "pack_deleted") or not self.current:
            return
        pack = ev["pack"]
        if pack.id != self.current.id or (pack.path and pack.path.parent != self.folder()):
            return
        if t == "pack_saved":
            self.current = pack
        else:
            self.current = None
            self.qs.setValue(QS_KEY, "")
        self.refresh()

    def save_as(self) -> None:
        full = self.chain.full_chain()
        if not full:
            return
        dlg = PackDialog(self.chain.window(), "Save chain as pack", full)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, desc = dlg.values()
        folder = self.folder()
        packs, _ = lorapacks.load_all(folder)
        same = next((p for p in packs if p.name.lower() == name.lower()), None)
        pid = ""
        if same:
            r = QMessageBox.question(self.chain.window(), "Replace pack?",
                                     f"A pack named “{same.name}” already exists. Replace its LoRAs?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                     QMessageBox.StandardButton.Cancel)
            if r != QMessageBox.StandardButton.Yes:
                return
            pid = same.id
        try:
            pack = self.library.save_pack(Pack(id=pid, name=name, description=desc, chain=full), folder)
        except OSError as e:
            QMessageBox.warning(self.chain.window(), "Couldn't save the pack", str(e))
            return
        self._set_current(pack)
        self.status(f"Saved LoRA pack “{pack.name}” to {pack.path}")

    def update_current(self) -> None:
        if not self.current:
            return
        pack = Pack(id=self.current.id, name=self.current.name, description=self.current.description,
                    chain=self.chain.full_chain())
        try:
            pack = self.library.save_pack(pack, self.folder())
        except OSError as e:
            QMessageBox.warning(self.chain.window(), "Couldn't save the pack", str(e))
            return
        self._set_current(pack)
        self.status(f"Updated LoRA pack “{pack.name}”")

    def manage(self) -> None:
        dlg = ManageDialog(self.chain.window(), self.folder(), self.library, self.events,
                           self.current.id if self.current else None)
        dlg.exec()
        if self.current:  # renamed or deleted there
            packs, _ = lorapacks.load_all(self.folder())
            self.current = next((p for p in packs if p.id == self.current.id), None)
            if not self.current:
                self.qs.setValue(QS_KEY, "")
            self.refresh()
        if dlg.to_load:
            self.load(dlg.to_load)

    def open_folder(self) -> None:
        folder = self.folder()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


def lorapacks_path(folder: Path, pid: str) -> Path:
    return Path(folder) / f"{pid}{lorapacks.SUFFIX}"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _pack_tip(p: Pack) -> str:
    lines = [p.description] if p.description else []
    lines += [f"{display_name(n)} {w:.2f}" + ("" if on else "  (off)") for n, w, on in p.chain] or ["No LoRAs"]
    return "\n".join(lines)


def _chain_html(chain: List[ChainEntry]) -> str:
    if not chain:
        return f'<span style="color:{theme.TEXT3}">No LoRAs</span>'
    rows = []
    for n, w, on in chain:
        if on:
            rows.append(f'{_esc(display_name(n))} <span style="color:{theme.ACCENT_TEXT}">{w:.2f}</span>')
        else:
            rows.append(f'<span style="color:{theme.TEXT3}">{_esc(display_name(n))} {w:.2f} · off</span>')
    return "<br>".join(rows)


class PackDialog(QDialog):
    """Name and description for a new pack, above the LoRAs it will hold."""

    def __init__(self, parent: QWidget, title: str, chain: List[ChainEntry], name: str = "",
                 description: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(440, 0)
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 20, 22, 18)
        v.setSpacing(14)
        self.name = QLineEdit(name)
        self.name.setPlaceholderText("Ink style")
        self.desc = QLineEdit(description)
        self.desc.setPlaceholderText("Optional: one line, e.g. lineart + flat colour")
        v.addWidget(field("Name", self.name))
        v.addWidget(field("Description", self.desc))
        loras = label("", 12, mono=True, wrap=True)
        loras.setObjectName("code")
        loras.setTextFormat(Qt.TextFormat.RichText)
        loras.setText(_chain_html(chain))
        v.addWidget(field(f"LoRAs ({count_text(chain)})", loras))
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        ok.setProperty("variant", "primary")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)
        self.name.textChanged.connect(lambda t: ok.setEnabled(bool(t.strip())))
        ok.setEnabled(bool(name.strip()))
        self.name.setFocus()

    def values(self) -> Tuple[str, str]:
        return self.name.text().strip(), self.desc.text().strip()


class ManageDialog(QDialog):
    """Rename, describe, delete or load packs. ``to_load`` is the pack picked with Load."""

    def __init__(self, parent: QWidget, folder: Path, library, events, current_id: Optional[str] = None) -> None:
        super().__init__(parent)
        self.folder = Path(folder)
        self.library = library
        events.event.connect(self._on_event)
        self.finished.connect(lambda _r: events.event.disconnect(self._on_event))
        self.to_load: Optional[Pack] = None
        self.packs: List[Pack] = []
        self.setWindowTitle("LoRA packs")
        self.resize(680, 440)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(14)
        head = QHBoxLayout()
        head.addWidget(label("LoRA packs", 16, "strong", heading=True))
        head.addStretch(1)
        self.where = label("", 11, "muted", mono=True)
        head.addWidget(self.where)
        outer.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(18)
        self.list = QListWidget()
        self.list.setObjectName("packList")
        self.list.setFixedWidth(220)
        self.list.currentRowChanged.connect(self._show)
        body.addWidget(self.list)
        right = QVBoxLayout()
        right.setSpacing(14)
        self.name = QLineEdit()
        self.desc = QLineEdit()
        self.desc.setPlaceholderText("Optional: one line")
        right.addWidget(field("Name", self.name))
        right.addWidget(field("Description", self.desc))
        self.loras = label("", 12, mono=True, wrap=True)
        self.loras.setObjectName("code")
        self.loras.setTextFormat(Qt.TextFormat.RichText)
        self.loras.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        right.addWidget(field("LoRAs", self.loras))
        right.addWidget(label("To change the LoRAs, load the pack, edit the chain, then Packs › Update.",
                              11, "muted", wrap=True))
        right.addStretch(1)
        acts = QHBoxLayout()
        self.delete_btn = button("Delete", "trash", icon_color=theme.RED)
        self.delete_btn.clicked.connect(self._delete)
        self.load_btn = button("Load")
        self.load_btn.clicked.connect(self._load)
        self.save_btn = button("Save", variant="primary")
        self.save_btn.clicked.connect(self._save)
        acts.addWidget(self.delete_btn)
        acts.addStretch(1)
        acts.addWidget(self.load_btn)
        acts.addWidget(self.save_btn)
        right.addLayout(acts)
        self.editor = QWidget()
        self.editor.setLayout(right)
        body.addWidget(self.editor, 1)
        outer.addLayout(body, 1)

        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        outer.addWidget(close)
        self.name.textChanged.connect(self._sync_buttons)
        self.desc.textChanged.connect(self._sync_buttons)
        self._reload(current_id)

    def _reload(self, select: Optional[str] = None) -> None:
        self.packs, errors = lorapacks.load_all(self.folder)
        n = len(self.packs)
        self.where.setText(f"{self.folder.name}/ · {n} pack{'' if n == 1 else 's'}")
        self.where.setToolTip(str(self.folder) + ("\n\nCouldn't read:\n" + "\n".join(errors) if errors else ""))
        self.list.blockSignals(True)
        self.list.clear()
        row = 0
        for i, p in enumerate(self.packs):
            item = QListWidgetItem(f"{p.name}\n{count_text(p.chain)} LoRA{'' if len(p.chain) == 1 else 's'}")
            item.setToolTip(_pack_tip(p))
            self.list.addItem(item)
            if p.id == select:
                row = i
        self.list.blockSignals(False)
        self.editor.setEnabled(bool(self.packs))
        if self.packs:
            self.list.setCurrentRow(row)
            self._show(row)
        else:
            self.name.clear()
            self.desc.clear()
            self.loras.setText(f'<span style="color:{theme.TEXT3}">No packs yet. Save one from the LoRA chain\'s '
                               f'Packs menu.</span>')

    def _pack(self) -> Optional[Pack]:
        i = self.list.currentRow()
        return self.packs[i] if 0 <= i < len(self.packs) else None

    def _show(self, _row: int) -> None:
        p = self._pack()
        if not p:
            return
        for w, t in ((self.name, p.name), (self.desc, p.description)):
            w.blockSignals(True)
            w.setText(t)
            w.blockSignals(False)
        self.loras.setText(_chain_html(p.chain))
        self.loras.setToolTip(", ".join(format_chain_items(p.chain)))
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        p = self._pack()
        changed = bool(p) and (self.name.text().strip(), self.desc.text().strip()) != (p.name, p.description)
        self.save_btn.setEnabled(changed and bool(self.name.text().strip()))

    def _save(self) -> None:
        p = self._pack()
        if not p or not self.name.text().strip():
            return
        try:  # same id: renaming keeps the file name, so --lora-pack <id> keeps working
            self.library.save_pack(Pack(id=p.id, name=self.name.text().strip(), description=self.desc.text().strip(),
                                        chain=p.chain), self.folder)  # the list reloads in _on_event
        except OSError as e:
            QMessageBox.warning(self, "Couldn't save the pack", str(e))
            return

    def _delete(self) -> None:
        p = self._pack()
        if not p:
            return
        r = QMessageBox.question(self, "Delete pack?", f"Delete the LoRA pack “{p.name}”?\n\n{p.path}",
                                 QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                 QMessageBox.StandardButton.Cancel)
        if r != QMessageBox.StandardButton.Yes:
            return
        try:
            self.library.delete_pack(p)  # the list reloads in _on_event
        except OSError as e:
            QMessageBox.warning(self, "Couldn't delete the pack", str(e))
            return

    def _on_event(self, ev: dict) -> None:
        """A pack saved or deleted, here or by a phone: reload the list, keeping the selection."""
        if ev["type"] in ("pack_saved", "pack_deleted"):
            p = self._pack()
            self._reload(p.id if p else None)

    def _load(self) -> None:
        p = self._pack()
        if p:
            self.to_load = p
            self.accept()
