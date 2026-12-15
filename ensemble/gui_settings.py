"""The Settings page: the config file's settings that aren't on the Generate form
(prompt templates, the refine sampler, folders and workflows, engine options).

Every change is emitted as ``changed({field: value})``; the window writes it into the
config file, the same file the CLI and the Discord bot read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPlainTextEdit, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from . import theme
from .settings import DEFAULT_IMG2IMG_WORKFLOW, DEFAULT_TXT2IMG_WORKFLOW, Settings
from .widgets import Switch, button, field, label, no_buttons

SAME_AS_BASE = "Same as base"


def _rel(path: Optional[str], base: Path) -> str:
    """``path`` relative to ``base`` when it is inside it, for display."""
    if not path:
        return ""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(base.resolve())) if p.is_absolute() else path
    except ValueError:
        return path


class SettingsPage(QWidget):
    changed = Signal(dict)     # {Settings field: value}
    open_config = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._loading = False
        self._base = Path(".")

        page = QWidget()
        page.setObjectName("form")
        outer = QHBoxLayout(page)
        outer.setContentsMargins(28, 28, 28, 48)
        col = QVBoxLayout()
        col.setSpacing(18)
        holder = QWidget()
        holder.setMaximumWidth(860)
        holder.setLayout(col)
        outer.addStretch(1)
        outer.addWidget(holder, 100)
        outer.addStretch(1)

        # header
        head = QHBoxLayout()
        head.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(6)
        titles.addWidget(label("Settings", 30, weight=QFont.Weight.DemiBold, heading=True))
        self.intro = label("", 13, "label", wrap=True)
        self.intro.setTextFormat(Qt.TextFormat.RichText)
        titles.addWidget(self.intro)
        head.addLayout(titles, 1)
        self.saved = QLabel("Saved")
        self.saved.setObjectName("saved")
        self.saved.setFont(theme.font(12, QFont.Weight.DemiBold))
        self.saved.setFixedHeight(26)
        open_btn = button("Open config file", "external")
        open_btn.clicked.connect(self.open_config)
        head.addWidget(self.saved, 0, Qt.AlignmentFlag.AlignBottom)
        head.addWidget(open_btn, 0, Qt.AlignmentFlag.AlignBottom)
        col.addLayout(head)

        # templates
        card, v = self._card("Prompt templates", "The Templates switch on the Generate page turns these on and off "
                                                 "per run.  [PROMPT_TEMPLATE]")
        self.pos = QPlainTextEdit()
        self.pos.setFixedHeight(70)
        self.pos.setPlaceholderText("masterpiece, best quality, …")
        self.neg = QPlainTextEdit()
        self.neg.setFixedHeight(90)
        self.neg.setPlaceholderText("worst quality, low quality, …")
        v.addWidget(field("Quality tags, appended to every prompt", self.pos))
        v.addWidget(field("Negative, used when the negative box is empty", self.neg))
        self.pos.textChanged.connect(lambda: self._emit("pos_template", self.pos.toPlainText().strip() or None))
        self.neg.textChanged.connect(lambda: self._emit("neg_template", self.neg.toPlainText().strip() or None))
        col.addWidget(card)

        # refine
        card, v = self._card("Refine pass", "Sampler for upscale & refine. Scale, steps and denoise are on the "
                                            "Generate page.  [REF_SAMPLER_CFG]")
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        self.ref_sampler = self._combo()
        self.ref_scheduler = self._combo()
        self.ref_cfg = QDoubleSpinBox()
        self.ref_cfg.setRange(0.0, 30.0)
        self.ref_cfg.setSingleStep(0.5)
        self.ref_cfg.setDecimals(1)
        self.ref_cfg.setSpecialValueText(SAME_AS_BASE)  # shown at 0
        no_buttons(self.ref_cfg)
        grid.addWidget(field("Sampler", self.ref_sampler), 0, 0)
        grid.addWidget(field("Scheduler", self.ref_scheduler), 0, 1)
        grid.addWidget(field("CFG", self.ref_cfg), 0, 2)
        for i in range(3):
            grid.setColumnStretch(i, 1)
        v.addLayout(grid)
        self.ref_sampler.currentIndexChanged.connect(lambda: self._emit("ref_sampler", self.ref_sampler.currentData()))
        self.ref_scheduler.currentIndexChanged.connect(
            lambda: self._emit("ref_scheduler", self.ref_scheduler.currentData()))
        self.ref_cfg.valueChanged.connect(lambda x: self._emit("ref_cfg", x or None))
        col.addWidget(card)

        # folders
        card, v = self._card("Folders and workflows", "Relative paths are relative to the config file's folder.")
        self.paths = {}
        for fname, title, kind in (("output_dir", "Output", "dir"), ("characters_dir", "Characters", "dir"),
                                   ("lora_packs_dir", "LoRA packs", "dir"),
                                   ("workflow", "txt2img workflow", "file"),
                                   ("img2img_workflow", "img2img workflow", "file")):
            row = QHBoxLayout()
            row.setSpacing(12)
            name = label(title, 12, "secondary", QFont.Weight.Medium)
            name.setFixedWidth(150)
            edit = QLineEdit()
            edit.setFont(theme.font(12, mono=True))
            edit.editingFinished.connect(lambda f=fname, e=edit: self._emit(f, e.text().strip() or None))
            browse = button("Browse…")
            browse.clicked.connect(lambda _=False, f=fname, e=edit, k=kind: self._browse(f, e, k))
            row.addWidget(name)
            row.addWidget(edit, 1)
            row.addWidget(browse)
            v.addLayout(row)
            self.paths[fname] = edit
        col.addWidget(card)

        # engine
        card, v = self._card("Engine", "Takes effect the next time the app starts.  [ENGINE]")
        row = QHBoxLayout()
        texts = QVBoxLayout()
        texts.setSpacing(4)
        texts.addWidget(label("Read model weights from disk", 13, "strong", QFont.Weight.Medium))
        texts.addWidget(label("About 2.6 GB peak RAM instead of 8 GB. Slower first load on slow disks. "
                              "Same as --fast-disk.", 12, "muted", wrap=True))
        self.fast_disk = Switch()
        self.fast_disk.toggled.connect(lambda on: self._emit("fast_disk", on))
        row.addLayout(texts, 1)
        row.addWidget(self.fast_disk, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(row)
        col.addWidget(card)

        self._col = col
        self._tail = label("Model, VAE, LoRAs, size, steps, CFG, sampler and the upscale settings are on the "
                           "Generate page, and are saved to the same file.", 12, "muted", wrap=True)
        col.addWidget(self._tail)
        col.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(scroll)

    # ------------------------------------------------------------------ building
    def add_card(self, card: QWidget) -> None:
        """Add a section after the built-in ones (the window's Phone card)."""
        self._col.insertWidget(self._col.indexOf(self._tail), card)

    @staticmethod
    def _card(title: str, hint: str):
        card = QFrame()
        card.setObjectName("settingsCard")
        v = QVBoxLayout(card)
        v.setContentsMargins(20, 18, 20, 20)
        v.setSpacing(14)
        heads = QVBoxLayout()
        heads.setSpacing(4)
        heads.addWidget(label(title, 15, weight=QFont.Weight.DemiBold))
        heads.addWidget(label(hint, 12, "muted", wrap=True))
        v.addLayout(heads)
        return card, v

    @staticmethod
    def _combo() -> QComboBox:
        c = QComboBox()
        c.setFont(theme.font(12, mono=True))
        c.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        c.setMinimumContentsLength(8)
        c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        return c

    def _emit(self, fname: str, value: Any) -> None:
        if not self._loading:
            self.changed.emit({fname: value})

    def _browse(self, fname: str, edit: QLineEdit, kind: str) -> None:
        cur = edit.text().strip() or edit.placeholderText()
        start = str(self._base / cur) if cur and not Path(cur).is_absolute() else cur
        if kind == "dir":
            path = QFileDialog.getExistingDirectory(self, "Choose folder", start)
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Choose workflow", start, "API workflow (*.json)")
        if path:
            edit.setText(_rel(path, self._base))
            self._emit(fname, path)

    # ------------------------------------------------------------------ state
    def set_lists(self, samplers: List[str], schedulers: List[str], s: Settings) -> None:
        self._loading = True
        try:
            for combo, names, cur in ((self.ref_sampler, samplers, s.ref_sampler),
                                      (self.ref_scheduler, schedulers, s.ref_scheduler)):
                combo.clear()
                combo.addItem(SAME_AS_BASE, None)
                for n in names:
                    combo.addItem(n, n)
                if cur:
                    i = combo.findData(cur)
                    if i < 0:
                        combo.addItem(f"{cur} (not found)", cur)
                        i = combo.count() - 1
                    combo.setCurrentIndex(i)
        finally:
            self._loading = False

    def set_values(self, s: Settings, config: Path, defaults: dict) -> None:
        """Show ``s`` (the config's values). ``defaults`` gives placeholder text for unset paths."""
        self._loading = True
        self._base = config.parent
        try:
            self.intro.setText(
                f"Saved to <span style='color:{theme.TEXT_BODY}; font-family:monospace'>{config}</span> as you "
                "change them. <span style='font-family:monospace'>./run.sh</span> and the Discord bot read the same "
                "file, so a CLI run matches what you see here.")
            if self.pos.toPlainText().strip() != (s.pos_template or ""):
                self.pos.setPlainText(s.pos_template or "")
            if self.neg.toPlainText().strip() != (s.neg_template or ""):
                self.neg.setPlainText(s.neg_template or "")
            for combo, cur in ((self.ref_sampler, s.ref_sampler), (self.ref_scheduler, s.ref_scheduler)):
                i = combo.findData(cur) if cur else 0
                if i >= 0:
                    combo.setCurrentIndex(i)
            self.ref_cfg.setValue(s.ref_cfg or 0.0)
            for fname, edit in self.paths.items():
                edit.setText(_rel(getattr(s, fname), self._base))
                edit.setPlaceholderText(defaults.get(fname, ""))
            self.fast_disk.setChecked(bool(s.fast_disk))
        finally:
            self._loading = False

    def set_saved(self, state: str, tip: str = "") -> None:
        """state: "saved", "saving" or "error"."""
        self.saved.setText({"saved": "✓  Saved", "saving": "Saving…", "error": "Not saved"}.get(state, state))
        self.saved.setProperty("state", "error" if state == "error" else "")
        self.saved.style().unpolish(self.saved)
        self.saved.style().polish(self.saved)
        self.saved.setToolTip(tip)


DEFAULT_PATHS = {"workflow": f"workflows/{DEFAULT_TXT2IMG_WORKFLOW}",
                 "img2img_workflow": f"workflows/{DEFAULT_IMG2IMG_WORKFLOW}"}
