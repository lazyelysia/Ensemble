"""PySide6 GUI: the CLI's generation pipeline behind a form, with preview and history.

The ``Engine`` lives on a worker thread for the life of the window, so models stay
loaded between generations. Jobs are queued; Cancel interrupts the running one
through ``Engine.interrupt()`` and drops the queue. Each job is built the same way
as in generate.py: ``load_settings`` -> form overrides -> ``resolve_names`` ->
``populate`` -> ``Engine.generate`` -> ``pipeline.save_images``.

Form values start from the config file (else the workflow JSON). A combo set to
"(workflow's)" leaves that setting to the workflow; an unchecked LoRA chain keeps
the workflow's own LoRA nodes (``Settings.loras = None``).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import queue
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QRegularExpression, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QDesktopServices, QGuiApplication, QIcon, QImage, QImageReader,
                           QKeySequence, QPixmap, QRegularExpressionValidator)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
                               QSpinBox, QSplitter, QToolButton, QVBoxLayout, QWidget)

from .engine import DEFAULT_COMFY_DIR, Engine, WorkflowError
from .pipeline import copy_workflow, find_installed, inherit, load_source, save_images, stamp
from .settings import (DEFAULT_IMG2IMG_WORKFLOW, DEFAULT_TXT2IMG_WORKFLOW, DEFAULT_UPSCALE,
                       PROJECT_DIR, Settings, load_settings, populate, resolve_names)
from .workflow import is_sampler, load_workflow, sampler_role

APP_NAME = "anima-generator"
WORKFLOW_DEFAULT = "(workflow's)"
THUMB = 128
HISTORY_LIMIT = 300
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
MAX_SEED = 2**32 - 1


# ====================================================================== jobs
@dataclass
class GenerateJob:
    """txt2img ``count`` images with consecutive seeds, each optionally upscaled."""
    settings: Settings  # form values, names not resolved yet
    prompt: str
    negative: Optional[str]
    seed: int
    count: int
    use_template: bool
    upscale: bool
    out_dir: Path
    id: int = 0


@dataclass
class RefineJob:
    """Upscale + refine an existing image. Its stored prompt, negative and seed are used
    (else the form's), and with ``use_image_models`` its model and LoRAs as well."""
    path: Path
    settings: Settings
    prompt: str
    negative: Optional[str]
    seed: int
    use_template: bool
    use_image_models: bool
    out_dir: Path
    id: int = 0


class _Cancelled(Exception):
    pass


class Worker(QThread):
    """Owns the Engine. Starts ComfyUI, then runs queued jobs until ``stop()``."""

    ready = Signal(dict)            # name lists: models, loras, vaes, upscalers, samplers, schedulers
    start_failed = Signal(str)
    state = Signal(bool, int)       # busy, jobs waiting
    status = Signal(str)
    progress = Signal(int, int)     # value, max (max 0: busy indicator)
    image_ready = Signal(str, QImage)
    warning = Signal(str)
    error = Signal(str, str)        # message, details
    job_finished = Signal(str)

    def __init__(self, comfy_dir: str, verbose: bool = False, fast_disk: bool = False) -> None:
        super().__init__()
        self.engine = Engine(comfy_dir, verbose=verbose, fast_disk=fast_disk)
        self._queue: "queue.Queue" = queue.Queue()
        self._next_id = 1
        self._cancel_below = 0   # jobs with an id below this are cancelled
        self._current: Optional[int] = None
        self._label = ""
        self._node = ""

    # ---------------------------------------------------------- GUI thread
    def submit(self, job) -> None:
        job.id = self._next_id
        self._next_id += 1
        self._queue.put(job)
        self.state.emit(self._current is not None, self._queue.qsize())

    def cancel(self) -> None:
        """Cancel the running job and everything queued."""
        self._cancel_below = self._next_id
        self._drain()
        if self._current is not None:
            self.engine.interrupt()  # only once started: interrupt() imports ComfyUI
        self.state.emit(self._current is not None, 0)

    def stop(self) -> None:
        self.cancel()
        self._queue.put(None)

    def _drain(self) -> None:
        try:
            while True:
                if self._queue.get_nowait() is None:
                    self._queue.put(None)
                    return
        except queue.Empty:
            pass

    # ---------------------------------------------------------- worker thread
    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            self.status.emit("Starting ComfyUI…")
            self.engine.start()
            e = self.engine
            self.ready.emit({
                "models": e.list_models("diffusion_models"), "loras": e.list_models("loras"),
                "vaes": e.list_models("vae"), "upscalers": e.list_models("upscale_models"),
                "samplers": e.samplers(), "schedulers": e.schedulers(),
            })
            self.status.emit(f"Ready (ComfyUI started in {time.perf_counter() - t0:.1f} s)")
        except Exception as ex:
            logging.exception("ComfyUI failed to start")
            self.start_failed.emit(f"{type(ex).__name__}: {ex}")
            return
        try:
            while True:
                job = self._queue.get()
                if job is None:
                    break
                if job.id < self._cancel_below:
                    continue
                self._current = job.id
                self.state.emit(True, self._queue.qsize())
                t0 = time.perf_counter()
                try:
                    n = self._run_generate(job) if isinstance(job, GenerateJob) else self._run_refine(job)
                    self.job_finished.emit(f"Done: {n} image{'s' if n != 1 else ''} in "
                                           f"{time.perf_counter() - t0:.1f} s")
                except _Cancelled:
                    self.job_finished.emit("Cancelled")
                except WorkflowError as ex:
                    if job.id < self._cancel_below:
                        self.job_finished.emit("Cancelled")
                    else:
                        msg = str(ex)
                        self.error.emit(msg.split("\n", 1)[0], msg)
                        self.job_finished.emit("Failed")
                except Exception as ex:
                    logging.exception("job failed")
                    self.error.emit(f"{type(ex).__name__}: {ex}", "")
                    self.job_finished.emit("Failed")
                finally:
                    self._current = None
                    self.progress.emit(0, 1)
                    self.state.emit(False, self._queue.qsize())
        finally:
            self.engine.shutdown()

    def _check(self, job) -> None:
        if job.id < self._cancel_below:
            raise _Cancelled()

    def _generate(self, job, wf: dict, label: str, images: Optional[dict] = None):
        self._check(job)
        self._label, self._node = label, ""
        self.status.emit(label)
        self.progress.emit(0, 0)
        return self.engine.generate(wf, progress=self._progress_cb(wf), images=images)

    def _progress_cb(self, wf: dict) -> Callable[[dict], None]:
        def cb(ev: dict) -> None:
            if ev["event"] == "executing" and ev.get("node"):
                node = wf.get(str(ev["node"]), {})
                self._node = node.get("_meta", {}).get("title") or node.get("class_type", "")
                self.status.emit(f"{self._label} · {self._node}")
                self.progress.emit(0, 0)
            elif ev["event"] == "progress":
                self.progress.emit(int(ev["value"]), int(ev["max"]))
                self.status.emit(f"{self._label} · {self._node} {ev['value']}/{ev['max']}")
        return cb

    def _emit_saved(self, paths: List[Path], images: list) -> None:
        for path, img in zip(paths, images):
            self.image_ready.emit(str(path), pil_to_qimage(img))

    def _run_generate(self, job: GenerateJob) -> int:
        s = resolve_names(job.settings, self.engine.list_models)
        base = load_workflow(s.workflow or DEFAULT_TXT2IMG_WORKFLOW)
        i2i = load_workflow(s.img2img_workflow or DEFAULT_IMG2IMG_WORKFLOW) if job.upscale else None
        n = 0
        for i in range(job.count):
            seed = (job.seed + i) % (MAX_SEED + 1)
            label = f"Image {i + 1}/{job.count}" if job.count > 1 else "Generating"
            wf = populate(copy_workflow(base), s, job.prompt, job.negative, seed, use_template=job.use_template)
            result = self._generate(job, wf, f"{label} (seed {seed})")
            paths = save_images(result.images, result.workflow, job.out_dir, f"{stamp()}_{seed}")
            self._emit_saved(paths, result.images)
            n += len(paths)
            for path, img in zip(paths, result.images) if i2i else ():
                wf2 = populate(copy_workflow(i2i), s, job.prompt, job.negative, seed, image_name=path.name,
                               image_size=img.size, use_template=job.use_template)
                up = self._generate(job, wf2, f"{label} · upscale", images={path.name: img})
                saved = save_images(up.images, up.workflow, job.out_dir, f"{path.stem}_up", img.size)
                self._emit_saved(saved, up.images)
                n += len(saved)
        return n

    def _run_refine(self, job: RefineJob) -> int:
        src = load_source(job.path)
        s = resolve_names(job.settings, self.engine.list_models)
        s = inherit(s, src, keep_model=not job.use_image_models, keep_loras=not job.use_image_models,
                    list_files=self.engine.list_models, warn=self.warning.emit)
        if src.positive is not None:
            prompt, negative, use_template = src.positive, src.negative, False
        else:
            self.warning.emit(f"{job.path.name}: no prompt stored in the image; using the form's")
            prompt, negative, use_template = job.prompt, job.negative, job.use_template
        seed = src.seed if src.seed is not None else job.seed
        wf = populate(load_workflow(s.img2img_workflow or DEFAULT_IMG2IMG_WORKFLOW), s, prompt, negative, seed,
                      image_name=job.path.name, image_size=src.image.size, use_template=use_template)
        result = self._generate(job, wf, f"Refining {job.path.name}", images={job.path.name: src.image})
        paths = save_images(result.images, result.workflow, job.out_dir,
                            f"{stamp()}_{seed}_{job.path.stem}_up", src.image.size)
        self._emit_saved(paths, result.images)
        return len(paths)


def pil_to_qimage(img) -> QImage:
    img = img.convert("RGB")
    data = img.tobytes()
    return QImage(data, img.width, img.height, 3 * img.width, QImage.Format.Format_RGB888).copy()


class ThumbLoader(QThread):
    """Loads history thumbnails off the GUI thread."""

    loaded = Signal(str, QImage)

    def __init__(self, paths: List[Path]) -> None:
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        for p in self.paths:
            if self.isInterruptionRequested():
                return
            self.loaded.emit(str(p), load_thumbnail(p))


def load_thumbnail(path: Path) -> QImage:
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid():
        reader.setScaledSize(size.scaled(THUMB, THUMB, Qt.AspectRatioMode.KeepAspectRatio))
    return reader.read()


# ====================================================================== widgets
class ImageView(QLabel):
    """Shows one image scaled to fit, keeping its aspect ratio."""

    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(240, 240)
        self._pixmap: Optional[QPixmap] = None
        self.path: Optional[str] = None
        self.clear_image()

    def clear_image(self, text: str = "No image yet") -> None:
        self._pixmap, self.path = None, None
        self.setPixmap(QPixmap())
        self.setText(text)

    def set_image(self, image: QImage, path: Optional[str]) -> None:
        self._pixmap, self.path = QPixmap.fromImage(image), path
        self._rescale()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        dpr = self.devicePixelRatioF()
        pm = self._pixmap.scaled(self.size() * dpr, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
        pm.setDevicePixelRatio(dpr)
        self.setPixmap(pm)

    def mouseDoubleClickEvent(self, event) -> None:
        if self.path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.path))


class LoraChain(QGroupBox):
    """Ordered list of (LoRA, strength) rows. Unchecked = keep the workflow's LoRA nodes."""

    def __init__(self) -> None:
        super().__init__("LoRA chain")
        self.setCheckable(True)
        self.setToolTip("Applied in order. Unchecked: keep the workflow's own LoRA nodes.\n"
                        "Checked and empty: remove all LoRAs.")
        self._names: List[str] = []
        self._rows: List[QWidget] = []
        outer = QVBoxLayout(self)
        self._box = QVBoxLayout()
        self._box.setSpacing(4)
        outer.addLayout(self._box)
        self._empty = QLabel("No LoRAs")
        self._empty.setEnabled(False)
        self._box.addWidget(self._empty)
        add = QPushButton("Add LoRA")
        add.clicked.connect(lambda: self.add_row(self._names[0] if self._names else "", 1.0))
        outer.addWidget(add, alignment=Qt.AlignmentFlag.AlignLeft)

    def set_names(self, names: List[str]) -> None:
        self._names = list(names)
        for row in self._rows:
            combo: QComboBox = row.combo
            self._fill(combo, combo.currentData())

    def _fill(self, combo: QComboBox, current: Optional[str]) -> None:
        combo.blockSignals(True)
        combo.clear()
        for n in self._names:
            combo.addItem(n, n)
        if current:
            found = find_installed(current, self._names) if self._names else None
            idx = combo.findData(found) if found else -1
            if idx < 0:
                combo.addItem(f"{current} (not found)", current)
                idx = combo.count() - 1
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def add_row(self, name: str, strength: float) -> None:
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        row.combo = QComboBox()
        row.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row.combo.setMinimumContentsLength(12)
        row.combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._fill(row.combo, name)
        row.strength = QDoubleSpinBox()
        row.strength.setRange(-5.0, 5.0)
        row.strength.setSingleStep(0.05)
        row.strength.setDecimals(2)
        row.strength.setValue(strength)
        lay.addWidget(row.combo, 1)
        lay.addWidget(row.strength)
        for text, tip, fn in (("▲", "Move up", lambda: self._move(row, -1)),
                              ("▼", "Move down", lambda: self._move(row, 1)),
                              ("✕", "Remove", lambda: self._remove(row))):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(fn)
            lay.addWidget(b)
        self._rows.append(row)
        self._box.addWidget(row)
        self._empty.setVisible(False)

    def _move(self, row: QWidget, delta: int) -> None:
        i = self._rows.index(row)
        j = i + delta
        if 0 <= j < len(self._rows):
            self._rows[i], self._rows[j] = self._rows[j], self._rows[i]
            self._box.removeWidget(row)
            self._box.insertWidget(j + 1, row)  # +1: the "No LoRAs" label is item 0

    def _remove(self, row: QWidget) -> None:
        self._rows.remove(row)
        self._box.removeWidget(row)
        row.deleteLater()
        self._empty.setVisible(not self._rows)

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


# ====================================================================== window
class MainWindow(QMainWindow):
    def __init__(self, config: Optional[str], comfy_dir: str, verbose: bool,
                 fast_disk: bool = False) -> None:
        super().__init__()
        self.setWindowTitle("Anima Generator")
        self.setAcceptDrops(True)
        self.qs = QSettings(APP_NAME, APP_NAME)
        self.config_error: Optional[str] = None
        try:
            self.base = load_settings(config)
        except (FileNotFoundError, ValueError) as e:
            self.base, self.config_error = Settings(), str(e)
        self.out_dir = Path(self.qs.value("out_dir", str(PROJECT_DIR / "output")))
        self.ready = False
        self.busy = False
        self.queued = 0
        self.last_seed: Optional[int] = None
        self.items: dict = {}  # path -> QListWidgetItem
        self.loaders: List[ThumbLoader] = []

        self._build_ui()
        self._build_menu()
        self._load_form_defaults()
        self._restore()
        self._scan_history()

        self.worker = Worker(comfy_dir, verbose, fast_disk)
        w = self.worker
        w.ready.connect(self._on_ready)
        w.start_failed.connect(self._on_start_failed)
        w.state.connect(self._on_state)
        w.status.connect(self.status.setText)
        w.progress.connect(self._on_progress)
        w.image_ready.connect(self._on_image)
        w.warning.connect(lambda m: self.statusBar().showMessage(m, 10000))
        w.error.connect(self._on_error)
        w.job_finished.connect(lambda m: (self.status.setText(m), self.statusBar().showMessage(m, 5000)))
        w.start()
        if self.config_error:
            QTimer.singleShot(0, lambda: QMessageBox.warning(
                self, "Config file", f"{self.config_error}\n\nUsing the workflow's settings."))

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        form_widget = QWidget()
        left = QVBoxLayout(form_widget)

        left.addWidget(QLabel("Prompt"))
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("1girl, silver hair, night city, rain")
        self.prompt.setMinimumHeight(90)
        left.addWidget(self.prompt, 2)
        left.addWidget(QLabel("Negative prompt"))
        self.negative = QPlainTextEdit()
        self.negative.setPlaceholderText("Empty: the config's negative template (else the workflow's)")
        self.negative.setMinimumHeight(50)
        left.addWidget(self.negative, 1)
        self.use_template = QCheckBox("Apply prompt templates")
        tips = []
        if self.base.pos_template:
            tips.append(f"Appended to the prompt:\n{self.base.pos_template}")
        if self.base.neg_template:
            tips.append(f"Negative when the box is empty:\n{self.base.neg_template}")
        self.use_template.setToolTip("\n\n".join(tips) or "The config file has no templates.")
        left.addWidget(self.use_template)

        models = QGroupBox("Model")
        mf = QFormLayout(models)
        self.model = self._combo()
        self.vae = self._combo()
        mf.addRow("Diffusion model", self.model)
        mf.addRow("VAE", self.vae)
        left.addWidget(models)

        self.loras = LoraChain()
        left.addWidget(self.loras)

        gen = QGroupBox("Generation")
        gf = QFormLayout(gen)
        seed_row = QHBoxLayout()
        self.seed = QLineEdit()
        self.seed.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{0,10}")))
        self.seed.setPlaceholderText("seed")
        self.random_seed = QCheckBox("Random")
        self.random_seed.toggled.connect(lambda on: self.seed.setReadOnly(on))
        seed_row.addWidget(self.seed, 1)
        seed_row.addWidget(self.random_seed)
        gf.addRow("Seed", seed_row)
        self.count = self._spin(1, 100, 1)
        self.count.setToolTip("Images to generate, with consecutive seeds")
        gf.addRow("Count", self.count)
        size_row = QHBoxLayout()
        self.width_ = self._spin(64, 4096, 16)
        self.height_ = self._spin(64, 4096, 16)
        swap = QToolButton()
        swap.setText("⇄")
        swap.setToolTip("Swap width and height")
        swap.clicked.connect(lambda: self._swap_size())
        size_row.addWidget(self.width_)
        size_row.addWidget(QLabel("×"))
        size_row.addWidget(self.height_)
        size_row.addWidget(swap)
        gf.addRow("Size", size_row)
        self.steps = self._spin(1, 200, 1)
        gf.addRow("Steps", self.steps)
        self.cfg = self._dspin(0.0, 30.0, 0.5, 1)
        gf.addRow("CFG", self.cfg)
        self.sampler = self._combo()
        self.scheduler = self._combo()
        gf.addRow("Sampler", self.sampler)
        gf.addRow("Scheduler", self.scheduler)
        left.addWidget(gen)

        up = QGroupBox("Upscale / refine")
        uf = QFormLayout(up)
        self.upscale = QCheckBox("Upscale each new image")
        self.upscale.setToolTip("After generating, run the img2img workflow on each result too (both are saved)")
        uf.addRow(self.upscale)
        self.upscale_by = self._dspin(1.0, 4.0, 0.05, 2)
        self.upscale_by.setToolTip("Net scale factor. 1 refines at the same size without the upscale model.")
        uf.addRow("Scale", self.upscale_by)
        self.upscale_model = self._combo()
        uf.addRow("Upscale model", self.upscale_model)
        self.denoise = self._dspin(0.0, 1.0, 0.05, 2)
        uf.addRow("Denoise", self.denoise)
        self.ref_steps = self._spin(1, 200, 1)
        uf.addRow("Refine steps", self.ref_steps)
        self.use_image_models = QCheckBox("Refine with the image's model and LoRAs")
        self.use_image_models.setToolTip("When refining an existing image, use the model and LoRAs stored in it "
                                         "instead of the ones above")
        uf.addRow(self.use_image_models)
        left.addWidget(up)
        left.addStretch(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(form_widget)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        controls = QWidget()
        cl = QVBoxLayout(controls)
        cl.setContentsMargins(6, 0, 6, 6)
        buttons = QHBoxLayout()
        self.generate_btn = QPushButton("Generate")
        self.generate_btn.setDefault(True)
        self.generate_btn.setToolTip("Ctrl+Enter. Jobs queue up while one is running.")
        self.generate_btn.clicked.connect(self.generate)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Esc. Stops the running job and clears the queue.")
        self.cancel_btn.clicked.connect(self.cancel)
        buttons.addWidget(self.generate_btn, 2)
        buttons.addWidget(self.cancel_btn, 1)
        cl.addLayout(buttons)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        cl.addWidget(self.progress)
        self.status = QLabel("Starting…")
        self.status.setWordWrap(True)
        cl.addWidget(self.status)

        left_panel = QWidget()
        lp = QVBoxLayout(left_panel)
        lp.setContentsMargins(0, 0, 0, 0)
        lp.addWidget(scroll, 1)
        lp.addWidget(controls)

        # right side: preview / info / history
        self.view = ImageView()
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(lambda pos: self._image_menu(self.view.mapToGlobal(pos)))
        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setPlaceholderText("Generation info of the selected image")
        actions = QHBoxLayout()
        self.refine_btn = QPushButton("Upscale / refine")
        self.refine_btn.setToolTip("Upscale and refine the selected image with the settings under "
                                   "\"Upscale / refine\"")
        self.refine_btn.clicked.connect(self.refine_selected)
        self.load_btn = QPushButton("Load settings")
        self.load_btn.setToolTip("Copy the selected image's prompt, seed, model, LoRAs and size into the form")
        self.load_btn.clicked.connect(self.load_selected_settings)
        folder_btn = QPushButton("Open folder")
        folder_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out_dir))))
        actions.addWidget(self.refine_btn)
        actions.addWidget(self.load_btn)
        actions.addStretch(1)
        actions.addWidget(folder_btn)
        info_panel = QWidget()
        ip = QVBoxLayout(info_panel)
        ip.setContentsMargins(0, 0, 0, 0)
        ip.addLayout(actions)
        ip.addWidget(self.info)

        self.history = QListWidget()
        self.history.setViewMode(QListWidget.ViewMode.IconMode)
        self.history.setFlow(QListWidget.Flow.LeftToRight)
        self.history.setWrapping(False)
        self.history.setMovement(QListWidget.Movement.Static)
        self.history.setIconSize(QSize(THUMB, THUMB))
        self.history.setGridSize(QSize(THUMB + 12, THUMB + 12))
        self.history.setUniformItemSizes(True)
        self.history.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.history.setMinimumHeight(THUMB + 30)
        self.history.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history.customContextMenuRequested.connect(
            lambda pos: self._image_menu(self.history.viewport().mapToGlobal(pos)))
        self.history.currentItemChanged.connect(self._on_select)

        self.right = QSplitter(Qt.Orientation.Vertical)
        self.right.addWidget(self.view)
        self.right.addWidget(info_panel)
        self.right.addWidget(self.history)
        self.right.setStretchFactor(0, 5)
        self.right.setStretchFactor(1, 1)
        self.right.setStretchFactor(2, 0)
        self.right.setSizes([700, 140, THUMB + 40])

        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.addWidget(left_panel)
        self.split.addWidget(self.right)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([420, 900])
        self.setCentralWidget(self.split)
        self.resize(1360, 900)

        for w in (self.generate_btn, self.model, self.vae, self.sampler, self.scheduler, self.upscale_model,
                  self.loras):
            w.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self._update_image_actions()

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("&File")
        for text, key, fn in (("&Open image…", QKeySequence.StandardKey.Open, self.open_image),
                              ("Open output &folder", None,
                               lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out_dir)))),
                              ("&Change output folder…", None, self.choose_out_dir),
                              (None, None, None),
                              ("&Quit", QKeySequence.StandardKey.Quit, self.close)):
            if text is None:
                m.addSeparator()
                continue
            a = QAction(text, self)
            if key is not None:
                a.setShortcut(key)
            a.triggered.connect(fn)
            m.addAction(a)
        gen = QAction("Generate", self)
        gen.setShortcuts([QKeySequence("Ctrl+Return"), QKeySequence("Ctrl+Enter")])
        gen.triggered.connect(self.generate)
        cancel = QAction("Cancel", self)
        cancel.setShortcut(QKeySequence("Escape"))
        cancel.triggered.connect(self.cancel)
        self.addActions([gen, cancel])

    @staticmethod
    def _combo() -> QComboBox:
        c = QComboBox()
        c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(14)
        return c

    @staticmethod
    def _spin(lo: int, hi: int, step: int) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        return s

    @staticmethod
    def _dspin(lo: float, hi: float, step: float, decimals: int) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(decimals)
        return s

    def _swap_size(self) -> None:
        w, h = self.width_.value(), self.height_.value()
        self.width_.setValue(h)
        self.height_.setValue(w)

    # ------------------------------------------------------------------ form <-> settings
    def _load_form_defaults(self) -> None:
        """Numbers from the config, else the workflows' own values. Combos are filled in
        ``_on_ready``, once ComfyUI has listed the installed files."""
        b = self.base
        wf_vals = _workflow_values(b.workflow or DEFAULT_TXT2IMG_WORKFLOW, b.img2img_workflow
                                   or DEFAULT_IMG2IMG_WORKFLOW)
        pick = lambda v, k, d: v if v is not None else wf_vals.get(k, d)  # noqa: E731
        self.width_.setValue(pick(b.width, "width", 1024))
        self.height_.setValue(pick(b.height, "height", 1024))
        self.steps.setValue(pick(b.steps, "steps", 20))
        self.cfg.setValue(pick(b.cfg, "cfg", 1.0))
        self.upscale_by.setValue(b.upscale_by if b.upscale_by is not None else DEFAULT_UPSCALE)
        self.denoise.setValue(pick(b.denoise, "denoise", 0.4))
        self.ref_steps.setValue(pick(b.ref_steps, "ref_steps", 12))
        self.use_template.setChecked(True)
        self.random_seed.setChecked(True)
        self.use_image_models.setChecked(True)
        self.loras.set_chain(b.loras)

    def _settings(self) -> Settings:
        """The form as Settings. Every field the form shows is set explicitly, so a combo on
        "(workflow's)" really leaves it to the workflow, even if the config sets it."""
        s = self.base
        if not self.use_template.isChecked():
            s = dataclasses.replace(s, pos_template=None, neg_template=None)
        return dataclasses.replace(
            s, diffusion_model=self.model.currentData(), vae=self.vae.currentData(),
            loras=self.loras.chain(), width=self.width_.value(), height=self.height_.value(),
            steps=self.steps.value(), cfg=self.cfg.value(), sampler=self.sampler.currentData(),
            scheduler=self.scheduler.currentData(), upscale_by=self.upscale_by.value(),
            upscale_model=self.upscale_model.currentData(), denoise=self.denoise.value(),
            ref_steps=self.ref_steps.value())

    def _negative(self) -> Optional[str]:
        return self.negative.toPlainText().strip() or None

    def _next_seed(self) -> int:
        if self.random_seed.isChecked() or not self.seed.text():
            seed = random.randint(0, MAX_SEED)
        else:
            seed = min(int(self.seed.text()), MAX_SEED)
        self.seed.setText(str(seed))
        return seed

    @staticmethod
    def _fill_combo(combo: QComboBox, names: List[str], current: Optional[str]) -> None:
        combo.clear()
        combo.addItem(WORKFLOW_DEFAULT, None)
        for n in names:
            combo.addItem(n, n)
        if current:
            found = find_installed(current, names)
            idx = combo.findData(found) if found else -1
            if idx < 0:
                combo.addItem(f"{current} (not found)", current)
                idx = combo.count() - 1
            combo.setCurrentIndex(idx)

    # ------------------------------------------------------------------ actions
    def generate(self) -> None:
        if not self.ready:
            return
        job = GenerateJob(self._settings(), self.prompt.toPlainText().strip(), self._negative(),
                          self._next_seed(), self.count.value(), self.use_template.isChecked(),
                          self.upscale.isChecked(), self.out_dir)
        self.worker.submit(job)

    def refine_selected(self) -> None:
        path = self._selected_path()
        if not self.ready or not path:
            return
        job = RefineJob(Path(path), self._settings(), self.prompt.toPlainText().strip(), self._negative(),
                        self._next_seed(), self.use_template.isChecked(), self.use_image_models.isChecked(),
                        self.out_dir)
        self.worker.submit(job)

    def cancel(self) -> None:
        if self.busy or self.queued:
            self.worker.cancel()
            self.status.setText("Cancelling…")

    def load_selected_settings(self) -> None:
        path = self._selected_path()
        if not path:
            return
        try:
            src = load_source(Path(path))
        except OSError as e:
            QMessageBox.warning(self, "Load settings", str(e))
            return
        if src.positive is None:
            self.statusBar().showMessage(f"{Path(path).name} has no generation info", 5000)
            return
        b = self.base
        prompt, templated = _strip_template(src.positive, b.pos_template)
        self.prompt.setPlainText(prompt)
        neg = src.negative or ""
        self.negative.setPlainText("" if templated and neg == (b.neg_template or "").strip() else neg)
        self.use_template.setChecked(templated or not b.pos_template)
        if src.seed is not None:
            self.random_seed.setChecked(False)
            self.seed.setText(str(src.seed))
        if src.model:
            found = find_installed(src.model[1], [self.model.itemData(i) for i in range(1, self.model.count())])
            if found:
                self.model.setCurrentIndex(self.model.findData(found))
            else:
                self.statusBar().showMessage(f"Model {src.model[1]!r} is not installed", 8000)
        if src.loras is not None:
            self.loras.set_chain(src.loras)
        extra = _base_pass_values(src.image)
        if extra.get("size"):
            self.width_.setValue(extra["size"][0])
            self.height_.setValue(extra["size"][1])
        if extra.get("steps"):
            self.steps.setValue(extra["steps"])
        if extra.get("cfg") is not None:
            self.cfg.setValue(extra["cfg"])
        self.statusBar().showMessage(f"Loaded settings from {Path(path).name}", 5000)

    def open_image(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Open image", str(self.out_dir),
                                                "Images (*.png *.jpg *.jpeg *.webp)")
        self._add_external([Path(f) for f in files])

    def choose_out_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output folder", str(self.out_dir))
        if d:
            self.out_dir = Path(d)
            self.qs.setValue("out_dir", d)
            self.statusBar().showMessage(f"Saving to {d}", 5000)

    # ------------------------------------------------------------------ worker signals
    def _on_ready(self, lists: dict) -> None:
        b = self.base
        self._fill_combo(self.model, lists["models"], b.diffusion_model)
        self._fill_combo(self.vae, lists["vaes"], b.vae)
        self._fill_combo(self.sampler, lists["samplers"], b.sampler)
        self._fill_combo(self.scheduler, lists["schedulers"], b.scheduler)
        self._fill_combo(self.upscale_model, lists["upscalers"], b.upscale_model)
        self.loras.set_names(lists["loras"])
        self.ready = True
        for w in (self.model, self.vae, self.sampler, self.scheduler, self.upscale_model, self.loras):
            w.setEnabled(True)
        self._on_state(False, 0)

    def _on_start_failed(self, msg: str) -> None:
        self.status.setText("ComfyUI failed to start")
        QMessageBox.critical(self, "ComfyUI failed to start", msg)

    def _on_state(self, busy: bool, queued: int) -> None:
        self.busy, self.queued = busy, queued
        self.generate_btn.setEnabled(self.ready)
        self.generate_btn.setText(f"Generate ({queued} queued)" if queued else "Generate")
        self.cancel_btn.setEnabled(busy or queued > 0)
        self._update_image_actions()

    def _on_progress(self, value: int, maximum: int) -> None:
        self.progress.setRange(0, maximum)
        self.progress.setValue(value)

    def _on_image(self, path: str, image: QImage) -> None:
        thumb = image.scaled(THUMB, THUMB, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
        item = self._add_item(Path(path), front=True)
        item.setIcon(QIcon(QPixmap.fromImage(thumb)))
        self.history.setCurrentItem(item)
        self.history.scrollToItem(item)

    def _on_error(self, message: str, details: str) -> None:
        box = QMessageBox(QMessageBox.Icon.Warning, "Generation failed", message, parent=self)
        if details and details != message:
            box.setDetailedText(details)
        box.exec()

    # ------------------------------------------------------------------ history
    def _scan_history(self) -> None:
        if not self.out_dir.is_dir():
            return
        files = sorted((p for p in self.out_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
                       key=lambda p: p.stat().st_mtime, reverse=True)[:HISTORY_LIMIT]
        for p in files:
            self._add_item(p)
        self._load_thumbs(files)
        if files:
            self.history.setCurrentRow(0)

    def _load_thumbs(self, paths: List[Path]) -> None:
        if not paths:
            return
        loader = ThumbLoader(paths)
        loader.loaded.connect(self._on_thumb)
        loader.finished.connect(lambda: self.loaders.remove(loader))
        self.loaders.append(loader)
        loader.start()

    def _on_thumb(self, path: str, image: QImage) -> None:
        item = self.items.get(path)
        if item is not None and not image.isNull():
            item.setIcon(QIcon(QPixmap.fromImage(image)))

    def _add_item(self, path: Path, front: bool = False) -> QListWidgetItem:
        key = str(path)
        if key in self.items:
            item = self.items[key]
            self.history.takeItem(self.history.row(item))
        else:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(path.name)
            item.setSizeHint(QSize(THUMB + 8, THUMB + 8))
            self.items[key] = item
        if front:
            self.history.insertItem(0, item)
        else:
            self.history.addItem(item)
        while self.history.count() > HISTORY_LIMIT:
            old = self.history.takeItem(self.history.count() - 1)
            self.items.pop(old.data(Qt.ItemDataRole.UserRole), None)
        return item

    def _add_external(self, paths: List[Path]) -> None:
        paths = [p for p in paths if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
        for p in reversed(paths):
            self._add_item(p, front=True)
        self._load_thumbs(paths)
        if paths:
            self.history.setCurrentItem(self.items[str(paths[0])])

    def _selected_path(self) -> Optional[str]:
        item = self.history.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _on_select(self, item: Optional[QListWidgetItem], _prev=None) -> None:
        self._update_image_actions()
        if item is None:
            self.view.clear_image()
            self.info.clear()
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            self.view.clear_image(f"Can't read {Path(path).name}")
            self.info.clear()
            return
        self.view.set_image(image, path)
        params = image.text("parameters")
        self.info.setPlainText(f"{Path(path).name}  ({image.width()}×{image.height()})\n\n{params}".rstrip())
        item.setToolTip(f"{Path(path).name}\n{params.splitlines()[0][:200] if params else ''}")

    def _update_image_actions(self) -> None:
        has = self.history.currentItem() is not None
        self.refine_btn.setEnabled(has and self.ready)
        self.load_btn.setEnabled(has)

    def _image_menu(self, global_pos) -> None:
        path = self._selected_path()
        if not path:
            return
        m = QMenu(self)
        m.addAction("Upscale / refine", self.refine_selected).setEnabled(self.ready)
        m.addAction("Load settings", self.load_selected_settings)
        m.addSeparator()
        m.addAction("Copy prompt", lambda: self._copy_info(path, "positive"))
        m.addAction("Copy seed", lambda: self._copy_info(path, "seed"))
        m.addAction("Copy path", lambda: QGuiApplication.clipboard().setText(path))
        m.addSeparator()
        m.addAction("Open", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
        m.addAction("Open containing folder",
                    lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent))))
        m.exec(global_pos)

    def _copy_info(self, path: str, key: str) -> None:
        try:
            value = getattr(load_source(Path(path)), key)
        except OSError:
            value = None
        if value is None:
            self.statusBar().showMessage(f"No {key} stored in {Path(path).name}", 5000)
        else:
            QGuiApplication.clipboard().setText(str(value))

    # ------------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, event) -> None:
        if any(u.isLocalFile() and u.toLocalFile().lower().endswith(IMAGE_SUFFIXES)
               for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self._add_external([Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()])

    # ------------------------------------------------------------------ persistence
    def _restore(self) -> None:
        q = self.qs
        if q.value("geometry"):
            self.restoreGeometry(q.value("geometry"))
        if q.value("split"):
            self.split.restoreState(q.value("split"))
        if q.value("right"):
            self.right.restoreState(q.value("right"))
        self.prompt.setPlainText(q.value("prompt", "") or "")
        self.negative.setPlainText(q.value("negative", "") or "")
        self.use_template.setChecked(q.value("use_template", True, type=bool))
        self.random_seed.setChecked(q.value("random_seed", True, type=bool))
        self.seed.setText(q.value("seed", "") or "")

    def closeEvent(self, event) -> None:
        q = self.qs
        q.setValue("geometry", self.saveGeometry())
        q.setValue("split", self.split.saveState())
        q.setValue("right", self.right.saveState())
        q.setValue("prompt", self.prompt.toPlainText())
        q.setValue("negative", self.negative.toPlainText())
        q.setValue("use_template", self.use_template.isChecked())
        q.setValue("random_seed", self.random_seed.isChecked())
        q.setValue("seed", self.seed.text())
        q.sync()
        self.status.setText("Shutting down…")
        for loader in self.loaders:
            loader.requestInterruption()
        self.worker.stop()
        # Shutdown frees the models on the worker thread before the process exits (see
        # Engine.shutdown); wait for it so atexit has nothing left to do.
        self.worker.wait()
        for loader in list(self.loaders):
            loader.wait()
        event.accept()


# ====================================================================== helpers
def _workflow_values(txt2img: str, img2img: str) -> dict:
    """Defaults for the number fields from the workflows themselves."""
    out: dict = {}
    for path, role in ((txt2img, "base"), (img2img, "refine")):
        try:
            wf = load_workflow(path)
        except (OSError, ValueError):
            continue
        for nid, node in wf.items():
            ct, inp = node.get("class_type", ""), node.get("inputs", {})
            lit = lambda k: inp.get(k) if not isinstance(inp.get(k), list) else None  # noqa: E731
            if ct.startswith("Empty") and "Latent" in ct and role == "base":
                out.setdefault("width", lit("width"))
                out.setdefault("height", lit("height"))
            elif is_sampler(ct) and sampler_role(wf, nid) == role:
                if role == "base":
                    out.setdefault("steps", lit("steps"))
                    out.setdefault("cfg", lit("cfg"))
                else:
                    out.setdefault("ref_steps", lit("steps"))
                    out.setdefault("denoise", lit("denoise"))
    return {k: v for k, v in out.items() if v is not None}


def _strip_template(prompt: str, template: Optional[str]) -> Tuple[str, bool]:
    """Undo ``apply_template``: (prompt without the template, whether it was there)."""
    t = (template or "").strip()
    if t and prompt.endswith(t):
        return prompt[:-len(t)].rstrip().rstrip(",").rstrip(), True
    return prompt, False


def _base_pass_values(img) -> dict:
    """Size, steps and CFG of a txt2img image, from its A1111 text. Empty for img2img
    results (they carry ``Denoising strength``), whose values describe the refine pass."""
    import re
    text = (getattr(img, "info", {}) or {}).get("parameters")
    if not isinstance(text, str) or "Denoising strength:" in text:
        return {}
    line = text.strip().split("\n")[-1]
    out: dict = {}
    if m := re.search(r"(?:^|, )Size: (\d+)x(\d+)", line):
        out["size"] = (int(m.group(1)), int(m.group(2)))
    if m := re.search(r"(?:^|, )Steps: (\d+)", line):
        out["steps"] = int(m.group(1))
    if m := re.search(r"(?:^|, )CFG scale: ([\d.]+)", line):
        out["cfg"] = float(m.group(1))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Anima Generator GUI")
    ap.add_argument("-c", "--config", default=None,
                    help="config file (default: $ANIMA_CONFIG, ./config.ini, ~/.config/anima-generator/config.ini)")
    ap.add_argument("--comfy-dir", default=DEFAULT_COMFY_DIR)
    ap.add_argument("--fast-disk", action="store_true",
                    help="keep model weights backed by the model files instead of copying them "
                         "into RAM: much less RAM, may be slower on slow disks")
    ap.add_argument("-v", "--verbose", action="store_true")
    a, qt_args = ap.parse_known_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    QGuiApplication.setDesktopFileName(APP_NAME)
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName("Anima Generator")
    win = MainWindow(a.config, a.comfy_dir, a.verbose, a.fast_disk)
    win.show()
    return app.exec()
