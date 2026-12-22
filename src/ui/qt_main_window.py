"""
ui/qt_main_window.py
─────────────────────
PySide6 main window for tode. A thin controller over the headless core:

    QMainWindow ── AnnotationCanvas
        │
        ├── LoadWorker   → AnnotationManager (video / image / folder)
        ├── ModelPanel   → AnnotationOptions (model, prompts, thresholds, outputs)
        ├── DetectWorker → AutoAnnotator (options) → boxes and / or polygons
        └── dialogs: settings · classes · export · health · logs

Every UI action maps onto an AnnotationManager call; the manager owns all state.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.annotation_options import AnnotationOptions
from core.audit_log import get_audit_log
from core.settings import Settings
from core.time_tracker import AnnotationTimer
from models.annotation_model import BoundingBox, ImageClassification, PolygonAnnotation
from ui.model_panel import ModelPanel
from ui.qt_canvas import DRAW, POLYGON, VIEW, AnnotationCanvas
from ui.qt_workers import DetectWorker, LoadWorker
from utils.config import APP_VERSION, OUTPUT_DIR
from utils.logger import get_logger

log = get_logger("ui.qt_main_window")

_VIDEO_EXTS = "*.mp4 *.avi *.mov *.mkv *.webm *.flv *.wmv"
_IMAGE_EXTS = "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"


def _has_ext(path: str, patterns: str) -> bool:
    return "*" + os.path.splitext(path)[1].lower() in patterns.split()


class TodeMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"tode {APP_VERSION} — image & video annotation")
        self.resize(1360, 880)
        self.setAcceptDrops(True)

        self.settings = Settings()
        self.manager = None
        self.current_index = 0
        self._indices: list[int] = []
        self._classes_before_load: dict[str, int] = {}
        self._busy = False
        self._worker = None
        self.timer = AnnotationTimer()
        self.audit = get_audit_log()
        self.audit.record("app_start", version=APP_VERSION,
                          model=self.settings.get("checkpoint"))

        self._build_ui()
        self._build_shortcuts()

        # 1 Hz clock: accrue active annotation time and refresh the readout.
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start()

        log.info("Qt main window ready")

    # ── construction ──────────────────────────────────────────────────────────
    def _build_ui(self):
        self.canvas = AnnotationCanvas()
        self.canvas.boxDrawn.connect(self._on_box_drawn)
        self.canvas.boxEdited.connect(self._on_box_edited)
        self.canvas.boxSelected.connect(self._on_box_selected)
        self.canvas.polygonDrawn.connect(self._on_polygon_drawn)
        self.canvas.polygonEdited.connect(self._on_polygon_edited)
        self.canvas.polygonSelected.connect(self._on_polygon_selected)
        self.canvas.openRequested.connect(self._open_source)

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)

        # left: canvas + frame nav
        left = QVBoxLayout()
        left.addWidget(self.canvas, 1)
        nav = QHBoxLayout()
        self.prev_btn = QPushButton("◀ Prev")
        self.next_btn = QPushButton("Next ▶")
        self.prev_btn.clicked.connect(lambda: self._nav(-1))
        self.next_btn.clicked.connect(lambda: self._nav(+1))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.valueChanged.connect(self._on_slider)
        self.counter = QLabel("Frame 0 / 0")
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.frame_slider, 1)
        nav.addWidget(self.next_btn)
        nav.addWidget(self.counter)
        left.addLayout(nav)
        root.addLayout(left, 1)

        # right: control panel
        root.addWidget(self._build_panel())

        self.setCentralWidget(central)
        self._build_toolbar()

        self.status = self.statusBar()
        self.time_label = QLabel("⏱ 0:00")
        self.time_label.setToolTip("Active annotation time (auto-pauses when idle) · time on current frame")
        self.status.addPermanentWidget(self.time_label)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.hide()
        self.status.addPermanentWidget(self.progress)
        self._set_status("No source loaded — open a video, image, or folder.")

    def _build_panel(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)

        v.addWidget(QLabel("<b>Mode</b>"))
        mode_row = QHBoxLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["View (V)", "Draw box (W)", "Polygon"])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_change)
        mode_row.addWidget(self.mode_combo)
        v.addLayout(mode_row)

        self.model_panel = ModelPanel(self.settings, self._manual_classes)
        v.addWidget(self.model_panel)

        self.detect_btn = QPushButton("⚡ Detect Frame")
        self.detect_btn.setObjectName("primary")
        self.detect_all_btn = QPushButton("🔁 Detect All Frames")
        self.detect_btn.clicked.connect(self._run_detect)
        self.detect_all_btn.clicked.connect(self._run_detect_all)
        v.addWidget(self.detect_btn)
        v.addWidget(self.detect_all_btn)

        self.track_check = QCheckBox("Track across frames (ByteTrack + Kalman)")
        self.track_check.setChecked(bool(self.settings.get("track_by_default")))
        self.track_check.setToolTip(
            "Detect All only: link detections across frames with ByteTrack for "
            "temporally-consistent, smoother annotations."
        )
        v.addWidget(self.track_check)

        v.addWidget(QLabel("<b>Class for new annotation</b>"))
        self.class_edit = QLineEdit("object")
        v.addWidget(self.class_edit)

        v.addWidget(QLabel("<b>Annotations</b>"))
        self.box_list = QListWidget()
        self.box_list.setMinimumHeight(130)
        self.box_list.currentRowChanged.connect(self._on_list_row)
        v.addWidget(self.box_list, 1)

        del_row = QHBoxLayout()
        self.del_btn = QPushButton("🗑 Delete")
        self.del_btn.setObjectName("danger")
        self.clear_btn = QPushButton("Clear frame")
        self.del_btn.clicked.connect(self._delete_selected)
        self.clear_btn.clicked.connect(self._clear_frame)
        del_row.addWidget(self.del_btn)
        del_row.addWidget(self.clear_btn)
        v.addLayout(del_row)

        self.classify_btn = QPushButton("🏷 Classify frame")
        self.classify_btn.clicked.connect(self._classify_frame)
        v.addWidget(self.classify_btn)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(350)
        return scroll

    def _build_toolbar(self):
        tb = self.addToolBar("Main")
        tb.setMovable(False)

        def act(text, slot, shortcut=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            tb.addAction(a)
            return a

        act("📂 Open", self._open_source, "Ctrl+O")
        act("🎬 Video", self._open_video)
        act("🖼 Image", self._open_image)
        act("📁 Folder", self._open_folder)
        tb.addSeparator()
        act("💾 Save", self._save, "Ctrl+S")
        act("📤 Export", self._export, "Ctrl+E")
        tb.addSeparator()
        act("🏷 Classes", self._open_classes)
        act("📊 Health", self._open_health)
        act("⚙ Settings", self._open_settings, "Ctrl+,")
        act("📋 Logs", self._show_logs)

    def _build_shortcuts(self):
        specs = {
            "A": lambda: self._nav(-1), "Left": lambda: self._nav(-1),
            "D": lambda: self._nav(+1), "Right": lambda: self._nav(+1),
            "Home": lambda: self._nav("first"), "End": lambda: self._nav("last"),
            "W": lambda: self.mode_combo.setCurrentIndex(1),
            "V": lambda: self.mode_combo.setCurrentIndex(0),
            "Y": self._run_detect,
            "Delete": self._clear_frame,
        }
        for key, fn in specs.items():
            a = QAction(self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(fn)
            self.addAction(a)

    # ── source opening ──────────────────────────────────────────────────────
    def _open_source(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video or image", "",
            f"Media ({_VIDEO_EXTS} {_IMAGE_EXTS})",
        )
        if path:
            self._open_path(path)

    def _open_path(self, path: str):
        """Open a video, an image, or a folder of images."""
        if os.path.isdir(path):
            self._start_load("image_folder", path)
        elif _has_ext(path, _VIDEO_EXTS):
            self._open_video(path)
        elif _has_ext(path, _IMAGE_EXTS):
            self._start_load("image", path)
        else:
            self._set_status(f"Unsupported file type: {os.path.basename(path)}")

    def dragEnterEvent(self, event):
        if not self._busy and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = next((u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()), "")
        if path:
            event.acceptProposedAction()
            # Return first: opening a video shows a dialog, which would hold up
            # the application the file was dragged from.
            QTimer.singleShot(0, lambda: self._open_path(path))

    def _open_video(self, path: str | None = None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open video", "", f"Video ({_VIDEO_EXTS})")
        if not path:
            return
        step, ok = QInputDialog.getInt(self, "Frame step", "Load every N-th frame:", 1, 1, 30)
        if not ok:
            step = 1
        self._start_load("video", path, step)

    def _open_image(self, path: str | None = None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open image", "", f"Image ({_IMAGE_EXTS})")
        if path:
            self._start_load("image", path)

    def _open_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Open image folder")
        if path:
            self._start_load("image_folder", path)

    def _start_load(self, source_type: str, path: str, step: int = 1):
        if self._busy:
            return
        self._set_busy(True, f"Loading {os.path.basename(path)}…")
        self._worker = LoadWorker(source_type, path, step)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_loaded)
        self._worker.error.connect(self._on_worker_error)
        self._worker.start()

    def _on_loaded(self, manager):
        # The user's class list carries over; ids saved with the project win.
        for name in self._manual_classes():
            manager.class_id_for(name)
        self.manager = manager
        self.model_panel.refresh_classes()
        self._indices = manager.all_frame_indices()
        self.current_index = 0
        self._set_busy(False)
        # Fresh timer for this project; carry over prior time if it exists.
        self.timer = AnnotationTimer()
        self.timer.load(self._timing_path())
        self.timer.start()
        # Route audit entries into this project's own audit.jsonl too.
        base = getattr(getattr(manager, "l_store", None), "base_dir", None)
        self.audit.set_project_sink(os.path.join(base, "audit.jsonl") if base else None)
        self.audit.record(
            "source_loaded",
            target=getattr(getattr(manager, "l_store", None), "video_name", "?"),
            frames=len(self._indices),
        )
        self.frame_slider.setMaximum(max(0, len(self._indices) - 1))
        self._show_frame(0)
        self._set_status(f"Loaded {len(self._indices)} frame(s).")

    def _timing_path(self) -> str:
        base = getattr(getattr(self.manager, "l_store", None), "base_dir", ".")
        return os.path.join(base, "timing.json")

    # ── frame display ─────────────────────────────────────────────────────────
    def _show_frame(self, pos: int):
        if not self.manager or not self._indices:
            return
        pos = max(0, min(pos, len(self._indices) - 1))
        self.current_index = pos
        idx = self._indices[pos]
        self.timer.set_frame(idx)
        ann = self.manager.get_annotation(idx)
        frame = self.manager._read_frame_reliable(ann, idx) if ann else None
        self.canvas.set_image_bgr(frame)
        self.canvas.set_boxes(ann.boxes if ann else [], selected=-1)
        self.canvas.set_polygons(ann.polygons if ann else [], selected=-1)
        self.counter.setText(f"Frame {pos + 1} / {len(self._indices)}")
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(pos)
        self.frame_slider.blockSignals(False)
        self._refresh_box_list()

    def _refresh_box_list(self, selected: int = -1):
        """List the frame's boxes, then its polygons; *selected* is a row."""
        self.box_list.blockSignals(True)
        self.box_list.clear()
        ann = self._current_ann()
        if ann:
            for i, b in enumerate(ann.boxes):
                src = "AUTO" if b.confidence < 1.0 else "MAN "
                self.box_list.addItem(f"[{i:02d}] {src} {b.class_name}")
            for i, p in enumerate(ann.polygons):
                src = "AUTO" if p.confidence < 1.0 else "MAN "
                self.box_list.addItem(
                    f"[{i:02d}] {src} {p.class_name} · polygon, {len(p.points)} pts"
                )
        self._select_row(selected)
        self.box_list.blockSignals(False)

    def _select_row(self, row: int):
        self.box_list.blockSignals(True)
        self.box_list.setCurrentRow(row)
        if row < 0:
            self.box_list.clearSelection()
        self.box_list.blockSignals(False)

    def _current_ann(self):
        if not self.manager or not self._indices:
            return None
        return self.manager.get_annotation(self._indices[self.current_index])

    def _nav(self, where):
        if not self._indices:
            return
        if where == "first":
            self._show_frame(0)
        elif where == "last":
            self._show_frame(len(self._indices) - 1)
        else:
            self._show_frame(self.current_index + int(where))

    def _on_slider(self, value):
        self._show_frame(value)

    # ── mode ──────────────────────────────────────────────────────────────────
    def _on_mode_change(self, index: int):
        self.canvas.set_mode({0: VIEW, 1: DRAW, 2: POLYGON}.get(index, VIEW))

    # ── classes ───────────────────────────────────────────────────────────────
    @property
    def _class_ids(self) -> dict[str, int]:
        """Class name → id: the project's list, or a provisional one before loading."""
        return self.manager.class_ids if self.manager else self._classes_before_load

    def _manual_classes(self) -> list[str]:
        return self.manager.manual_classes() if self.manager else list(self._classes_before_load)

    def _new_annotation_class(self) -> tuple[int, str]:
        """Id and name of the class typed for new annotations."""
        name = self.class_edit.text().strip() or "object"
        cid = self.manager.class_id_for(name)
        # Reuse the project's spelling, so one id never carries two names.
        name = next(known for known, known_id in self._class_ids.items() if known_id == cid)
        self.model_panel.refresh_classes()
        return cid, name

    # ── box / polygon operations (mapped to AnnotationManager) ─────────────────
    def _on_box_drawn(self, cx, cy, w, h):
        ann = self._current_ann()
        if not ann:
            return
        self.timer.touch()
        cid, name = self._new_annotation_class()
        self.manager.add_box(ann.frame_index, BoundingBox(cid, name, cx, cy, w, h, 1.0))
        self.audit.record("box_added", target=f"frame:{ann.frame_index}", cls=name)
        self.canvas.set_boxes(ann.boxes, selected=len(ann.boxes) - 1)
        self._refresh_box_list(selected=len(ann.boxes) - 1)

    def _on_box_edited(self, index, cx, cy, w, h):
        # The canvas mutated the BoundingBox object in place; just refresh views.
        self.timer.touch()
        ann = self._current_ann()
        if ann:
            self.audit.record("box_edited", target=f"frame:{ann.frame_index}", index=index)
        self._refresh_box_list(selected=index)

    def _on_box_selected(self, index):
        self._select_row(index)

    def _on_polygon_drawn(self, points):
        ann = self._current_ann()
        if not ann:
            return
        self.timer.touch()
        cid, name = self._new_annotation_class()
        self.manager.add_polygon(ann.frame_index, PolygonAnnotation(cid, name, points, 1.0))
        self.audit.record(
            "polygon_added", target=f"frame:{ann.frame_index}", cls=name, points=len(points)
        )
        self.canvas.set_polygons(ann.polygons, selected=len(ann.polygons) - 1)
        self._refresh_box_list(selected=len(ann.boxes) + len(ann.polygons) - 1)

    def _on_polygon_edited(self, index):
        # Like a box, the polygon was changed in place.
        self.timer.touch()
        ann = self._current_ann()
        if ann:
            self.audit.record("polygon_edited", target=f"frame:{ann.frame_index}", index=index)
            self._refresh_box_list(selected=len(ann.boxes) + index)

    def _on_polygon_selected(self, index):
        ann = self._current_ann()
        if ann:
            self._select_row(len(ann.boxes) + index)

    def _on_list_row(self, row):
        ann = self._current_ann()
        n_boxes = len(ann.boxes) if ann else 0
        if row >= n_boxes:
            self.canvas.set_selected_polygon(row - n_boxes)
        else:
            self.canvas.set_selected(row)

    def _delete_selected(self):
        ann = self._current_ann()
        row = self.box_list.currentRow()
        if not ann or not 0 <= row < len(ann.boxes) + len(ann.polygons):
            return
        self.timer.touch()
        target = f"frame:{ann.frame_index}"
        if row < len(ann.boxes):
            self.manager.remove_box(ann.frame_index, row)
            self.audit.record("box_deleted", target=target, index=row)
        else:
            index = row - len(ann.boxes)
            self.manager.remove_polygon(ann.frame_index, index)
            self.audit.record("polygon_deleted", target=target, index=index)
        self._refresh_annotations()

    def _clear_frame(self):
        ann = self._current_ann()
        if ann:
            self.manager.clear_frame(ann.frame_index)
            self.audit.record("frame_cleared", target=f"frame:{ann.frame_index}")
            self._refresh_annotations()

    def _refresh_annotations(self):
        """Redraw the frame's annotations with nothing selected."""
        ann = self._current_ann()
        self.canvas.set_boxes(ann.boxes if ann else [])
        self.canvas.set_polygons(ann.polygons if ann else [])
        self._refresh_box_list()

    def _classify_frame(self):
        ann = self._current_ann()
        if not ann:
            return
        self.timer.touch()
        cid, name = self._new_annotation_class()
        self.manager.set_classification(ann.frame_index, ImageClassification(cid, name, 1.0))
        self.audit.record("frame_classified", target=f"frame:{ann.frame_index}", cls=name)
        self._set_status(f"Frame classified as '{name}'.")

    # ── auto-annotation ───────────────────────────────────────────────────────
    def _run_detect(self):
        ann = self._current_ann()
        if ann and (options := self._checked_options()):
            self._start_detect(ann.frame_index, options, self._on_detect_one)

    def _run_detect_all(self):
        if self.manager and (options := self._checked_options()):
            self._start_detect(None, options, self._on_detect_all)

    def _checked_options(self) -> AnnotationOptions | None:
        """Options for a new run, or None (after telling the user why) if it can't start."""
        if self._busy:
            return None
        options = self.model_panel.options()
        problem = options.problem()
        if problem:
            QMessageBox.information(self, "Auto-annotation", problem)
            return None
        return options

    def _start_detect(self, index: int | None, options: AnnotationOptions, on_done):
        self._set_busy(True, f"Running {options.label}…")
        self._worker = DetectWorker(
            self.manager, index, options,
            track=index is None and self.track_check.isChecked(),
        )
        self._worker.status.connect(self._set_status)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(on_done)
        self._worker.error.connect(self._on_worker_error)
        self._worker.start()

    def _on_detect_one(self, idx):
        self._set_busy(False)
        self._show_frame(self.current_index)
        ann = self.manager.get_annotation(idx)
        options = self._worker.options
        self.audit.record(
            "detect_frame", target=f"frame:{idx}", boxes=len(ann.boxes),
            polygons=len(ann.polygons), model=options.model_id,
        )
        self._set_status(
            f"{options.label}: {len(ann.boxes)} box(es), {len(ann.polygons)} polygon(s)."
        )

    def _on_detect_all(self, count):
        self._set_busy(False)
        self._show_frame(self.current_index)
        options = self._worker.options
        self.audit.record(
            "detect_all", annotated=count, total=self.manager.total_count,
            model=options.model_id, track=self._worker.track,
        )
        self._set_status(
            f"{options.label} complete — {count}/{self.manager.total_count} annotated."
        )

    # ── save / export ─────────────────────────────────────────────────────────
    def _save(self):
        if not self.manager:
            return
        self.manager.save_annotations()
        try:
            self.timer.save(self._timing_path())
        except OSError as exc:            # noqa: BLE001 - saving time is best-effort
            log.warning(f"Could not save timing: {exc}")
        self.audit.record(
            "annotations_saved",
            annotated=self.manager.annotated_count,
            active_seconds=round(self.timer.active_seconds, 1),
        )
        mins = self.timer.active_seconds / 60
        self._set_status(f"Annotations saved · {mins:.1f} min active annotation time.")

    def _export(self):
        if not self.manager:
            return
        from ui.dialogs.export_dialog import ExportDialog, default_export_dir
        boxes = sum(len(a.boxes) for a in self.manager._annotations.values())
        polygons = sum(len(a.polygons) for a in self.manager._annotations.values())
        n_below = sum(1 for a in self.manager._annotations.values()
                      for b in a.boxes if b.confidence < 0.5)
        n_empty = sum(1 for a in self.manager._annotations.values()
                      if not (a.boxes or a.polygons))
        default_dir = default_export_dir(os.path.join(OUTPUT_DIR, "exports"))
        dlg = ExportDialog(
            self, default_dir, self.manager.total_count, boxes, polygons, n_below, n_empty,
        )
        if not dlg.exec() or not dlg.options:
            return
        opts = dlg.options
        try:
            self.manager.save_annotations()           # disk exporters read saved labels
            count = self._run_export(opts)
            self.audit.record("dataset_exported", target=opts["out_dir"],
                              fmt=opts["format"], annotations=count, split=opts["split"])
            message = (
                f"Exported {count} annotation(s) as {opts['format'].upper()} to:\n{opts['out_dir']}"
            )
            if polygons and opts["format"] in ("pascal_voc", "csv"):
                message += (
                    f"\n\nThis format stores boxes only, so {polygons} polygon(s) were left "
                    "out. Use COCO or YOLO to export them."
                )
            QMessageBox.information(self, "Export complete", message)
        except Exception as exc:          # noqa: BLE001
            self.audit.record("export_failed", target=opts["out_dir"],
                              fmt=opts["format"], error=str(exc))
            QMessageBox.critical(self, "Export failed", str(exc))

    def _run_export(self, opts: dict) -> int:
        from core.exporters.coco import COCOExporter
        from core.exporters.csv_exporter import CSVExporter
        from core.exporters.pascal_voc import PascalVOCExporter
        from core.exporters.yolo import YOLOExporter
        exporters = {"yolo": YOLOExporter, "coco": COCOExporter,
                     "pascal_voc": PascalVOCExporter, "csv": CSVExporter}
        cls = exporters.get(opts["format"], YOLOExporter)
        labels_dir = self.manager.l_store.base_dir
        images_dir = getattr(self.manager.extractor, "output_dir", labels_dir)
        # Exporters look names up by position, so unused ids need a placeholder.
        names = {cid: name for name, cid in self._class_ids.items()}
        class_names = [names.get(i, f"class_{i}") for i in range(max(names, default=-1) + 1)]
        os.makedirs(opts["out_dir"], exist_ok=True)
        count = cls(
            labels_dir=labels_dir, images_dir=images_dir,
            class_names=class_names, output_dir=opts["out_dir"],
        ).export()
        self._write_split(opts)
        return count

    def _write_split(self, opts: dict) -> None:
        import random
        train, val, _test = opts["split"]
        stems = sorted(
            f"frame_{a.frame_index:06d}"
            for a in self.manager._annotations.values()
            if a.boxes or a.polygons or opts.get("include_empty")
        )
        # Not security-related; the fixed seed gives a dataset the same split every time.
        random.Random(42).shuffle(stems)  # nosec B311
        n = len(stems)
        n_tr, n_va = n * train // 100, n * val // 100
        parts = {
            "train": stems[:n_tr],
            "val": stems[n_tr:n_tr + n_va],
            "test": stems[n_tr + n_va:],
        }
        for name, items in parts.items():
            with open(os.path.join(opts["out_dir"], f"{name}.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(items))

    def _show_logs(self):
        from ui.dialogs.log_viewer import LogViewerDialog
        LogViewerDialog(self).exec()

    def _open_settings(self):
        from ui.dialogs.settings_dialog import SettingsDialog
        self.model_panel.store_settings()
        dlg = SettingsDialog(self.settings, self)
        result = dlg.exec()
        self.model_panel.load_settings()
        if result == 2:          # Reset → reopen with defaults
            self.settings.save()
            return self._open_settings()
        if result:               # Applied
            self.audit.record("settings_changed", redetect=dlg.needs_redetect())
            extra = " Re-run Detect to apply model/size changes." if dlg.needs_redetect() else ""
            self._set_status("Settings applied." + extra)
        return None

    def _open_classes(self):
        from ui.dialogs.class_manager import ClassManagerDialog
        ClassManagerDialog(self, self.manager, self._class_ids).exec()
        self.model_panel.refresh_classes()
        self._refresh_annotations()

    def _open_health(self):
        from ui.dialogs.dataset_health import DatasetHealthDialog
        DatasetHealthDialog(self, self.manager, self.model_panel.options().confidence).exec()

    # ── helpers ───────────────────────────────────────────────────────────────
    def _on_progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self._set_status(f"Detecting… {done}/{total} frames")

    def _set_busy(self, busy: bool, msg: str = ""):
        self._busy = busy
        self.progress.setVisible(busy)
        if busy:
            self.progress.setRange(0, 0)
            if msg:
                self._set_status(msg)
        else:
            self.progress.setRange(0, 100)

    def _on_worker_error(self, msg: str):
        self._set_busy(False)
        QMessageBox.critical(self, "Error", msg)
        self._set_status("Error — see dialog.")

    def _set_status(self, text: str):
        self.status.showMessage(text)

    # ── time tracking ───────────────────────────────────────────────────────────
    def _tick_clock(self):
        """1 Hz: accrue active time and refresh the readout."""
        self.timer.tick()
        self._update_time_label()

    def _update_time_label(self):
        total = AnnotationTimer.format_hms(self.timer.active_seconds)
        if self.manager and self._indices:
            idx = self._indices[self.current_index]
            frame_s = self.timer.frame_seconds(idx)
            self.time_label.setText(f"⏱ {total} · frame {frame_s:.0f}s")
        else:
            self.time_label.setText(f"⏱ {total}")

    def closeEvent(self, event):
        """Persist settings and timing, and record the session end on window close."""
        try:
            self.model_panel.store_settings()
            self.settings.save()
            if self.manager:
                self.timer.save(self._timing_path())
        except OSError:
            pass
        self.audit.record("app_exit", active_seconds=round(self.timer.active_seconds, 1))
        super().closeEvent(event)
