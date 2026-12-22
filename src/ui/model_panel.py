"""
ui/model_panel.py
──────────────────
Auto-annotation controls: which model (or ensemble of models) to run, the text
prompts for zero-shot detection, the confidence threshold, and whether to output
bounding boxes, segmentation polygons, or both.

The panel only edits values. ``options()`` returns them as an immutable
``AnnotationOptions`` for the detection worker.
"""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from core.annotation_options import AnnotationOptions
from core.class_names import clean_prompts, parse_prompts
from core.model_catalog import (
    ENSEMBLE,
    FAMILY_LABELS,
    FAMILY_MODELS,
    GROUNDED_SAM,
    RFDETR,
    RTDETR,
    model_family,
)
from core.settings import Settings
from utils.config import ENSEMBLE_MODEL, ENSEMBLE_STRATEGIES, RTDETR_DEFAULT_MODEL

_STRATEGY_LABELS = {"nms": "NMS · keep best", "nmm": "NMM · merge boxes"}
# Ensemble rows name the family, so its checkpoints are listed without this prefix.
_MEMBER_PREFIX = {RTDETR: "PekingU/rtdetr_", RFDETR: "rfdetr-", GROUNDED_SAM: "grounded-sam2-"}


def _spin(value_range: tuple[float, float], tooltip: str) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(*value_range)
    spin.setSingleStep(0.05)
    spin.setToolTip(tooltip)
    return spin


def _checkpoint_combo(family: str, prefix: str = "PekingU/") -> QComboBox:
    """Checkpoints of *family*, shown without *prefix*. The item data is the full id."""
    combo = QComboBox()
    # elide long names instead of widening the panel
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(8)
    _fill_checkpoints(combo, family, prefix)
    return combo


def _fill_checkpoints(combo: QComboBox, family: str, prefix: str = "PekingU/") -> None:
    combo.clear()
    for model_id in FAMILY_MODELS.get(family, []):
        combo.addItem(model_id.removeprefix(prefix), model_id)
    if family == RTDETR:
        _select(combo, RTDETR_DEFAULT_MODEL)


def _select(combo: QComboBox, data: str) -> None:
    """Select the entry holding *data*, adding custom model ids as needed."""
    if combo.findData(data) < 0:
        combo.addItem(data, data)
    combo.setCurrentIndex(combo.findData(data))


class ModelPanel(QWidget):
    """Model selector, thresholds, prompts and output toggles."""

    changed = Signal()

    def __init__(self, settings: Settings, class_names: Callable[[], list[str]], parent=None):
        super().__init__(parent)
        self._settings = settings
        self._class_names = class_names      # prompts to use when none are typed
        self._last_checkpoint: dict[str, str] = {}
        self._family = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        root.addWidget(QLabel("<b>Auto-annotation model</b>"))
        self.family_combo = QComboBox()
        for family, label in FAMILY_LABELS.items():
            self.family_combo.addItem(label, family)
        root.addWidget(self.family_combo)
        self.checkpoint_combo = _checkpoint_combo(RTDETR)
        root.addWidget(self.checkpoint_combo)
        self.ensemble_box = self._build_ensemble()
        root.addWidget(self.ensemble_box)

        self.prompt_box = QWidget()
        prompts = QVBoxLayout(self.prompt_box)
        prompts.setContentsMargins(0, 0, 0, 0)
        prompts.addWidget(QLabel("Text prompts"))
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setClearButtonEnabled(True)
        self.prompt_edit.setToolTip(
            "What Grounding DINO looks for, separated by commas.\n"
            "Leave empty to use your own classes from the class manager."
        )
        prompts.addWidget(self.prompt_edit)
        root.addWidget(self.prompt_box)

        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("Confidence"))
        self.conf_spin = _spin((0.05, 0.95), "Detections below this score are dropped.")
        conf_row.addWidget(self.conf_spin)
        root.addLayout(conf_row)

        self.boxes_check = QCheckBox("Output Bounding Boxes")
        self.polygons_check = QCheckBox("Output Segmentation Polygons")
        root.addWidget(self.boxes_check)
        root.addWidget(self.polygons_check)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#8b909c; font-size:12px;")
        root.addWidget(self.hint)

        self.load_settings()

        self.family_combo.currentIndexChanged.connect(self._on_family)
        for combo in (self.checkpoint_combo, self.strategy_combo, *self.member_combos.values()):
            combo.currentIndexChanged.connect(self._refresh)
        for check in (self.boxes_check, self.polygons_check, *self.member_checks.values()):
            check.toggled.connect(self._refresh)
        for spin in (self.conf_spin, self.merge_iou_spin):
            spin.valueChanged.connect(self._refresh)
        self.prompt_edit.textChanged.connect(self._refresh)

    def _build_ensemble(self) -> QWidget:
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(1, 1)
        self.member_checks: dict[str, QCheckBox] = {}
        self.member_combos: dict[str, QComboBox] = {}
        for row, (family, prefix) in enumerate(_MEMBER_PREFIX.items()):
            self.member_checks[family] = QCheckBox(FAMILY_LABELS[family])
            self.member_combos[family] = _checkpoint_combo(family, prefix)
            grid.addWidget(self.member_checks[family], row, 0)
            grid.addWidget(self.member_combos[family], row, 1)

        merge = QHBoxLayout()
        self.strategy_combo = QComboBox()
        for strategy in ENSEMBLE_STRATEGIES:
            self.strategy_combo.addItem(_STRATEGY_LABELS[strategy], strategy)
        self.strategy_combo.setToolTip(
            "How overlapping detections from different models are combined.\n"
            "NMS keeps the most confident one; NMM merges them into one."
        )
        self.merge_iou_spin = _spin(
            (0.10, 0.95), "Detections overlapping by at least this IoU count as the same object.",
        )
        merge.addWidget(self.strategy_combo, 1)
        merge.addWidget(QLabel("IoU"))
        merge.addWidget(self.merge_iou_spin)
        grid.addLayout(merge, len(_MEMBER_PREFIX), 0, 1, 2)
        return box

    # ── settings ──────────────────────────────────────────────────────────────
    def load_settings(self) -> None:
        """Show the values stored in the settings."""
        get = self._settings.get
        model_id = get("checkpoint")
        family = model_family(model_id)
        self.family_combo.setCurrentIndex(self.family_combo.findData(family))
        self._show_family(family)
        if family != ENSEMBLE:
            _select(self.checkpoint_combo, model_id)

        members = {model_family(m): m for m in get("ensemble_members")}
        for member, check in self.member_checks.items():
            check.setChecked(member in members)
            if member in members:
                _select(self.member_combos[member], members[member])
        self.strategy_combo.setCurrentIndex(
            max(0, self.strategy_combo.findData(get("ensemble_strategy")))
        )
        self.merge_iou_spin.setValue(float(get("ensemble_iou")))
        self.prompt_edit.setText(get("text_prompts"))
        self.conf_spin.setValue(float(get("confidence")))
        self.boxes_check.setChecked(bool(get("output_boxes")))
        self.polygons_check.setChecked(bool(get("output_polygons")))
        self._refresh()

    def store_settings(self) -> None:
        """Copy the current values into the settings (without saving to disk)."""
        opts = self.options()
        self._settings.update({
            "checkpoint":        opts.model_id,
            "ensemble_members":  list(self._members()),
            "ensemble_strategy": opts.ensemble_strategy,
            "ensemble_iou":      opts.ensemble_iou,
            "text_prompts":      self.prompt_edit.text().strip(),
            "confidence":        opts.confidence,
            "output_boxes":      opts.output_boxes,
            "output_polygons":   opts.output_polygons,
        })

    # ── values ────────────────────────────────────────────────────────────────
    def options(self) -> AnnotationOptions:
        """The current selection, ready to hand to a worker thread."""
        ensemble = self.family_combo.currentData() == ENSEMBLE
        typed = parse_prompts(self.prompt_edit.text())
        return AnnotationOptions(
            model_id          = ENSEMBLE_MODEL if ensemble else self.checkpoint_combo.currentData(),
            confidence        = round(self.conf_spin.value(), 2),
            iou               = float(self._settings.get("nms_iou")),
            output_boxes      = self.boxes_check.isChecked(),
            output_polygons   = self.polygons_check.isChecked(),
            prompts           = tuple(typed or clean_prompts(self._class_names())),
            ensemble_members  = self._members() if ensemble else (),
            ensemble_strategy = self.strategy_combo.currentData(),
            ensemble_iou      = round(self.merge_iou_spin.value(), 2),
            class_agnostic    = bool(self._settings.get("class_agnostic_nms")),
        )

    def _members(self) -> tuple[str, ...]:
        return tuple(
            self.member_combos[family].currentData()
            for family, check in self.member_checks.items() if check.isChecked()
        )

    # ── view updates ──────────────────────────────────────────────────────────
    def _on_family(self) -> None:
        self._show_family(self.family_combo.currentData())
        self._refresh()

    def _show_family(self, family: str) -> None:
        """Offer the checkpoints of *family*, restoring the one last picked."""
        if family == self._family:
            return
        if self._family and self._family != ENSEMBLE:
            self._last_checkpoint[self._family] = self.checkpoint_combo.currentData()
        self._family = family
        if family != ENSEMBLE:
            self.checkpoint_combo.blockSignals(True)
            _fill_checkpoints(self.checkpoint_combo, family)
            if family in self._last_checkpoint:
                _select(self.checkpoint_combo, self._last_checkpoint[family])
            self.checkpoint_combo.blockSignals(False)

    def refresh_classes(self) -> None:
        """Show the project's classes as the default prompts."""
        names = ", ".join(clean_prompts(self._class_names()))
        self.prompt_edit.setPlaceholderText(names or "e.g. hard hat, safety vest")

    def _refresh(self) -> None:
        opts = self.options()
        self.checkpoint_combo.setVisible(opts.family != ENSEMBLE)
        self.ensemble_box.setVisible(opts.family == ENSEMBLE)
        for family, check in self.member_checks.items():
            self.member_combos[family].setEnabled(check.isChecked())
        self.prompt_box.setVisible(opts.needs_prompts)
        self.refresh_classes()
        # Keeps its tick while disabled, so it is back when the model can segment.
        self.polygons_check.setEnabled(opts.can_segment)
        hint = "" if opts.can_segment else "This model outputs boxes only."
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        self.changed.emit()
