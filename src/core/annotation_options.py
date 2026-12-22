"""
core/annotation_options.py
───────────────────────────
Everything that defines one auto-annotation run: which model, its thresholds,
the text prompts, the ensemble setup, and which annotation types to output.

The object is immutable, so the UI can hand it to a worker thread and keep
changing its own controls.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.model_catalog import (
    ENSEMBLE,
    FAMILY_LABELS,
    model_family,
    supports_segmentation,
    uses_prompts,
)
from utils.config import DETECT_CONFIDENCE, DETECT_IOU, ENSEMBLE_IOU, RTDETR_DEFAULT_MODEL


@dataclass(frozen=True)
class AnnotationOptions:
    """Settings of one auto-annotation run."""
    model_id:          str   = RTDETR_DEFAULT_MODEL
    confidence:        float = DETECT_CONFIDENCE
    iou:               float = DETECT_IOU
    output_boxes:      bool  = True
    output_polygons:   bool  = True
    prompts:           tuple[str, ...] = ()
    ensemble_members:  tuple[str, ...] = ()
    ensemble_strategy: str   = "nms"
    ensemble_iou:      float = ENSEMBLE_IOU
    class_agnostic:    bool  = False

    @property
    def family(self) -> str:
        return model_family(self.model_id)

    @property
    def label(self) -> str:
        """Short display name of the selected model family."""
        return FAMILY_LABELS[self.family]

    @property
    def can_segment(self) -> bool:
        return supports_segmentation(self.model_id, self.ensemble_members)

    @property
    def needs_prompts(self) -> bool:
        return uses_prompts(self.model_id, self.ensemble_members)

    def problem(self) -> str | None:
        """Why this run cannot produce anything, or None when it is fine."""
        if not (self.output_boxes or self.output_polygons):
            return "Enable bounding boxes, segmentation polygons, or both."
        if self.family == ENSEMBLE and len(self.ensemble_members) < 2:
            return "Select at least two models for the ensemble."
        if self.needs_prompts and not self.prompts:
            return (
                "Grounding DINO needs to know what to look for. Type text prompts, "
                "or add classes in the class manager."
            )
        if not self.output_boxes and not self.can_segment:
            return (
                f"{self.label} with this model only produces bounding boxes. Enable "
                "them, or pick a segmentation model."
            )
        return None
