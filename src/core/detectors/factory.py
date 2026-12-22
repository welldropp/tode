"""
core/detectors/factory.py
──────────────────────────
Creates the backend that serves a given model id.
"""
from __future__ import annotations

from core.base_detector import BaseDetector
from core.model_catalog import ENSEMBLE, GROUNDED_SAM, RFDETR, model_family


def create_detector(model_id: str, confidence: float, iou: float) -> BaseDetector:
    """Build the (not yet loaded) backend for *model_id*."""
    family = model_family(model_id)
    if family == RFDETR:
        from core.detectors.rfdetr_detector import RFDetrDetector
        return RFDetrDetector(confidence=confidence, iou=iou)
    if family == GROUNDED_SAM:
        from core.detectors.grounded_sam_detector import GroundedSamDetector
        return GroundedSamDetector(confidence=confidence, iou=iou)
    if family == ENSEMBLE:
        from core.detectors.ensemble_detector import EnsembleDetector
        return EnsembleDetector(confidence=confidence, iou=iou)
    from core.detectors.rtdetr_detector import RTDetrDetector
    return RTDetrDetector(confidence=confidence, iou=iou)
