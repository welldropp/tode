"""
core/model_catalog.py
──────────────────────
What each selectable model id is: its family, its display name, and whether it
can segment. Import-light, so the UI can query it without loading a backend.
"""
from __future__ import annotations

from utils.config import (
    ENSEMBLE_MODEL,
    GROUNDED_SAM_MODELS,
    RFDETR_ALIASES,
    RFDETR_MODELS,
    RTDETR_MODELS,
)

RTDETR, RFDETR, GROUNDED_SAM, ENSEMBLE = "rtdetr", "rfdetr", "grounded_sam", "ensemble"

FAMILY_LABELS = {
    RTDETR:       "RT-DETR",
    RFDETR:       "RF-DETR",
    GROUNDED_SAM: "Grounding DINO + SAM 2",
    ENSEMBLE:     "Ensemble",
}

FAMILY_MODELS = {
    RTDETR:       list(RTDETR_MODELS),
    RFDETR:       list(RFDETR_MODELS),
    GROUNDED_SAM: list(GROUNDED_SAM_MODELS),
}

ALL_MODELS = [m for models in FAMILY_MODELS.values() for m in models] + [ENSEMBLE_MODEL]


def model_family(model_id: str) -> str:
    """Family of *model_id*. Unknown ids are treated as RT-DETR HuggingFace ids."""
    if model_id == ENSEMBLE_MODEL:
        return ENSEMBLE
    if model_id in GROUNDED_SAM_MODELS:
        return GROUNDED_SAM
    if model_id in RFDETR_MODELS or model_id in RFDETR_ALIASES:
        return RFDETR
    return RTDETR


def supports_segmentation(model_id: str, members: tuple[str, ...] = ()) -> bool:
    """Whether *model_id* outputs polygons. For an ensemble, whether any member does."""
    family = model_family(model_id)
    if family == ENSEMBLE:
        return any(supports_segmentation(m) for m in members)
    return family == GROUNDED_SAM or (family == RFDETR and "-seg" in model_id)


def uses_prompts(model_id: str, members: tuple[str, ...] = ()) -> bool:
    """Whether *model_id* needs text prompts. For an ensemble, whether any member does."""
    family = model_family(model_id)
    if family == ENSEMBLE:
        return any(uses_prompts(m) for m in members)
    return family == GROUNDED_SAM
