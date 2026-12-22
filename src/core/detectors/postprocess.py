"""
core/detectors/postprocess.py
──────────────────────────────
Post-processing shared by the detection backends.
"""
from __future__ import annotations

import numpy as np

from models.annotation_model import BoundingBox


def nms_indices(
    xyxy: np.ndarray, confidence: np.ndarray, class_id: np.ndarray, iou: float,
) -> np.ndarray:
    """Indices that survive class-aware NMS (``supervision.Detections.with_nms``)."""
    import supervision as sv

    if len(xyxy) == 0:
        return np.empty(0, dtype=int)
    detections = sv.Detections(
        xyxy=np.asarray(xyxy, dtype=np.float32),
        confidence=np.asarray(confidence, dtype=np.float32),
        class_id=np.asarray(class_id, dtype=int),
        data={"index": np.arange(len(xyxy))},
    )
    return detections.with_nms(threshold=iou, class_agnostic=False).data["index"]


def to_bounding_box(
    xyxy, img_w: int, img_h: int, class_id: int, class_name: str, confidence: float,
) -> BoundingBox:
    """Pixel corners → normalised ``BoundingBox``, clipped to the image."""
    x1, x2 = (min(max(float(v) / img_w, 0.0), 1.0) for v in (xyxy[0], xyxy[2]))
    y1, y2 = (min(max(float(v) / img_h, 0.0), 1.0) for v in (xyxy[1], xyxy[3]))
    return BoundingBox(
        class_id   = class_id,
        class_name = class_name,
        x_center   = (x1 + x2) / 2,
        y_center   = (y1 + y2) / 2,
        width      = x2 - x1,
        height     = y2 - y1,
        confidence = float(confidence),
    )


def to_pixel_xyxy(box: BoundingBox, img_w: int, img_h: int) -> list[float]:
    """Normalised ``BoundingBox`` → ``[x1, y1, x2, y2]`` in (float) pixels."""
    return [
        (box.x_center - box.width / 2) * img_w,
        (box.y_center - box.height / 2) * img_h,
        (box.x_center + box.width / 2) * img_w,
        (box.y_center + box.height / 2) * img_h,
    ]
