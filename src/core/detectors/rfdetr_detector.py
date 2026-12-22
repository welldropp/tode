"""
core/detectors/rfdetr_detector.py
──────────────────────────────────
Detection and instance-segmentation backend powered by Roboflow **RF-DETR**
(the open-source ``rfdetr`` package, Apache-2.0).

``rfdetr-*`` checkpoints return boxes; ``rfdetr-seg-*`` checkpoints also return
masks, which are converted to editable polygons. Weights download on first use
and run locally; no API key is needed.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.base_detector import BaseDetector
from core.detectors.postprocess import nms_indices, to_bounding_box
from core.model_catalog import supports_segmentation
from core.segmentation import mask_to_annotations
from models.annotation_model import BoundingBox, DetectedObject
from utils.config import RFDETR_ALIASES
from utils.logger import get_logger

log = get_logger("core.detectors.RFDetrDetector")

# model id → class name in the `rfdetr` package
_MODEL_CLASSES = {
    "rfdetr-nano":        "RFDETRNano",
    "rfdetr-small":       "RFDETRSmall",
    "rfdetr-medium":      "RFDETRMedium",
    "rfdetr-base":        "RFDETRBase",
    "rfdetr-large":       "RFDETRLarge",
    "rfdetr-seg-preview": "RFDETRSegPreview",
    "rfdetr-seg-nano":    "RFDETRSegNano",
    "rfdetr-seg-small":   "RFDETRSegSmall",
    "rfdetr-seg-medium":  "RFDETRSegMedium",
    "rfdetr-seg-large":   "RFDETRSegLarge",
}


class RFDetrDetector(BaseDetector):
    """RF-DETR detector / segmenter. Accepts an ``rfdetr-*`` model id."""

    def __init__(self, confidence: float = 0.45, iou: float = 0.45):
        self.confidence = confidence
        self.iou        = iou
        self._model     = None
        self._model_id  = ""
        self._names: list[str] = []

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def load(self, model_path: str) -> None:
        if self._model is not None and self._model_id == model_path:
            return
        try:
            import rfdetr
        except ImportError as exc:
            raise ImportError(
                "The RF-DETR models need the 'rfdetr' package. "
                "Install it with:  pip install \"rfdetr>=1.13,<2\""
            ) from exc

        class_name = _MODEL_CLASSES[RFDETR_ALIASES.get(model_path, model_path)]
        log.info(f"[RF-DETR] loading '{model_path}'…")
        try:
            model = getattr(rfdetr, class_name)()
        except Exception as exc:
            log.error(f"[RF-DETR] load failed: {exc}", exc_info=True)
            raise
        self._model    = model
        self._model_id = model_path
        self._names    = list(model.class_names)
        log.info(f"[RF-DETR] ready — {len(self._names)} classes")

    def is_loaded(self) -> bool:
        return self._model is not None

    # ── inference ─────────────────────────────────────────────────────────────
    def detect(self, bgr_frame) -> list[BoundingBox]:
        return self.detect_batch([bgr_frame])[0]

    def detect_batch(self, bgr_frames: list) -> list[list[BoundingBox]]:
        return [
            [obj.box for obj in objects]
            for objects in self.predict_batch(bgr_frames, with_polygons=False)
        ]

    def predict_batch(
        self, bgr_frames: list, with_polygons: bool = True,
    ) -> list[list[DetectedObject]]:
        out: list[list[DetectedObject]] = [[] for _ in bgr_frames]
        valid = [i for i, frame in enumerate(bgr_frames) if frame is not None]
        if not self.is_loaded() or not valid:
            return out

        results = self._model.predict(
            [cv2.cvtColor(bgr_frames[i], cv2.COLOR_BGR2RGB) for i in valid],
            threshold=self.confidence,
            include_source_image=False,
        )
        for i, detections in zip(valid, results, strict=True):
            h, w = bgr_frames[i].shape[:2]
            out[i] = self._to_objects(detections, w, h, with_polygons)
        return out

    def _to_objects(
        self, detections, img_w: int, img_h: int, with_polygons: bool,
    ) -> list[DetectedObject]:
        """Convert one ``supervision.Detections`` into boxes plus polygons."""
        ids = {name: i for i, name in enumerate(self._names)}
        masks = detections.mask if with_polygons else None
        objects: list[DetectedObject] = []
        for i in nms_indices(
            detections.xyxy, detections.confidence, detections.class_id, self.iou,
        ):
            # Raw ids follow COCO's sparse 1–90 numbering, so go by name instead.
            name = str(detections.data["class_name"][i])
            if name not in ids:       # background / unused category slot
                continue
            conf = float(detections.confidence[i])
            box = to_bounding_box(detections.xyxy[i], img_w, img_h, ids[name], name, conf)
            polygons = [] if masks is None else mask_to_annotations(
                np.asarray(masks[i]), ids[name], name, conf,
            )
            objects.append(DetectedObject(box, polygons))
        return objects

    # ── metadata ──────────────────────────────────────────────────────────────
    @property
    def class_names(self) -> dict[int, str]:
        return dict(enumerate(self._names))

    @property
    def supports_segmentation(self) -> bool:
        return supports_segmentation(self._model_id)

    @property
    def backend_name(self) -> str:
        return "RF-DETR"
