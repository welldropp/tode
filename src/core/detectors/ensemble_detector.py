"""
core/detectors/ensemble_detector.py
────────────────────────────────────
Runs several backends on the same frame and merges their results, so an object
found by more than one model ends up as a single annotation.

Two merge strategies, both from ``supervision``:

  nms — keep the most confident box of each overlapping group
        (``Detections.with_nms``)
  nmm — merge each overlapping group into one box covering all of them
        (``Detections.with_nmm``)

Members agree on classes by canonical name, so "motorbike" from one model and
"motorcycle" from another count as the same object. When the winning box comes
from a box-only model, it takes over the outline another member found for it.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from core.base_detector import BaseDetector
from core.class_names import canonical_name, resolve_class
from core.detectors.postprocess import to_bounding_box, to_pixel_xyxy
from core.segmentation import mask_to_annotations, polygons_to_mask
from models.annotation_model import BoundingBox, DetectedObject, PolygonAnnotation
from utils.config import ENSEMBLE_IOU, ENSEMBLE_STRATEGIES
from utils.logger import get_logger

log = get_logger("core.detectors.EnsembleDetector")


def _suppressed_by(
    winners: list[int], xyxy: np.ndarray, keys: np.ndarray, iou: float, class_agnostic: bool,
) -> dict[int, list[int]]:
    """Map each NMS winner to itself plus the detections it suppressed."""
    import supervision as sv

    groups = {w: [w] for w in winners}
    overlap = sv.box_iou_batch(xyxy, xyxy[winners])
    if not class_agnostic:
        overlap = np.where(keys[:, None] == keys[winners][None, :], overlap, 0.0)
    for i in range(len(xyxy)):
        best = int(overlap[i].argmax())
        if i not in groups and overlap[i, best] >= iou:
            groups[winners[best]].append(i)
    return groups


def _merged_polygons(
    group: list[DetectedObject], box: BoundingBox, img_w: int, img_h: int, union: bool,
) -> list[PolygonAnnotation]:
    """Outline for a merged object, relabelled to match its box."""
    outlined = sorted((o for o in group if o.polygons), key=lambda o: -o.box.confidence)
    if not outlined:
        return []
    if union and len(outlined) > 1:
        mask = polygons_to_mask([p for o in outlined for p in o.polygons], img_w, img_h)
        return mask_to_annotations(mask, box.class_id, box.class_name, box.confidence)
    return [
        PolygonAnnotation(box.class_id, box.class_name, list(poly.points), box.confidence)
        for poly in outlined[0].polygons
    ]


def merge_objects(
    objects: list[DetectedObject],
    img_w: int,
    img_h: int,
    strategy: str = "nms",
    iou: float = ENSEMBLE_IOU,
    class_agnostic: bool = False,
    class_ids: dict[str, int] | None = None,
) -> list[DetectedObject]:
    """
    Merge detections of one frame that came from different models.

    ``class_ids`` (class name → id) numbers the output classes and is extended
    with any class it does not know yet.
    """
    import supervision as sv

    if strategy not in ENSEMBLE_STRATEGIES:
        raise ValueError(f"Unknown ensemble strategy: {strategy!r}")
    if not objects:
        return []

    class_ids = {} if class_ids is None else class_ids
    classes = [
        resolve_class(class_ids, canonical_name(o.box.class_name), o.box.class_id)
        for o in objects
    ]
    xyxy = np.array([to_pixel_xyxy(o.box, img_w, img_h) for o in objects], dtype=np.float32)
    scores = np.array([o.box.confidence for o in objects], dtype=np.float32)
    keys = np.array([cid for _, cid in classes], dtype=int)
    detections = sv.Detections(
        xyxy=xyxy, confidence=scores, class_id=keys, data={"index": np.arange(len(objects))},
    )

    if strategy == "nmm":
        merged = detections.with_nmm(threshold=iou, class_agnostic=class_agnostic)
        columns = [xyxy, scores[:, None]] + ([] if class_agnostic else [keys[:, None]])
        groups = {
            i: members
            for members in sv.box_non_max_merge(np.hstack(columns), iou_threshold=iou)
            for i in members
        }
    else:
        merged = detections.with_nms(threshold=iou, class_agnostic=class_agnostic)
        winners = [int(i) for i in merged.data["index"]]
        groups = _suppressed_by(winners, xyxy, keys, iou, class_agnostic)

    out: list[DetectedObject] = []
    for corners, score, index in zip(
        merged.xyxy, merged.confidence, merged.data["index"], strict=True,
    ):
        name, cid = classes[int(index)]
        box = to_bounding_box(corners, img_w, img_h, cid, name, float(score))
        group = [objects[i] for i in groups[int(index)]]
        own = objects[int(index)]
        if strategy == "nms" and own.polygons:
            group = [own]
        polygons = _merged_polygons(group, box, img_w, img_h, union=strategy == "nmm")
        out.append(DetectedObject(box, polygons))
    return out


class EnsembleDetector(BaseDetector):
    """Combines several detection backends into one."""

    def __init__(
        self,
        confidence: float = 0.45,
        iou: float = 0.45,
        factory: Callable[[str, float, float], BaseDetector] | None = None,
    ):
        if factory is None:
            from core.detectors.factory import create_detector as factory
        self.confidence = confidence
        self.iou        = iou
        self._factory   = factory
        self._members: dict[str, BaseDetector] = {}
        self._prompts: list[str] = []
        self.strategy       = "nms"
        self.merge_iou      = ENSEMBLE_IOU
        self.class_agnostic = False

    # ── configuration ─────────────────────────────────────────────────────────
    def configure(
        self,
        members: Sequence[str],
        strategy: str = "nms",
        merge_iou: float = ENSEMBLE_IOU,
        class_agnostic: bool = False,
    ) -> None:
        """Choose the member models. Members that stay selected stay loaded."""
        self._members = {
            model_id: self._members.get(model_id)
            or self._factory(model_id, self.confidence, self.iou)
            for model_id in members
        }
        self.strategy       = strategy
        self.merge_iou      = merge_iou
        self.class_agnostic = class_agnostic
        self.set_prompts(self._prompts)

    @property
    def prompts(self) -> list[str]:
        return [p for member in self._members.values() for p in member.prompts]

    def set_prompts(self, prompts: list[str]) -> None:
        self._prompts = list(prompts)
        for member in self._members.values():
            member.set_prompts(prompts)

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def load(self, model_path: str) -> None:
        """Load every member. *model_path* is the ensemble id and is not used."""
        if not self._members:
            raise ValueError("Select at least one model for the ensemble.")
        for model_id, member in self._members.items():
            member.load(model_id)

    def is_loaded(self) -> bool:
        return bool(self._members) and all(m.is_loaded() for m in self._members.values())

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
        found: list[list[DetectedObject]] = [[] for _ in bgr_frames]
        for model_id, member in self._members.items():
            member.confidence = self.confidence
            member.iou        = self.iou
            results = member.predict_batch(bgr_frames, with_polygons)
            for objects, extra in zip(found, results, strict=True):
                objects.extend(extra)
            log.debug(f"[Ensemble] {model_id}: {sum(map(len, results))} object(s)")

        class_ids = {name: cid for cid, name in self.class_names.items()}
        return [
            [] if frame is None else merge_objects(
                objects, frame.shape[1], frame.shape[0],
                self.strategy, self.merge_iou, self.class_agnostic, class_ids,
            )
            for frame, objects in zip(bgr_frames, found, strict=True)
        ]

    # ── metadata ──────────────────────────────────────────────────────────────
    @property
    def class_names(self) -> dict[int, str]:
        class_ids: dict[str, int] = {}
        for member in self._members.values():
            for cid, name in member.class_names.items():
                resolve_class(class_ids, canonical_name(name), cid)
        return {cid: name for name, cid in class_ids.items()}

    @property
    def supports_segmentation(self) -> bool:
        return any(m.supports_segmentation for m in self._members.values())

    @property
    def backend_name(self) -> str:
        return "Ensemble (" + " + ".join(m.backend_name for m in self._members.values()) + ")"
