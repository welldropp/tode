"""
core/auto_annotator.py
───────────────────────
Public-facing detector facade. All other modules use:

    from core.auto_annotator import AutoAnnotator

The backend follows from the model id: RT-DETR (default), RF-DETR, Grounding
DINO + SAM 2, or an ensemble. Loading and inference share one lock, so a model
is never swapped while another thread is using it.

  .annotate_frame() / .annotate_frames()  — bounding boxes only
  .predict_frames()                       — boxes plus polygons
  .configure()                            — apply a full AnnotationOptions
"""
import threading

from core.annotation_options import AnnotationOptions
from core.base_detector import BaseDetector
from core.detectors.factory import create_detector
from core.model_catalog import ENSEMBLE, model_family
from models.annotation_model import BoundingBox, DetectedObject
from utils.config import DETECT_CONFIDENCE, DETECT_IOU, RTDETR_DEFAULT_MODEL
from utils.logger import get_logger

log = get_logger("core.AutoAnnotator")


class AutoAnnotator:
    """Thread-safe facade over the detection backends."""

    def __init__(
        self,
        model_id:   str   = RTDETR_DEFAULT_MODEL,
        confidence: float = DETECT_CONFIDENCE,
        iou:        float = DETECT_IOU,
    ):
        self._model_id   = model_id
        self._confidence = confidence
        self._iou        = iou
        self._detector: BaseDetector = create_detector(model_id, confidence, iou)
        self._lock = threading.RLock()
        log.debug(f"AutoAnnotator created — conf={confidence}, iou={iou}, model={model_id}")

    # ── confidence / iou pass-through ─────────────────────────────────────────
    @property
    def confidence(self) -> float:
        return self._confidence

    @confidence.setter
    def confidence(self, val: float):
        self._confidence = val
        self._detector.confidence = val

    @property
    def iou(self) -> float:
        return self._iou

    @iou.setter
    def iou(self, val: float):
        self._iou = val
        self._detector.iou = val

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def load(self):
        with self._lock:
            if self._detector.is_loaded():
                return
            self._detector.load(self._model_id)

    def reload(self, model_id: str):
        """Swap the model at runtime, switching backend when its family differs."""
        with self._lock:
            self._select(model_id)
            self._detector.load(model_id)
        log.info(f"Model reloaded — {model_id}  backend={self._detector.backend_name}")

    def configure(self, options: AnnotationOptions) -> None:
        """Apply *options* and load the models they need (downloading if missing)."""
        with self._lock:
            self._confidence = options.confidence
            self._iou        = options.iou
            self._select(options.model_id)
            if options.family == ENSEMBLE:
                self._detector.configure(
                    options.ensemble_members, options.ensemble_strategy,
                    options.ensemble_iou, options.class_agnostic,
                )
            self._detector.set_prompts(list(options.prompts))
            self._detector.load(options.model_id)

    def _select(self, model_id: str) -> None:
        """Point the facade at *model_id*, without loading it yet."""
        if model_family(model_id) != model_family(self._model_id):
            self._detector = create_detector(model_id, self._confidence, self._iou)
        self._detector.confidence = self._confidence
        self._detector.iou        = self._iou
        self._model_id = model_id

    def is_loaded(self) -> bool:
        return self._detector.is_loaded()

    # ── inference ─────────────────────────────────────────────────────────────
    def annotate_frame(self, bgr_frame) -> list[BoundingBox]:
        with self._lock:
            self.load()
            log.debug(
                f"Running detection — conf={self._confidence}, iou={self._iou}, "
                f"backend={self._detector.backend_name}"
            )
            boxes = self._detector.detect(bgr_frame)
        log.info(f"Detection complete — {len(boxes)} object(s)  [{self._detector.backend_name}]")
        return boxes

    def annotate_frames(self, bgr_frames: list) -> list[list[BoundingBox]]:
        """Batch annotation API — delegates to the backend's batched inference."""
        with self._lock:
            self.load()
            log.debug(
                f"Running batched detection — {len(bgr_frames)} frames, "
                f"conf={self._confidence}, iou={self._iou}, backend={self._detector.backend_name}"
            )
            try:
                boxes_list = self._detector.detect_batch(bgr_frames)
            except Exception:
                boxes_list = [
                    self._detector.detect(f) if f is not None else [] for f in bgr_frames
                ]
        total = sum(len(b) for b in boxes_list)
        log.info(f"Batched detection complete — {total} object(s)  [{self._detector.backend_name}]")
        return boxes_list

    def predict_frames(
        self, bgr_frames: list, with_polygons: bool = True,
    ) -> list[list[DetectedObject]]:
        """Detect objects per frame, with polygons where the backend can segment."""
        with self._lock:
            self.load()
            try:
                results = self._detector.predict_batch(bgr_frames, with_polygons)
            except Exception as exc:
                if len(bgr_frames) == 1:
                    raise
                # A full batch may simply not fit in memory; go frame by frame.
                log.warning(f"Batched inference failed, retrying per frame: {exc}")
                results = [
                    self._detector.predict_batch([f], with_polygons)[0] for f in bgr_frames
                ]
        log.info(
            f"Detection complete — {sum(map(len, results))} object(s) in "
            f"{len(bgr_frames)} frame(s)  [{self._detector.backend_name}]"
        )
        return results

    # ── metadata ──────────────────────────────────────────────────────────────
    @property
    def class_names(self) -> dict[int, str]:
        return self._detector.class_names

    @property
    def prompts(self) -> list[str]:
        return self._detector.prompts

    @property
    def supports_segmentation(self) -> bool:
        return self._detector.supports_segmentation

    @property
    def model_path(self) -> str:
        return self._model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def backend_name(self) -> str:
        return self._detector.backend_name
