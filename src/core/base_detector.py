"""
core/base_detector.py
─────────────────────
Detector abstraction — every backend implements this interface so the rest of
the app never imports a specific backend.

Backends: RT-DETR, RF-DETR, Grounding DINO + SAM 2, and an ensemble of those.
Box-only backends implement ``detect``; segmenting backends also override
``predict_batch`` and ``supports_segmentation``.
"""
from abc import ABC, abstractmethod

from models.annotation_model import BoundingBox, DetectedObject


class BaseDetector(ABC):
    """Shared interface for every detection backend."""

    confidence: float = 0.45
    iou:        float = 0.45

    # ── lifecycle ─────────────────────────────────────────────────────────────
    @abstractmethod
    def load(self, model_path: str) -> None:
        """Load weights from *model_path*.  Must be idempotent."""

    @abstractmethod
    def is_loaded(self) -> bool: ...

    # ── inference ─────────────────────────────────────────────────────────────
    @abstractmethod
    def detect(self, bgr_frame) -> list[BoundingBox]:
        """
        Run detection on a single BGR frame (numpy HWC uint8).
        Returns normalised BoundingBox list (x_center, y_center, w, h ∈ [0,1]).
        """

    def detect_batch(self, bgr_frames: list) -> list[list[BoundingBox]]:
        """
        Optional batch API. Default implementation falls back to calling
        `detect` for each frame which preserves backwards compatibility.
        Backends can override this for faster batched inference.
        """
        return [self.detect(f) for f in bgr_frames]

    def predict_batch(
        self, bgr_frames: list, with_polygons: bool = True,
    ) -> list[list[DetectedObject]]:
        """
        Detect objects per frame, with outlines where the backend can segment.
        ``with_polygons=False`` lets a backend skip the segmentation work.
        """
        return [
            [DetectedObject(box=box) for box in boxes]
            for boxes in self.detect_batch(bgr_frames)
        ]

    # ── open-vocabulary prompts ───────────────────────────────────────────────
    @property
    def prompts(self) -> list[str]:
        """Text classes this backend is looking for; empty for fixed-class models."""
        return []

    def set_prompts(self, prompts: list[str]) -> None:
        """Set the text classes to look for. Fixed-class models ignore this."""
        return None

    # ── metadata ──────────────────────────────────────────────────────────────
    @property
    @abstractmethod
    def class_names(self) -> dict[int, str]:
        """Return {class_id: class_name} dict."""

    @property
    def supports_segmentation(self) -> bool:
        """Whether ``predict_batch`` can return polygons."""
        return False

    # ── helpers ───────────────────────────────────────────────────────────────
    @property
    def backend_name(self) -> str:
        return self.__class__.__name__
