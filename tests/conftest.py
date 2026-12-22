"""Shared test fixtures + sys.path setup so `from core import ...` works."""
import os
import sys

_repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(_repo_root, "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from core.base_detector import BaseDetector  # noqa: E402
from models.annotation_model import (  # noqa: E402
    BoundingBox,
    DetectedObject,
    PolygonAnnotation,
)


def make_object(name, xyxy, confidence=0.9, class_id=0, polygon=False):
    """A detection from normalised corners, outlined by its own box if *polygon*."""
    x1, y1, x2, y2 = xyxy
    box = BoundingBox(
        class_id, name, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, confidence,
    )
    outline = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    polygons = [PolygonAnnotation(class_id, name, outline, confidence)] if polygon else []
    return DetectedObject(box, polygons)


class FakeDetector(BaseDetector):
    """In-memory backend that returns the same objects for every frame."""

    def __init__(self, objects=(), names=None, segments=True, prompted=False):
        self.confidence = self.iou = 0.45
        self.objects = list(objects)
        self.names = names or {o.box.class_id: o.box.class_name for o in objects}
        self.segments = segments
        self.prompted = prompted
        self.loaded_ids = []          # model ids passed to load()
        self.polygon_requests = []    # with_polygons of every predict_batch()
        self._prompts = []

    def load(self, model_path):
        self.loaded_ids.append(model_path)

    def is_loaded(self):
        return bool(self.loaded_ids)

    def detect(self, bgr_frame):
        return self.predict_batch([bgr_frame], with_polygons=False)[0]

    def predict_batch(self, bgr_frames, with_polygons=True):
        self.polygon_requests.append(with_polygons)
        with_polygons = with_polygons and self.segments
        return [
            [] if frame is None else [
                make_object(
                    o.box.class_name,
                    (o.box.x_center - o.box.width / 2, o.box.y_center - o.box.height / 2,
                     o.box.x_center + o.box.width / 2, o.box.y_center + o.box.height / 2),
                    o.box.confidence, o.box.class_id, polygon=with_polygons and bool(o.polygons),
                )
                for o in self.objects
            ]
            for frame in bgr_frames
        ]

    @property
    def prompts(self):
        return list(self._prompts)

    def set_prompts(self, prompts):
        if self.prompted:
            self._prompts = list(prompts)

    @property
    def class_names(self):
        return self.names

    @property
    def supports_segmentation(self):
        return self.segments


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Redirect everything the app writes to a temporary directory."""
    monkeypatch.setattr("core.image_frame_extractor.FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setattr("storage.frame_storage.FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setattr("storage.label_storage.LABELS_DIR", str(tmp_path / "labels"))
    monkeypatch.setattr("core.settings.CONFIG_DIR", str(tmp_path / "config"))
    return tmp_path


@pytest.fixture
def image_folder(tmp_path):
    """Three small blank images."""
    folder = tmp_path / "shots"
    folder.mkdir()
    for i in range(3):
        cv2.imwrite(str(folder / f"{i}.png"), np.full((60, 80, 3), 40 * i, np.uint8))
    return folder


@pytest.fixture
def open_project(workspace, image_folder):
    """Factory for an AnnotationManager over ``image_folder``, using a fake backend."""
    from core.annotation_manager import AnnotationManager
    from core.auto_annotator import AutoAnnotator
    from core.image_frame_extractor import ImageFrameExtractor
    from core.image_loader import ImageLoader
    from storage.frame_storage import FrameStorage
    from storage.label_storage import LabelStorage

    def _open(detector=None):
        loader = ImageLoader(str(image_folder))
        loader.open()
        annotator = AutoAnnotator()
        annotator._detector = detector or FakeDetector()
        manager = AnnotationManager(
            loader, ImageFrameExtractor(loader), annotator,
            FrameStorage("shots"), LabelStorage("shots"),
        )
        manager.load_video()
        manager.load_existing_labels()
        return manager

    return _open
