"""RF-DETR backend with the ``rfdetr`` package stubbed out."""
import sys
import types

import cv2
import numpy as np
import pytest
import supervision as sv

from core.detectors import rfdetr_detector
from core.detectors.rfdetr_detector import RFDetrDetector
from core.segmentation import polygons_to_mask
from utils.config import RFDETR_ALIASES, RFDETR_MODELS

H, W = 120, 200


def _mask():
    return cv2.ellipse(np.zeros((H, W), np.uint8), (60, 50), (40, 25), 0, 0, 360, 1, -1).astype(bool)


class _FakeModel:
    """Mimics ``rfdetr``: COCO's sparse 1–90 ids, and names in ``data``."""
    class_names = ["person", "zebra", "giraffe"]
    segments = True

    def __init__(self):
        self.calls = []

    def predict(self, images, threshold, include_source_image):
        self.calls.append((images, threshold))
        detections = sv.Detections(
            xyxy=np.array([[20, 25, 100, 75], [22, 26, 101, 76], [150, 10, 190, 60],
                           [0, 0, 5, 5]], dtype=np.float32),
            confidence=np.array([0.9, 0.6, 0.8, 0.7], dtype=np.float32),
            class_id=np.array([24, 24, 25, 12]),
            mask=np.stack([_mask(), _mask(), np.zeros((H, W), bool), _mask()])
            if self.segments else None,
            data={"class_name": np.array(["zebra", "zebra", "giraffe", "N/A"])},
        )
        return [detections for _ in images]


class _FakeBoxModel(_FakeModel):
    segments = False


@pytest.fixture
def detector(monkeypatch):
    package = types.ModuleType("rfdetr")
    for class_name in rfdetr_detector._MODEL_CLASSES.values():
        setattr(package, class_name, _FakeModel if "Seg" in class_name else _FakeBoxModel)
    monkeypatch.setitem(sys.modules, "rfdetr", package)
    return RFDetrDetector(confidence=0.5, iou=0.5)


@pytest.fixture
def frame():
    image = np.zeros((H, W, 3), np.uint8)
    image[..., 0] = 255          # pure blue in BGR
    return image


def test_every_listed_model_has_a_class():
    for model_id in RFDETR_MODELS + list(RFDETR_ALIASES.values()):
        assert model_id in rfdetr_detector._MODEL_CLASSES


@pytest.mark.parametrize("model_id", RFDETR_MODELS + list(RFDETR_ALIASES))
def test_every_model_id_loads(detector, model_id):
    detector.load(model_id)
    assert detector.is_loaded()
    assert detector.supports_segmentation == ("-seg" in model_id)


def test_masks_become_normalised_polygons(detector, frame):
    detector.load("rfdetr-seg-preview")
    (objects,) = detector.predict_batch([frame])
    zebra = objects[0]
    assert (zebra.box.class_name, zebra.box.class_id) == ("zebra", 1)   # not the raw id 24
    assert zebra.box.x_center == pytest.approx(60 / W)
    assert zebra.box.width == pytest.approx(80 / W)

    (poly,) = zebra.polygons
    assert (poly.class_name, poly.class_id) == ("zebra", 1)
    assert poly.confidence == zebra.box.confidence
    assert all(0 <= x <= 1 and 0 <= y <= 1 for x, y in poly.points)
    drawn = polygons_to_mask([poly], W, H)
    assert (drawn & _mask()).sum() / (drawn | _mask()).sum() > 0.93


def test_duplicates_and_unnamed_categories_are_dropped(detector, frame):
    detector.load("rfdetr-seg-preview")
    (objects,) = detector.predict_batch([frame])
    assert [o.box.class_name for o in objects] == ["zebra", "giraffe"]


def test_empty_mask_keeps_the_box(detector, frame):
    detector.load("rfdetr-seg-preview")
    (objects,) = detector.predict_batch([frame])
    assert objects[1].box.class_name == "giraffe" and objects[1].polygons == []


def test_polygons_can_be_skipped(detector, frame):
    detector.load("rfdetr-seg-preview")
    (objects,) = detector.predict_batch([frame], with_polygons=False)
    assert objects and not any(o.polygons for o in objects)


def test_box_checkpoint_has_no_polygons(detector, frame):
    detector.load("rfdetr-large")
    (objects,) = detector.predict_batch([frame], with_polygons=True)
    assert objects and not any(o.polygons for o in objects)


def test_unreadable_frames_keep_their_slot(detector, frame):
    detector.load("rfdetr-seg-preview")
    results = detector.predict_batch([None, frame, None])
    assert [len(r) for r in results] == [0, 2, 0]
    images, threshold = detector._model.calls[0]
    assert len(images) == 1 and threshold == 0.5
    assert images[0][0, 0].tolist() == [0, 0, 255]      # converted to RGB
    assert detector.predict_batch([None]) == [[]]


def test_missing_package_explains_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "rfdetr", None)
    with pytest.raises(ImportError, match="pip install"):
        RFDetrDetector().load("rfdetr-seg-preview")
