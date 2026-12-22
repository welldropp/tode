"""Ensemble merging (NMS / NMM) and member handling."""
import numpy as np
import pytest

from core.detectors.ensemble_detector import EnsembleDetector, merge_objects
from core.segmentation import polygons_to_mask
from tests.conftest import FakeDetector, make_object

W, H = 200, 100
FRAME = np.zeros((H, W, 3), np.uint8)


def _corners(box):
    return (box.x_center - box.width / 2, box.y_center - box.height / 2,
            box.x_center + box.width / 2, box.y_center + box.height / 2)


class TestMerge:
    a = (0.10, 0.10, 0.50, 0.50)
    b = (0.12, 0.10, 0.54, 0.50)         # IoU with a ≈ 0.86
    far = (0.70, 0.60, 0.90, 0.90)

    def test_nms_keeps_the_most_confident_box(self):
        merged = merge_objects(
            [make_object("cat", self.a, 0.6), make_object("cat", self.b, 0.9)], W, H, "nms",
        )
        assert len(merged) == 1
        assert merged[0].box.confidence == pytest.approx(0.9)
        assert _corners(merged[0].box) == pytest.approx(self.b, abs=1e-5)

    def test_nmm_merges_into_the_enclosing_box(self):
        merged = merge_objects(
            [make_object("cat", self.a, 0.6), make_object("cat", self.b, 0.9)], W, H, "nmm",
        )
        assert len(merged) == 1
        assert _corners(merged[0].box) == pytest.approx((0.10, 0.10, 0.54, 0.50), abs=1e-5)

    @pytest.mark.parametrize("strategy", ["nms", "nmm"])
    def test_separate_objects_survive(self, strategy):
        objects = [make_object("cat", self.a), make_object("cat", self.far)]
        assert len(merge_objects(objects, W, H, strategy)) == 2

    @pytest.mark.parametrize("strategy", ["nms", "nmm"])
    def test_iou_threshold_decides_what_overlaps(self, strategy):
        objects = [make_object("cat", self.a, 0.6), make_object("cat", self.b, 0.9)]
        assert len(merge_objects(objects, W, H, strategy, iou=0.95)) == 2
        assert len(merge_objects(objects, W, H, strategy, iou=0.50)) == 1

    @pytest.mark.parametrize("strategy", ["nms", "nmm"])
    def test_classes_only_mix_when_class_agnostic(self, strategy):
        objects = [make_object("cat", self.a, 0.6, 0), make_object("dog", self.b, 0.9, 1)]
        assert len(merge_objects(objects, W, H, strategy)) == 2
        merged = merge_objects(objects, W, H, strategy, class_agnostic=True)
        assert [o.box.class_name for o in merged] == ["dog"]

    def test_synonyms_and_clashing_ids_count_as_one_class(self):
        # id 3 means different things to the two models
        objects = [
            make_object("motorbike", self.a, 0.6, 3), make_object("motorcycle", self.b, 0.9, 4),
            make_object("car", self.far, 0.8, 3),
        ]
        merged = merge_objects(objects, W, H)
        assert sorted(o.box.class_name for o in merged) == ["car", "motorcycle"]
        assert len({o.box.class_id for o in merged}) == 2

    def test_nms_winner_without_outline_takes_the_suppressed_one(self):
        merged = merge_objects(
            [make_object("cat", self.a, 0.6, polygon=True), make_object("cat", self.b, 0.9)],
            W, H, "nms",
        )
        (poly,) = merged[0].polygons
        assert poly.confidence == merged[0].box.confidence
        assert poly.points[0] == pytest.approx(self.a[:2])

    def test_nmm_unites_the_outlines(self):
        merged = merge_objects(
            [make_object("cat", self.a, 0.6, polygon=True),
             make_object("cat", self.b, 0.9, polygon=True)], W, H, "nmm",
        )
        mask = polygons_to_mask(merged[0].polygons, W, H)
        xs = np.where(mask.any(axis=0))[0]
        assert xs.min() == pytest.approx(0.10 * W, abs=1)
        assert xs.max() == pytest.approx(0.54 * W, abs=1)

    def test_empty_input_and_unknown_strategy(self):
        assert merge_objects([], W, H) == []
        with pytest.raises(ValueError, match="strategy"):
            merge_objects([make_object("cat", self.a)], W, H, "average")


class TestDetector:
    box = (0.1, 0.1, 0.5, 0.5)

    @pytest.fixture
    def members(self):
        return {
            "boxes": FakeDetector([make_object("cat", self.box, 0.9, 5)], segments=False),
            "masks": FakeDetector([make_object("cat", self.box, 0.7, 2, polygon=True)]),
            "text": FakeDetector([make_object("vest", (0.6, 0.6, 0.9, 0.9), 0.8, 0, polygon=True)],
                                 prompted=True),
        }

    @pytest.fixture
    def ensemble(self, members):
        return EnsembleDetector(0.5, 0.4, factory=lambda model_id, *_: members[model_id])

    def test_members_are_combined(self, ensemble):
        ensemble.configure(["boxes", "masks", "text"])
        ensemble.load("ensemble")
        (objects,) = ensemble.predict_batch([FRAME])
        assert sorted(o.box.class_name for o in objects) == ["cat", "vest"]
        assert all(len(o.polygons) == 1 for o in objects)
        assert ensemble.supports_segmentation
        assert sorted(ensemble.class_names.values()) == ["cat", "vest"]

    def test_thresholds_prompts_and_polygon_flag_reach_the_members(self, ensemble, members):
        ensemble.set_prompts(["vest"])
        ensemble.configure(["boxes", "text"], "nmm", 0.6)
        ensemble.confidence = 0.25
        ensemble.load("ensemble")
        ensemble.detect(FRAME)
        assert members["text"].confidence == 0.25 and members["text"].iou == 0.4
        assert members["text"].prompts == ["vest"] and members["boxes"].prompts == []
        assert members["text"].polygon_requests == [False]
        assert members["text"].loaded_ids == ["text"]

    def test_unreadable_frames_keep_their_slot(self, ensemble):
        ensemble.configure(["boxes", "masks"])
        assert [len(r) for r in ensemble.predict_batch([None, FRAME])] == [0, 1]

    def test_reconfiguring_keeps_loaded_members(self, members):
        created = []

        def factory(model_id, *_):
            created.append(model_id)
            return members[model_id]

        ensemble = EnsembleDetector(factory=factory)
        ensemble.configure(["boxes", "masks"])
        ensemble.configure(["masks", "text"])
        assert created == ["boxes", "masks", "text"]

    def test_needs_members(self, ensemble):
        assert ensemble.is_loaded() is False
        with pytest.raises(ValueError, match="model"):
            ensemble.load("ensemble")
