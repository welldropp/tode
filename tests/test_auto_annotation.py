"""Auto-annotation pipeline: options, model catalogue, output toggles, class ids."""
import threading
import time

import numpy as np
import pytest

from core.annotation_options import AnnotationOptions
from core.auto_annotator import AutoAnnotator
from core.class_names import canonical_name, resolve_class
from core.detectors.ensemble_detector import EnsembleDetector
from core.detectors.factory import create_detector
from core.model_catalog import (
    ALL_MODELS,
    ENSEMBLE,
    FAMILY_MODELS,
    GROUNDED_SAM,
    RFDETR,
    RTDETR,
    model_family,
    supports_segmentation,
    uses_prompts,
)
from models.annotation_model import BoundingBox, FrameAnnotation, PolygonAnnotation
from tests.conftest import FakeDetector, make_object

FRAME = np.zeros((60, 80, 3), np.uint8)
TRIANGLE = [(0.1, 0.1), (0.4, 0.1), (0.2, 0.4)]


class TestCatalogue:
    @pytest.mark.parametrize(("family", "backend"), [
        (RTDETR, "RTDetrDetector"), (RFDETR, "RFDetrDetector"),
        (GROUNDED_SAM, "GroundedSamDetector"),
    ])
    def test_every_model_gets_its_backend(self, family, backend):
        for model_id in FAMILY_MODELS[family]:
            assert model_family(model_id) == family
            assert type(create_detector(model_id, 0.5, 0.5)).__name__ == backend

    def test_ensemble_and_custom_ids(self):
        assert model_family("ensemble") == ENSEMBLE
        assert isinstance(create_detector("ensemble", 0.5, 0.5), EnsembleDetector)
        assert model_family("someone/finetuned-rtdetr") == RTDETR
        assert model_family("rfdetr-seg") == RFDETR and supports_segmentation("rfdetr-seg")
        assert len(set(ALL_MODELS)) == len(ALL_MODELS)

    def test_capabilities(self):
        assert not supports_segmentation("rfdetr-large")
        assert not supports_segmentation("PekingU/rtdetr_r50vd")
        assert supports_segmentation("grounded-sam2-tiny") and uses_prompts("grounded-sam2-tiny")
        assert not supports_segmentation("ensemble", ("PekingU/rtdetr_r50vd", "rfdetr-base"))
        assert supports_segmentation("ensemble", ("PekingU/rtdetr_r50vd", "rfdetr-seg-nano"))
        assert uses_prompts("ensemble", ("rfdetr-base", "grounded-sam2-tiny"))


class TestOptions:
    @pytest.mark.parametrize(("options", "fragment"), [
        ({"output_boxes": False, "output_polygons": False}, "Enable"),
        ({"model_id": "ensemble", "ensemble_members": ("rfdetr-base",)}, "two models"),
        ({"model_id": "grounded-sam2-tiny"}, "prompts"),
        ({"model_id": "rfdetr-base", "output_boxes": False}, "only produces bounding boxes"),
    ])
    def test_impossible_runs_are_explained(self, options, fragment):
        assert fragment in AnnotationOptions(**options).problem()

    @pytest.mark.parametrize("options", [
        {},
        {"model_id": "rfdetr-seg-preview", "output_boxes": False},
        {"model_id": "grounded-sam2-tiny", "prompts": ("vest",)},
        {"model_id": "ensemble", "ensemble_members": ("rfdetr-base", "rfdetr-seg-nano")},
    ])
    def test_valid_runs(self, options):
        assert AnnotationOptions(**options).problem() is None


class TestClassNames:
    def test_synonyms(self):
        assert canonical_name("Traffic_Light ") == "traffic light"
        assert canonical_name("motorbike") == canonical_name("Motorcycle")

    def test_ids_are_never_shared(self):
        ids = {"helmet": 0}
        assert resolve_class(ids, "person", 0) == ("person", 1)     # 0 is taken
        assert resolve_class(ids, "zebra", 22) == ("zebra", 22)     # free, so kept
        assert resolve_class(ids, "Person", 5) == ("person", 1)     # same class
        assert resolve_class(ids, "vest") == ("vest", 23)
        assert len(set(ids.values())) == len(ids)


class TestOutputToggles:
    """FrameAnnotation.apply_detections."""

    @pytest.fixture
    def annotation(self):
        ann = FrameAnnotation(0, "frame_000000.png")
        ann.add_box(BoundingBox(1, "mine", 0.5, 0.5, 0.1, 0.1))
        ann.add_box(BoundingBox(2, "auto", 0.5, 0.5, 0.1, 0.1, 0.6))
        ann.add_polygon(PolygonAnnotation(1, "mine", TRIANGLE))
        ann.add_polygon(PolygonAnnotation(2, "auto", TRIANGLE, 0.6))
        return ann

    objects = [make_object("new", (0.1, 0.1, 0.5, 0.5), polygon=True)]

    def _names(self, ann):
        return [b.class_name for b in ann.boxes], [p.class_name for p in ann.polygons]

    @pytest.mark.parametrize(("boxes", "polygons", "expected"), [
        (True, True, (["new"], ["new"])),
        (True, False, (["new"], ["mine"])),
        (False, True, (["mine"], ["new"])),
        (False, False, (["mine"], ["mine"])),
    ])
    def test_each_output_is_independent(self, annotation, boxes, polygons, expected):
        annotation.apply_detections(self.objects, boxes, polygons)
        assert self._names(annotation) == expected

    def test_annotated_flag_follows(self):
        ann = FrameAnnotation(0, "x.png")
        ann.apply_detections(self.objects, False, True)
        assert ann.is_annotated
        ann.apply_detections([], True, True)
        assert not ann.is_annotated


class TestFacade:
    def _annotator(self, detector):
        annotator = AutoAnnotator()
        annotator._detector = detector
        return annotator

    def test_configure_switches_backend_and_passes_settings(self, monkeypatch):
        backends = {}

        def factory(model_id, confidence, iou):
            return backends.setdefault(model_id, FakeDetector(prompted=True))

        monkeypatch.setattr("core.auto_annotator.create_detector", factory)
        annotator = AutoAnnotator()
        annotator.configure(AnnotationOptions(
            model_id="grounded-sam2-tiny", confidence=0.3, iou=0.7, prompts=("vest",),
        ))
        backend = backends["grounded-sam2-tiny"]
        assert (backend.confidence, backend.iou) == (0.3, 0.7)
        assert annotator.prompts == ["vest"] and backend.loaded_ids == ["grounded-sam2-tiny"]
        assert annotator.model_id == "grounded-sam2-tiny"

        # another checkpoint of the same family reuses the backend object
        annotator.configure(AnnotationOptions(model_id="grounded-sam2-base", prompts=("vest",)))
        assert backend.loaded_ids[-1] == "grounded-sam2-base"

    def test_ensemble_settings_reach_the_backend(self, monkeypatch):
        monkeypatch.setattr(EnsembleDetector, "load", lambda self, model_id: None)
        annotator = AutoAnnotator()
        annotator.configure(AnnotationOptions(
            model_id="ensemble", ensemble_members=("PekingU/rtdetr_r18vd", "rfdetr-seg-nano"),
            ensemble_strategy="nmm", ensemble_iou=0.7, class_agnostic=True,
        ))
        backend = annotator._detector
        assert list(backend._members) == ["PekingU/rtdetr_r18vd", "rfdetr-seg-nano"]
        assert (backend.strategy, backend.merge_iou, backend.class_agnostic) == ("nmm", 0.7, True)

    def test_failed_batch_is_retried_frame_by_frame(self):
        class Picky(FakeDetector):
            def predict_batch(self, frames, with_polygons=True):
                if len(frames) > 1:
                    raise RuntimeError("out of memory")
                return super().predict_batch(frames, with_polygons)

        annotator = self._annotator(Picky([make_object("cat", (0, 0, 0.5, 0.5))]))
        assert [len(r) for r in annotator.predict_frames([FRAME, None, FRAME])] == [1, 0, 1]

    def test_single_frame_errors_are_not_hidden(self):
        class Broken(FakeDetector):
            def predict_batch(self, frames, with_polygons=True):
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            self._annotator(Broken()).predict_frames([FRAME])

    def test_model_is_not_swapped_during_inference(self):
        events = []

        class Slow(FakeDetector):
            def predict_batch(self, frames, with_polygons=True):
                events.append("start")
                time.sleep(0.05)
                events.append("end")
                return [[] for _ in frames]

            def load(self, model_path):
                events.append("load")
                super().load(model_path)

        annotator = self._annotator(Slow())
        annotator.load()
        runs = [threading.Thread(target=annotator.predict_frames, args=([FRAME],))
                for _ in range(3)]
        runs.append(threading.Thread(target=annotator.reload, args=("PekingU/rtdetr_r18vd",)))
        for thread in runs:
            thread.start()
        for thread in runs:
            thread.join()
        assert events.count("load") == 2
        starts = [i for i, e in enumerate(events) if e == "start"]
        assert len(starts) == 3 and all(events[i + 1] == "end" for i in starts)


class TestManager:
    """End to end through AnnotationManager, on a real image folder."""

    @pytest.fixture
    def detector(self):
        return FakeDetector([
            make_object("zebra", (0.1, 0.1, 0.5, 0.5), 0.9, 22, polygon=True),
            make_object("car", (0.6, 0.6, 0.9, 0.9), 0.8, 2, polygon=True),
        ])

    @pytest.mark.parametrize(("boxes", "polygons"), [(1, 1), (1, 0), (0, 1)])
    def test_toggles_on_one_frame_and_on_all(self, open_project, detector, boxes, polygons):
        manager = open_project(detector)
        flags = {"output_boxes": bool(boxes), "output_polygons": bool(polygons)}
        ann = manager.auto_annotate_frame(0, **flags)
        assert (len(ann.boxes), len(ann.polygons)) == (2 * boxes, 2 * polygons)
        manager.auto_annotate_all(**flags)
        assert manager.annotated_count == 3
        for index in manager.all_frame_indices():
            ann = manager.get_annotation(index)
            assert (len(ann.boxes), len(ann.polygons)) == (2 * boxes, 2 * polygons)
        # the backend is told, so it can skip the segmentation work
        assert set(detector.polygon_requests) == {bool(polygons)}

    def test_box_model_leaves_manual_polygons_alone(self, open_project):
        manager = open_project(
            FakeDetector([make_object("cat", (0, 0, 0.5, 0.5))], segments=False)
        )
        manager.add_polygon(0, PolygonAnnotation(0, "cat", TRIANGLE))
        ann = manager.auto_annotate_frame(0)
        assert len(ann.boxes) == 1 and len(ann.polygons) == 1

    def test_labels_survive_save_and_reload(self, open_project, detector):
        manager = open_project(detector)
        manager.auto_annotate_frame(1)
        manager.save_annotations()
        ann = open_project().get_annotation(1)
        assert [b.class_name for b in ann.boxes] == ["zebra", "car"]
        assert [p.class_name for p in ann.polygons] == ["zebra", "car"]
        assert ann.polygons[0].points[0] == pytest.approx((0.1, 0.1))

    def test_cleared_frames_stay_empty_after_reload(self, open_project, detector):
        manager = open_project(detector)
        manager.auto_annotate_all()
        manager.save_annotations()
        manager.auto_annotate_frame(0, output_polygons=False)     # polygons switched off
        manager.clear_frame(1)
        manager.save_annotations()
        reloaded = open_project()
        assert len(reloaded.get_annotation(0).boxes) == 2
        assert reloaded.get_annotation(0).polygons == []
        assert not reloaded.get_annotation(1).is_annotated
        assert len(reloaded.get_annotation(2).polygons) == 2

    def test_unannotated_frames_are_not_written(self, open_project, detector, workspace):
        manager = open_project(detector)
        manager.auto_annotate_frame(0)
        manager.save_annotations()
        written = {p.name for p in (workspace / "labels" / "shots").glob("frame_*")}
        assert written == {"frame_000000.txt", "frame_000000.seg.txt"}

    def test_class_ids_do_not_clash_between_models(self, open_project, detector):
        manager = open_project(detector)
        manager.class_id_for("helmet")                         # the user's class: id 0
        manager.auto_annotate_frame(0)
        # a second model that numbers its classes from zero
        manager.detector._detector = FakeDetector(
            [make_object("vest", (0, 0, 0.3, 0.3), 0.9, 0, polygon=True),
             make_object("Zebra", (0.5, 0.5, 0.9, 0.9), 0.9, 1, polygon=True)],
        )
        ann = manager.auto_annotate_frame(1)
        assert manager.class_ids["helmet"] == 0 and manager.class_ids["zebra"] == 22
        assert [(b.class_name, b.class_id) for b in ann.boxes] == [("vest", 23), ("zebra", 22)]
        assert [(p.class_name, p.class_id) for p in ann.polygons] == [("vest", 23), ("zebra", 22)]

    def test_saved_ids_are_kept_when_a_project_is_reopened(self, open_project, detector):
        manager = open_project(detector)
        manager.add_box(0, BoundingBox(manager.class_id_for("helmet"), "helmet", .5, .5, .1, .1))
        manager.save_annotations()
        reopened = open_project(FakeDetector([make_object("person", (0, 0, 0.5, 0.5), 0.9, 0)]))
        ann = reopened.auto_annotate_frame(1)
        assert reopened.class_ids["helmet"] == 0
        assert ann.boxes[0].class_id != 0

    def test_only_the_users_classes_are_offered_as_prompts(self, open_project, detector):
        manager = open_project(detector)
        manager.class_id_for("helmet")
        manager.auto_annotate_frame(0)
        assert manager.manual_classes() == ["helmet"]          # not the model's vocabulary
        manager.class_id_for("zebra")                          # now the user asked for it
        assert manager.manual_classes() == ["helmet", "zebra"]

    def test_tracking_keeps_polygons_with_their_boxes(self, open_project, detector):
        manager = open_project(detector)
        manager.auto_annotate_all(track=True)
        tracked = [manager.get_annotation(i) for i in manager.all_frame_indices()]
        assert any(ann.boxes for ann in tracked)
        for ann in tracked:
            assert [b.class_name for b in ann.boxes] == [p.class_name for p in ann.polygons]
            assert all(b.track_id is not None for b in ann.boxes)
