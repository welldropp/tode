"""Grounding DINO + SAM 2 backend: prompt handling and box → polygon refinement."""
import sys

import numpy as np
import pytest

from core.class_names import clean_prompts, parse_prompts
from core.detectors.grounded_sam_detector import (
    GroundedSamDetector,
    prompt_spans,
    prompt_to_caption,
)
from core.model_catalog import FAMILY_MODELS, GROUNDED_SAM

H, W = 100, 200


class TestPrompts:
    @pytest.mark.parametrize("text", [
        "hard hat, safety vest", "hard hat; safety vest;", "hard hat. safety vest.",
        "  hard   hat ,\nsafety vest, Hard Hat",
    ])
    def test_typed_prompts_are_split_and_deduplicated(self, text):
        assert parse_prompts(text) == ["hard hat", "safety vest"]

    def test_dots_inside_a_name_do_not_split(self):
        assert parse_prompts("5.56 round, no.4 bolt") == ["5.56 round", "no.4 bolt"]

    def test_blank_prompts_are_dropped(self):
        assert parse_prompts(" , . ;") == []
        assert clean_prompts(["", "  ", "--", "cat"]) == ["cat"]

    def test_caption_format(self):
        assert prompt_to_caption(["Hard Hat", "cat"]) == "hard hat. cat."

    def test_separators_inside_a_name_cannot_split_the_caption(self):
        assert prompt_to_caption(["No.4 bolt?", "cat"]).count(".") == 2

    def test_spans_follow_the_separators(self):
        # [CLS] hard hat . cat . [SEP]
        assert prompt_spans([101, 11, 12, 1012, 13, 1012, 102], 1012) == [(1, 3), (4, 5)]


class _WordTokenizer:
    """One token per word, plus one per full stop."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.replace(".", " .").split()}


def _with_tokenizer(detector):
    detector._dino_processor = type("P", (), {"tokenizer": _WordTokenizer()})()
    return detector


def test_long_class_lists_are_split_over_several_captions():
    detector = _with_tokenizer(GroundedSamDetector())
    detector.set_prompts([f"class{i}" for i in range(300)])      # two tokens each
    chunks = detector._prompt_chunks()
    assert [i for chunk in chunks for i in chunk] == list(range(300))
    assert max(map(len, chunks)) * 2 <= 254
    detector.set_prompts(["cat", "dog"])
    assert detector._prompt_chunks() == [[0, 1]]


@pytest.fixture
def detector():
    """Detector whose two networks are replaced by fixed outputs."""
    det = GroundedSamDetector(confidence=0.4, iou=0.5)
    det._dino = object()
    det.segment_calls = []

    def ground(rgb):
        # two overlapping "vest" boxes, and one "hard hat"
        return (
            np.array([[20, 40, 60, 90], [22, 41, 61, 90], [100, 10, 140, 30]], np.float32),
            np.array([0.8, 0.5, 0.7], np.float32),
            np.array([1, 1, 0]),
        )

    def segment(rgb, xyxy):
        det.segment_calls.append(xyxy)
        masks = np.zeros((len(xyxy), H, W), bool)
        for mask, (x1, y1, x2, y2) in zip(masks, xyxy.astype(int), strict=True):
            mask[y1:y2, x1:x2] = True
        return list(masks)

    det._ground, det._segment = ground, segment
    det.set_prompts(["Hard hat", "vest"])
    return det


@pytest.fixture
def frame():
    return np.zeros((H, W, 3), np.uint8)


def test_boxes_are_labelled_with_the_prompt(detector, frame):
    (objects,) = detector.predict_batch([frame])
    found = {o.box.class_name: o.box for o in objects}
    assert set(found) == {"Hard hat", "vest"}           # as typed, duplicates merged
    assert found["vest"].class_id == 1 and found["vest"].confidence == pytest.approx(0.8)
    assert detector.class_names == {0: "Hard hat", 1: "vest"}


def test_sam_refines_each_kept_box_into_a_polygon(detector, frame):
    (objects,) = detector.predict_batch([frame])
    assert len(detector.segment_calls[0]) == 2          # only boxes that survived NMS
    for obj in objects:
        (poly,) = obj.polygons
        assert poly.class_name == obj.box.class_name
        xs = [x for x, _ in poly.points]
        assert min(xs) == pytest.approx(obj.box.x_center - obj.box.width / 2, abs=0.01)


def test_boxes_only_never_runs_sam(detector, frame):
    (objects,) = detector.predict_batch([frame], with_polygons=False)
    assert len(objects) == 2 and not any(o.polygons for o in objects)
    assert len(detector.detect(frame)) == 2
    assert detector.segment_calls == []


def test_no_prompts_is_an_error(detector, frame):
    detector.set_prompts([" "])
    with pytest.raises(ValueError, match="prompt"):
        detector.predict_batch([frame])


def test_unreadable_frame_gives_nothing(detector):
    assert detector.predict_batch([None]) == [[]]


@pytest.mark.parametrize("model_id", FAMILY_MODELS[GROUNDED_SAM])
def test_missing_packages_explain_how_to_install(monkeypatch, model_id):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="pip install"):
        GroundedSamDetector().load(model_id)


def test_scores_are_assigned_to_the_right_prompt():
    """The real scoring code, fed with hand-made token logits."""
    torch = pytest.importorskip("torch")

    ids = torch.tensor([[101, 11, 12, 1012, 13, 1012, 102]])      # hard hat . vest .
    logits = torch.full((1, 3, 256), -10.0)
    logits[0, 0, 2] = 2.0            # query 0: "hat"
    logits[0, 1, 4] = 3.0            # query 1: "vest"
    logits[0, 2, 3] = 5.0            # query 2: only the separator, so no class
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.4], [0.25, 0.5, 0.1, 0.2], [0.5, 0.5, 1.0, 1.0]]])

    class _Batch(dict):
        def to(self, _device):
            return self

    class _Processor:
        tokenizer = _WordTokenizer()

        def __call__(self, images, text, return_tensors):
            assert text == "hard hat. vest."
            return _Batch(input_ids=ids)

    _Processor.tokenizer.convert_tokens_to_ids = lambda token: 1012
    det = GroundedSamDetector(confidence=0.4)
    det._dino_processor = _Processor()
    det._dino = lambda input_ids: type("Out", (), {"logits": logits, "pred_boxes": boxes})()
    det.set_prompts(["hard hat", "vest"])

    xyxy, scores, labels = det._ground(np.zeros((H, W, 3), np.uint8))
    assert labels.tolist() == [0, 1]
    assert xyxy[0].tolist() == pytest.approx([80, 30, 120, 70])
    assert scores[1] == pytest.approx(0.9526, abs=1e-3)
