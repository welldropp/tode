"""Mask → polygon conversion (core.segmentation)."""
import cv2
import numpy as np
import pytest

from core.segmentation import (
    mask_to_annotations,
    mask_to_polygons,
    polygons_to_mask,
    simplify_polygon,
)
from utils.config import POLYGON_MAX_POINTS


def _iou(a, b):
    return (a & b).sum() / (a | b).sum()


def _circle(h=300, w=400, center=(200, 150), radius=100):
    return cv2.circle(np.zeros((h, w), np.uint8), center, radius, 1, -1).astype(bool)


def test_annotation_is_normalised_and_labelled():
    mask = np.zeros((100, 200), bool)
    mask[20:80, 50:150] = True
    (poly,) = mask_to_annotations(mask, 7, "zebra", 0.8)
    assert (poly.class_id, poly.class_name, poly.confidence) == (7, "zebra", 0.8)
    xs, ys = zip(*poly.points, strict=True)
    # width and height differ, so swapped axes would show up here
    assert min(xs) == pytest.approx(0.25, abs=0.01) and max(xs) == pytest.approx(0.75, abs=0.01)
    assert min(ys) == pytest.approx(0.20, abs=0.02) and max(ys) == pytest.approx(0.80, abs=0.02)


def test_outline_is_editable_yet_accurate():
    mask = _circle()
    polygons = mask_to_annotations(mask, 0, "ball", 0.9)
    assert len(polygons) == 1
    assert 8 <= len(polygons[0].points) <= POLYGON_MAX_POINTS
    assert _iou(polygons_to_mask(polygons, 400, 300), mask) > 0.97


def test_vertex_count_is_capped_on_ragged_outlines():
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    radii = np.where(np.arange(720) % 4 < 2, 200, 150)
    star = np.stack([300 + radii * np.cos(angles), 300 + radii * np.sin(angles)], axis=1)
    assert len(simplify_polygon(star.astype(np.int32), max_points=40)) <= 40


def test_holes_do_not_become_polygons():
    mask = _circle()
    mask[130:170, 180:220] = False
    assert len(mask_to_polygons(mask)) == 1


def test_split_object_keeps_large_parts_and_drops_specks():
    mask = np.zeros((100, 200), bool)
    mask[10:90, 10:80] = True          # two halves of an object behind a pole
    mask[10:90, 100:160] = True
    mask[2:5, 190:193] = True          # speck
    assert len(mask_to_polygons(mask)) == 2


@pytest.mark.parametrize("filled", [(), (5, 5)])
def test_empty_or_single_pixel_mask_gives_nothing(filled):
    mask = np.zeros((20, 20), bool)
    if filled:
        mask[filled] = True
    assert mask_to_polygons(mask) == []
