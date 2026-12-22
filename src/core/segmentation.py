"""
core/segmentation.py
─────────────────────
Conversion between pixel masks and editable, normalised polygons, built on
``supervision.mask_to_polygons``.

A raw mask outline has a vertex every few pixels, which nobody can edit by hand,
so outlines are simplified and capped at ``POLYGON_MAX_POINTS`` vertices.
"""
from __future__ import annotations

import cv2
import numpy as np

from models.annotation_model import PolygonAnnotation
from utils.config import POLYGON_MAX_POINTS, POLYGON_MIN_PART_RATIO, POLYGON_TOLERANCE


def _area(polygon: np.ndarray) -> float:
    return cv2.contourArea(polygon.astype(np.int32))


def simplify_polygon(polygon: np.ndarray, max_points: int = POLYGON_MAX_POINTS) -> np.ndarray:
    """Reduce an ``(N, 2)`` pixel outline to at most *max_points* vertices."""
    import supervision as sv

    contour = polygon.reshape(-1, 1, 2).astype(np.int32)
    epsilon = POLYGON_TOLERANCE * cv2.arcLength(contour, True)
    simple = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(simple) < 3:
        simple = polygon
    if len(simple) > max_points:
        simple = sv.approximate_polygon(simple, percentage=1 - max_points / len(simple))
    return simple


def mask_to_polygons(mask: np.ndarray, max_points: int = POLYGON_MAX_POINTS) -> list[np.ndarray]:
    """
    Outline a boolean ``(H, W)`` mask as simplified pixel polygons, largest first.

    Holes are filled, because the YOLO-seg label format cannot represent them,
    and specks much smaller than the main region are dropped. Separate large
    regions, such as an object split by a pole, are all kept.
    """
    import supervision as sv

    outlines = sorted(sv.mask_to_polygons(np.asarray(mask, dtype=bool)), key=_area, reverse=True)
    if not outlines or _area(outlines[0]) <= 0:
        return []

    min_area = POLYGON_MIN_PART_RATIO * _area(outlines[0])
    kept: list[np.ndarray] = []
    for outline in outlines:
        if _area(outline) < min_area:
            break
        # supervision reports holes as outlines of their own, inside the region.
        x, y = map(float, outline[0])
        if any(cv2.pointPolygonTest(outer.astype(np.int32), (x, y), False) >= 0 for outer in kept):
            continue
        kept.append(outline)
    return [simplify_polygon(outline, max_points) for outline in kept]


def mask_to_annotations(
    mask: np.ndarray, class_id: int, class_name: str, confidence: float,
) -> list[PolygonAnnotation]:
    """Convert a boolean ``(H, W)`` mask to normalised ``PolygonAnnotation`` parts."""
    h, w = mask.shape[:2]
    return [
        PolygonAnnotation(
            class_id   = class_id,
            class_name = class_name,
            points     = [(float(x) / w, float(y) / h) for x, y in polygon],
            confidence = confidence,
        )
        for polygon in mask_to_polygons(mask)
    ]


def polygons_to_mask(polygons: list[PolygonAnnotation], img_w: int, img_h: int) -> np.ndarray:
    """Rasterise normalised polygons into one boolean ``(H, W)`` mask."""
    canvas = np.zeros((img_h, img_w), dtype=np.uint8)
    for poly in polygons:
        points = np.round(np.array(poly.points) * (img_w, img_h)).astype(np.int32)
        cv2.fillPoly(canvas, [points], 1)
    return canvas.astype(bool)
