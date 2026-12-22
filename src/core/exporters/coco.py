"""
core/exporters/coco.py
────────────────────────
Export annotations in COCO JSON format.
"""
from __future__ import annotations

import json
import os

from core.exporters.base import BaseExporter


def _polygon_area(points: list[tuple[float, float]]) -> float:
    """Shoelace area."""
    pairs = zip(points, points[1:] + points[:1], strict=True)
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in pairs)) / 2


def _bounds(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _owner(polygon: dict, boxes: list[dict]) -> int | None:
    """Index of the box *polygon* outlines: same class, tightest fit around it."""
    x1, y1, x2, y2 = _bounds(polygon["points"])
    area = (x2 - x1) * (y2 - y1)
    best, best_iou = None, 0.0
    for i, box in enumerate(boxes):
        if box["class_id"] != polygon["class_id"]:
            continue
        w = min(x2, box["cx"] + box["w"] / 2) - max(x1, box["cx"] - box["w"] / 2)
        h = min(y2, box["cy"] + box["h"] / 2) - max(y1, box["cy"] - box["h"] / 2)
        inter = max(w, 0.0) * max(h, 0.0)
        iou = inter / (area + box["w"] * box["h"] - inter) if inter else 0.0
        if inter >= 0.8 * area and iou > best_iou:
            best, best_iou = i, iou
    return best


class COCOExporter(BaseExporter):
    """Export to a single ``annotations.json`` in COCO format."""

    def export(self) -> int:
        categories = [
            {"id": i, "name": n, "supercategory": "object"}
            for i, n in enumerate(self.class_names)
        ]
        images   = []
        anns     = []
        ann_id   = 0
        img_id   = 0
        count    = 0

        for lbl_file in self._label_files():
            stem  = os.path.splitext(lbl_file)[0]
            img_w, img_h = 640, 640  # fallback if image not found

            for ext in (".jpg", ".jpeg", ".png", ".bmp"):
                img_path = os.path.join(self.images_dir, stem + ext)
                if os.path.isfile(img_path):
                    try:
                        from PIL import Image  # type: ignore
                        with Image.open(img_path) as im:
                            img_w, img_h = im.size
                    except Exception:  # nosec B110
                        pass
                    break

            images.append({"id": img_id, "file_name": stem + ".jpg", "width": img_w, "height": img_h})

            rows = self._parse_label_file(lbl_file)
            outlines: list[list[list[tuple[float, float]]]] = [[] for _ in rows]
            for polygon in self._parse_polygon_file(stem):
                owner = _owner(polygon, rows)
                if owner is None:             # polygon without a box of its own
                    x1, y1, x2, y2 = _bounds(polygon["points"])
                    rows.append({
                        "class_id": polygon["class_id"],
                        "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2, "w": x2 - x1, "h": y2 - y1,
                    })
                    outlines.append([polygon["points"]])
                else:
                    outlines[owner].append(polygon["points"])

            for row, parts in zip(rows, outlines, strict=True):
                x = (row["cx"] - row["w"] / 2) * img_w
                y = (row["cy"] - row["h"] / 2) * img_h
                w = row["w"] * img_w
                h = row["h"] * img_h
                anns.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": row["class_id"],
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "area": round(
                        sum(map(_polygon_area, parts)) * img_w * img_h if parts else w * h, 2,
                    ),
                    "segmentation": [
                        [round(v, 2) for px, py in part for v in (px * img_w, py * img_h)]
                        for part in parts
                    ],
                    "iscrowd": 0,
                })
                ann_id += 1
                count  += 1

            img_id += 1

        payload = {
            "info":        {"description": "tode export"},
            "categories":  categories,
            "images":      images,
            "annotations": anns,
        }
        out_path = os.path.join(self.output_dir, "annotations.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return count
