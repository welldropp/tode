"""
ui/qt_canvas.py
────────────────
PySide6 annotation canvas. Displays a frame (letterboxed) and supports:

  • view mode    — click a box or polygon to select it (click again to reach
                   the one underneath) and drag it to move it. A box has 8
                   resize handles. On a polygon, drag a vertex to reshape it,
                   double-click an edge to add a vertex, right-click a vertex
                   to delete it
  • draw mode    — click-drag to draw a new bounding box
  • polygon mode — click to place vertices, double-click to close, Esc cancels

All box / polygon coordinates the canvas emits and consumes are NORMALISED
([0, 1]) so they map 1-to-1 onto the core BoundingBox / PolygonAnnotation
models regardless of the displayed scale.
"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

# Modes
VIEW, DRAW, POLYGON = "view", "draw", "polygon"

_HANDLE = 7          # half-size of a resize handle, in pixels
_VERTEX = 4          # radius of a polygon vertex
_EDGE   = 6          # how close to a line a click counts as on it
_BODY   = -1         # drag target: the whole shape instead of a handle / vertex
_PALETTE = [
    "#00ff88", "#ff5a5a", "#4da6ff", "#ffb14d", "#c86bff",
    "#ffe14d", "#4dffd6", "#ff7ac0", "#9dff4d", "#4d7aff",
]


def _class_color(class_id: int) -> QColor:
    return QColor(_PALETTE[class_id % len(_PALETTE)])


class AnnotationCanvas(QWidget):
    """Interactive annotation surface (bounding boxes + polygons)."""

    boxDrawn      = Signal(float, float, float, float)  # cx, cy, w, h (norm)
    boxEdited     = Signal(int, float, float, float, float)
    boxSelected   = Signal(int)                          # -1 = deselect
    polygonDrawn  = Signal(object)                       # list[(nx, ny)]
    polygonEdited   = Signal(int)
    polygonSelected = Signal(int)
    openRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._pixmap: QPixmap | None = None
        self._img_w = 0
        self._img_h = 0

        self._mode = VIEW
        self._boxes: list = []       # list[BoundingBox]
        self._polys: list = []       # list[PolygonAnnotation]
        self._selected = -1          # index into _boxes
        self._selected_poly = -1     # index into _polys; at most one of the two is set
        self._poly_opacity = 0.35

        # interaction state
        self._drag_start: QPointF | None = None
        self._drag_cur:   QPointF | None = None
        self._active_handle: int | None = None   # box handle / polygon vertex, or _BODY
        self._dragged = False                    # the pointer moved since the press
        self._on_edge = False                    # the press landed on a polygon edge
        self._poly_points: list[tuple[float, float]] = []  # normalized, in progress

    # ── public API ────────────────────────────────────────────────────────────
    def set_mode(self, mode: str) -> None:
        self._mode = mode
        if mode != POLYGON:
            self._poly_points = []
        if mode != VIEW:
            self._selected = self._selected_poly = -1
        self.update()

    def mode(self) -> str:
        return self._mode

    def set_image_bgr(self, bgr) -> None:
        if bgr is None:
            self._pixmap = None
            self._img_w = self._img_h = 0
        else:
            self._img_h, self._img_w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)
            qimg = QImage(rgb.data, self._img_w, self._img_h,
                          3 * self._img_w, QImage.Format.Format_RGB888)
            self._pixmap = QPixmap.fromImage(qimg.copy())
        self.update()

    def set_boxes(self, boxes: list, selected: int = -1) -> None:
        self._boxes = list(boxes)
        self.set_selected(selected)

    def set_polygons(self, polys: list, selected: int = -1) -> None:
        self._polys = list(polys)
        self.set_selected_polygon(selected)

    def set_selected(self, index: int) -> None:
        """Select a box; -1 clears the box selection."""
        self._selected = index if 0 <= index < len(self._boxes) else -1
        if self._selected >= 0:
            self._selected_poly = -1
        self._active_handle = None
        self.update()

    def set_selected_polygon(self, index: int) -> None:
        """Select a polygon; -1 clears the polygon selection."""
        self._selected_poly = index if 0 <= index < len(self._polys) else -1
        if self._selected_poly >= 0:
            self._selected = -1
        self._active_handle = None
        self.update()

    def set_polygon_opacity(self, value: float) -> None:
        self._poly_opacity = max(0.0, min(1.0, value))
        self.update()

    def clear(self) -> None:
        self._boxes, self._polys, self._poly_points = [], [], []
        self._selected = self._selected_poly = -1
        self.update()

    # ── coordinate mapping (widget ↔ normalized) ───────────────────────────────
    def _display_rect(self) -> QRectF:
        """Letterboxed rectangle where the image is painted, in widget coords."""
        if not self._img_w or not self._img_h:
            return QRectF(0, 0, self.width(), self.height())
        scale = min(self.width() / self._img_w, self.height() / self._img_h)
        dw, dh = self._img_w * scale, self._img_h * scale
        return QRectF((self.width() - dw) / 2, (self.height() - dh) / 2, dw, dh)

    def _to_norm(self, p: QPointF) -> tuple[float, float]:
        r = self._display_rect()
        if r.width() <= 0 or r.height() <= 0:
            return 0.0, 0.0
        nx = (p.x() - r.left()) / r.width()
        ny = (p.y() - r.top()) / r.height()
        return min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0)

    def _to_widget(self, nx: float, ny: float) -> QPointF:
        r = self._display_rect()
        return QPointF(r.left() + nx * r.width(), r.top() + ny * r.height())

    def _box_widget_rect(self, box) -> QRectF:
        tl = self._to_widget(box.x_center - box.width / 2, box.y_center - box.height / 2)
        br = self._to_widget(box.x_center + box.width / 2, box.y_center + box.height / 2)
        return QRectF(tl, br)

    def _handle_points(self, rect: QRectF) -> list[QPointF]:
        lft, top, rgt, bot = rect.left(), rect.top(), rect.right(), rect.bottom()
        mx, my = (lft + rgt) / 2, (top + bot) / 2
        # order: 0 TL,1 TM,2 TR,3 MR,4 BR,5 BM,6 BL,7 ML
        return [
            QPointF(lft, top), QPointF(mx, top), QPointF(rgt, top), QPointF(rgt, my),
            QPointF(rgt, bot), QPointF(mx, bot), QPointF(lft, bot), QPointF(lft, my),
        ]

    # ── painting ────────────────────────────────────────────────────────────
    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#14141f"))
        if self._pixmap is None:
            p.setPen(QColor("#666688"))
            p.setFont(QFont("Sans", 12))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Open a video, image, or folder to begin\n(click here or use the toolbar)")
            p.end()
            return

        rect = self._display_rect()
        p.drawPixmap(rect.toRect(), self._pixmap)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # polygons (committed)
        for i, poly in enumerate(self._polys):
            self._paint_polygon(p, poly, i == self._selected_poly)

        # polygon in progress
        if self._mode == POLYGON and self._poly_points:
            pen = QPen(QColor("#ffe14d"), 2, Qt.PenStyle.DashLine)
            p.setPen(pen)
            pts = [self._to_widget(nx, ny) for nx, ny in self._poly_points]
            for i in range(1, len(pts)):
                p.drawLine(pts[i - 1], pts[i])
            for pt in pts:
                p.setBrush(QBrush(QColor("#ffe14d")))
                p.drawEllipse(pt, 3, 3)

        # boxes
        for i, box in enumerate(self._boxes):
            self._paint_box(p, box, i == self._selected)

        # box being drawn
        if self._mode == DRAW and self._drag_start and self._drag_cur:
            pen = QPen(QColor("#00ff88"), 2, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(self._drag_start, self._drag_cur).normalized())
        p.end()

    def _paint_box(self, p: QPainter, box, selected: bool) -> None:
        rect = self._box_widget_rect(box)
        color = _class_color(box.class_id)
        p.setPen(QPen(color, 3 if selected else 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect)

        self._paint_label(p, rect.topLeft(), box, color)

        if selected:
            p.setBrush(QBrush(QColor("#ffffff")))
            p.setPen(QPen(color, 1))
            for hp in self._handle_points(rect):
                p.drawRect(QRectF(hp.x() - _HANDLE, hp.y() - _HANDLE, 2 * _HANDLE, 2 * _HANDLE))

    def _paint_label(self, p: QPainter, anchor: QPointF, item, color: QColor) -> None:
        """Class name and score, above *anchor*, or below it at the top edge."""
        label = f"{item.class_name}"
        if item.confidence < 1.0:
            label += f" {item.confidence:.2f}"
        p.setFont(QFont("Sans", 8, QFont.Weight.Bold))
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(label) + 8
        th = fm.height() + 2
        top = anchor.y() - th if anchor.y() - th >= 0 else anchor.y()
        p.fillRect(QRectF(anchor.x(), top, tw, th), color)
        p.setPen(QColor("#101018"))
        p.drawText(QRectF(anchor.x() + 4, top, tw, th), Qt.AlignmentFlag.AlignVCenter, label)

    def _paint_polygon(self, p: QPainter, poly, selected: bool) -> None:
        if len(poly.points) < 2:
            return
        color = _class_color(poly.class_id)
        points = [self._to_widget(nx, ny) for nx, ny in poly.points]
        fill = QColor(color)
        fill.setAlphaF(self._poly_opacity)
        p.setBrush(QBrush(fill))
        p.setPen(QPen(color, 3 if selected else 2))
        p.drawPolygon(QPolygonF(points))

        if selected:
            p.setBrush(QBrush(QColor("#ffffff")))
            p.setPen(QPen(color, 1))
            for pt in points:
                p.drawEllipse(pt, _VERTEX, _VERTEX)
        if selected or not self._boxes:       # otherwise the boxes carry the labels
            self._paint_label(p, min(points, key=lambda pt: pt.y()), poly, color)

    # ── mouse / keyboard ──────────────────────────────────────────────────────
    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            if event.button() == Qt.MouseButton.RightButton:
                if self._mode == POLYGON:
                    self._poly_points = []
                    self.update()
                elif self._mode == VIEW:
                    self._delete_vertex(QPointF(event.position()))
            return
        pos = QPointF(event.position())

        if self._pixmap is None:
            self.openRequested.emit()
            return

        if self._mode == DRAW:
            self._drag_start = pos
            self._drag_cur = pos
        elif self._mode == POLYGON:
            self._poly_points.append(self._to_norm(pos))
            self.update()
        else:  # VIEW — select / begin edit
            self._begin_view_interaction(pos)

    def _begin_view_interaction(self, pos: QPointF) -> None:
        self._active_handle = None
        self._drag_start = pos
        self._dragged = self._on_edge = False

        # handles of the current selection take priority over everything else
        if self._selected >= 0:
            rect = self._box_widget_rect(self._boxes[self._selected])
            for hi, hp in enumerate(self._handle_points(rect)):
                if abs(pos.x() - hp.x()) <= _HANDLE and abs(pos.y() - hp.y()) <= _HANDLE:
                    self._active_handle = hi
                    return
        elif self._selected_poly >= 0:
            self._active_handle = self._vertex_at(pos)
            if self._active_handle is not None:
                return
            self._on_edge = self._edge_at(pos) is not None

        hits = self._shapes_at(pos)
        if self._selection() in hits or self._on_edge:
            self._active_handle = _BODY
        else:
            self._select_shape(hits[0] if hits else None)

    # ── selection and hit-testing ─────────────────────────────────────────────
    def _selection(self) -> tuple[str, int] | None:
        if self._selected >= 0:
            return "box", self._selected
        if self._selected_poly >= 0:
            return "polygon", self._selected_poly
        return None

    def _select_shape(self, shape: tuple[str, int] | None) -> None:
        kind, index = shape or ("box", -1)
        if kind == "polygon":
            self.set_selected_polygon(index)
            self.polygonSelected.emit(index)
        else:
            self._selected_poly = -1
            self.set_selected(index)
            self.boxSelected.emit(index)

    def _shapes_at(self, pos: QPointF) -> list[tuple[str, int]]:
        """Shapes under *pos*, topmost first. Polygons go before the boxes around
        them, except on the border of a box."""
        borders, inside = [], []
        for i in reversed(range(len(self._boxes))):
            rect = self._box_widget_rect(self._boxes[i])
            if rect.contains(pos):
                inner = rect.adjusted(_EDGE, _EDGE, -_EDGE, -_EDGE)
                (inside if inner.contains(pos) else borders).append(("box", i))
        polygons = [
            ("polygon", i) for i in reversed(range(len(self._polys)))
            if self._polygon_widget_shape(i).containsPoint(pos, Qt.FillRule.OddEvenFill)
        ]
        return borders + polygons + inside

    def _polygon_widget_shape(self, index: int) -> QPolygonF:
        return QPolygonF([self._to_widget(nx, ny) for nx, ny in self._polys[index].points])

    def _vertex_at(self, pos: QPointF) -> int | None:
        """Vertex of the selected polygon under *pos*."""
        points = self._polys[self._selected_poly].points
        distances = [(self._to_widget(*pt) - pos).manhattanLength() for pt in points]
        nearest = min(range(len(points)), key=distances.__getitem__, default=None)
        return nearest if nearest is not None and distances[nearest] <= 2 * _VERTEX else None

    def _edge_at(self, pos: QPointF) -> int | None:
        """Edge of the selected polygon under *pos*, named by its first vertex."""
        shape = self._polygon_widget_shape(self._selected_poly)
        for i in range(shape.count()):
            a, b = shape.at(i), shape.at((i + 1) % shape.count())
            ab = b - a
            length_sq = QPointF.dotProduct(ab, ab)
            t = QPointF.dotProduct(pos - a, ab) / length_sq if length_sq else 0.0
            offset = pos - (a + ab * min(max(t, 0.0), 1.0))
            if QPointF.dotProduct(offset, offset) <= _EDGE ** 2:
                return i
        return None

    def _insert_vertex(self, pos: QPointF) -> None:
        if self._selected_poly < 0 or self._vertex_at(pos) is not None:
            return
        edge = self._edge_at(pos)
        if edge is not None:
            self._polys[self._selected_poly].points.insert(edge + 1, self._to_norm(pos))
            self.polygonEdited.emit(self._selected_poly)
            self.update()

    def _delete_vertex(self, pos: QPointF) -> None:
        if self._selected_poly < 0:
            return
        points = self._polys[self._selected_poly].points
        vertex = self._vertex_at(pos)
        if vertex is not None and len(points) > 3:
            points.pop(vertex)
            self.polygonEdited.emit(self._selected_poly)
            self.update()

    def mouseMoveEvent(self, event):
        pos = QPointF(event.position())
        if self._mode == DRAW and self._drag_start:
            self._drag_cur = pos
            self.update()
        elif self._mode == VIEW and self._active_handle is not None and self._drag_start:
            if self._selected_poly >= 0:
                self._apply_polygon_drag(pos)
            else:
                self._apply_edit_drag(pos)
            self._dragged = True

    def _apply_polygon_drag(self, pos: QPointF) -> None:
        points = self._polys[self._selected_poly].points
        if self._active_handle != _BODY:
            points[self._active_handle] = self._to_norm(pos)
        else:
            (x0, y0), (x1, y1) = self._to_norm(self._drag_start), self._to_norm(pos)
            xs, ys = [x for x, _ in points], [y for _, y in points]
            # stop at the image border instead of deforming the outline
            dx = min(max(x1 - x0, -min(xs)), 1.0 - max(xs))
            dy = min(max(y1 - y0, -min(ys)), 1.0 - max(ys))
            points[:] = [(x + dx, y + dy) for x, y in points]
            self._drag_start = pos
        self.update()

    def _apply_edit_drag(self, pos: QPointF) -> None:
        box = self._boxes[self._selected]
        nx1 = box.x_center - box.width / 2
        ny1 = box.y_center - box.height / 2
        nx2 = box.x_center + box.width / 2
        ny2 = box.y_center + box.height / 2
        cx, cy = self._to_norm(pos)

        h = self._active_handle
        if h == _BODY:
            pnx, pny = self._to_norm(self._drag_start)
            dx, dy = cx - pnx, cy - pny
            nx1 += dx
            nx2 += dx
            ny1 += dy
            ny2 += dy
            self._drag_start = pos
        else:
            if h in (0, 6, 7):      # left edge
                nx1 = cx
            if h in (2, 3, 4):      # right edge
                nx2 = cx
            if h in (0, 1, 2):      # top edge
                ny1 = cy
            if h in (4, 5, 6):      # bottom edge
                ny2 = cy

        nx1, nx2 = sorted((max(0.0, nx1), min(1.0, nx2)))
        ny1, ny2 = sorted((max(0.0, ny1), min(1.0, ny2)))
        box.x_center = (nx1 + nx2) / 2
        box.y_center = (ny1 + ny2) / 2
        box.width = max(1e-4, nx2 - nx1)
        box.height = max(1e-4, ny2 - ny1)
        self.update()

    def mouseReleaseEvent(self, event):
        if self._mode == DRAW and self._drag_start and self._drag_cur:
            nx1, ny1 = self._to_norm(self._drag_start)
            nx2, ny2 = self._to_norm(self._drag_cur)
            self._drag_start = self._drag_cur = None
            if abs(nx2 - nx1) > 0.005 and abs(ny2 - ny1) > 0.005:
                cx, cy = (nx1 + nx2) / 2, (ny1 + ny2) / 2
                w, h = abs(nx2 - nx1), abs(ny2 - ny1)
                self.boxDrawn.emit(cx, cy, w, h)
            self.update()
        elif self._mode == VIEW and self._active_handle is not None:
            on_body = self._active_handle == _BODY
            self._active_handle = None
            self._drag_start = None
            if not self._dragged:
                hits = self._shapes_at(QPointF(event.position()))
                if on_body and not self._on_edge and self._selection() in hits:
                    # a second click reaches the next shape under the cursor
                    self._select_shape(hits[(hits.index(self._selection()) + 1) % len(hits)])
            elif self._selected_poly >= 0:
                self.polygonEdited.emit(self._selected_poly)
            else:
                b = self._boxes[self._selected]
                self.boxEdited.emit(self._selected, b.x_center, b.y_center, b.width, b.height)

    def mouseDoubleClickEvent(self, event):
        if self._mode == POLYGON and len(self._poly_points) >= 3:
            pts = list(self._poly_points)
            self._poly_points = []
            self.polygonDrawn.emit(pts)
            self.update()
        elif self._mode == VIEW:
            self._insert_vertex(QPointF(event.position()))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._mode == POLYGON:
            self._poly_points = []
            self.update()
        else:
            super().keyPressEvent(event)
