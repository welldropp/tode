"""Desktop UI: model panel, canvas editing, and the detection flow (offscreen)."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.model_catalog import ENSEMBLE, GROUNDED_SAM, RFDETR, RTDETR  # noqa: E402
from core.settings import Settings  # noqa: E402
from models.annotation_model import BoundingBox, PolygonAnnotation  # noqa: E402
from tests.conftest import FakeDetector, make_object  # noqa: E402
from ui.dialogs.class_manager import ClassManagerDialog  # noqa: E402
from ui.dialogs.dataset_health import compute_health  # noqa: E402
from ui.model_panel import ModelPanel  # noqa: E402
from ui.qt_canvas import AnnotationCanvas  # noqa: E402
from ui.qt_main_window import TodeMainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _choose(panel, family):
    panel.family_combo.setCurrentIndex(panel.family_combo.findData(family))


# ── model panel ───────────────────────────────────────────────────────────────

@pytest.fixture
def classes():
    return []


@pytest.fixture
def panel(app, workspace, classes):
    return ModelPanel(Settings(), lambda: classes)


class TestModelPanel:
    def test_each_family_shows_its_own_controls(self, panel):
        expected = {        # checkpoint, ensemble, prompts
            RTDETR: (True, False, False), RFDETR: (True, False, False),
            GROUNDED_SAM: (True, False, True), ENSEMBLE: (False, True, False),
        }
        for family, visible in expected.items():
            _choose(panel, family)
            assert tuple(
                not w.isHidden()
                for w in (panel.checkpoint_combo, panel.ensemble_box, panel.prompt_box)
            ) == visible
            assert panel.options().family == family
        panel.member_checks[GROUNDED_SAM].setChecked(True)
        assert not panel.prompt_box.isHidden()

    def test_output_toggles_are_independent(self, panel):
        _choose(panel, RFDETR)
        for boxes in (True, False):
            for polygons in (True, False):
                panel.boxes_check.setChecked(boxes)
                panel.polygons_check.setChecked(polygons)
                opts = panel.options()
                assert (opts.output_boxes, opts.output_polygons) == (boxes, polygons)

    def test_polygon_toggle_needs_a_model_that_segments(self, panel):
        _choose(panel, RTDETR)
        assert not panel.polygons_check.isEnabled() and not panel.hint.isHidden()
        _choose(panel, RFDETR)
        assert panel.polygons_check.isEnabled() and panel.polygons_check.isChecked()
        panel.checkpoint_combo.setCurrentIndex(panel.checkpoint_combo.findData("rfdetr-large"))
        assert not panel.polygons_check.isEnabled()

    def test_prompts_fall_back_to_the_class_list(self, panel, classes):
        _choose(panel, GROUNDED_SAM)
        assert panel.options().problem()
        classes[:] = ["helmet", "vest"]
        panel.refresh_classes()
        assert panel.prompt_edit.placeholderText() == "helmet, vest"
        assert panel.options().prompts == ("helmet", "vest")
        panel.prompt_edit.setText("crane, ladder")
        assert panel.options().prompts == ("crane", "ladder")

    def test_ensemble_options(self, panel):
        _choose(panel, ENSEMBLE)
        for check in panel.member_checks.values():
            check.setChecked(True)
        panel.strategy_combo.setCurrentIndex(panel.strategy_combo.findData("nmm"))
        panel.merge_iou_spin.setValue(0.7)
        panel.conf_spin.setValue(0.3)
        opts = panel.options()
        assert opts.model_id == "ensemble" and len(opts.ensemble_members) == 3
        assert (opts.ensemble_strategy, opts.ensemble_iou, opts.confidence) == ("nmm", 0.7, 0.3)
        assert opts.can_segment and opts.needs_prompts

    def test_checkpoint_is_remembered_per_family(self, panel):
        _choose(panel, RFDETR)
        panel.checkpoint_combo.setCurrentIndex(panel.checkpoint_combo.findData("rfdetr-seg-large"))
        _choose(panel, RTDETR)
        assert panel.options().model_id.startswith("PekingU/")
        _choose(panel, RFDETR)
        assert panel.options().model_id == "rfdetr-seg-large"

    @pytest.mark.parametrize("family", [RTDETR, RFDETR, GROUNDED_SAM, ENSEMBLE])
    def test_settings_round_trip(self, panel, family):
        _choose(panel, family)
        panel.member_checks[GROUNDED_SAM].setChecked(True)
        panel.prompt_edit.setText("crane, ladder")
        panel.boxes_check.setChecked(False)
        panel.conf_spin.setValue(0.25)
        panel.store_settings()
        panel._settings.save()
        assert ModelPanel(Settings(), list).options() == panel.options()

    def test_custom_checkpoint_from_settings(self, app, workspace):
        settings = Settings()
        settings.set("checkpoint", "someone/finetuned-rtdetr")
        assert ModelPanel(settings, list).options().model_id == "someone/finetuned-rtdetr"


# ── canvas ────────────────────────────────────────────────────────────────────

class TestCanvas:
    @pytest.fixture
    def canvas(self, app):
        canvas = AnnotationCanvas()
        canvas.resize(800, 600)
        canvas.set_image_bgr(np.zeros((600, 800, 3), np.uint8))     # 1:1, no letterbox
        self.box = BoundingBox(0, "cat", 0.5, 0.5, 0.5, 0.5)
        square = [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]
        self.poly = PolygonAnnotation(0, "cat", square)
        canvas.set_boxes([self.box])
        canvas.set_polygons([self.poly])
        self.edits, self.selected = [], []
        canvas.polygonEdited.connect(self.edits.append)
        canvas.polygonSelected.connect(lambda i: self.selected.append(("polygon", i)))
        canvas.boxSelected.connect(lambda i: self.selected.append(("box", i)))
        return canvas

    def _at(self, x, y):
        return QPoint(round(x * 800), round(y * 600))

    def _click(self, canvas, x, y, button=Qt.MouseButton.LeftButton):
        QTest.mouseClick(canvas, button, pos=self._at(x, y))

    def _drag(self, canvas, start, end):
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=self._at(*start))
        # QTest.mouseMove sends no pressed button on every platform, so build the event
        pos = QPointF(self._at(*end))
        QApplication.sendEvent(canvas, QMouseEvent(
            QEvent.Type.MouseMove, pos, canvas.mapToGlobal(pos), Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        ))
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=self._at(*end))

    def test_click_selects_polygon_then_the_box_around_it(self, canvas):
        self._click(canvas, 0.5, 0.5)
        self._click(canvas, 0.5, 0.5)
        self._click(canvas, 0.5, 0.5)
        self._click(canvas, 0.05, 0.05)
        assert self.selected == [("polygon", 0), ("box", 0), ("polygon", 0), ("box", -1)]
        self._click(canvas, 0.3, 0.3)            # inside the box, outside the polygon
        assert self.selected[-1] == ("box", 0)

    def test_drag_vertex(self, canvas):
        canvas.set_selected_polygon(0)
        self._drag(canvas, (0.4, 0.4), (0.3, 0.35))
        assert self.poly.points[0] == pytest.approx((0.3, 0.35))
        assert self.poly.points[1:] == [(0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]
        assert self.edits == [0]

    def test_drag_body_stops_at_the_border(self, canvas):
        canvas.set_selected_polygon(0)
        self._drag(canvas, (0.5, 0.5), (0.6, 0.5))
        assert self.poly.points[0] == pytest.approx((0.5, 0.4))
        self._drag(canvas, (0.6, 0.5), (0.99, 0.5))
        xs = [x for x, _ in self.poly.points]
        assert max(xs) == pytest.approx(1.0) and max(xs) - min(xs) == pytest.approx(0.2)

    def test_double_click_on_an_edge_adds_a_vertex(self, canvas):
        canvas.set_selected_polygon(0)
        self._click(canvas, 0.5, 0.4)
        QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=self._at(0.5, 0.4))
        assert len(self.poly.points) == 5
        assert self.poly.points[1] == pytest.approx((0.5, 0.4))
        assert self.edits == [0]

    def test_right_click_removes_a_vertex_but_keeps_a_triangle(self, canvas):
        canvas.set_selected_polygon(0)
        self._click(canvas, 0.6, 0.6, Qt.MouseButton.RightButton)
        assert self.poly.points == [(0.4, 0.4), (0.6, 0.4), (0.4, 0.6)]
        self._click(canvas, 0.4, 0.4, Qt.MouseButton.RightButton)
        assert len(self.poly.points) == 3

    def test_only_one_shape_is_selected(self, canvas):
        canvas.set_selected(0)
        canvas.set_selected_polygon(0)
        assert (canvas._selected, canvas._selected_poly) == (-1, 0)
        canvas.set_selected(0)
        assert (canvas._selected, canvas._selected_poly) == (0, -1)

    def test_malformed_polygon_does_not_break_clicks(self, canvas):
        canvas.set_polygons([PolygonAnnotation(0, "broken", [])], selected=0)
        self._click(canvas, 0.5, 0.5)
        assert not canvas.grab().isNull()


# ── main window ───────────────────────────────────────────────────────────────

class TestMainWindow:
    @pytest.fixture
    def detector(self):
        return FakeDetector([
            make_object("zebra", (0.1, 0.1, 0.5, 0.5), 0.9, 22, polygon=True),
            make_object("car", (0.6, 0.6, 0.9, 0.9), 0.8, 2, polygon=True),
        ])

    @pytest.fixture
    def window(self, app, open_project, detector, monkeypatch):
        monkeypatch.setattr("core.auto_annotator.create_detector", lambda *_: detector)
        window = TodeMainWindow()
        window._on_loaded(open_project(detector))
        yield window
        window.close()

    def _detect(self, window, run):
        run()
        assert window._worker.wait(5000)
        for _ in range(3):
            QApplication.processEvents()       # deliver the worker's signals
        assert not window._busy

    @pytest.mark.parametrize(("boxes", "polygons"), [(1, 1), (1, 0), (0, 1)])
    def test_detect_respects_the_toggles(self, window, detector, boxes, polygons):
        _choose(window.model_panel, RFDETR)
        window.model_panel.boxes_check.setChecked(bool(boxes))
        window.model_panel.polygons_check.setChecked(bool(polygons))
        self._detect(window, window._run_detect)
        ann = window._current_ann()
        assert (len(ann.boxes), len(ann.polygons)) == (2 * boxes, 2 * polygons)
        assert window.box_list.count() == 2 * (boxes + polygons)
        assert (len(window.canvas._boxes), len(window.canvas._polys)) == (2 * boxes, 2 * polygons)
        assert detector.loaded_ids == ["rfdetr-seg-preview"]

    def test_detect_all(self, window):
        _choose(window.model_panel, RFDETR)
        self._detect(window, window._run_detect_all)
        assert window.manager.annotated_count == 3

    def test_impossible_run_is_refused_with_a_reason(self, window, monkeypatch):
        shown = []
        monkeypatch.setattr(
            "ui.qt_main_window.QMessageBox.information", lambda *args: shown.append(args[2]),
        )
        _choose(window.model_panel, GROUNDED_SAM)
        window._run_detect()
        assert window._worker is None and "prompts" in shown[0]

    def test_drawing_a_class_makes_it_a_prompt(self, window):
        _choose(window.model_panel, GROUNDED_SAM)
        window.class_edit.setText("helmet")
        window._on_polygon_drawn([(0.1, 0.1), (0.2, 0.1), (0.1, 0.2)])
        assert window.model_panel.options().prompts == ("helmet",)
        assert window.model_panel.options().problem() is None

    def test_list_covers_boxes_then_polygons(self, window):
        _choose(window.model_panel, RFDETR)
        self._detect(window, window._run_detect)
        window.box_list.setCurrentRow(3)                       # second polygon
        assert (window.canvas._selected, window.canvas._selected_poly) == (-1, 1)
        window._delete_selected()
        ann = window._current_ann()
        assert [p.class_name for p in ann.polygons] == ["zebra"] and len(ann.boxes) == 2
        window.box_list.setCurrentRow(0)
        window._delete_selected()
        assert [b.class_name for b in ann.boxes] == ["car"] and len(ann.polygons) == 1
        window._clear_frame()
        assert window.box_list.count() == 0 and not window.canvas._polys

    def test_canvas_selection_is_mirrored_in_the_list(self, window):
        _choose(window.model_panel, RFDETR)
        self._detect(window, window._run_detect)
        window.canvas.polygonSelected.emit(1)
        assert window.box_list.currentRow() == 3
        window.canvas.boxSelected.emit(-1)
        assert window.box_list.currentRow() == -1

    def test_class_manager_covers_polygons(self, window, monkeypatch):
        _choose(window.model_panel, RFDETR)
        self._detect(window, window._run_detect)
        dialog = ClassManagerDialog(window, window.manager, window._class_ids)
        assert dialog._counts() == {22: 2, 2: 2}
        monkeypatch.setattr("ui.dialogs.class_manager.QInputDialog.getText",
                            lambda *a, **k: ("horse", True))
        dialog.table.selectRow(1)                              # rows are sorted by id
        dialog._rename()
        ann = window._current_ann()
        assert ann.polygons[0].class_name == ann.boxes[0].class_name == "horse"
        monkeypatch.setattr("ui.dialogs.class_manager.QInputDialog.getItem",
                            lambda *a, **k: ("car", True))
        dialog._merge()
        assert {item.class_id for item in (*ann.boxes, *ann.polygons)} == {2}

    def test_health_counts_polygon_only_frames(self, window):
        window._on_polygon_drawn([(0.1, 0.1), (0.2, 0.1), (0.1, 0.2)])
        health = compute_health(window.manager)
        assert health["polygons"] == 1 and health["empty_frames"] == 2
        assert health["class_counts"] == {"object": 1}

    def test_export_names_match_the_class_ids(self, window, workspace):
        _choose(window.model_panel, RFDETR)
        self._detect(window, window._run_detect)
        window.manager.save_annotations()
        out = workspace / "export"
        window._run_export({"format": "yolo", "out_dir": str(out), "split": (100, 0, 0)})
        yaml = (out / "data.yaml").read_text()
        assert "nc: 23" in yaml and "22: zebra" in yaml and "2: car" in yaml
        assert (out / "labels_seg" / "frame_000000.txt").exists()

    @pytest.mark.parametrize(("name", "opened"), [
        ("clip.MP4", ("video", "clip.MP4")), ("photo.jpg", ("image", "photo.jpg")),
        ("shots", ("image_folder", "shots")), ("notes.txt", None),
    ])
    def test_dropped_files_are_opened(self, window, image_folder, monkeypatch, name, opened):
        calls = []
        monkeypatch.setattr("ui.qt_main_window.QInputDialog.getInt", lambda *a: (1, True))
        monkeypatch.setattr(
            window, "_start_load",
            lambda kind, path, step=1: calls.append((kind, os.path.basename(path))),
        )
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(image_folder.parent / name))])
        copy, left = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton
        keys = Qt.KeyboardModifier.NoModifier
        enter = QDragEnterEvent(QPoint(50, 50), copy, mime, left, keys)
        QApplication.sendEvent(window, enter)
        assert enter.isAccepted()
        QApplication.sendEvent(window, QDropEvent(QPointF(50, 50), copy, mime, left, keys))
        assert calls == []                      # deferred until the drop has returned
        QApplication.processEvents()
        assert calls == ([opened] if opened else [])

    def test_choices_are_restored_on_the_next_start(self, window):
        _choose(window.model_panel, ENSEMBLE)
        window.model_panel.boxes_check.setChecked(False)
        window.close()
        options = TodeMainWindow().model_panel.options()
        assert options.family == ENSEMBLE and not options.output_boxes
