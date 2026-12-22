# Development

## Local setup

```bash
git clone https://github.com/tedo001/tode.1.git
cd tode.1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-test.txt
```

The `requirements-test.txt` variant intentionally omits `torch` / `transformers`
/ `PySide6` so it installs in seconds and is fine for headless CI. The detector
tests stub the models, so no heavy ML deps are needed to run the suite. With the
full `requirements.txt` installed, the desktop UI tests run too, offscreen.

## Tests

```bash
pytest tests/ -v
```

Tests are split per-module:

| File                          | Layer covered                                        |
|-------------------------------|------------------------------------------------------|
| `tests/test_models.py`        | `models.annotation_model` — BoundingBox, FrameAnnotation |
| `tests/test_storage.py`       | `storage.{label_storage,frame_storage}`              |
| `tests/test_exporter.py`      | `core.exporter` — YOLO + COCO export                  |
| `tests/test_detectors.py`     | `core.auto_annotator` facade + RT-DETR routing (stub) |
| `tests/test_segmentation.py`  | `core.segmentation` — mask to polygon conversion     |
| `tests/test_rfdetr_detector.py` | RF-DETR backend (stubbed `rfdetr`)                 |
| `tests/test_grounded_sam_detector.py` | Prompt handling, box to polygon refinement   |
| `tests/test_ensemble_detector.py` | NMS / NMM merging, ensemble members              |
| `tests/test_auto_annotation.py` | Options, output toggles, class ids, manager, tracking |
| `tests/test_qt_ui.py`         | Model panel, canvas editing, detection flow (needs PySide6) |
| `tests/test_loaders.py`       | `core.{image_loader,image_frame_extractor}`          |
| `tests/test_image_utils.py`   | `utils.image_utils` — drawing, resizing               |
| `tests/test_config.py`        | `utils.config` defaults                              |

All tests are headless; they don't open a display, a webcam, or load real model
weights.

## Lint

```bash
ruff check .
```

Ruff is pinned in CI so a new ruff release can't break a previously
green build — bump the pin in `.github/workflows/ci.yml` deliberately.

## Docker

The repository root `Dockerfile` builds the default GUI-capable image used
by `docker-compose.yml` (and a `web` stage for the FastAPI server). CPU and GPU
variants live under `docker/` — see `docker/README.md` for build commands and
the trade-offs of each. To build the desktop installer instead, see
`packaging/README.md`.
