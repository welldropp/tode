# Architecture

`tode` is a **PySide6 desktop app** (plus an optional FastAPI web server) on top of
a fully headless core. The package layout mirrors the runtime layers — the UI
never reaches into another UI module's internals, and the headless layers never
import Qt.

```
┌─────────────────────────────────────────────────────────────────┐
│  ui/        PySide6 — qt_main_window, model_panel, qt_canvas     │  ← display layer
├─────────────────────────────────────────────────────────────────┤
│  core/      annotation_manager, auto_annotator, exporter,        │
│             detectors/, segmentation, tracker, loaders           │  ← headless app logic
├─────────────────────────────────────────────────────────────────┤
│  storage/   label_storage (YOLO/JSON), frame_storage             │  ← persistence
├─────────────────────────────────────────────────────────────────┤
│  models/    BoundingBox, PolygonAnnotation, FrameAnnotation      │  ← pure types
│  utils/     config, image_utils, logger                          │  ← shared helpers
└─────────────────────────────────────────────────────────────────┘
```

## Detection backends

```
ModelPanel ──▶ AnnotationOptions ──▶ DetectWorker (QThread)
                                          │
                                          ▼
              AnnotationManager ──▶ AutoAnnotator ──▶ BaseDetector
                    │                 (facade, lock)    ├─ RTDetrDetector
                    ▼                                   ├─ RFDetrDetector
     FrameAnnotation.apply_detections                   ├─ GroundedSamDetector
        (boxes and / or polygons)                       └─ EnsembleDetector ──▶ the others
```

| Backend | Models | Library | Returns |
|---|---|---|---|
| `rtdetr_detector` | RT-DETR / RT-DETRv2 | `transformers` | boxes |
| `rfdetr_detector` | RF-DETR, RF-DETR-Seg | `rfdetr` | boxes, or boxes and polygons |
| `grounded_sam_detector` | Grounding DINO + SAM 2.1 | `transformers` | boxes and polygons for text prompts |
| `ensemble_detector` | any of the above | `supervision` | merged boxes and polygons |

- `core.auto_annotator.AutoAnnotator` is the facade every caller uses. The model
  id decides the backend (`core.model_catalog`, `core.detectors.factory`).
  Loading and inference share one lock, so a model is never swapped while
  another thread is using it.
- `AnnotationOptions` is immutable: the UI builds one per run and hands it to the
  worker thread, so changing a control never affects a run in progress.
- Backends return `DetectedObject`s: a box plus zero or more outline parts.
  `FrameAnnotation.apply_detections` applies the two output toggles.
  `with_polygons=False` is passed down so that backends can skip segmentation.
- torch, transformers, rfdetr and supervision are imported **lazily** inside the
  methods, so importing a backend stays cheap and a missing package only matters
  when its model is used. The error then says what to install.
- Weights are downloaded on first use and cached. No API keys are involved.
  HuggingFace models are pinned to a commit in `utils.config.HF_REVISIONS`; to
  move to a newer version, change the commit there. A custom model that is not
  listed uses its latest version.

### Adding a backend

1. Implement `BaseDetector` in `core/detectors/`. Override `predict_batch` and
   `supports_segmentation` if it produces polygons, `set_prompts` if it takes text.
2. List its model ids in `utils/config.py` (HuggingFace ones in `HF_REVISIONS` too) and its family in `core/model_catalog.py`.
3. Create it in `core/detectors/factory.py`.

### Masks to polygons

`core.segmentation` turns a mask into polygons with `supervision.mask_to_polygons`,
then makes them editable: holes are filled (the YOLO-seg format cannot store
them), specks are dropped, and outlines are simplified to 80 vertices at most.
The limits are the `POLYGON_*` constants in `utils/config.py`.

### Class names and ids

Backends disagree on both: RT-DETR says `motorbike`, RF-DETR says `motorcycle`
and numbers classes 1–90 with gaps, and Grounding DINO numbers its prompts from
zero. `AnnotationManager.class_ids` is the single list of a project. Detections
are relabelled through `core.class_names.resolve_class`, which matches synonyms
and never gives two classes the same id.

## Why these models

All of them, code and weights, are **Apache-2.0**, and `supervision` is MIT, so
nothing restricts downstream products. The RF-DETR XL / 2XL detection weights are
under a different license and are therefore not offered.

`supervision` is pinned below 0.31, which removed the ByteTrack tracker that
`core.tracker` uses.

## Note on the YOLO *format*

The YOLO **dataset format** (`class cx cy w h`, normalised) is retained for
export/import and on-disk labels. It is the de-facto standard training layout
and is independent of the detector.

## Packaging

The desktop app ships as a WEKA-style installer (PyInstaller bundle wrapped in
an Inno Setup wizard on Windows; a tarball on Linux). See `packaging/README.md`.
