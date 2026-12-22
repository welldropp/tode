# tode

A fast, open-source annotation tool for video frames and images — bounding boxes, polygon segmentation, and image classification. Auto-annotate with RT-DETR, RF-DETR, Grounding DINO + SAM 2, or an ensemble of them, all running locally. Ships as a PySide6 desktop app with a one-click installer, plus a web server for multi-user workflows.

![tode desktop app: an ensemble of RT-DETR, RF-DETR and Grounding DINO + SAM 2 outputs bounding boxes and segmentation polygons in one pass](docs/images/tode_screenshot.png)

<sub>One **Detect Frame** click with the ensemble. "thatched roof" is not a class the detectors were trained on; it was found from the text prompt. Photo: [Taronga Zoo, Sydney 2007](https://www.flickr.com/photos/96147639@N00/363931462) by Rob Chandler, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), annotations added.</sub>

---

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Quick Start](#quick-start)
- [Desktop App](#desktop-app)
  - [Opening a Source](#opening-a-source)
  - [Annotation Types](#annotation-types)
  - [Keyboard Shortcuts](#keyboard-shortcuts)
  - [Exporting](#exporting)
- [Auto-Annotation Models](#auto-annotation-models)
  - [RT-DETR](#rt-detr)
  - [RF-DETR](#rf-detr)
  - [Grounding DINO + SAM 2](#grounding-dino--sam-2)
  - [Ensemble](#ensemble)
- [Simultaneous BBox & Polygon Controls](#simultaneous-bbox--polygon-controls)
- [Web Server](#web-server)
  - [Starting the Server](#starting-the-server)
  - [REST API](#rest-api)
- [Performance](#performance)
- [Output Structure](#output-structure)
- [Project Structure](#project-structure)
- [Running Tests](#running-tests)
- [Docker](#docker)
- [License](#license)

---

## Features

**Auto-annotation**
- **RT-DETR** — fast bounding boxes for the 80 COCO classes
- **RF-DETR** — bounding boxes, or instance segmentation with the `rfdetr-seg-*` checkpoints
- **Grounding DINO + SAM 2** — zero-shot: finds whatever you name in a text prompt or in your class list, and outlines it
- **Ensemble** — runs several models and merges their results with NMS or NMM, with adjustable confidence and IoU
- **Boxes, polygons, or both in one pass** — two independent output toggles
- Masks become simplified polygons (80 vertices at most) that you can edit by hand
- Optional ByteTrack tracking when detecting on all frames of a video
- Runs locally with openly licensed weights that download on first use; no API key needed

**Desktop app (PySide6)**
- Three annotation types: **bounding box**, **polygon segmentation**, **image classification**
- Click-and-drag box drawing with full resize / move handles
- Polygon drawing and editing — drag, add, and delete vertices, or move the whole outline
- One frame at a time or all at once, on videos, images, and image folders
- Adjustable **frame step** — load every Nth frame for fast navigation on long videos
- Class manager (rename, merge, delete), dataset health report, and settings presets
- Live log viewer, per-frame clear, label persistence across sessions

**Export formats**
- YOLO (images/ + labels/ + labels_seg/ + data.yaml)
- COCO JSON, including segmentation
- Pascal VOC XML
- CSV

**Web server (FastAPI)**
- REST API for projects, frame upload, per-frame annotations, ZIP export
- Dark-theme SPA at `http://localhost:8000` — works in any browser
- Canvas annotation (bbox / polygon / classification), frame strip, keyboard navigation

**Performance**
- Frames saved as **JPEG** (not PNG) — 5–10× faster writes, 10× smaller files
- Image folder loading skips unnecessary decoding — near-instant for large folders
- Label scan does one `os.listdir()` at startup instead of per-frame file stats
- Background frame extraction — UI is responsive immediately after opening a video

---

## Screenshots

**Edit any polygon.** Detected outlines are ordinary polygons: select one, then drag, add or delete its points. Here RF-DETR outlined the dog.

![A dog outlined by RF-DETR, selected so that the points of its polygon can be dragged](docs/images/polygon_editing.png)

**Annotate what you can name.** Grounding DINO + SAM 2 finds and outlines "red collar", a class no built-in detector knows.

![Grounding DINO + SAM 2 with the text prompts dog, red collar and bicycle, each found with a box and a polygon](docs/images/text_prompts.png)

**Choose the output.** The same photo with each combination of the two output toggles:

| Boxes and polygons | Boxes only | Polygons only |
|:---:|:---:|:---:|
| ![Giraffe and zebras with boxes and polygons](docs/images/output_both.jpg) | ![The same animals with boxes only](docs/images/output_boxes.jpg) | ![The same animals with polygons only](docs/images/output_polygons.jpg) |

**Manage the dataset.**

| Dataset health | Export |
|:---:|:---:|
| ![Dataset health dialog with class balance and confidence distribution](docs/images/dataset_health.png) | ![Export dialog with format, split and destination](docs/images/export_dialog.png) |
| **Classes** | **Settings** |
| ![Class manager with colours, shortcut keys and annotation counts](docs/images/class_manager.png) | ![Detection settings and presets](docs/images/settings_dialog.png) |

**Work in the browser.** The [web server](#web-server) auto-annotates boxes with RT-DETR:

![The web app with giraffes and zebras annotated by RT-DETR](docs/images/web_server.png)

<sub>Every annotation shown is unedited model output. Photos, all [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) with annotations added: [FDI的臘腸狗](https://www.flickr.com/photos/enixii/437277328) by chia ying Yang; [African Adventure](https://www.flickr.com/photos/ladydragonflyherworld/4908888842) by LadyDragonflyCC; [Taronga Zoo, Sydney 2007](https://www.flickr.com/photos/96147639@N00/363931462) by Rob Chandler. The other photos in the web app's frame strip are credited in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).</sub>

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/tedo001/tode.1.git
cd tode.1

# 2. Virtual environment (Python 3.11 or 3.12)
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install desktop dependencies
pip install -r requirements.txt

# 4. Launch the desktop app
python main.py                     # weights download when a model is first used

# 5. (Optional) Install and launch the web server
pip install -r requirements-server.txt
python run_server.py               # → http://localhost:8000
```

**Your first auto-annotation**

1. Click **📂 Open** and pick a video or image, or **📁 Folder** for a set of images.
2. Under **Auto-annotation model**, choose **RF-DETR** for the COCO classes. For anything else, choose **Grounding DINO + SAM 2** and type what to look for, such as `hard hat, safety vest`.
3. Tick **Output Bounding Boxes**, **Output Segmentation Polygons**, or both.
4. Press **⚡ Detect Frame** (`Y`), correct the result on the canvas, then run **🔁 Detect All Frames**.
5. **💾 Save** (`Ctrl+S`) and **📤 Export** (`Ctrl+E`).

A CUDA GPU is used automatically when PyTorch finds one. Everything also runs on a CPU, but Grounding DINO + SAM 2 then takes several seconds or more per frame.

Already have an older checkout? Run `pip install -r requirements.txt` again: RF-DETR is a new dependency, and SAM 2 needs `transformers` 4.56 or newer.

> **Prefer a one-click install?** tode also ships as a WEKA-style installer
> (`tode-setup.exe` on Windows, a tarball on Linux) that bundles Python and all
> dependencies — no manual setup. See [`packaging/README.md`](packaging/README.md).

---

## Desktop App

### Opening a Source

| Toolbar button | Action |
|---|---|
| `📂 Open` | Pick a video or an image |
| `🎬 Video` | Pick a video, then choose the frame step |
| `🖼 Image` | Pick a single image |
| `📁 Folder` | Pick a folder of images |

**Drag and drop** a video, an image, or a folder of images onto the window to open it.

**Click the canvas** when no source is loaded to open the file picker directly.

**Supported video formats:** MP4, AVI, MOV, MKV, WEBM, FLV, WMV

**Supported image formats:** JPG, PNG, BMP, TIFF, WEBP

**Frame Step** — opening a video asks for a step (1–30). At `step=5` a 30 fps video loads 6× fewer frames; at `step=1` (default) every frame is indexed. Frames not yet extracted from the background thread are decoded on-demand.

---

### Annotation Types

Pick the mode in the **Mode** list. New annotations get the class typed in **Class for new annotation**.

#### Bounding Box (`W` key → Draw mode)
1. Click and drag on the canvas to draw a box
2. In **View** mode, click inside a box to select it — 8 resize handles appear
3. Drag a handle to resize; drag the body to move
4. Click an empty area to deselect

#### Polygon Segmentation (**Polygon** mode)
1. Click to place each vertex
2. **Double-click** to close the polygon and commit it
3. **Escape** or a right-click cancels the polygon in progress
4. Saved in YOLO-seg format (`.seg.txt` sidecar)

Polygons, whether drawn or detected, are edited in **View** mode. Click one to select it, then:

| Action | Result |
|---|---|
| Drag a vertex | Reshape the outline |
| Drag inside the outline | Move the whole polygon |
| Double-click an edge | Add a vertex |
| Right-click a vertex | Delete it (three always remain) |
| Click again on the same spot | Select the box or polygon underneath |

#### Image Classification (`🏷 Classify frame` button)
- Assigns a single class label to the whole frame (no spatial extent)
- Saved as a `.cls.txt` sidecar

---

### Keyboard Shortcuts

| Key | Action |
|---|---|
| `A` / `←` | Previous frame |
| `D` / `→` | Next frame |
| `Home` | Jump to first frame |
| `End` | Jump to last frame |
| `W` | Switch to **Draw Box** mode |
| `V` | Switch to **View** mode |
| `Esc` | Cancel the polygon in progress |
| `Y` | Auto-annotate the current frame |
| `Ctrl+S` | Save annotations |
| `Ctrl+E` | Export dataset |
| `Ctrl+O` | Open source dialog |
| `Delete` | Clear all annotations on the current frame |

---

### Exporting

Click **📤 Export** and choose a format and output folder.

| Format | Output |
|---|---|
| **YOLO** | `images/` + `labels/` + `data.yaml` — ready for `yolo train`; polygons in `labels_seg/` (YOLO-seg) |
| **COCO** | `annotations.json` (images, annotations with `segmentation`, categories) |
| **Pascal VOC** | One XML per image (boxes only) |
| **CSV** | One row per bounding box (boxes only) |

In COCO, a polygon is attached to the box it outlines; a polygon without a box becomes an annotation of its own. To train a YOLO segmentation model, use the files in `labels_seg/` as the `labels/` folder.

The YOLO/COCO export uses the standard dataset layout, so the result feeds
straight into any detection trainer (RT-DETR fine-tuning via `transformers`,
or any framework that reads YOLO `data.yaml` / COCO `annotations.json`).

---

## Auto-Annotation Models

Pick a model family under **Auto-annotation model**, then a checkpoint.

| | RT-DETR | RF-DETR | Grounding DINO + SAM 2 | Ensemble |
|---|---|---|---|---|
| **Bounding boxes** | ✅ | ✅ | ✅ | ✅ |
| **Segmentation polygons** | — | ✅ `rfdetr-seg-*` | ✅ | ✅ if a member segments |
| **Classes** | 80 COCO classes | 80 COCO classes | Anything you can name | Those of its members |
| **Text prompts** | — | — | Required | Required with Grounding DINO + SAM 2 |
| **Speed** | Fast | Fast | Slow | Sum of its members |
| **Best for** | Quick boxes | Boxes and masks of common objects | Classes no detector was trained on | Fewer missed objects |
| **Library** | `transformers` | `rfdetr` | `transformers` | `supervision` |
| **Weights license** | Apache-2.0 | Apache-2.0 | Apache-2.0 | That of its members |

Weights are downloaded on first use and cached, so later runs work offline. Without a connection, set `HF_HUB_OFFLINE=1` to skip slow connection attempts. Your images never leave your machine.

Models name and number classes differently. tode keeps one class list per project, so for example `motorbike` from one model and `motorcycle` from another share a single class id.

### RT-DETR

| Checkpoint | Backbone | Speed | Accuracy |
|---|---|---|---|
| `PekingU/rtdetr_r18vd` | ResNet-18 | Fastest | Good |
| `PekingU/rtdetr_r34vd` | ResNet-34 | Fast | Better |
| `PekingU/rtdetr_r50vd` (default) | ResNet-50 | Medium | High |
| `PekingU/rtdetr_r101vd` | ResNet-101 | Slow | Best |
| `PekingU/rtdetr_v2_r18vd`, `PekingU/rtdetr_v2_r50vd` | RT-DETRv2 | — | Improved |

Set a different default, including your own fine-tuned HuggingFace checkpoint, with the `TODE_RTDETR_MODEL` environment variable.

### RF-DETR

| Checkpoints | Output |
|---|---|
| `rfdetr-seg-preview` (default) | Boxes and polygons |
| `rfdetr-seg-nano`, `rfdetr-seg-small`, `rfdetr-seg-medium`, `rfdetr-seg-large` | Boxes and polygons, from fastest to most accurate |
| `rfdetr-nano`, `rfdetr-small`, `rfdetr-medium`, `rfdetr-base`, `rfdetr-large` | Boxes only |

`rfdetr-seg` is accepted as a short name for `rfdetr-seg-medium`. The XL and 2XL detection checkpoints are left out because their weights are not under an open-source license.

### Grounding DINO + SAM 2

Grounding DINO finds boxes for the classes you name, and SAM 2 refines each box into a polygon.

| Checkpoint | Grounding DINO | SAM 2.1 |
|---|---|---|
| `grounded-sam2-tiny` (default) | `IDEA-Research/grounding-dino-tiny` | `facebook/sam2.1-hiera-tiny` |
| `grounded-sam2-small` | `IDEA-Research/grounding-dino-tiny` | `facebook/sam2.1-hiera-small` |
| `grounded-sam2-base` | `IDEA-Research/grounding-dino-base` | `facebook/sam2.1-hiera-base-plus` |
| `grounded-sam2-large` | `IDEA-Research/grounding-dino-base` | `facebook/sam2.1-hiera-large` |

- Type prompts separated by commas in **Text prompts**: `hard hat, safety vest`.
- Leave the field empty to use the classes you added in **🏷 Classes** or drew yourself. They are shown in grey in the field.
- Short, concrete nouns work best. If objects are missed, lower **Confidence**.
- With polygons switched off, SAM 2 is neither downloaded nor run.

### Ensemble

Tick two or three models and choose a checkpoint for each. All of them run on every frame, and detections of the same class that overlap are combined:

| Strategy | Result for each group of overlapping detections |
|---|---|
| **NMS · keep best** | The most confident box. If its model cannot segment, it takes the polygon another model found for the same object |
| **NMM · merge boxes** | One box around the whole group, with the polygons united |

- **IoU** sets how much two detections must overlap to count as the same object. **Confidence** applies to every member.
- An object found only by a box-only model has no polygon, so it is absent when only polygons are output.
- **⚙ Settings → Class-agnostic NMS** also combines overlapping detections of different classes.
- All members stay in memory together, so choose smaller checkpoints on a small GPU.

---

## Simultaneous BBox & Polygon Controls

Two independent toggles decide what auto-annotation writes:

| Output Bounding Boxes | Output Segmentation Polygons | Result |
|:---:|:---:|---|
| ☑ | ☑ | Boxes and polygons of the same objects, in one pass |
| ☑ | ☐ | Boxes only (skips the segmentation work) |
| ☐ | ☑ | Polygons only |

- An **enabled** output replaces all annotations of that type on the frame, including hand-drawn ones.
- A **disabled** output removes what an earlier detection left on the frame, and keeps what you drew yourself. Labels reloaded from disk count as yours, because the label files store no confidence.
- The polygon toggle is greyed out for models that only produce boxes. Existing polygons are then treated as if the toggle were off.

The same switches exist in code:

```python
from core.annotation_options import AnnotationOptions

manager.detector.configure(AnnotationOptions(
    model_id="ensemble",
    ensemble_members=("PekingU/rtdetr_r50vd", "rfdetr-seg-preview", "grounded-sam2-tiny"),
    ensemble_strategy="nms",
    prompts=("hard hat", "safety vest"),
))
manager.auto_annotate_all(output_boxes=True, output_polygons=True)
```

---

## Web Server

The web server is a standalone FastAPI app that does **not** modify `main.py` or any desktop code. Run it alongside or instead of the desktop app.

### Starting the Server

```bash
pip install -r requirements-server.txt
python run_server.py
```

Open `http://localhost:8000` in a browser.

**Environment variables:**

| Variable | Default | Description |
|---|---|---|
| `TODE_HOST` | `0.0.0.0` | Bind address |
| `TODE_PORT` | `8000` | Port |
| `TODE_RELOAD` | `false` | Uvicorn auto-reload (dev mode) |

### REST API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/api/projects` | List all projects |
| `POST` | `/api/projects` | Create a project |
| `GET` | `/api/projects/{id}` | Get project metadata |
| `DELETE` | `/api/projects/{id}` | Delete a project |
| `PATCH` | `/api/projects/{id}/classes` | Update class list |
| `POST` | `/api/projects/{id}/upload` | Upload frame images |
| `GET` | `/api/projects/{id}/export?fmt=yolo` | Download annotations as ZIP |
| `GET` | `/api/projects/{id}/frames` | List frames |
| `GET` | `/api/projects/{id}/frames/{idx}/image` | Get frame image |
| `GET` | `/api/projects/{id}/frames/{idx}/annotations` | Get frame annotations |
| `POST` | `/api/projects/{id}/frames/{idx}/annotations` | Save frame annotations |

All annotation endpoints accept and return JSON with `boxes`, `polygons`, and `classifications` arrays.

---

## Performance

| Scenario | Before | After |
|---|---|---|
| Write one 1080p frame | ~40 ms (PNG) | ~6 ms (JPEG) |
| 1000-frame background extraction | ~40 s disk I/O | ~6 s |
| Load 1000-image folder | Decodes all 1000 images | Zero decodes — path copy only |
| Startup label scan (1000 frames) | ~3000 `stat()` calls | 1 `listdir()` call |
| 10-min 30fps video at `step=5` | 18 000 frames | 3 600 frames |

Frames are cached as JPEG on first access. Subsequent navigation reads the JPEG from disk (~5 ms per frame). Old projects with `.png` frames are supported automatically via a fallback path.

---

## Output Structure

```
output/
├── frames/
│   └── <source_name>/
│       ├── frame_000000.jpg        ← JPEG cache (new projects)
│       └── frame_000005.jpg
├── labels/
│   └── <source_name>/
│       ├── frame_000000.txt        ← YOLO bbox  (class cx cy w h)
│       ├── frame_000000.seg.txt    ← YOLO-seg polygons
│       ├── frame_000000.cls.txt    ← image-level classification
│       └── classes.json            ← class id → name mapping
└── server_projects/                ← web server projects
    └── <project_id>/
        ├── meta.json
        ├── frames/
        └── labels/
```

Label format:

| File | Format |
|---|---|
| `.txt` | `<class_id> <cx> <cy> <w> <h>` (normalised, YOLO) |
| `.seg.txt` | `<class_id> <x1> <y1> <x2> <y2> … <xN> <yN>` (normalised, YOLO-seg) |
| `.cls.txt` | `<class_id> <confidence>` |

---

## Project Structure

```
tode/
├── main.py                         # desktop app entry point
├── run_server.py                   # web server entry point
├── requirements.txt                # desktop dependencies
├── requirements-server.txt         # web server dependencies
├── requirements-test.txt           # test dependencies
│
├── src/
│   ├── core/
│   │   ├── annotation_manager.py   # orchestrates the full pipeline
│   │   ├── video_loader.py         # OpenCV video I/O
│   │   ├── frame_extractor.py      # sequential JPEG frame extraction
│   │   ├── image_loader.py         # single image / folder loader
│   │   ├── image_frame_extractor.py
│   │   ├── auto_annotator.py       # detector facade (thread-safe)
│   │   ├── annotation_options.py   # settings of one auto-annotation run
│   │   ├── model_catalog.py        # model families and what they can output
│   │   ├── class_names.py          # class names / ids shared by all models, prompts
│   │   ├── segmentation.py         # mask ↔ polygon conversion
│   │   ├── tracker.py              # ByteTrack tracking
│   │   ├── exporter.py             # multi-format dataset export
│   │   ├── base_detector.py
│   │   ├── analytics/              # stats, report generator
│   │   ├── detectors/
│   │   │   ├── factory.py              # model id → backend
│   │   │   ├── rtdetr_detector.py      # RT-DETR
│   │   │   ├── rfdetr_detector.py      # RF-DETR boxes / segmentation
│   │   │   ├── grounded_sam_detector.py  # Grounding DINO + SAM 2
│   │   │   ├── ensemble_detector.py    # several models, NMS / NMM merging
│   │   │   └── postprocess.py          # shared NMS and box conversion
│   │   ├── exporters/              # YOLO / COCO / Pascal VOC / CSV / JSON
│   │   ├── importers/              # YOLO / COCO / CSV / JSON importers
│   │   └── pipeline/               # QueueManager, BatchProcessor, Scheduler
│   │
│   ├── models/
│   │   ├── annotation_model.py     # BoundingBox, PolygonAnnotation, DetectedObject,
│   │   │                           # ImageClassification, FrameAnnotation
│   │   ├── project_config.py
│   │   ├── batch_config.py
│   │   ├── class_definition.py
│   │   ├── export_config.py
│   │   └── session.py
│   │
│   ├── storage/
│   │   ├── label_storage.py        # YOLO .txt / .seg.txt / .cls.txt I/O
│   │   ├── frame_storage.py
│   │   ├── project_storage.py
│   │   ├── session_storage.py
│   │   └── formats/                # YOLO / COCO / CSV / Pascal VOC / JSON
│   │
│   └── ui/                         # PySide6 desktop UI
│       ├── qt_main_window.py       # main window, toolbar, panel, event wiring
│       ├── model_panel.py          # model selector, prompts, output toggles
│       ├── qt_canvas.py            # annotation canvas (boxes + polygons)
│       ├── qt_workers.py           # QThread load / detect workers
│       ├── theme.py                # dark theme (icons in assets/)
│       └── dialogs/                # settings, classes, export, health, logs
│
├── server/                         # FastAPI web server (standalone)
│   ├── app.py
│   ├── config.py
│   ├── routes/                     # health, projects, frames
│   ├── schemas/                    # Pydantic request/response models
│   ├── services/                   # project, annotation, export services
│   └── static/                     # index.html, app.js, style.css
│
├── docs/                           # architecture, development, screenshots
├── packaging/                      # PyInstaller spec + Inno Setup wizard + CI
├── tests/                          # pytest
└── output/                         # generated files (gitignored)
```

---

## Running Tests

```bash
pip install -r requirements-test.txt
pytest tests/ -q
```

The suite covers the detection backends (mask-to-polygon conversion, prompt handling, ensemble merging, output toggles), loaders, extractors, exporters, importers, annotation models, storage, pipeline, analytics, and utilities. Models are stubbed, so nothing is downloaded. The desktop UI tests also run, offscreen, when `PySide6` is installed.

---

## Docker

Build and run in a reproducible Linux environment with all dependencies pre-installed.

```bash
# Build
docker build -t tode .

# Smoke test
docker run --rm tode python -c "from core import AutoAnnotator; print('OK')"

# GUI on Linux (X11)
xhost +local:docker
docker compose up
```

Outputs persist on the host via volume mounts (`./output/`).

### GPU (NVIDIA)

Install [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) then uncomment `deploy.resources` in `docker-compose.yml`:

```bash
docker compose up          # GPU used automatically
```

| Platform | GUI in Docker? | Recommended |
|---|---|---|
| Linux | ✅ X11 forwarding | Full app |
| Windows | ❌ Needs WSL2 + VcXsrv | Headless only |
| macOS | ❌ No native X11 | `python main.py` in venv |

---

## License

Licensed under the **MIT License** — see [`LICENSE`](LICENSE).

tode is fully permissive: use it privately or commercially, modify it, and ship
it in closed-source products — just keep the copyright notice. This is possible
because every runtime dependency is permissively licensed: the **PySide6** GUI
is **LGPL** (dynamically linked, no copyleft on your code), `transformers`,
`rfdetr` and all model weights are Apache-2.0, `supervision` is MIT, and torch/OpenCV/numpy are
BSD/Apache.

| Action | Allowed? |
|---|---|
| Use locally / privately | ✅ |
| Modify source code | ✅ |
| Use in a closed-source or commercial product | ✅ — just keep the MIT notice |
| Redistribute / fork | ✅ |
| Train on your own data and keep the weights | ✅ — your data, your weights |

> **LGPL note (PySide6):** MIT covers tode's own code. PySide6 is LGPL, so if you
> redistribute the bundled Qt libraries, keep them replaceable (the default
> PyInstaller/installer layout already satisfies this — Qt ships as separate
> DLLs, not statically linked).

See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for the full dependency licence table.

## Contributing

Contributions are welcome! Participation in this project is governed by our
[Code of Conduct](CODE_OF_CONDUCT.md).
