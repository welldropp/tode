# Third-Party Licenses

This project bundles and depends on the following third-party software. Each is
the property of its respective owners and licensed under the terms below.

## Direct Python dependencies

| Package | Version | License | Notes |
|---|---|---|---|
| [PySide6](https://doc.qt.io/qtforpython/) | ≥ 6.6.0 | **LGPL-3.0** | Qt for Python — the official Qt binding. LGPL permits use in closed-source/commercial apps as long as the Qt libraries remain replaceable (dynamically linked, as bundled). |
| [torch](https://github.com/pytorch/pytorch) | ≥ 2.2.0 | BSD-3-Clause | Permissive. Runtime of all detection models. |
| [torchvision](https://github.com/pytorch/vision) | ≥ 0.17.0 | BSD-3-Clause | Permissive. |
| [transformers](https://github.com/huggingface/transformers) | ≥ 4.56.0 | Apache-2.0 | Permissive. Provides RT-DETR / RT-DETRv2, Grounding DINO and SAM 2. |
| [rfdetr](https://github.com/roboflow/rf-detr) | ≥ 1.13.0, < 2.0.0 | Apache-2.0 | Permissive. Provides RF-DETR and RF-DETR-Seg. |
| [supervision](https://github.com/roboflow/supervision) | ≥ 0.30.0, < 0.31.0 | MIT | Permissive. NMS / NMM, mask to polygon conversion, ByteTrack. |
| [opencv-python](https://github.com/opencv/opencv-python) | ≥ 4.8.0 | Apache-2.0 | Permissive. |
| [Pillow](https://github.com/python-pillow/Pillow) | ≥ 10.0.0 | MIT-CMU (HPND) | Permissive. |
| [numpy](https://github.com/numpy/numpy) | ≥ 1.24.0 | BSD-3-Clause | Permissive. |
| [requests](https://github.com/psf/requests) | ≥ 2.28.0 | Apache-2.0 | Permissive. |

### Web server (optional, `requirements-server.txt`)

| Package | License |
|---|---|
| [fastapi](https://github.com/tiangolo/fastapi) | MIT |
| [uvicorn](https://github.com/encode/uvicorn) | BSD-3-Clause |
| [gunicorn](https://github.com/benoitc/gunicorn) | MIT |
| [python-multipart](https://github.com/Kludex/python-multipart) | Apache-2.0 |
| [aiofiles](https://github.com/Tinche/aiofiles) | Apache-2.0 |

## Model weights

| Software | Source | License | Notes |
|---|---|---|---|
| RT-DETR pretrained weights (`PekingU/rtdetr_*`) | downloaded from the [HuggingFace Hub](https://huggingface.co/PekingU) at runtime | Apache-2.0 | Trained on **COCO** ([cocodataset.org](https://cocodataset.org), CC-BY-4.0). Predictions inherit dataset attribution requirements. Weights are not bundled — they download on first use. |
| RF-DETR and RF-DETR-Seg pretrained weights (`rfdetr-*`) | downloaded by the [`rfdetr`](https://github.com/roboflow/rf-detr) package at runtime | Apache-2.0 | Not bundled. Only Apache-2.0 checkpoints are offered; the XL / 2XL detection weights are under Roboflow's PML 1.0 and are deliberately excluded. |
| Grounding DINO weights (`grounding-dino-tiny`, `grounding-dino-base`) | downloaded from the [HuggingFace Hub](https://huggingface.co/IDEA-Research) at runtime | Apache-2.0 | Not bundled. |
| SAM 2.1 weights (`sam2.1-hiera-*`) | downloaded from the [HuggingFace Hub](https://huggingface.co/facebook) at runtime | Apache-2.0 | Not bundled. |

## Documentation images

| File | Contains | License |
|---|---|---|
| `docs/images/tode_screenshot.png` | [Taronga Zoo, Sydney 2007](https://www.flickr.com/photos/96147639@N00/363931462) by Rob Chandler, shown in the app with annotations drawn over it | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `docs/images/polygon_editing.png`, `text_prompts.png` | [FDI的臘腸狗](https://www.flickr.com/photos/enixii/437277328) by chia ying Yang, shown in the app with annotations drawn over it | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `docs/images/output_both.jpg`, `output_boxes.jpg`, `output_polygons.jpg` | [African Adventure](https://www.flickr.com/photos/ladydragonflyherworld/4908888842) by LadyDragonflyCC, shown in the app with annotations drawn over it | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `docs/images/web_server.png` | [Taronga Zoo, Sydney 2007](https://www.flickr.com/photos/96147639@N00/363931462) by Rob Chandler; [African Adventure](https://www.flickr.com/photos/ladydragonflyherworld/4908888842) by LadyDragonflyCC; [FDI的臘腸狗](https://www.flickr.com/photos/enixii/437277328) by chia ying Yang; [Sun in November? believe it](https://www.flickr.com/photos/mccun934/6307575796) by Mike McCune; [who are u lookin at](https://www.flickr.com/photos/13412697@N08/1366157429) by fnstein; [The "new" GMC Envoy](https://www.flickr.com/photos/aikos/15412845283) by Aiko, Thomas & Juliette+Isaac. Shown in the web app, the first with annotations drawn over it | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |

## User-supplied content

- **Annotated images** — the user retains all rights to images and labels they
  create with this tool. Exported datasets are the user's property.

## Why MIT for this project

Every dependency tode ships is permissively licensed, so tode itself can be
**MIT** — usable in private, commercial, and closed-source products:

- Detection: `transformers` and `rfdetr` (Apache-2.0), `supervision` (MIT),
  torch/torchvision (BSD). No AGPL dependency (the previous Ultralytics YOLO
  engine was removed).
- GUI: **PySide6 is LGPL-3.0** — unlike GPL PyQt6, LGPL allows use in
  closed-source apps provided the Qt libraries stay dynamically linked and
  replaceable, which the standard PyInstaller/installer layout satisfies (Qt
  ships as separate DLLs).

**LGPL obligation when redistributing:** keep the bundled Qt/PySide6 libraries
replaceable (don't statically link them) and retain their license notices. That
is the only copyleft-style condition; tode's own source is unrestricted MIT.
