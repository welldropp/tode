"""Global configuration constants."""
import os

# ── Version ─────────────────────────────────────────────────────────────────
APP_VERSION = "1.0.1"

# ── Directories ───────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
FRAMES_DIR  = os.path.join(OUTPUT_DIR, "frames")
LABELS_DIR  = os.path.join(OUTPUT_DIR, "labels")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
CONFIG_DIR  = os.path.join(OUTPUT_DIR, "config")   # persisted app settings / presets

# ── Frame extraction ──────────────────────────────────────────────────────────
DEFAULT_FPS_STEP = 1        # extract every N-th frame
FRAME_WIDTH      = 640
FRAME_HEIGHT     = 480

# ── Detection model catalogue (RT-DETR via HuggingFace transformers) ───────────
# tode uses RT-DETR (Apache-2.0) for detection + the `supervision` library for
# post-processing. Weights are auto-downloaded from the HuggingFace Hub on first
# use and cached under the HF cache dir. No local weight files are required.
RTDETR_MODELS = [
    "PekingU/rtdetr_r18vd",       # fastest / smallest (~76 MB)
    "PekingU/rtdetr_r34vd",
    "PekingU/rtdetr_r50vd",       # balanced (default)
    "PekingU/rtdetr_r101vd",      # most accurate
    "PekingU/rtdetr_v2_r18vd",    # RT-DETRv2 variants
    "PekingU/rtdetr_v2_r50vd",
]
RTDETR_DEFAULT_MODEL = os.environ.get("TODE_RTDETR_MODEL", "PekingU/rtdetr_r50vd")

# RF-DETR (Roboflow `rfdetr` package). Only Apache-2.0 checkpoints are listed;
# the XL / 2XL *detection* weights use a non-permissive platform licence.
RFDETR_MODELS = [
    "rfdetr-seg-preview",         # segmentation, balanced (default)
    "rfdetr-seg-nano",            # segmentation, fastest
    "rfdetr-seg-small",
    "rfdetr-seg-medium",
    "rfdetr-seg-large",           # segmentation, most accurate
    "rfdetr-nano",                # boxes only from here down
    "rfdetr-small",
    "rfdetr-medium",
    "rfdetr-base",
    "rfdetr-large",
]
RFDETR_ALIASES = {"rfdetr-seg": "rfdetr-seg-medium"}

# Zero-shot pipeline: Grounding DINO finds boxes from text, SAM 2 outlines them.
# name → (Grounding DINO HuggingFace id, SAM 2 HuggingFace id), all Apache-2.0.
GROUNDED_SAM_MODELS = {
    "grounded-sam2-tiny":  ("IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-tiny"),
    "grounded-sam2-small": ("IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-small"),
    "grounded-sam2-base":  ("IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-base-plus"),
    "grounded-sam2-large": ("IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-large"),
}

# Commit of each HuggingFace model above, so that a change to a repository cannot
# alter results or slip in other files. Models not listed here, such as a custom
# TODE_RTDETR_MODEL, use the latest version.
HF_REVISIONS = {
    "PekingU/rtdetr_r18vd":              "ac77a11ff0170a41b771c03264987f8ce2b0d753",
    "PekingU/rtdetr_r34vd":              "826c5207a5d14863c6dbfe2722a8f7971ac615f5",
    "PekingU/rtdetr_r50vd":              "df939e661d8c52e80608d1ec566561aabd25a4e7",
    "PekingU/rtdetr_r101vd":             "666b771116612e6e54adfdcb31a1b326f7595fbf",
    "PekingU/rtdetr_v2_r18vd":           "5650961749fa93567c0d46fc7f43ea4f9e914107",
    "PekingU/rtdetr_v2_r50vd":           "282494075698cab9faa1096ae26856890030c817",
    "IDEA-Research/grounding-dino-tiny": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    "IDEA-Research/grounding-dino-base": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "facebook/sam2.1-hiera-tiny":        "de431c4043854a71d8101e17995dfe596bf101a5",
    "facebook/sam2.1-hiera-small":       "ee5bba1d82bb8749febdf90f45e84b687142ba03",
    "facebook/sam2.1-hiera-base-plus":   "b7320756a13354e7530a63935656d35b2f91a290",
    "facebook/sam2.1-hiera-large":       "665f8e2ad61cf5f53d65644ff27c8ee525124610",
}

# Pseudo model id: run several of the models above and merge their results.
ENSEMBLE_MODEL = "ensemble"
ENSEMBLE_DEFAULT_MEMBERS = [RTDETR_DEFAULT_MODEL, "rfdetr-seg-preview"]

# ── Inference defaults ────────────────────────────────────────────────────────
DETECT_CONFIDENCE = 0.45
DETECT_IOU        = 0.45
DETECT_INPUT_SIZE = 640
DETECT_BATCH_SIZE = 8
DETECT_MAX_BOXES  = 100
ENSEMBLE_STRATEGIES = ("nms", "nmm")   # suppress duplicates | merge them
ENSEMBLE_IOU        = 0.55

# ── Mask → polygon conversion ─────────────────────────────────────────────────
POLYGON_TOLERANCE      = 0.002   # simplification, as a fraction of the perimeter
POLYGON_MAX_POINTS     = 80      # hard cap so outlines stay editable by hand
POLYGON_MIN_PART_RATIO = 0.10    # drop fragments below this share of the largest

# ── UI colours ────────────────────────────────────────────────────────────────
BG_DARK    = "#1e1e2e"
BG_PANEL   = "#2a2a3e"
ACCENT     = "#7c6af7"
TEXT_LIGHT = "#e0e0f0"
BOX_COLOR  = "#00ff88"          # manual bbox overlay colour

# ── Label storage format ──────────────────────────────────────────────────────
# "yolo" → .txt  (class cx cy w h — normalised)
LABEL_FORMAT = "yolo"

for _d in (OUTPUT_DIR, FRAMES_DIR, LABELS_DIR, WEIGHTS_DIR, CONFIG_DIR):
    os.makedirs(_d, exist_ok=True)
