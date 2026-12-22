"""
core/detectors/grounded_sam_detector.py
────────────────────────────────────────
Zero-shot auto-labelling: **Grounding DINO** finds boxes for any class named in
text, then **SAM 2** refines each box into a segmentation polygon.

Both models run locally through HuggingFace ``transformers`` with Apache-2.0
weights that download on first use. SAM 2 is loaded only when polygons are
requested, so a boxes-only pass neither downloads nor runs it.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.base_detector import BaseDetector
from core.class_names import clean_prompts
from core.detectors.postprocess import nms_indices, to_bounding_box
from core.segmentation import mask_to_annotations
from models.annotation_model import BoundingBox, DetectedObject
from utils.config import GROUNDED_SAM_MODELS, HF_REVISIONS
from utils.logger import get_logger

log = get_logger("core.detectors.GroundedSamDetector")

_MAX_TEXT_TOKENS = 254      # Grounding DINO reads 256, two are [CLS] and [SEP]


def prompt_to_caption(prompts: list[str]) -> str:
    """Class names → Grounding DINO's ``"cat. hard hat."`` caption format."""
    # "." and "?" separate phrases for the model, so they cannot stay in a name.
    cleaned = (" ".join(p.lower().replace(".", " ").replace("?", " ").split()) for p in prompts)
    return " ".join(f"{p}." for p in cleaned)


def prompt_spans(input_ids: list[int], separator_id: int) -> list[tuple[int, int]]:
    """Token range ``[start, end)`` of each phrase in a tokenised caption."""
    spans: list[tuple[int, int]] = []
    start = 1                               # skip [CLS]
    for pos, token in enumerate(input_ids):
        if token == separator_id:
            spans.append((start, pos))
            start = pos + 1
    return spans


class GroundedSamDetector(BaseDetector):
    """Grounding DINO + SAM 2. Accepts a ``grounded-sam2-*`` model id."""

    def __init__(self, confidence: float = 0.45, iou: float = 0.45):
        self.confidence = confidence
        self.iou        = iou
        self._model_id  = ""
        self._device    = "cpu"
        self._prompts: list[str] = []
        self._dino = self._dino_processor = None
        self._sam  = self._sam_processor  = None

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def load(self, model_path: str) -> None:
        if self._dino is not None and self._model_id == model_path:
            return
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "Grounding DINO needs 'torch' and 'transformers'. "
                "Install them with:  pip install torch \"transformers>=4.56\""
            ) from exc

        dino_id, _ = GROUNDED_SAM_MODELS[model_path]
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info(f"[Grounding DINO] loading '{dino_id}' on {self._device}…")
        try:
            revision = HF_REVISIONS[dino_id]
            processor = AutoProcessor.from_pretrained(dino_id, revision=revision)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id, revision=revision)
        except Exception as exc:
            log.error(f"[Grounding DINO] load failed: {exc}", exc_info=True)
            raise
        self._dino_processor = processor
        self._dino = model.to(self._device).eval()
        self._sam = self._sam_processor = None
        self._model_id = model_path
        log.info("[Grounding DINO] ready")

    def _load_sam(self) -> None:
        if self._sam is not None:
            return
        try:
            from transformers import Sam2Model, Sam2Processor
        except ImportError as exc:
            raise ImportError(
                "SAM 2 needs transformers 4.56 or newer. "
                "Upgrade with:  pip install -U \"transformers>=4.56\""
            ) from exc

        _, sam_id = GROUNDED_SAM_MODELS[self._model_id]
        log.info(f"[SAM 2] loading '{sam_id}' on {self._device}…")
        try:
            revision = HF_REVISIONS[sam_id]
            self._sam_processor = Sam2Processor.from_pretrained(sam_id, revision=revision)
            self._sam = Sam2Model.from_pretrained(sam_id, revision=revision).to(self._device).eval()
        except Exception as exc:
            log.error(f"[SAM 2] load failed: {exc}", exc_info=True)
            raise
        log.info("[SAM 2] ready")

    def is_loaded(self) -> bool:
        return self._dino is not None

    # ── prompts ───────────────────────────────────────────────────────────────
    @property
    def prompts(self) -> list[str]:
        return list(self._prompts)

    def set_prompts(self, prompts: list[str]) -> None:
        self._prompts = clean_prompts(prompts)

    # ── inference ─────────────────────────────────────────────────────────────
    def detect(self, bgr_frame) -> list[BoundingBox]:
        return [obj.box for obj in self._predict(bgr_frame, with_polygons=False)]

    def predict_batch(
        self, bgr_frames: list, with_polygons: bool = True,
    ) -> list[list[DetectedObject]]:
        # One frame at a time: both models work at ~1000 px, so batches of video
        # frames would exhaust the memory of typical GPUs.
        return [self._predict(frame, with_polygons) for frame in bgr_frames]

    def _predict(self, bgr_frame, with_polygons: bool) -> list[DetectedObject]:
        if not self.is_loaded() or bgr_frame is None:
            return []
        if not self._prompts:
            raise ValueError("Grounding DINO needs at least one text prompt.")

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        xyxy, scores, labels = self._ground(rgb)
        keep = nms_indices(xyxy, scores, labels, self.iou)
        xyxy, scores, labels = xyxy[keep], scores[keep], labels[keep]

        objects = [
            DetectedObject(to_bounding_box(box, w, h, int(c), self._prompts[c], score))
            for box, score, c in zip(xyxy, scores, labels, strict=True)
        ]
        if with_polygons and objects:
            for obj, mask in zip(objects, self._segment(rgb, xyxy), strict=True):
                obj.polygons = mask_to_annotations(
                    mask, obj.box.class_id, obj.box.class_name, obj.box.confidence,
                )
        return objects

    def _prompt_chunks(self) -> list[list[int]]:
        """Group prompt indices so each caption fits the model's text length."""
        tokenizer = self._dino_processor.tokenizer
        chunks: list[list[int]] = [[]]
        used = 0
        for i, prompt in enumerate(self._prompts):
            caption = prompt_to_caption([prompt])
            size = len(tokenizer(caption, add_special_tokens=False)["input_ids"])
            if chunks[-1] and used + size > _MAX_TEXT_TOKENS:
                chunks.append([])
                used = 0
            chunks[-1].append(i)
            used += size
        return chunks

    def _ground(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Grounding DINO: pixel boxes, scores, and the prompt index of each box."""
        import torch

        h, w = rgb.shape[:2]
        separator_id = self._dino_processor.tokenizer.convert_tokens_to_ids(".")
        all_boxes, all_scores, all_labels = [], [], []
        for chunk in self._prompt_chunks():
            caption = prompt_to_caption([self._prompts[i] for i in chunk])
            inputs = self._dino_processor(
                images=rgb, text=caption, return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                outputs = self._dino(**inputs)

            # Score every prompt by its own tokens. The stock post-processing
            # returns free text such as "hat" or "hat vest" instead, which cannot
            # be traced back to one class reliably.
            token_scores = outputs.logits[0].sigmoid()
            spans = prompt_spans(inputs["input_ids"][0].tolist(), separator_id)
            per_prompt = torch.stack([token_scores[:, a:b].amax(dim=1) for a, b in spans], dim=1)
            scores, best = per_prompt.max(dim=1)
            keep = scores > self.confidence

            cx, cy, bw, bh = outputs.pred_boxes[0][keep].unbind(dim=1)
            boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1)
            all_boxes.append(boxes.cpu().numpy() * np.array([w, h, w, h], dtype=np.float32))
            all_scores.append(scores[keep].cpu().numpy())
            all_labels.append(np.array(chunk, dtype=int)[best[keep].cpu().numpy()])
        return np.concatenate(all_boxes), np.concatenate(all_scores), np.concatenate(all_labels)

    def _segment(self, rgb: np.ndarray, xyxy: np.ndarray) -> list[np.ndarray]:
        """SAM 2: one boolean ``(H, W)`` mask per box."""
        import torch

        self._load_sam()
        inputs = self._sam_processor(
            images=rgb, input_boxes=[xyxy.tolist()], return_tensors="pt",
        ).to(self._device)
        with torch.no_grad():
            outputs = self._sam(**inputs, multimask_output=False)

        # Upscale one mask at a time; all at once is gigabytes on large frames.
        low_res = outputs.pred_masks.cpu()
        sizes = inputs["original_sizes"].cpu()
        return [
            self._sam_processor.post_process_masks(low_res[:, i:i + 1], sizes)[0][0, 0]
            .numpy().astype(bool)
            for i in range(low_res.shape[1])
        ]

    # ── metadata ──────────────────────────────────────────────────────────────
    @property
    def class_names(self) -> dict[int, str]:
        return dict(enumerate(self._prompts))

    @property
    def supports_segmentation(self) -> bool:
        return True

    @property
    def backend_name(self) -> str:
        return "Grounding DINO + SAM 2"
