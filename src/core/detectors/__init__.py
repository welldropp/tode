"""
core/detectors/
────────────────
Detection backend implementations.

  RTDetrDetector       — RT-DETR via HuggingFace transformers      (Apache-2.0)
  RFDetrDetector       — RF-DETR boxes / masks via `rfdetr`        (Apache-2.0)
  GroundedSamDetector  — Grounding DINO + SAM 2 via transformers   (Apache-2.0)
  EnsembleDetector     — runs several of the above and merges them

Heavy deps (torch / transformers / rfdetr / supervision) are imported lazily
inside the backends, so importing this package stays cheap. Create one with:

    from core.detectors.factory import create_detector
"""
