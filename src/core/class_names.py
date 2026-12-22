"""
core/class_names.py
────────────────────
Class naming shared by all detection backends.

Backends disagree on class names and ids: RT-DETR says "motorbike" where RF-DETR
says "motorcycle", and RF-DETR numbers COCO classes 1–90 with gaps. Comparing
canonical names and assigning ids per project keeps labels from different models
consistent, so one id never ends up meaning two classes in the same dataset.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

# Spellings used by RT-DETR checkpoints for the same COCO classes.
_ALIASES = {
    "aeroplane":   "airplane",
    "diningtable": "dining table",
    "motorbike":   "motorcycle",
    "pottedplant": "potted plant",
    "sofa":        "couch",
    "tvmonitor":   "tv",
}


def canonical_name(name: str) -> str:
    """Lower-case, single-spaced class name with known synonyms unified."""
    key = " ".join(name.replace("_", " ").lower().split())
    return _ALIASES.get(key, key)


def resolve_class(
    class_ids: dict[str, int], name: str, preferred_id: int | None = None,
) -> tuple[str, int]:
    """
    Return the ``(name, id)`` that *class_ids* uses for *name*, adding it if new.

    A new class gets *preferred_id* when that id is free, otherwise the next
    unused one. The returned name can differ from *name* when the project
    already has the same class under another spelling.
    """
    if name in class_ids:
        return name, class_ids[name]
    key = canonical_name(name)
    for known, cid in list(class_ids.items()):
        if canonical_name(known) == key:
            return known, cid
    used = set(class_ids.values())
    if preferred_id is None or preferred_id in used:
        preferred_id = max(used, default=-1) + 1
    class_ids[name] = preferred_id
    return name, preferred_id


def clean_prompts(names: Iterable[str]) -> list[str]:
    """Strip, drop blanks, and de-duplicate class names, keeping their order."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in names:
        name = " ".join(raw.split())
        key = canonical_name(name)
        if any(ch.isalnum() for ch in key) and key not in seen:
            seen.add(key)
            out.append(name)
    return out


def parse_prompts(text: str) -> list[str]:
    """Split typed prompts: ``"hard hat, vest"`` or the native ``"hard hat. vest."``."""
    return clean_prompts(re.split(r"[,;\n]|\.(?=\s|$)", text))
