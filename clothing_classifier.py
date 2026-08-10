"""Role-aware zero-shot clothing classification using SigLIP.

Image 1 is classified as a person wearing an outfit.  Image 2 is classified
with product/reference wording that also supports flat-lays and mannequins.
Keeping those vocabularies separate avoids forcing a garment-only reference
through labels that all say "a person wearing ...".
"""
from __future__ import annotations

import logging
import time
from io import BytesIO
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import pipeline

from clothing_taxonomy import GARMENTS, SOURCE_OUTFITS

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_ID = "google/siglip2-base-patch16-224"       # primary
FALLBACK_MODEL_ID = "google/siglip-base-patch16-224"  # fallback
HYPOTHESIS_TEMPLATE = "This is a photo of {}."

_classifier = None


class ClassificationError(RuntimeError):
    """Raised when SigLIP cannot load or complete inference."""


def get_classifier():
    """Lazy-load the SigLIP pipeline once and cache it globally."""
    global _classifier
    if _classifier is not None:
        return _classifier

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else -1
    dtype = torch.float16 if use_cuda else torch.float32

    log.info("Loading SigLIP model (device=%s, dtype=%s) …", device, dtype)
    t0 = time.perf_counter()

    try:
        _classifier = pipeline(
            "zero-shot-image-classification",
            model=MODEL_ID,
            device=device,
            torch_dtype=dtype,
        )
    except Exception:
        log.warning("Primary model failed, falling back to %s", FALLBACK_MODEL_ID)
        _classifier = pipeline(
            "zero-shot-image-classification",
            model=FALLBACK_MODEL_ID,
            device=device,
        )

    log.info("SigLIP loaded in %.2f s", time.perf_counter() - t0)
    return _classifier


# The old module-level names remain available for callers that inspect them,
# but now describe the richer reference-garment taxonomy.
CLASS_PROMPTS: dict[str, list[str]] = {
    key: list(spec.prompts) for key, spec in GARMENTS.items()
}
GARMENT_STRUCTURE: dict[str, str] = {
    key: spec.structure for key, spec in GARMENTS.items()
}

_PROMPTS_BY_ROLE: dict[str, dict[str, tuple[str, ...]]] = {
    "source": {key: spec.prompts for key, spec in SOURCE_OUTFITS.items()},
    "reference": {key: spec.prompts for key, spec in GARMENTS.items()},
}
_FLAT_PROMPTS_BY_ROLE: dict[str, list[str]] = {
    role: [prompt for prompts in classes.values() for prompt in prompts]
    for role, classes in _PROMPTS_BY_ROLE.items()
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def classify_clothing(
    image_bytes: bytes,
    role: str = "reference",
    margin_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Classify a source outfit or target clothing reference.

    Parameters
    ----------
    image_bytes : raw image bytes (PNG, JPEG, etc.)
    role : ``"source"`` for Image 1 or ``"reference"`` for Image 2
    margin_threshold : optional absolute top-two score gap for confidence

    Returns
    -------
    List of dicts sorted best-first, each with:
        label, score, peak, best_prompt, category, subcategory, structure.
        The first item additionally includes confident, margin, and runner_up.
    """
    if role not in _PROMPTS_BY_ROLE:
        raise ValueError("role must be 'source' or 'reference'")

    t0 = time.perf_counter()
    try:
        with Image.open(BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.load()
    except Exception as exc:
        log.warning("Could not decode image: %s", exc)
        return []

    class_prompts = _PROMPTS_BY_ROLE[role]
    flat_prompts = _FLAT_PROMPTS_BY_ROLE[role]

    try:
        clf = get_classifier()
        raw = clf(
            image,
            candidate_labels=flat_prompts,
            hypothesis_template=HYPOTHESIS_TEMPLATE,
        )
    except Exception as exc:
        log.error("SigLIP inference failed: %s", exc)
        raise ClassificationError("clothing analysis is temporarily unavailable") from exc

    by_prompt = {r["label"]: r["score"] for r in raw}

    aggregated: list[tuple[str, tuple[str, ...], list[float], float]] = []
    for cls, prompts in class_prompts.items():
        scores = [by_prompt.get(p, 0.0) for p in prompts]
        aggregated.append((cls, prompts, scores, float(np.mean(scores))))

    results: list[dict[str, Any]] = []
    for cls, prompts, scores, class_mean in aggregated:
        if role == "source":
            spec = SOURCE_OUTFITS[cls]
            category = "source-outfit"
            subcategory = cls.replace("-", " ").title()
        else:
            spec = GARMENTS[cls]
            category = spec.category
            subcategory = spec.subcategory

        results.append({
            "label": cls,
            # SigLIP uses independent sigmoid similarities. Keep the absolute
            # score; normalizing across classes can make uniformly poor matches
            # look confident and changes the score when taxonomy size changes.
            "score": round(class_mean, 4),
            "peak": round(float(np.max(scores)), 4),
            "best_prompt": prompts[int(np.argmax(scores))],
            "category": category,
            "subcategory": subcategory,
            "structure": spec.structure,
        })

    results.sort(key=lambda d: d["score"], reverse=True)

    if len(results) > 1:
        gap = results[0]["score"] - results[1]["score"]
        if margin_threshold is None:
            margin_threshold = 0.03
        minimum_score = 0.15
        results[0]["margin"] = round(gap, 4)
        results[0]["runner_up"] = results[1]["label"]
        results[0]["confident"] = bool(
            results[0]["score"] >= minimum_score
            and gap >= margin_threshold
        )
    elif results:
        results[0]["margin"] = results[0]["score"]
        results[0]["runner_up"] = None
        results[0]["confident"] = True

    elapsed = time.perf_counter() - t0
    log.info(
        "SigLIP %s classify: top=%s (%.2f%%) in %.3f s",
        role,
        results[0]["label"] if results else "?",
        results[0]["score"] * 100 if results else 0,
        elapsed,
    )
    return results
