"""Zero-shot clothing classifier using SigLIP.

Classifies a person's outfit into one of 11 categories using prompt
ensembling (3 paraphrases per class, averaged).  The model is loaded
once and cached globally so subsequent calls are fast (~40 ms on GPU,
~1-2 s on CPU).

Extracted from siglip_clothing_classifier_v2.ipynb.
"""
from __future__ import annotations

import logging
import time
from io import BytesIO
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import pipeline

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_ID = "google/siglip2-base-patch16-224"       # primary
FALLBACK_MODEL_ID = "google/siglip-base-patch16-224"  # fallback
HYPOTHESIS_TEMPLATE = "This is a photo of {}."

_classifier = None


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


# ---------------------------------------------------------------------------
# Candidate labels — 3 paraphrases per class for prompt ensembling.
# ---------------------------------------------------------------------------
CLASS_PROMPTS: dict[str, list[str]] = {
    "kurta": [
        "a person wearing a long kurta tunic that falls below the hips",
        "a person in a traditional South Asian kurta with side slits",
        "a long loose straight-cut tunic shirt worn untucked over trousers",
    ],
    "shalwar kameez": [
        "a person wearing a shalwar kameez with loose baggy trousers",
        "a person in a long kameez tunic with wide gathered shalwar",
        "a traditional Pakistani shalwar kameez outfit in one matching fabric",
    ],
    "suit": [
        "a person in a matching suit jacket and trousers of the same fabric",
        "a person wearing a formal two-piece business suit with a tie",
        "a person in a tailored suit with a buttoned blazer and dress shoes",
    ],
    "shirt and trousers": [
        "a person in a collared dress shirt and formal trousers, no jacket",
        "a person wearing a tucked-in button-up shirt with dress pants and a belt",
        "office wear: a plain formal shirt with creased trousers",
    ],
    "shirt and pants": [
        "a person wearing a casual button-up shirt and pants",
        "a person in an untucked casual shirt with pants",
        "a checked or printed casual shirt worn with chinos",
    ],
    "t-shirt and pants": [
        "a person wearing a plain t-shirt and pants",
        "a person in a short-sleeve t-shirt with casual pants",
        "casual streetwear: a t-shirt and pants",
    ],
    "blazer and trousers": [
        "a person wearing a blazer over a shirt with contrasting trousers",
        "a person in a sport coat and mismatched pants",
        "a smart-casual jacket over a shirt, not a matching suit",
    ],
    "dress or gown": [
        "a person wearing a long one-piece dress with no waist seam",
        "a person in a floor-length evening gown",
        "a single continuous garment falling from shoulders to ankles",
    ],
    "sweater or hoodie": [
        "a person wearing a knitted sweater or pullover",
        "a person in a hooded sweatshirt",
        "a jumper worn over the torso with casual pants",
    ],
    "jacket or coat": [
        "a person wearing a heavy winter coat or puffer jacket",
        "a person in a long outdoor overcoat",
        "a zipped jacket worn as the outermost layer",
    ],
    "gym clothes": [
        "a person wearing athletic gym clothes",
        "a person in a sports jersey and shorts",
        "an activewear tracksuit for exercise",
    ],
}

# One-piece = single continuous garment; two-piece = separate top + bottom.
GARMENT_STRUCTURE: dict[str, str] = {
    "kurta":              "one-piece",
    "shalwar kameez":     "two-piece",
    "suit":               "two-piece",
    "shirt and trousers": "two-piece",
    "shirt and pants":    "two-piece",
    "t-shirt and pants":  "two-piece",
    "blazer and trousers":"two-piece",
    "dress or gown":      "one-piece",
    "sweater or hoodie":  "two-piece",
    "jacket or coat":     "two-piece",
    "gym clothes":        "two-piece",
}

# Flat list of all prompt strings for the pipeline call.
_FLAT_PROMPTS = [p for prompts in CLASS_PROMPTS.values() for p in prompts]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def classify_clothing(
    image_bytes: bytes,
    margin_threshold: float = 0.05,
) -> list[dict[str, Any]]:
    """Classify clothing in an image.

    Parameters
    ----------
    image_bytes : raw image bytes (PNG, JPEG, etc.)
    margin_threshold : minimum score gap between #1 and #2 to be "confident"

    Returns
    -------
    List of dicts sorted best-first, each with:
        label, score, peak, best_prompt, structure, confident (on #1 only)
    """
    t0 = time.perf_counter()
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        log.warning("Could not decode image: %s", exc)
        return []

    try:
        clf = get_classifier()
        raw = clf(
            image,
            candidate_labels=_FLAT_PROMPTS,
            hypothesis_template=HYPOTHESIS_TEMPLATE,
        )
    except Exception as exc:
        log.error("SigLIP inference failed: %s", exc)
        return []

    by_prompt = {r["label"]: r["score"] for r in raw}

    results: list[dict[str, Any]] = []
    for cls, prompts in CLASS_PROMPTS.items():
        scores = [by_prompt.get(p, 0.0) for p in prompts]
        results.append({
            "label": cls,
            "score": round(float(np.mean(scores)), 4),
            "peak": round(float(np.max(scores)), 4),
            "best_prompt": prompts[int(np.argmax(scores))],
            "structure": GARMENT_STRUCTURE[cls],
        })

    results.sort(key=lambda d: d["score"], reverse=True)

    if len(results) > 1:
        gap = results[0]["score"] - results[1]["score"]
        results[0]["confident"] = bool(gap >= margin_threshold)

    elapsed = time.perf_counter() - t0
    log.info(
        "SigLIP classify: top=%s (%.2f%%) in %.3f s",
        results[0]["label"] if results else "?",
        results[0]["score"] * 100 if results else 0,
        elapsed,
    )
    return results
