"""Compose role-explicit prompts for fully automatic virtual try-on."""
from __future__ import annotations

import logging
from typing import Any

from clothing_taxonomy import (
    CATEGORY_LABELS,
    GarmentSpec,
    resolve_garment,
    resolve_source_outfit,
)

log = logging.getLogger(__name__)


_CUSTOM_LOWER_PROMPT = (
    "Replace the person's lower-body garment with the garment from the "
    "reference image. Match the reference exactly: same garment category, "
    "color, pattern, fabric texture, waistband, fly and closure, pockets, "
    "leg cut, and total length. Fit it naturally to the hips and legs with "
    "realistic folds and shadows following the pose. The upper-body "
    "clothing, face, hair, hands, shoes, and background stay exactly as "
    "they are.Match the reference lower-body garment's exact coverage and length. "
    "Generate realistic legs only where newly exposed by the reference garment. "
    "If the reference garment is longer than the original clothing, extend the "
    "garment naturally to cover the legs exactly as shown in the reference, "
    "with realistic folds, seams, and fabric details."
)


_IMAGE_ROLES = (
    "IMAGE 1 is the source person and is the only authority for identity, "
    "body, pose, framing, lighting, and background. IMAGE 2 is the clothing "
    "reference and is the only authority for the replacement garment. Do not "
    "copy the face, body, pose, hands, setting, or camera view from Image 2."
)

_REFERENCE_MATCH = (
    "Read the garment directly from Image 2. Reproduce only visible evidence: "
    "the exact colors, pattern scale and placement, material appearance, "
    "texture, seams, panels, trim, closures, pockets, logos, embellishments, "
    "silhouette, fit, and length. If a detail is hidden or unclear, use the "
    "least-inventive physically plausible continuation. Never replace a visible "
    "reference detail with a stereotype associated with the detected label."
)

_DIMENSION_LOCK = (
    "CRITICAL DIMENSION RULE: The garment dimensions must match Image 2 "
    "exactly. Do not lengthen, shorten, widen, narrow, or reshape any garment "
    "piece beyond what is visible in Image 2. If Image 2 shows a waist-length "
    "shirt, keep it waist-length — do not extend it into a tunic or kurta. "
    "If Image 2 shows a long kurta, keep it long — do not shorten it into a "
    "shirt. The hem, sleeves, and overall silhouette must precisely match the "
    "reference garment's actual visible dimensions."
)

_PRESERVE = (
    "Keep Image 1's face, facial features, expression, skin tone, hair, body "
    "shape and proportions, hands, pose, camera angle, crop, perspective, "
    "lighting, shadows, background, footwear, and visible accessories "
    "unchanged. Clothing replacement must not beautify, reshape, age, or "
    "otherwise redesign the person."
)

_INTEGRATION = (
    "Fit the referenced clothing to Image 1's existing body and pose with "
    "realistic scale, gravity, drape, folds, seams, contact shadows, and edge "
    "occlusion. Preserve correct hand, hair, and accessory overlap. Do not add "
    "or remove limbs or fingers. Where a shorter garment reveals skin that was "
    "covered in Image 1, reconstruct only the newly visible area using the same "
    "skin tone, anatomy, focus, grain, and lighting."
)

_OUTPUT = (
    "Return one coherent photorealistic edited image. No split screen, collage, "
    "before-and-after layout, duplicate person, garment floating beside the "
    "person, text, labels, border, or watermark."
)


_SCOPE_INSTRUCTIONS = {
    "upper-garment": (
        "Modify only the upper-body clothing required by Image 2. Remove any "
        "upper garment being replaced cleanly so no old collar, sleeve, hem, "
        "pattern, or long fabric remains. Keep Image 1's lower garment and "
        "footwear unchanged. Do not extend the upper garment below its visible "
        "hem in Image 2."
    ),
    "lower-garment": (
        "Replace only the lower-body garment from its natural waistband to its "
        "hem. Remove the old lower garment cleanly so no old waistband, pockets, "
        "leg shape, pattern, or fabric remains. Keep Image 1's upper garments and "
        "footwear unchanged, while rebuilding physically correct overlaps at the "
        "waist, hands, top hem, and shoes."
    ),
    "full-outfit": (
        "Replace the COMPLETE visible outfit on Image 1 with EVERY clothing "
        "piece visible in Image 2. You MUST replace BOTH the upper garment AND "
        "the lower garment together — do not leave the old shirt, old pants, or "
        "any part of the old outfit behind. Remove the old outfit cleanly with "
        "no hybrid collars, sleeves, hems, waistbands, patterns, or fabric left "
        "behind. Preserve Image 1's footwear and accessories unless they must be "
        "naturally occluded by the new clothing; do not import the reference "
        "model's accessories."
    ),
}


_STRUCTURE_INSTRUCTIONS = {
    "upper": (
        "Treat the reference as one upper garment. Preserve its exact hem and "
        "sleeve lengths from Image 2; do not turn it into a tunic, kurta, "
        "dress, jacket, or full outfit. If Image 2 shows a short shirt ending "
        "at the waist, the result must also end at the waist."
    ),
    "upper-layer": (
        "Treat the reference as an outer upper layer. Preserve the existing base "
        "clothing beneath it; replace only an existing outer layer, or add the "
        "reference layer if none exists. Match whether it is open or closed and "
        "create natural torso layering without replacing the lower garment."
    ),
    "upper-layer-long": (
        "Treat the reference as long outerwear. Preserve the existing base "
        "clothing beneath it; replace only an existing outer layer, or add the "
        "reference coat if none exists. Match its exact below-the-hip length and "
        "opening; do not shorten it into a jacket or extend it into a dress."
    ),
    "upper-long": (
        "Treat the reference as a long upper garment (kurta/tunic). Preserve "
        "its exact side slits and below-the-hip length while keeping the "
        "existing lower garment. Do not shorten it into a regular shirt and do "
        "not lengthen it beyond what is visible in Image 2."
    ),
    "lower": (
        "Treat the reference as one lower garment with two leg openings. Preserve "
        "the exact rise, leg cut, and length; do not change the upper garment."
    ),
    "lower-short": (
        "Treat the reference as shorts. End both legs at the exact reference hem "
        "and reveal only the anatomically correct portions of Image 1's legs."
    ),
    "lower-skirt": (
        "Treat the reference as one skirt volume from waistband to hem. Do not "
        "create trouser legs or turn it into a dress."
    ),
    "lower-loose": (
        "Treat the reference as a loose gathered lower garment. Preserve its "
        "volume, gathering, taper, and cuffs rather than converting it to pants."
    ),
    "one-piece": (
        "Treat the reference as one complete dress or gown. Preserve every "
        "visible construction seam and the exact shoulder-to-hem silhouette; do "
        "not split it into a separate top and bottom."
    ),
    "one-piece-legged": (
        "Treat the reference as one connected jumpsuit with attached trouser "
        "legs. Preserve the visible waist construction without creating a "
        "separate top and pants."
    ),
    "two-piece": (
        "Treat the reference as a complete coordinated multi-garment outfit. "
        "Transfer BOTH the upper AND lower pieces together. Replace the person's "
        "existing shirt/top AND pants/bottom simultaneously. Do not keep either "
        "the old upper or old lower garment — both must be fully replaced with "
        "the pieces from Image 2. Preserve their exact waist relationship, "
        "overlap, and separate silhouettes."
    ),
    "two-piece-long-top": (
        "Transfer both the long upper piece (kameez) and loose lower piece "
        "(shalwar). Replace BOTH garments completely — do not keep the old shirt "
        "or old pants. Preserve the upper garment's side slits and exact length "
        "plus the lower garment's gathering and volume; do not merge them into "
        "a dress."
    ),
    "layered-two-piece": (
        "Transfer every clearly visible referenced clothing layer, including the "
        "outer coat/blazer/jacket AND the lower garment (trousers). Replace BOTH "
        "the upper and lower pieces completely — do not leave the old pants or "
        "old shirt behind. Preserve realistic layer order and do not convert "
        "contrasting pieces into a matching suit."
    ),
}


def _source_boundary_instruction(source_structure: str, target: GarmentSpec) -> str:
    """Handle partial edits when Image 1 currently has a one-piece garment."""

    if target.category == "full-outfit":
        return ""

    if (
        target.structure in ("upper-layer", "upper-layer-long")
        and source_structure in ("one-piece", "one-piece-legged")
    ):
        return (
            "Keep Image 1's existing one-piece garment intact as the base layer. "
            "Place the referenced outerwear over it with physically correct "
            "occlusion; do not split the one-piece garment at the waist."
        )

    if source_structure == "one-piece":
        if target.category == "upper-garment":
            return (
                "Image 1's current garment crosses the waist as one piece. "
                "Replace its upper portion with the reference garment, preserve "
                "the lower portion's visible color, texture, silhouette, and "
                "length as a separate skirt-like lower garment, and create one "
                "clean natural waist boundary."
            )
        return (
            "Image 1's current garment crosses the waist as one piece. Preserve "
            "the bodice's visible appearance as a separate upper garment ending "
            "naturally at the waist, then replace everything below that boundary "
            "with the referenced lower garment."
        )

    if source_structure == "one-piece-legged":
        if target.category == "upper-garment":
            return (
                "Image 1's current jumpsuit crosses the waist as one piece. "
                "Preserve its lower leg portions as a separate pair of pants with "
                "the same visible appearance, add a natural waistband, and "
                "replace only the upper portion."
            )
        return (
            "Image 1's current jumpsuit crosses the waist as one piece. Preserve "
            "its bodice as a separate upper garment ending naturally at the "
            "waist, then replace its attached legs with the referenced lower garment."
        )

    return ""


def build_prompt(
    person_class: str,
    garment_class: str,
    *,
    source_confident: bool = True,
    target_confident: bool = True,
) -> str:
    """Build a category/subcategory-specific prompt from automatic routing."""

    source = resolve_source_outfit(person_class)
    target = resolve_garment(garment_class)
    if target is None:
        raise ValueError(f"unsupported garment class: {garment_class}")

    if source is None or not source_confident:
        source_hint = (
            "The source-outfit classification is uncertain. Inspect Image 1 "
            "directly and remove only clothing inside the requested edit scope."
        )
    else:
        source_hint = (
            f"Image 1 currently appears to contain {source.description}. Use this "
            "only as removal guidance; visible pixels in Image 1 override the label."
        )

    confidence_note = ""
    if not target_confident:
        confidence_note = (
            " The automatic subcategory label has low confidence, so use it only "
            "to choose the edit region; Image 2's visible garment construction "
            "must override the label."
        )

    category_label = CATEGORY_LABELS[target.category]
    scope_instruction = _SCOPE_INSTRUCTIONS[target.category]
    structure_instruction = _STRUCTURE_INSTRUCTIONS[target.structure]
    source_structure = (
        source.structure
        if source is not None and source_confident
        else "unknown"
    )
    boundary_instruction = _source_boundary_instruction(source_structure, target)
    if boundary_instruction:
        boundary_instruction = f"\n{boundary_instruction}"

    if target.category == "lower-garment":
        prompt = (
            "VIRTUAL TRY-ON IMAGE EDIT\n\n"
            f"1. IMAGE ROLES\n{_IMAGE_ROLES}\n\n"
            f"2. TARGET\nAutomatically routed as {category_label} > "
            f"{target.subcategory}: {target.description}.{confidence_note}\n\n"
            f"3. INSTRUCTIONS\n{_CUSTOM_LOWER_PROMPT}\n\n"
            f"4. OUTPUT\n{_OUTPUT}"
        )
    else:
        prompt = (
            "VIRTUAL TRY-ON IMAGE EDIT\n\n"
        f"1. IMAGE ROLES\n{_IMAGE_ROLES}\n\n"
        f"2. TARGET\nAutomatically routed as {category_label} > "
        f"{target.subcategory}: {target.description}.{confidence_note}\n"
        f"Pay special attention to {target.detail_focus}.\n"
        f"{_REFERENCE_MATCH}\n\n"
        f"3. DIMENSION LOCK\n{_DIMENSION_LOCK}\n\n"
        f"4. EDIT SCOPE\n{scope_instruction}\n{structure_instruction}"
        f"{boundary_instruction}\n\n"
        f"5. SOURCE CLEANUP\n{source_hint} Remove replaced fabric completely "
        "before fitting the new garment; do not blend old and new clothing.\n\n"
        f"6. PRESERVATION\n{_PRESERVE}\n\n"
        f"7. PHYSICAL INTEGRATION\n{_INTEGRATION}\n\n"
        f"8. OUTPUT\n{_OUTPUT}"
    )

    log.info(
        "Automatic prompt: source=%s target=%s category=%s confident=%s/%s",
        person_class,
        target.key,
        target.category,
        source_confident,
        target_confident,
    )
    return prompt


def build_prompt_from_results(
    source_result: dict[str, Any],
    reference_result: dict[str, Any],
) -> str:
    """Build a prompt directly from top classifier result dictionaries."""

    return build_prompt(
        source_result.get("label", "unknown"),
        reference_result["label"],
        source_confident=bool(source_result.get("confident", False)),
        target_confident=bool(reference_result.get("confident", False)),
    )
