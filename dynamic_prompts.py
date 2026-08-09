"""Build dynamic Flux prompts from SigLIP classification of both images.

Given what the person is currently wearing (Image A) and what the
reference garment is (Image B), this module constructs a highly specific
prompt that tells the Flux model exactly what transition to perform.

Prompt-engineering notes
------------------------
* Flux works best when the prompt is explicit about what to *remove* and
  what to *add*.  Vague phrases like "swap the outfit" tend to ghost the
  old garment or generate a weird hybrid.
* Structural transitions (one-piece → two-piece) need explicit
  instructions to "reveal the waistband / hips / legs" or the model
  will extend the old garment.
* Negative cues ("do NOT lengthen the shirt", "do NOT create a tunic")
  help avoid the most common hallucinations.
* Fabric fidelity is improved by reminding the model about folds,
  creases, seams, and draping at specific body landmarks.
"""
from __future__ import annotations

import logging
from clothing_classifier import GARMENT_STRUCTURE

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Human-readable descriptions — more detail than before so the model
# understands the *shape* of each garment, not just the name.
# ---------------------------------------------------------------------------
CLASS_DESCRIPTIONS: dict[str, str] = {
    "kurta": (
        "a long, loose, straight-cut kurta tunic that extends well below "
        "the waist, past the hips and toward the knees, with side slits"
    ),
    "shalwar kameez": (
        "a shalwar kameez — a long kameez tunic top reaching the knees "
        "paired with loose, gathered shalwar trousers"
    ),
    "suit": (
        "a formal two-piece suit with a tailored, buttoned jacket and "
        "matching trousers of the same fabric"
    ),
    "shirt and trousers": (
        "a collared dress shirt tucked into formal trousers with a belt"
    ),
    "shirt and pants": (
        "a casual button-up or printed shirt with pants"
    ),
    "t-shirt and pants": (
        "a round-neck or crew-neck t-shirt with casual pants"
    ),
    "blazer and trousers": (
        "a smart-casual blazer layered over a shirt, paired with "
        "contrasting trousers (not a matching suit)"
    ),
    "dress or gown": (
        "a one-piece dress or gown — a single continuous garment flowing "
        "from the shoulders down"
    ),
    "sweater or hoodie": (
        "a knitted sweater, pullover, or hooded sweatshirt worn as the "
        "main torso layer"
    ),
    "jacket or coat": (
        "an outer-layer jacket or coat worn over other clothing"
    ),
    "gym clothes": (
        "athletic activewear — a sport jersey or fitted top with shorts "
        "or track pants"
    ),
}


# ---------------------------------------------------------------------------
# Core prompt fragments — reused across many templates.
# ---------------------------------------------------------------------------

# Preservation clause — tells Flux what NOT to change.
_PRESERVE = (
    "IMPORTANT — keep ALL of the following completely unchanged and "
    "identical to the original photo: the person's face, facial features, "
    "skin tone, hair style, hair color, body proportions, hand positions, "
    "shoe style, exact pose, and the entire background scene. "
    "Do not alter lighting direction or camera angle."
)

# Reference-matching clause — tells Flux to copy the garment exactly.
_MATCH_REF = (
    "REFERENCE MATCHING IS THE TOP PRIORITY. "
    "The reference image defines EVERY visual detail of the new outfit: "
    "exact colors, exact fabric, exact texture, exact pattern, exact fit. "
    "Both the upper garment AND lower garment must be pixel-accurate "
    "copies of what appears in the reference image. "
    "Do NOT invent, change, or hallucinate any color, pattern, fabric, "
    "or detail — copy only what you see in the reference."
)

# Fabric realism clause.
_FABRIC_REALISM = (
    "Render the fabric with photorealistic quality: natural folds and "
    "creases at the shoulders, elbows, waist, and knees; correct shadow "
    "fall under folds; visible seam lines; fabric weight and drape "
    "appropriate to the material shown in the reference."
)

# Anatomy clause — used when a transition exposes skin.
_ANATOMY = (
    "Where the new garment exposes skin that was previously covered, "
    "synthesize realistic skin with correct anatomy, natural muscle "
    "definition, matching skin tone, consistent lighting, and seamless "
    "blending at garment edges."
)


# ---------------------------------------------------------------------------
# Structure-based transition templates.
#
# Key = (source_structure, target_structure)
# Placeholders: {source}, {target}, {match_ref}, {preserve}, {fabric},
#               {anatomy}
# ---------------------------------------------------------------------------
TEMPLATES: dict[tuple[str, str], str] = {

    # ── ONE-PIECE → TWO-PIECE ────────────────────────────────────────────
    ("one-piece", "two-piece"): (
        "Look at the reference image. Copy BOTH garments exactly — same "
        "colors, same fabrics, same patterns, same fit. Every detail "
        "must come from the reference image, nothing invented.\n\n"

        "The person is wearing {source}. REMOVE this entirely. Strip it "
        "from the body, leaving no trace of the long garment.\n\n"

        "Put the reference outfit on the person:\n"
        "• TOP must be short (waist or hip length only). Do NOT extend "
        "below the hips.\n"
        "• BOTTOM must be a separate garment with a visible waistband.\n"
        "• Show clear separation between top and bottom at the waist.\n"
        "• Reveal the full legs in the bottom garment.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    # ── TWO-PIECE → TWO-PIECE ────────────────────────────────────────────
    ("two-piece", "two-piece"): (
        "Look at the reference image. Copy BOTH garments exactly — same "
        "colors, same fabrics, same patterns, same fit. Every detail "
        "must come from the reference image.\n\n"

        "Remove the person's {source} completely — both top and bottom.\n\n"

        "Put the reference outfit on the person:\n"
        "• Fit the new top naturally to the torso.\n"
        "• Fit the new bottom naturally to the hips and legs.\n"
        "• Maintain clear separation between top and bottom at the waist.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    # ── ONE-PIECE → ONE-PIECE ────────────────────────────────────────────
    ("one-piece", "one-piece"): (
        "Look at the reference image. Copy the garment exactly — same "
        "color, same fabric, same pattern, same fit, same length. "
        "Every detail must come from the reference image.\n\n"

        "Remove the person's {source} completely.\n\n"

        "Put the reference garment on the person. It is a single "
        "continuous piece flowing naturally from the shoulders with "
        "no artificial waist seam.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    # ── TWO-PIECE → ONE-PIECE ────────────────────────────────────────────
    ("two-piece", "one-piece"): (
        "Look at the reference image. Copy the garment exactly — same "
        "color, same fabric, same pattern, same fit, same length.\n\n"

        "Remove the person's {source} completely — both pieces.\n\n"

        "Put the reference garment on the person:\n"
        "• Single continuous piece from shoulders to hem.\n"
        "• NO visible waistband or belt line.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),
}


# ---------------------------------------------------------------------------
# Special-case overrides for the most common transitions that benefit from
# hyper-specific instructions. These have been tuned to avoid the most
# common failure modes (ghosting, hybrid garments, wrong length, etc.).
#
# Each key is (source_class, target_class).
# ---------------------------------------------------------------------------
_SPECIAL_CASES: dict[tuple[str, str], str] = {

    # ── KURTA transitions (most problematic — the long tunic persists) ───

    ("kurta", "shirt and pants"): (
        "Look at the reference image. Copy BOTH garments exactly: same "
        "shirt color, same shirt pattern, same pants color, same pants "
        "wash, same pants fit.\n\n"

        "Remove the person's long kurta tunic completely. Erase every "
        "trace of the long fabric.\n\n"

        "Put the reference outfit on the person:\n"
        "• SHORT waist-length shirt (NOT a long kurta). Collar and "
        "sleeves exactly from reference.\n"
        "• PANTS exactly from reference. Structured fabric, not soft "
        "cotton. Clear waistband and pockets. Full length.\n"
        "• Clear waist separation between shirt and pants.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    ("kurta", "shirt and trousers"): (
        "Look at the reference image. Copy BOTH garments exactly: same "
        "dress shirt color/fabric, same formal trousers color/crease.\n\n"

        "Remove the person's long kurta tunic completely. Erase every "
        "trace of the long fabric.\n\n"

        "Put the reference outfit on the person:\n"
        "• Dress shirt tucked in at the waist (NOT a long kurta).\n"
        "• Formal creased trousers with a belt.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    ("kurta", "suit"): (
        "Look at the reference image. Copy the formal suit exactly: "
        "same fabric, lapel, buttons, and matching trousers.\n\n"

        "Remove the person's long kurta tunic completely.\n\n"

        "Put the reference suit on the person:\n"
        "• Buttoned suit jacket (standard hip length, NOT a long coat).\n"
        "• Matching formal trousers.\n"
        "• Clear two-piece structure.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    ("kurta", "t-shirt and pants"): (
        "Look at the reference image. Copy BOTH garments exactly: same "
        "t-shirt color/print, same pants color/wash/fit.\n\n"

        "Remove the person's long kurta tunic completely.\n\n"

        "Put the reference outfit on the person:\n"
        "• SHORT t-shirt ending at the waist (NOT a long tunic).\n"
        "• PANTS exactly from reference. Structured fabric with waistband.\n"
        "• Clear separation between top and bottom.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    ("kurta", "blazer and trousers"): (
        "Look at the reference image. Copy the blazer and trousers "
        "exactly: same fabrics, colors, and fit.\n\n"

        "Remove the person's long kurta tunic completely.\n\n"

        "Put the reference outfit on the person:\n"
        "• Blazer jacket (standard hip length, NOT a long coat).\n"
        "• Separate trousers with waistband.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    # ── SHALWAR KAMEEZ transitions ───────────────────────────────────────

    ("shalwar kameez", "shirt and pants"): (
        "Look at the reference image. It shows a casual shirt and pants. "
        "Copy BOTH garments exactly as they appear in the reference — "
        "same shirt color, same shirt pattern, same pants color, same "
        "pants wash, same pants fit. Every detail of the outfit must come "
        "from the reference image, nothing invented.\n\n"

        "Now remove the person's shalwar kameez completely — erase the "
        "long kameez top and the baggy shalwar trousers entirely.\n\n"

        "Put the reference outfit on the person:\n"
        "• SHORT waist-length shirt (not a long kameez). Collar, sleeves, "
        "fabric, color, pattern — all from the reference.\n"
        "• PANTS exactly from the reference: same fabric color, same wash, "
        "same fit, same pockets, same leg shape. Structured fabric, not "
        "soft or baggy. Full-length to the shoes.\n"
        "• Clear separation between shirt and pants at the waist.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    ("shalwar kameez", "shirt and trousers"): (
        "Look at the reference image. It shows a dress shirt and formal "
        "trousers. Copy BOTH garments exactly — same shirt color, same "
        "shirt fabric, same trouser color, same trouser fabric and crease. "
        "Every detail must come from the reference.\n\n"

        "Remove the person's shalwar kameez completely — erase both the "
        "long kameez and the baggy shalwar.\n\n"

        "Put the reference outfit on the person:\n"
        "• Dress shirt tucked in at the waist — color and fabric from "
        "the reference only.\n"
        "• Formal trousers with crease and belt — color, fabric, and "
        "fit from the reference only. NOT baggy like shalwar.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    ("shalwar kameez", "suit"): (
        "Look at the reference image. It shows a formal suit — jacket "
        "and matching trousers. Copy the suit exactly: same fabric, same "
        "color, same lapel, same buttons, same trouser crease.\n\n"

        "Remove the person's shalwar kameez completely — erase both "
        "pieces.\n\n"

        "Put the reference suit on the person:\n"
        "• Tailored suit jacket — NOT a kameez.\n"
        "• Matching trousers — NOT baggy shalwar.\n"
        "• Sharp, structured, formal.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    ("shalwar kameez", "t-shirt and pants"): (
        "Look at the reference image. It shows a t-shirt and pants. "
        "Copy BOTH garments exactly as they appear in the reference — "
        "same t-shirt color, same t-shirt print, same pants color, same "
        "pants wash, same pants fit. Every detail of the outfit must come "
        "from the reference image, nothing invented.\n\n"

        "Now remove the person's shalwar kameez completely — erase the "
        "long kameez tunic and the baggy shalwar trousers entirely.\n\n"

        "Put the reference outfit on the person:\n"
        "• SHORT t-shirt ending at the waist (not a long tunic). Color, "
        "neckline, print — all from the reference.\n"
        "• PANTS exactly from the reference: same fabric color, same wash, "
        "same fit, same pockets, same leg shape. Structured fabric, not "
        "soft or baggy. Full-length to the shoes.\n"
        "• Clear separation between t-shirt and pants at the waist.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    # ── SUIT transitions ─────────────────────────────────────────────────

    ("suit", "shirt and pants"): (
        "Look at the reference image. Copy BOTH garments exactly: same "
        "casual shirt collar/pattern, same pants color/wash/fit.\n\n"

        "Remove the person's formal suit completely — both jacket and "
        "trousers.\n\n"

        "Put the reference outfit on the person:\n"
        "• Casual shirt exactly from reference.\n"
        "• Jeans exactly from reference (NOT suit trousers).\n"
        "• Look should be casual, not formal.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    ("suit", "kurta"): (
        "Look at the reference image. Copy the long kurta tunic exactly: "
        "same fabric, embroidery, neckline, and length.\n\n"

        "Remove the person's formal suit completely — both jacket and "
        "trousers.\n\n"

        "Put the reference kurta on the person:\n"
        "• SINGLE continuous garment extending below the hips.\n"
        "• NO waist break, no separate top and bottom.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    # ── DRESS / GOWN transitions ─────────────────────────────────────────

    ("dress or gown", "shirt and pants"): (
        "Look at the reference image. Copy BOTH garments exactly: same "
        "shirt color/pattern, same pants color/wash/fit.\n\n"

        "Remove the person's dress or gown completely. Erase the single "
        "long garment.\n\n"

        "Put the reference outfit on the person:\n"
        "• SHORT shirt ending at the waist (NOT a dress-length top).\n"
        "• Separate pants with a waistband.\n"
        "• Clear separation between top and bottom at the waist.\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    ("dress or gown", "suit"): (
        "Look at the reference image. Copy the formal suit exactly: "
        "same fabric, lapel, buttons, matching trousers.\n\n"

        "Remove the person's dress or gown completely.\n\n"

        "Put the reference suit on the person:\n"
        "• Tailored suit jacket and matching trousers.\n"
        "• Clear two-piece structure (NOT a single dress).\n\n"

        "{preserve}\n\n{fabric}\n\n{anatomy}"
    ),

    # ── SAME-CLASS transition (person already wearing the target) ────────
    # When source == target, we still re-dress to match the *reference*.

    ("kurta", "kurta"): (
        "Look at the reference image. Copy the reference kurta exactly: "
        "same fabric, color, pattern, neckline, sleeve length, side slit, "
        "and overall length.\n\n"

        "Replace the person's existing kurta with the reference kurta.\n"
        "The new kurta should drape naturally following the pose.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    ("shalwar kameez", "shalwar kameez"): (
        "Look at the reference image. Copy the reference shalwar kameez "
        "exactly: same kameez fabric/color/length, same shalwar "
        "fabric/gathering style.\n\n"

        "Replace the person's existing outfit with the reference one.\n\n"

        "{preserve}\n\n{fabric}"
    ),

    ("suit", "suit"): (
        "Look at the reference image. Copy the reference suit exactly: "
        "same jacket lapel/buttons/fabric, same trousers crease/fit.\n\n"

        "Replace the person's existing suit with the reference one.\n"
        "Maintain the sharp two-piece structure.\n\n"

        "{preserve}\n\n{fabric}"
    ),
}


def build_prompt(person_class: str, garment_class: str) -> str:
    """Build a dynamic Flux prompt from the two SigLIP classifications.

    Parameters
    ----------
    person_class : what the person in Image A is currently wearing
    garment_class : what the reference garment in Image B is

    Returns
    -------
    A complete prompt string ready to send to Flux.
    """
    src_structure = GARMENT_STRUCTURE.get(person_class, "two-piece")
    tgt_structure = GARMENT_STRUCTURE.get(garment_class, "two-piece")

    src_desc = CLASS_DESCRIPTIONS.get(person_class, person_class)
    tgt_desc = CLASS_DESCRIPTIONS.get(garment_class, garment_class)

    # 1. Check for a specific (class, class) override first.
    key = (person_class, garment_class)
    if key in _SPECIAL_CASES:
        template = _SPECIAL_CASES[key]
    else:
        # 2. Fall back to the structure-based template.
        template = TEMPLATES.get(
            (src_structure, tgt_structure),
            TEMPLATES[("two-piece", "two-piece")],  # safe fallback
        )

    prompt = template.format(
        source=src_desc,
        target=tgt_desc,
        match_ref=_MATCH_REF,
        preserve=_PRESERVE,
        fabric=_FABRIC_REALISM,
        anatomy=_ANATOMY,
    )

    log.info(
        "Dynamic prompt: %s → %s (%s→%s)\n%s",
        person_class, garment_class,
        src_structure, tgt_structure,
        prompt[:300],
    )
    return prompt
