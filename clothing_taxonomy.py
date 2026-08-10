"""Shared clothing taxonomy for automatic virtual try-on routing.

The source person and the reference image are intentionally classified with
different vocabularies.  A source image contains a person wearing an outfit;
a reference can be a flat-lay product, a mannequin, or a modeled outfit.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceOutfitSpec:
    """Broad description of the clothing currently worn in Image 1."""

    key: str
    description: str
    structure: str
    prompts: tuple[str, ...]


@dataclass(frozen=True)
class GarmentSpec:
    """A target category/subcategory that can be routed automatically."""

    key: str
    category: str
    subcategory: str
    structure: str
    description: str
    prompts: tuple[str, ...]
    detail_focus: str


CATEGORY_LABELS = {
    "upper-garment": "Upper garment",
    "lower-garment": "Lower garment",
    "full-outfit": "Full outfit",
}


# ---------------------------------------------------------------------------
# Source outfits — what the person in Image 1 is wearing (4 generic classes)
# ---------------------------------------------------------------------------
SOURCE_OUTFITS: dict[str, SourceOutfitSpec] = {
    "shirt-and-bottom": SourceOutfitSpec(
        key="shirt-and-bottom",
        description="a short upper garment worn with a separate lower garment",
        structure="two-piece",
        prompts=(
            "a person wearing a shirt or t-shirt with separate pants or trousers",
            "a person in a short top and a clearly separate lower garment",
        ),
    ),
    "kameez-shalwar": SourceOutfitSpec(
        key="kameez-shalwar",
        description="a long kameez worn with loose shalwar trousers",
        structure="two-piece-long-top",
        prompts=(
            "a person wearing a Pakistani shalwar kameez with a long tunic and loose trousers",
            "a South Asian two-piece outfit with a long embroidered top and baggy gathered lower garment",
        ),
    ),
    "kurta-and-bottom": SourceOutfitSpec(
        key="kurta-and-bottom",
        description="a long kurta or tunic over trousers or pajama",
        structure="long-top",
        prompts=(
            "a person wearing a long kurta or tunic over trousers",
            "a person in a below-the-hip top with side slits and separate pants",
        ),
    ),
    "dress-or-outfit": SourceOutfitSpec(
        key="dress-or-outfit",
        description="a dress, gown, suit, coat outfit, or other non-standard outfit",
        structure="one-piece",
        prompts=(
            "a person wearing a one-piece dress, gown, or jumpsuit",
            "a person wearing a formal suit, coat outfit, or layered outerwear ensemble",
        ),
    ),
}


# ---------------------------------------------------------------------------
# Reference garments — what is shown in Image 2 (6 generic classes)
# ---------------------------------------------------------------------------
GARMENTS: dict[str, GarmentSpec] = {
    # ── Upper garment (short — ends at or near the waist) ────────────────
    "shirt": GarmentSpec(
        key="shirt",
        category="upper-garment",
        subcategory="Shirt",
        structure="upper",
        description="the shirt, t-shirt, blouse, polo, or sweater shown in Image 2",
        prompts=(
            "a single standalone short upper garment such as a shirt, t-shirt, polo, blouse, or sweater",
            "a catalog reference of a top that ends at or near the waist, not a long tunic or kurta",
        ),
        detail_focus="neckline, collar, buttons, sleeves, cuffs, hem length, fit, and any graphic or logo placement",
    ),

    # ── Upper garment (long — kurta / tunic) ─────────────────────────────
    "kurta": GarmentSpec(
        key="kurta",
        category="upper-garment",
        subcategory="Kurta",
        structure="upper-long",
        description="the kurta or long tunic shown in Image 2",
        prompts=(
            "a single standalone long kurta or tunic that extends well below the hips with side slits",
            "a South Asian kurta with embroidery, a long hem reaching the knees, and visible side slits",
        ),
        detail_focus="neckline and placket, embroidery, cuffs, side slits, sleeve length, exact below-the-hip hem length, and drape",
    ),

    # ── Full outfit: shalwar kameez ──────────────────────────────────────
    "kameez-shalwar": GarmentSpec(
        key="kameez-shalwar",
        category="full-outfit",
        subcategory="Kameez shalwar",
        structure="two-piece-long-top",
        description="the complete kameez shalwar shown in Image 2",
        prompts=(
            "a complete Pakistani shalwar kameez outfit with a long embroidered kameez top and loose gathered shalwar trousers",
            "a coordinated South Asian two-piece outfit showing the kameez neckline, embroidery, side slits, and gathered shalwar",
        ),
        detail_focus="kameez neckline, embroidery, sleeves, side slits and length, plus shalwar gathering, volume, cuffs, and matching fabric",
    ),

    # ── Full outfit: dress / coat / pant (formal / layered) ──────────────
    "dress-coat-pant": GarmentSpec(
        key="dress-coat-pant",
        category="full-outfit",
        subcategory="Dress coat pant",
        structure="layered-two-piece",
        description="the complete coat, blazer, or suit outfit with trousers shown in Image 2",
        prompts=(
            "a complete outfit with a coat, blazer, or suit jacket worn with formal trousers or dress pants",
            "a coordinated layered outfit showing outerwear over a shirt with matching or contrasting trousers",
        ),
        detail_focus="coat or blazer lapels, buttons, pockets, layering, the inner shirt if visible, and the trouser waistband, cut, and length",
    ),

    # ── Full outfit: shirt and lower (casual two-piece) ──────────────────
    "shirt-and-lower": GarmentSpec(
        key="shirt-and-lower",
        category="full-outfit",
        subcategory="Shirt and lower",
        structure="two-piece",
        description="the complete shirt-and-bottom outfit shown in Image 2",
        prompts=(
            "a complete casual outfit with a shirt or t-shirt and separate pants, jeans, trousers, or shorts",
            "a modeled two-piece outfit where both the upper top and the lower garment are clearly visible together",
        ),
        detail_focus="shirt or top neckline, sleeves, hem and tuck state, plus the exact referenced bottom type, waistband, cut, and length",
    ),

    # ── Full outfit: dress / gown (one-piece) ────────────────────────────
    "dress": GarmentSpec(
        key="dress",
        category="full-outfit",
        subcategory="Dress",
        structure="one-piece",
        description="the complete dress or gown shown in Image 2",
        prompts=(
            "a complete one-piece dress or gown covering the torso and lower body",
            "a catalog or modeled dress whose neckline, bodice, waist, skirt, and hem are visible",
        ),
        detail_focus="neckline, bodice, waist construction, sleeves, closure, skirt silhouette, and exact hem length",
    ),
}


# ---------------------------------------------------------------------------
# Legacy aliases — map old fine-grained labels to the new generic keys
# ---------------------------------------------------------------------------
LEGACY_TARGET_ALIASES = {
    # Old upper-garment labels → shirt
    "t-shirt": "shirt",
    "sweater": "shirt",
    "hoodie": "shirt",
    "blouse": "shirt",
    "polo": "shirt",
    # Old upper-layer labels → shirt (classifier will see the garment shape)
    "jacket": "dress-coat-pant",
    "coat": "dress-coat-pant",
    "blazer": "dress-coat-pant",
    # Old lower-garment labels → shirt-and-lower (rarely sent alone now)
    "trousers": "shirt-and-lower",
    "jeans": "shirt-and-lower",
    "casual-pants": "shirt-and-lower",
    "joggers": "shirt-and-lower",
    "shorts": "shirt-and-lower",
    "skirt": "shirt-and-lower",
    "shalwar": "kameez-shalwar",
    # Old full-outfit labels
    "shalwar-kameez": "kameez-shalwar",
    "shirt-and-bottom-outfit": "shirt-and-lower",
    "tshirt-and-bottom-outfit": "shirt-and-lower",
    "blazer-and-trousers-outfit": "dress-coat-pant",
    "activewear-outfit": "shirt-and-lower",
    "suit": "dress-coat-pant",
    "gown": "dress",
    "jumpsuit": "dress",
    # Legacy text aliases
    "shirt and trousers": "shirt-and-lower",
    "shirt and pants": "shirt-and-lower",
    "t-shirt and pants": "shirt-and-lower",
    "blazer and trousers": "dress-coat-pant",
    "dress or gown": "dress",
    "sweater or hoodie": "shirt",
    "jacket or coat": "dress-coat-pant",
    "gym clothes": "shirt-and-lower",
}

LEGACY_SOURCE_ALIASES = {
    # Old source labels → new generic source keys
    "short-top-and-bottom": "shirt-and-bottom",
    "long-top-and-bottom": "kurta-and-bottom",
    "outerwear-and-bottom": "dress-or-outfit",
    "dress-or-gown": "dress-or-outfit",
    "jumpsuit": "dress-or-outfit",
    "suit": "dress-or-outfit",
    "shalwar-kameez": "kameez-shalwar",
    "activewear": "shirt-and-bottom",
    # Legacy text aliases
    "kurta": "kurta-and-bottom",
    "shalwar kameez": "kameez-shalwar",
    "shirt and trousers": "shirt-and-bottom",
    "shirt and pants": "shirt-and-bottom",
    "t-shirt and pants": "shirt-and-bottom",
    "blazer and trousers": "dress-or-outfit",
    "dress or gown": "dress-or-outfit",
    "sweater or hoodie": "shirt-and-bottom",
    "jacket or coat": "dress-or-outfit",
    "gym clothes": "shirt-and-bottom",
}


def resolve_garment(key: str) -> GarmentSpec | None:
    """Resolve a current or legacy target label."""

    return GARMENTS.get(LEGACY_TARGET_ALIASES.get(key, key))


def resolve_source_outfit(key: str) -> SourceOutfitSpec | None:
    """Resolve a current or legacy source-outfit label."""

    return SOURCE_OUTFITS.get(LEGACY_SOURCE_ALIASES.get(key, key))


def public_taxonomy() -> list[dict[str, object]]:
    """Return categories/subcategories without classifier prompt internals."""

    categories: list[dict[str, object]] = []
    for category, label in CATEGORY_LABELS.items():
        categories.append({
            "name": category,
            "label": label,
            "subcategories": [
                {
                    "key": spec.key,
                    "label": spec.subcategory,
                    "structure": spec.structure,
                }
                for spec in GARMENTS.values()
                if spec.category == category
            ],
        })
    return categories
