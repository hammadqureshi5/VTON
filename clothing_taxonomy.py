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


SOURCE_OUTFITS: dict[str, SourceOutfitSpec] = {
    "short-top-and-bottom": SourceOutfitSpec(
        key="short-top-and-bottom",
        description="a short upper garment worn with a separate lower garment",
        structure="two-piece",
        prompts=(
            "a person wearing a waist-length shirt or t-shirt with separate pants",
            "a person in a short casual top and a clearly separate lower garment",
            "a two-piece outfit with a visible break between the top and bottom",
        ),
    ),
    "long-top-and-bottom": SourceOutfitSpec(
        key="long-top-and-bottom",
        description="a long tunic-style upper garment worn over a lower garment",
        structure="long-top",
        prompts=(
            "a person wearing a long tunic or kurta over trousers",
            "a person in a below-the-hip top with side slits and separate pants",
            "a long loose upper garment extending toward the knees over a bottom",
        ),
    ),
    "outerwear-and-bottom": SourceOutfitSpec(
        key="outerwear-and-bottom",
        description="an outer jacket, blazer, hoodie, or coat over other clothing",
        structure="layered",
        prompts=(
            "a person wearing an outer jacket or coat over clothes",
            "a person in layered outerwear with a separate lower garment",
            "a person whose visible main garment is a blazer, hoodie, jacket, or coat",
        ),
    ),
    "dress-or-gown": SourceOutfitSpec(
        key="dress-or-gown",
        description="a continuous dress or gown covering the torso and lower body",
        structure="one-piece",
        prompts=(
            "a person wearing a one-piece dress",
            "a person wearing a long continuous gown",
            "a single garment covering the body from the shoulders to the hem",
        ),
    ),
    "jumpsuit": SourceOutfitSpec(
        key="jumpsuit",
        description="a one-piece jumpsuit with an attached top and trouser legs",
        structure="one-piece-legged",
        prompts=(
            "a person wearing a one-piece jumpsuit",
            "a single garment with an attached top and full trouser legs",
            "a person in a romper or jumpsuit with no separate waistband garment",
        ),
    ),
    "suit": SourceOutfitSpec(
        key="suit",
        description="a tailored jacket with matching formal trousers",
        structure="two-piece",
        prompts=(
            "a person wearing a matching tailored suit jacket and trousers",
            "a person in a formal business suit made from one matching fabric",
            "a coordinated two-piece suit with lapels and formal trousers",
        ),
    ),
    "shalwar-kameez": SourceOutfitSpec(
        key="shalwar-kameez",
        description="a long kameez worn with loose shalwar trousers",
        structure="two-piece-long-top",
        prompts=(
            "a person wearing a Pakistani shalwar kameez",
            "a long kameez tunic worn with loose gathered shalwar trousers",
            "a South Asian two-piece outfit with a long top and baggy lower garment",
        ),
    ),
    "activewear": SourceOutfitSpec(
        key="activewear",
        description="an athletic top with shorts, joggers, or track pants",
        structure="two-piece",
        prompts=(
            "a person wearing a coordinated athletic outfit",
            "a person in a sports top with shorts or track pants",
            "a person dressed in gym clothes or activewear",
        ),
    ),
}


GARMENTS: dict[str, GarmentSpec] = {
    # Upper garments
    "t-shirt": GarmentSpec(
        key="t-shirt",
        category="upper-garment",
        subcategory="T-shirt",
        structure="upper",
        description="the T-shirt shown in Image 2",
        prompts=(
            "a single standalone t-shirt product, not a complete outfit",
            "a catalog reference of a crew-neck or V-neck tee",
            "a t-shirt whose neckline, sleeves, hem, color, and print are clearly visible",
        ),
        detail_focus="neckline, sleeve shape and length, shoulder seams, hem length, fit, and any graphic or logo placement",
    ),
    "shirt": GarmentSpec(
        key="shirt",
        category="upper-garment",
        subcategory="Shirt",
        structure="upper",
        description="the shirt or blouse shown in Image 2",
        prompts=(
            "a single standalone button-up shirt or blouse product",
            "a catalog reference of a collared shirt with a front placket",
            "a shirt whose collar, buttons, cuffs, sleeves, and hem are clearly visible",
        ),
        detail_focus="collar, placket, buttons, cuffs, sleeve length, hem shape, tuck state, and fit",
    ),
    "sweater": GarmentSpec(
        key="sweater",
        category="upper-garment",
        subcategory="Sweater",
        structure="upper",
        description="the sweater or pullover shown in Image 2",
        prompts=(
            "a single standalone knitted sweater or pullover product",
            "a catalog reference of a sweater with no hood",
            "a knit top whose neckline, cuffs, ribbing, texture, and hem are visible",
        ),
        detail_focus="neckline, knit texture, ribbing, cuffs, sleeve volume, hem length, and fit",
    ),
    "hoodie": GarmentSpec(
        key="hoodie",
        category="upper-garment",
        subcategory="Hoodie",
        structure="upper-layer",
        description="the hoodie shown in Image 2",
        prompts=(
            "a single standalone hooded sweatshirt product",
            "a catalog reference of a pullover or zip-front hoodie",
            "a hoodie whose hood, drawstrings, cuffs, pocket, zipper, and hem are visible",
        ),
        detail_focus="hood construction, drawstrings, zipper if present, pocket shape, cuffs, hem, sleeve volume, and fit",
    ),
    "jacket": GarmentSpec(
        key="jacket",
        category="upper-garment",
        subcategory="Jacket",
        structure="upper-layer",
        description="the jacket shown in Image 2",
        prompts=(
            "a single standalone waist-length or hip-length jacket product",
            "a catalog reference of an outer jacket, not a long coat or suit blazer",
            "a jacket whose collar, closure, pockets, cuffs, and hem are clearly visible",
        ),
        detail_focus="collar, front closure, zipper or buttons, pockets, cuffs, hem length, lining visibility, and fit",
    ),
    "coat": GarmentSpec(
        key="coat",
        category="upper-garment",
        subcategory="Coat",
        structure="upper-layer-long",
        description="the coat shown in Image 2",
        prompts=(
            "a single standalone long coat or overcoat product",
            "a catalog reference of outerwear extending below the hips",
            "a long coat whose lapels or collar, closure, pockets, sleeves, and hem are visible",
        ),
        detail_focus="lapels or collar, closure, pockets, cuffs, exact below-the-hip length, silhouette, and layering",
    ),
    "blazer": GarmentSpec(
        key="blazer",
        category="upper-garment",
        subcategory="Blazer",
        structure="upper-layer",
        description="the blazer shown in Image 2",
        prompts=(
            "a single standalone tailored blazer product without matching trousers",
            "a catalog reference of a structured sport coat or blazer",
            "a blazer whose lapels, buttons, pockets, shoulders, and hem are visible",
        ),
        detail_focus="lapel shape, button count and placement, pockets, shoulder structure, cuffs, vent, length, and fit",
    ),
    "kurta": GarmentSpec(
        key="kurta",
        category="upper-garment",
        subcategory="Kurta",
        structure="upper-long",
        description="the kurta shown in Image 2",
        prompts=(
            "a single standalone South Asian kurta tunic product",
            "a catalog reference of a long kurta top with side slits",
            "a kurta whose neckline, placket, sleeves, embroidery, side slits, and length are visible",
        ),
        detail_focus="neckline and placket, embroidery, cuffs, side slits, sleeve length, exact below-the-hip hem length, and drape",
    ),

    # Lower garments
    "trousers": GarmentSpec(
        key="trousers",
        category="lower-garment",
        subcategory="Trousers",
        structure="lower",
        description="the formal trousers shown in Image 2",
        prompts=(
            "a single standalone pair of formal trousers",
            "a catalog reference of tailored dress pants, not jeans or joggers",
            "trousers whose waistband, pleats, pockets, crease, leg cut, and hem are visible",
        ),
        detail_focus="waistband, rise, closure, pleats, pockets, crease, leg width, break, and hem length",
    ),
    "jeans": GarmentSpec(
        key="jeans",
        category="lower-garment",
        subcategory="Jeans",
        structure="lower",
        description="the jeans shown in Image 2",
        prompts=(
            "a single standalone pair of denim jeans",
            "a catalog reference of jeans with denim texture and five-pocket construction",
            "jeans whose wash, waistband, pockets, seams, leg cut, and hem are visible",
        ),
        detail_focus="denim wash and texture, waistband, rise, fly, pockets, stitching, leg cut, distressing, and hem",
    ),
    "casual-pants": GarmentSpec(
        key="casual-pants",
        category="lower-garment",
        subcategory="Casual pants",
        structure="lower",
        description="the casual pants or chinos shown in Image 2",
        prompts=(
            "a single standalone pair of casual pants or chinos",
            "a catalog reference of non-denim casual pants, not formal trousers",
            "pants whose waistband, pockets, leg shape, fabric, and hem are visible",
        ),
        detail_focus="waistband, rise, closure, pockets, fabric, leg cut, cuff if present, and hem length",
    ),
    "joggers": GarmentSpec(
        key="joggers",
        category="lower-garment",
        subcategory="Joggers",
        structure="lower",
        description="the joggers or sweatpants shown in Image 2",
        prompts=(
            "a single standalone pair of joggers or sweatpants",
            "a catalog reference of casual drawstring pants with elastic cuffs",
            "joggers whose waistband, drawstring, pockets, leg taper, and cuffs are visible",
        ),
        detail_focus="elastic waistband, drawstring, pockets, fabric weight, leg taper, cuffs, and length",
    ),
    "shorts": GarmentSpec(
        key="shorts",
        category="lower-garment",
        subcategory="Shorts",
        structure="lower-short",
        description="the shorts shown in Image 2",
        prompts=(
            "a single standalone pair of shorts",
            "a catalog reference of a lower garment ending above or near the knees",
            "shorts whose waistband, pockets, leg opening, inseam, and hem are visible",
        ),
        detail_focus="waistband, rise, closure or drawstring, pockets, inseam, leg opening, and exact hem length",
    ),
    "skirt": GarmentSpec(
        key="skirt",
        category="lower-garment",
        subcategory="Skirt",
        structure="lower-skirt",
        description="the skirt shown in Image 2",
        prompts=(
            "a single standalone skirt product",
            "a catalog reference of a waist-worn skirt, not a dress",
            "a skirt whose waistband, silhouette, pleats or slit, and hem length are visible",
        ),
        detail_focus="waistband, rise, closure, silhouette, pleats or slit, volume, and exact hem length",
    ),
    "shalwar": GarmentSpec(
        key="shalwar",
        category="lower-garment",
        subcategory="Shalwar",
        structure="lower-loose",
        description="the shalwar trousers shown in Image 2",
        prompts=(
            "a single standalone pair of loose South Asian shalwar trousers",
            "a catalog reference of gathered baggy shalwar pants",
            "shalwar trousers whose waistband, gathering, volume, taper, and cuffs are visible",
        ),
        detail_focus="waistband, gathering, crotch depth, fabric volume, leg taper, cuffs, and length",
    ),

    # Full outfits
    "dress": GarmentSpec(
        key="dress",
        category="full-outfit",
        subcategory="Dress",
        structure="one-piece",
        description="the complete dress shown in Image 2",
        prompts=(
            "a complete one-piece dress reference, not a separate top and skirt",
            "a catalog or modeled dress covering both the torso and lower body",
            "a dress whose neckline, bodice, waist construction, sleeves, skirt, and hem are visible",
        ),
        detail_focus="neckline, bodice, waist construction, sleeves, closure, skirt silhouette, and exact hem length",
    ),
    "gown": GarmentSpec(
        key="gown",
        category="full-outfit",
        subcategory="Gown",
        structure="one-piece",
        description="the complete gown shown in Image 2",
        prompts=(
            "a complete long formal gown reference",
            "a floor-length one-piece evening gown covering the torso and lower body",
            "a gown whose neckline, bodice, waist, sleeves, train, and floor-length hem are visible",
        ),
        detail_focus="neckline, bodice structure, waist, sleeves, embellishment, skirt volume, train, and exact floor-length hem",
    ),
    "jumpsuit": GarmentSpec(
        key="jumpsuit",
        category="full-outfit",
        subcategory="Jumpsuit",
        structure="one-piece-legged",
        description="the complete jumpsuit shown in Image 2",
        prompts=(
            "a complete one-piece jumpsuit reference with attached trouser legs",
            "a catalog or modeled jumpsuit, not a separate top and pants",
            "a jumpsuit whose neckline, bodice, waist, sleeves, legs, and closure are visible",
        ),
        detail_focus="neckline, bodice, waist construction, sleeves, closure, pockets, leg cut, and full length",
    ),
    "suit": GarmentSpec(
        key="suit",
        category="full-outfit",
        subcategory="Suit",
        structure="two-piece",
        description="the complete matching suit shown in Image 2",
        prompts=(
            "a complete matching suit reference with jacket and trousers",
            "a coordinated formal suit whose jacket and pants use the same fabric",
            "a modeled or catalog suit showing lapels, buttons, shirt layering, and matching trousers",
        ),
        detail_focus="jacket lapels, shoulders, buttons, pockets, vents, shirt or tie only if shown, and matching trouser cut",
    ),
    "shalwar-kameez": GarmentSpec(
        key="shalwar-kameez",
        category="full-outfit",
        subcategory="Shalwar kameez",
        structure="two-piece-long-top",
        description="the complete shalwar kameez shown in Image 2",
        prompts=(
            "a complete Pakistani shalwar kameez reference with a long top and loose trousers",
            "a coordinated kameez tunic and shalwar lower garment shown together",
            "a South Asian outfit showing the kameez neckline, embroidery, side slits, and gathered shalwar",
        ),
        detail_focus="kameez neckline, embroidery, sleeves, side slits and length, plus shalwar gathering, volume, cuffs, and matching fabric",
    ),
    "shirt-and-bottom-outfit": GarmentSpec(
        key="shirt-and-bottom-outfit",
        category="full-outfit",
        subcategory="Shirt and bottom outfit",
        structure="two-piece",
        description="the complete shirt-and-bottom outfit shown in Image 2",
        prompts=(
            "a complete outfit reference showing a button-up shirt and a separate lower garment",
            "a coordinated shirt with trousers, jeans, chinos, shorts, or a skirt to transfer together",
            "a modeled two-piece outfit where both the shirt and bottom are clearly visible",
        ),
        detail_focus="shirt collar, sleeves, placket, hem and tuck state, plus the exact referenced bottom type, waistband, cut, and length",
    ),
    "tshirt-and-bottom-outfit": GarmentSpec(
        key="tshirt-and-bottom-outfit",
        category="full-outfit",
        subcategory="T-shirt and bottom outfit",
        structure="two-piece",
        description="the complete T-shirt-and-bottom outfit shown in Image 2",
        prompts=(
            "a complete outfit reference showing a t-shirt and a separate lower garment",
            "a coordinated tee with pants, jeans, joggers, shorts, or a skirt to transfer together",
            "a modeled two-piece casual outfit where both the t-shirt and bottom are visible",
        ),
        detail_focus="T-shirt neckline, sleeves, hem and print, plus the exact referenced bottom type, waistband, cut, and length",
    ),
    "blazer-and-trousers-outfit": GarmentSpec(
        key="blazer-and-trousers-outfit",
        category="full-outfit",
        subcategory="Blazer and trousers outfit",
        structure="layered-two-piece",
        description="the complete blazer-and-trousers outfit shown in Image 2",
        prompts=(
            "a complete smart-casual outfit with a blazer and non-matching trousers",
            "a coordinated sport coat, inner shirt, and contrasting pants shown together",
            "a modeled blazer outfit that is not a matching formal suit",
        ),
        detail_focus="blazer lapels, buttons, pockets and layering, the inner top only if visible, and the contrasting trouser waistband, cut, and length",
    ),
    "activewear-outfit": GarmentSpec(
        key="activewear-outfit",
        category="full-outfit",
        subcategory="Activewear outfit",
        structure="two-piece",
        description="the complete activewear outfit shown in Image 2",
        prompts=(
            "a complete coordinated athletic or gym outfit",
            "a sports top with matching or coordinated shorts, leggings, joggers, or track pants",
            "a modeled activewear set where both the upper and lower garments are visible",
        ),
        detail_focus="top neckline and sleeves, logos or paneling, lower-garment type and waistband, athletic fabric, fit, and exact lengths",
    ),
}


LEGACY_TARGET_ALIASES = {
    "shirt and trousers": "shirt-and-bottom-outfit",
    "shirt and pants": "shirt-and-bottom-outfit",
    "t-shirt and pants": "tshirt-and-bottom-outfit",
    "blazer and trousers": "blazer-and-trousers-outfit",
    "dress or gown": "dress",
    "sweater or hoodie": "sweater",
    "jacket or coat": "jacket",
    "gym clothes": "activewear-outfit",
}

LEGACY_SOURCE_ALIASES = {
    "kurta": "long-top-and-bottom",
    "shalwar kameez": "shalwar-kameez",
    "suit": "suit",
    "shirt and trousers": "short-top-and-bottom",
    "shirt and pants": "short-top-and-bottom",
    "t-shirt and pants": "short-top-and-bottom",
    "blazer and trousers": "outerwear-and-bottom",
    "dress or gown": "dress-or-gown",
    "sweater or hoodie": "outerwear-and-bottom",
    "jacket or coat": "outerwear-and-bottom",
    "gym clothes": "activewear",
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
