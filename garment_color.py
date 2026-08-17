"""Measure the garment colours in the reference image and state them in words.

Colour is the one attribute a static prompt cannot assert. The same text is sent
for every reference, so it can say "hold the hue" but never *which* hue, and the
model settles on whatever its prior suggests: a teal suit came back charcoal,
then brown, then green. Every other fidelity problem we hit — necklines, pocket
squares, cargo pockets, sleeve length — is categorical, and prose fixes those.
Colour is a continuous value that has to come from the pixels.

So we read it here and write it into the prompt as literal text. No extra model
is involved: the hue is measured, not guessed, which makes it far more reliable
than asking a second network to name a colour.

The reference is split into an upper and a lower region when a person is
detected, because a suit, an outfit or a two-piece needs both stated. A flat
garment shot with nobody in it is measured as a single region.
"""
from __future__ import annotations

import colorsys
import logging

import cv2
import numpy as np

import garment_mask

log = logging.getLogger(__name__)

# A cluster must hold this share of a region's pixels before it is worth naming
# as a second colour. Below it we are describing noise, a shadow or a trim.
SECOND_COLOUR_SHARE = 0.20
# ...and it must differ this far in chromaticity — RGB normalised by intensity.
# Neither raw Lab distance nor hue alone works here. The lit and shaded sides of
# one navy jacket are far apart in lightness but are the same cloth, while a
# white t-shirt under a navy jacket differs from it *mostly* in lightness and
# must still be reported. Dividing out intensity separates the two cases: shading
# moves a colour along a line through the origin, a different cloth does not.
SECOND_COLOUR_DISTANCE = 0.05

CLUSTERS = 4
MAX_SAMPLE = 20_000     # pixels per region; k-means on a full image is wasteful
MIN_REGION_PIXELS = 400  # below this the measurement is not worth trusting


class ColourError(RuntimeError):
    """Raised when no garment area could be measured."""


# --------------------------------------------------------------------------- #
# naming
# --------------------------------------------------------------------------- #

# Hue bands in degrees. Teal is called out on its own because it is exactly the
# colour the model kept sliding off, in both directions.
_HUES = (
    (15, "red"),
    (40, "orange"),
    (52, "amber"),
    (66, "yellow"),
    (95, "yellow-green"),
    (145, "green"),
    (165, "green leaning blue"),
    (192, "blue-green (teal)"),
    (205, "cyan leaning blue"),
    (250, "blue"),
    (280, "blue-violet"),
    (310, "purple"),
    (335, "magenta"),
    (360, "red"),
)


def _hue_name(deg: float) -> str:
    for edge, name in _HUES:
        if deg < edge:
            return name
    return "red"


def _lightness_word(light: float) -> str:
    if light < 0.10:
        return "near-black"
    if light < 0.22:
        return "very dark"
    if light < 0.42:
        return "dark"
    if light < 0.62:
        return "mid-toned"
    if light < 0.80:
        return "light"
    if light < 0.93:
        return "pale"
    return "near-white"


def _saturation_word(sat: float) -> str:
    if sat < 0.12:
        return "almost neutral"
    if sat < 0.30:
        return "muted"
    if sat < 0.55:
        return "moderately saturated"
    if sat < 0.78:
        return "strong"
    return "vivid"


def name_rgb(rgb: tuple[int, int, int]) -> str:
    """Turn an RGB triple into a phrase a diffusion model can act on."""
    r, g, b = (c / 255.0 for c in rgb)
    hue, light, sat = colorsys.rgb_to_hls(r, g, b)
    hue_deg = hue * 360.0

    light_word = _lightness_word(light)
    sat_word = _saturation_word(sat)

    # With almost no saturation the hue is meaningless — it is a neutral, and
    # naming a hue would invite the model to paint one.
    if sat < 0.08 or light < 0.06 or light > 0.96:
        if light < 0.10:
            return "black"
        if light > 0.93:
            return "white"
        return f"{light_word} neutral grey"

    return f"{light_word}, {sat_word} {_hue_name(hue_deg)}"


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#%02X%02X%02X" % rgb


def _chromaticity(rgb: tuple[int, int, int]) -> np.ndarray:
    """RGB divided by its own intensity: colour with brightness taken out."""
    total = float(sum(rgb)) or 1.0
    return np.array(rgb, dtype=np.float32) / total


# --------------------------------------------------------------------------- #
# measurement
# --------------------------------------------------------------------------- #


def _skin_mask(image: np.ndarray) -> np.ndarray:
    """Rough skin detector, so arms and faces do not colour the garment."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    return ((cr >= 133) & (cr <= 175) & (cb >= 77) & (cb <= 128)).astype(np.uint8)


def _foreground(image: np.ndarray) -> np.ndarray:
    """Mask of the subject in a plain-background product shot.

    Reference images are overwhelmingly a garment or a model on seamless studio
    paper, so anything close to the colour of the border is background.
    """
    h, w = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab).astype(np.float32)

    band = max(2, min(h, w) // 60)
    border = np.concatenate([
        lab[:band].reshape(-1, 3), lab[-band:].reshape(-1, 3),
        lab[:, :band].reshape(-1, 3), lab[:, -band:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)

    dist = np.linalg.norm(lab - bg, axis=2)
    fg = (dist > 20.0).astype(np.uint8)

    # Close pinholes, then keep only the largest blob: stray specks of shadow on
    # the backdrop would otherwise be measured as garment.
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == largest).astype(np.uint8)
    return fg


def _regions(image: np.ndarray) -> dict[str, np.ndarray]:
    """Upper and lower garment masks, or a single region when nobody is found."""
    fg = _foreground(image)
    skin = _skin_mask(image)
    base = fg & (1 - skin)

    h = image.shape[0]
    try:
        kps = garment_mask._keypoints(image)
        person = garment_mask._person_mask(image, kps)
        base = base & person
    except Exception as exc:
        log.info("no person in the reference (%s); measuring it as one garment", exc)
        return {"garment": base}

    shoulder = garment_mask._point(kps, garment_mask.L_SHOULDER, garment_mask.R_SHOULDER)
    hip = garment_mask._point(kps, garment_mask.L_HIP, garment_mask.R_HIP)
    knee = garment_mask._point(kps, garment_mask.L_KNEE, garment_mask.R_KNEE)
    ankle = garment_mask._point(kps, garment_mask.L_ANKLE, garment_mask.R_ANKLE)

    if shoulder is None or hip is None:
        return {"garment": base}

    out: dict[str, np.ndarray] = {}

    upper = np.zeros_like(base)
    upper[int(shoulder):int(hip)] = 1
    out["upper"] = base & upper

    # Down to the ankles when they are visible, so trousers are measured over
    # their whole length rather than only the thigh.
    bottom = ankle if ankle is not None else (knee if knee is not None else h)
    if bottom and bottom > hip:
        lower = np.zeros_like(base)
        lower[int(hip):int(min(bottom, h))] = 1
        out["lower"] = base & lower

    return out


def _dominant(image: np.ndarray, mask: np.ndarray) -> list[tuple[tuple[int, int, int], float]]:
    """Cluster a masked region and return [(rgb, share), ...], largest first."""
    pixels = image[mask.astype(bool)]
    if len(pixels) < MIN_REGION_PIXELS:
        return []

    if len(pixels) > MAX_SAMPLE:
        idx = np.linspace(0, len(pixels) - 1, MAX_SAMPLE).astype(int)
        pixels = pixels[idx]

    # Cluster in Lab, where distance tracks how different two colours look.
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3)
    lab = np.float32(lab)

    k = min(CLUSTERS, len(lab))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centres = cv2.kmeans(
        lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.ravel()

    out = []
    for i in range(k):
        share = float((labels == i).sum()) / len(labels)
        centre = np.uint8(centres[i]).reshape(1, 1, 3)
        bgr = cv2.cvtColor(centre, cv2.COLOR_Lab2BGR).reshape(3)
        out.append(((int(bgr[2]), int(bgr[1]), int(bgr[0])), share, centres[i]))

    out.sort(key=lambda t: -t[1])
    return out


def measure(image_bytes: bytes) -> dict:
    """Measure the reference's garment colours.

    Returns {region: [{"rgb", "hex", "name", "share"}, ...]} with at most two
    entries per region, largest area first.
    """
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None:
        raise ColourError("could not decode the reference image")

    out: dict[str, list[dict]] = {}
    for region, mask in _regions(image).items():
        clusters = _dominant(image, mask)
        if not clusters:
            continue

        top_rgb, top_share, top_lab = clusters[0]
        entries = [{
            "rgb": top_rgb,
            "hex": _hex(top_rgb),
            "name": name_rgb(top_rgb),
            "share": round(top_share, 3),
        }]

        # A second colour is worth naming only when it covers real area and is
        # genuinely a different colour, not the shaded side of the same cloth.
        for rgb, share, lab in clusters[1:]:
            if share < SECOND_COLOUR_SHARE:
                continue
            gap = float(np.linalg.norm(_chromaticity(rgb) - _chromaticity(top_rgb)))
            if gap < SECOND_COLOUR_DISTANCE:
                continue
            entries.append({
                "rgb": rgb,
                "hex": _hex(rgb),
                "name": name_rgb(rgb),
                "share": round(share, 3),
            })
            break

        out[region] = entries

    if not out:
        raise ColourError("no garment area could be measured")
    return out


# --------------------------------------------------------------------------- #
# prompt text
# --------------------------------------------------------------------------- #

_LABELS = {
    "upper": "the garment on the torso",
    "lower": "the garment on the legs",
    "garment": "the garment",
}

# Which measured regions each category is allowed to talk about. A lower-body
# swap must not be told the colour of the top in the reference: the top is not
# changing, and naming a colour for it invites the model to repaint it. The
# unnamed "garment" region — a flat garment shot with no person — is always
# allowed, since it is the thing being swapped whatever the category.
CATEGORY_REGIONS = {
    "upper-body": ("upper", "garment"),
    "upper-garment": ("upper", "garment"),
    "lower-body": ("lower", "garment"),
    "lower-garment": ("lower", "garment"),
    "full-body": ("upper", "lower", "garment"),
}


def for_category(measurement: dict, category: str | None) -> dict:
    """Drop measured regions this category has no business restating."""
    allowed = CATEGORY_REGIONS.get((category or "").strip())
    if allowed is None:
        return measurement
    return {k: v for k, v in measurement.items() if k in allowed}


def prompt_block(measurement: dict) -> str:
    """Render a measurement as a paragraph to append to the prompt."""
    lines = []
    for region, entries in measurement.items():
        label = _LABELS.get(region, region)
        first = entries[0]
        line = f"- {label} is {first['name']}, hex {first['hex']}"
        if len(entries) > 1:
            second = entries[1]
            line += (f"; a second colour covers much of the same area: "
                     f"{second['name']}, hex {second['hex']}")
        lines.append(line + ".")

    return (
        "Measured colour. These colours were sampled from the reference image "
        "itself, so they are the reference's real values and outrank any "
        "impression to the contrary:\n"
        + "\n".join(lines)
        + "\nPaint those colours at that lightness and that saturation. A result "
        "that reads lighter, darker, greyer or shifted to a neighbouring hue is "
        "wrong, however plausible it looks on the garment."
    )


def describe(image_bytes: bytes) -> str | None:
    """Measure the reference and return prompt text, or None if it cannot."""
    try:
        return prompt_block(measure(image_bytes))
    except Exception as exc:
        log.warning("colour measurement failed: %s", exc)
        return None
