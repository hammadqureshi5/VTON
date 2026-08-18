"""Build a garment-agnostic version of the person image.

The remote model tends to copy the silhouette of whatever the person is already
wearing, which is why a knee-length kurta stays knee-length even when the prompt
asks for a waist-length shirt. Standard virtual try-on pipelines avoid this by
feeding a "clothing-agnostic" person image: the garment area is painted over
with flat grey so there is no hem, no outline and no fabric left to copy.

We locate that area with two small YOLO models (pose for the body landmarks,
segmentation for the person outline), so only the person's own pixels are
touched — the background, face and hands are left exactly as they were.

Everything here degrades gracefully: if a model is unavailable or no person is
detected, the original image is returned unchanged and the caller carries on.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np


log = logging.getLogger(__name__)

POSE_WEIGHTS = "yolo11n-pose.pt"
SEG_WEIGHTS = "yolo11n-seg.pt"

# COCO keypoint indices used by the YOLO pose model.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

# How far the masked band reaches, as a multiple of torso height (shoulder→hip).
NECK_MARGIN = 0.18      # above the shoulders, to catch collars
SHORT_HEM_MARGIN = 0.25  # below the hips, for waist-length garments
LONG_HEM_MARGIN = 0.35   # below the knees, for tunics and long coats
WAIST_MARGIN = 0.10      # above the hips, to catch waistbands
HAND_RADIUS = 0.22       # search area for skin around each wrist
WRIST_BACKSTOP = 0.04    # how far back past the wrist that search may reach
EDGE_GROW = 0.05         # dilation, so no rim of the old garment survives
# Lab distance that still counts as skin. Kept tight because earth-toned fabric
# sits close to skin tone, and leaking the old garment's colour is worse than
# repainting a hand the model will redraw anyway.
SKIN_TOLERANCE = 15.0

VALID_REGIONS = ("upper", "upper_long", "lower", "full")
VALID_FILLS = ("gray", "inpaint", "blur")
VALID_SHAPES = ("silhouette", "body", "block")
BLOCK_PAD = 0.12        # widening of the block beyond the person, in torso units

# Limb thickness for the body figure, as a multiple of shoulder width. Sized for
# a body in close-fitting clothes: wide enough that the figure never reads as
# skeletal, narrow enough that a tunic's flare falls outside it.
FIGURE_EASE = 0.12      # grown all round afterwards, so clothes have some room
ARM_WIDTH = 0.30
LEG_WIDTH = 0.42
NECK_WIDTH = 0.34

_models: dict[str, object] = {}


class MaskError(RuntimeError):
    """Raised when the garment region could not be located."""


def _load(weights: str):
    """Lazily load and cache a YOLO model. Weights download on first use."""
    if weights not in _models:
        from ultralytics import YOLO  # imported late: torch is slow to load

        log.info("loading %s", weights)
        _models[weights] = YOLO(weights)
    return _models[weights]


def _largest_person(result) -> int | None:
    """Index of the biggest detected box, or None when nothing was found."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None
    xyxy = boxes.xyxy.cpu().numpy()
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    return int(np.argmax(areas))


def _keypoints(image: np.ndarray) -> np.ndarray:
    """Return the (17, 3) keypoint array (x, y, confidence) for the main person."""
    result = _load(POSE_WEIGHTS)(image, verbose=False)[0]
    idx = _largest_person(result)
    if idx is None or result.keypoints is None:
        raise MaskError("no person detected in the image")

    xy = result.keypoints.xy.cpu().numpy()[idx]
    conf = result.keypoints.conf
    conf = (
        conf.cpu().numpy()[idx]
        if conf is not None
        else np.ones(len(xy), dtype=np.float32)
    )
    return np.concatenate([xy, conf[:, None]], axis=1)


def _person_mask(image: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Binary mask of the main person's silhouette."""
    h, w = image.shape[:2]
    try:
        result = _load(SEG_WEIGHTS)(image, classes=[0], verbose=False)[0]
        idx = _largest_person(result)
        if idx is None or result.masks is None:
            raise MaskError("segmentation found no person")
        mask = result.masks.data.cpu().numpy()[idx]
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return (mask > 0.5).astype(np.uint8)
    except Exception as exc:
        # Without a silhouette we would repaint the background too, so fall back
        # to the span of the visible landmarks rather than the whole frame.
        log.warning("person segmentation unavailable (%s); using body box", exc)
        visible = kps[kps[:, 2] >= 0.3]
        mask = np.zeros((h, w), dtype=np.uint8)
        if len(visible) == 0:
            return mask
        pad = 0.15 * (visible[:, 0].max() - visible[:, 0].min())
        x0 = int(np.clip(visible[:, 0].min() - pad, 0, w))
        x1 = int(np.clip(visible[:, 0].max() + pad, 0, w))
        mask[:, x0:x1] = 1
        return mask


def _point(kps: np.ndarray, *idx: int, min_conf: float = 0.3) -> float | None:
    """Mean y of the given keypoints, ignoring low-confidence ones."""
    ys = [kps[i][1] for i in idx if kps[i][2] >= min_conf]
    return float(np.mean(ys)) if ys else None


def _band(kps: np.ndarray, region: str, height: int) -> tuple[int, int]:
    """Vertical span of the garment area for this region, in pixels."""
    shoulder_y = _point(kps, L_SHOULDER, R_SHOULDER)
    hip_y = _point(kps, L_HIP, R_HIP)
    if shoulder_y is None or hip_y is None:
        raise MaskError("shoulders or hips not visible; cannot place the mask")

    torso = max(hip_y - shoulder_y, 1.0)
    knee_y = _point(kps, L_KNEE, R_KNEE)
    nose_y = _point(kps, NOSE)

    # Stop at the ankles so shoes and feet survive: every prompt promises the
    # footwear is untouched.
    ankle_y = _point(kps, L_ANKLE, R_ANKLE)
    legs_bottom = ankle_y if ankle_y is not None else float(height)

    if region == "lower":
        top = hip_y - WAIST_MARGIN * torso
        bottom = legs_bottom
    elif region == "full":
        top = shoulder_y - NECK_MARGIN * torso
        bottom = legs_bottom
    elif region == "upper_long":
        top = shoulder_y - NECK_MARGIN * torso
        bottom = (knee_y + LONG_HEM_MARGIN * torso) if knee_y else hip_y + 2.0 * torso
    else:  # "upper"
        top = shoulder_y - NECK_MARGIN * torso
        bottom = hip_y + SHORT_HEM_MARGIN * torso

    # Never paint over the face: stay below the midpoint of nose and shoulders.
    if nose_y is not None and region != "lower":
        top = max(top, nose_y + 0.5 * (shoulder_y - nose_y))

    return int(np.clip(top, 0, height)), int(np.clip(bottom, 0, height))


def _body_figure(
    kps: np.ndarray, size: tuple[int, int], torso: float
) -> np.ndarray | None:
    """Filled outline of the body itself: neck, torso, arms and legs.

    Drawn from the pose landmarks, so its shape depends on the person and not on
    what they are wearing. Restricting the mask to this figure keeps the
    anatomy readable while a tunic's flare — the part that makes the hole look
    like a tunic — falls outside it.

    Returns None when the torso landmarks are missing.
    """
    h, w = size

    def pt(i: int) -> tuple[int, int] | None:
        return (int(kps[i][0]), int(kps[i][1])) if kps[i][2] >= 0.3 else None

    ls, rs, lh, rh = pt(L_SHOULDER), pt(R_SHOULDER), pt(L_HIP), pt(R_HIP)
    if None in (ls, rs, lh, rh):
        return None

    span = float(abs(ls[0] - rs[0])) or 0.75 * torso
    fig = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(fig, [np.array([ls, rs, rh, lh], dtype=np.int32)], 1)

    arm = max(int(ARM_WIDTH * span), 3)
    leg = max(int(LEG_WIDTH * span), 4)
    for a, b, c, width in (
        (L_SHOULDER, L_ELBOW, L_WRIST, arm),
        (R_SHOULDER, R_ELBOW, R_WRIST, arm),
        (L_HIP, L_KNEE, L_ANKLE, leg),
        (R_HIP, R_KNEE, R_ANKLE, leg),
    ):
        joints = [pt(a), pt(b), pt(c)]
        for start, end in zip(joints, joints[1:]):
            if start and end:
                cv2.line(fig, start, end, 1, width)

    # The band reaches above the shoulders to catch collars, so the figure has
    # to reach up there too or the old neckline survives.
    neck = max(int(NECK_WIDTH * span), 3)
    mid = ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2)
    cv2.line(fig, mid, (mid[0], int(mid[1] - 0.4 * torso)), 1, neck)
    cv2.line(fig, ls, rs, 1, neck)

    ease = max(int(FIGURE_EASE * span), 3)
    return cv2.dilate(fig, np.ones((ease, ease), np.uint8))


def _lower_garment_colour(
    image: np.ndarray, person: np.ndarray, below: int, torso: float
) -> tuple[int, int, int] | None:
    """Median colour of the lower garment, sampled just below the masked band.

    Used to repaint the area under the hips. Flat grey there costs the model all
    knowledge of the leg colour, and it fills the gap by matching the new top —
    which is how a brown shalwar comes back black.
    """
    h = image.shape[0]
    start = min(below + int(0.05 * torso), h)
    end = min(below + int(0.45 * torso), h)
    if end <= start:
        return None

    strip = image[start:end]
    inside = person[start:end].astype(bool)
    if inside.sum() < 50:
        return None

    median = np.median(strip[inside].reshape(-1, 3), axis=0)
    return tuple(int(v) for v in median)


def _protect_hands(
    mask: np.ndarray, image: np.ndarray, kps: np.ndarray, torso: float
) -> None:
    """Take the hands back out of the mask, without sparing the sleeve.

    A plain disc around the wrist would also preserve whatever the wrist rests
    against — with arms at the sides that is a patch of the very garment we are
    erasing. So inside the disc we keep only pixels that match the skin tone
    sampled from the face.

    The disc is then cut back to the hand side of the wrist, using the elbow to
    say which way that is. A bare forearm is skin too, and protecting it hands
    the model real photographic skin exactly where a long sleeve from the
    reference has to be painted — which is why a person with rolled-up sleeves
    kept coming back in a short sleeve, and why the arm whose wrist the pose
    model missed was the one that came out right.
    """
    if kps[NOSE][2] < 0.3:
        return

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = mask.shape
    patch = max(int(0.08 * torso), 3)
    nx, ny = int(kps[NOSE][0]), int(kps[NOSE][1])
    face = lab[
        max(ny - patch, 0):min(ny + patch, h),
        max(nx - patch, 0):min(nx + patch, w),
    ]
    if face.size == 0:
        return
    skin = np.median(face.reshape(-1, 3), axis=0)

    radius = max(int(HAND_RADIUS * torso), 8)
    backstop = WRIST_BACKSTOP * torso
    distance = np.linalg.norm(lab - skin, axis=2)
    for wrist, elbow in ((L_WRIST, L_ELBOW), (R_WRIST, R_ELBOW)):
        if kps[wrist][2] < 0.3:
            continue
        wx, wy = float(kps[wrist][0]), float(kps[wrist][1])
        disc = np.zeros_like(mask)
        cv2.circle(disc, (int(wx), int(wy)), radius, 1, -1)

        if kps[elbow][2] >= 0.3:
            # The hand lies beyond the wrist, the forearm behind it. Drop the
            # half of the disc that reaches back up the arm, keeping a little
            # slack so the wrist joint itself stays protected.
            dx, dy = wx - float(kps[elbow][0]), wy - float(kps[elbow][1])
            span = (dx * dx + dy * dy) ** 0.5
            if span > 1.0:
                dx, dy = dx / span, dy / span
                y0, y1 = max(int(wy) - radius, 0), min(int(wy) + radius + 1, h)
                x0, x1 = max(int(wx) - radius, 0), min(int(wx) + radius + 1, w)
                ys, xs = np.mgrid[y0:y1, x0:x1]
                window = disc[y0:y1, x0:x1]
                window[((xs - wx) * dx + (ys - wy) * dy) < -backstop] = 0

        mask[(disc == 1) & (distance < SKIN_TOLERANCE)] = 0


def build_agnostic(
    image_bytes: bytes,
    region: str,
    fill: str = "gray",
    shape: str = "silhouette",
) -> bytes:
    """Return *image_bytes* with the garment area for *region* neutralised.

    *region* is one of ``upper``, ``upper_long``, ``lower`` or ``full``.
    *fill* is ``gray`` (flat neutral, the try-on standard), ``inpaint`` (blend
    from the surrounding pixels) or ``blur`` (destroy detail, keep colour).
    *shape* decides how much of the outline survives:

    ``silhouette``  the person's outline. Erases the fabric but leaves a stencil
                    of the old garment, and a tunic-shaped hole still reads as
                    a tunic.
    ``body``        the outline trimmed to a figure drawn from the pose
                    landmarks. The flare that hangs away from the body goes back
                    to being background, so the hole is body-shaped whatever the
                    person was wearing.
    ``block``       a solid rectangle. Hides the garment, but hides the anatomy
                    and the background with it, leaving the model to invent both.

    Raises MaskError when no person or no usable landmarks are found.
    """
    if region not in VALID_REGIONS:
        raise MaskError(f"unknown region: {region}")
    if fill not in VALID_FILLS:
        raise MaskError(f"unknown fill: {fill}")
    if shape not in VALID_SHAPES:
        raise MaskError(f"unknown shape: {shape}")

    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise MaskError("could not decode the person image")

    h = image.shape[0]
    kps = _keypoints(image)
    top, bottom = _band(kps, region, h)
    if bottom <= top:
        raise MaskError("computed an empty garment band")

    shoulder_y = _point(kps, L_SHOULDER, R_SHOULDER)
    hip_y = _point(kps, L_HIP, R_HIP)
    torso = max(hip_y - shoulder_y, 1.0)

    person = _person_mask(image, kps)

    if shape == "block":
        # A rectangle carries no information about what was underneath it.
        mask = np.zeros_like(person)
        columns = np.where(person[top:bottom].any(axis=0))[0]
        if len(columns) == 0:
            raise MaskError("person not found inside the garment band")
        pad = int(BLOCK_PAD * torso)
        x0 = max(int(columns.min()) - pad, 0)
        x1 = min(int(columns.max()) + pad, mask.shape[1])
        mask[top:bottom, x0:x1] = 1
    else:
        # Grow the outline slightly, otherwise a thin rim of the old garment
        # survives along the edges and the model reads it as the hem.
        grow = max(int(EDGE_GROW * torso), 3)
        mask = cv2.dilate(person, np.ones((grow, grow), np.uint8))
        mask[:top, :] = 0
        mask[bottom:, :] = 0

    _protect_hands(mask, image, kps, torso)

    if not mask.any():
        raise MaskError("garment band did not overlap the person")

    # Everything the garment covers, split into the part that sits on the body
    # and the part that hangs away from it.
    garment = mask.copy()
    flare = None
    if shape == "body":
        figure = _body_figure(kps, image.shape[:2], torso)
        if figure is None:
            log.warning("body landmarks incomplete; keeping the full outline")
        else:
            on_body = garment.astype(bool) & figure.astype(bool)
            mask = on_body.astype(np.uint8)
            flare = (garment.astype(bool) & ~figure.astype(bool)).astype(np.uint8)
            if not mask.any():
                raise MaskError("body figure missed the garment band")

    if fill == "gray":
        out = image.copy()
        out[mask.astype(bool)] = (128, 128, 128)
        # Below the hips the person keeps wearing their own lower garment, so
        # repaint that part in its real colour rather than leaving it neutral.
        if region == "upper_long":
            colour = _lower_garment_colour(image, person, bottom, torso)
            if colour is not None:
                below_hip = mask.astype(bool).copy()
                below_hip[: int(hip_y), :] = False
                out[below_hip] = colour
                log.info("repainted below the hips in the lower garment's colour")
        if flare is not None and flare.any():
            # Give the flare back to the background. Inpainting from the whole
            # garment area, not just the flare, keeps the old fabric's colour
            # from being smeared outwards into the gap it leaves behind.
            background = cv2.inpaint(image, garment * 255, 7, cv2.INPAINT_TELEA)
            out[flare.astype(bool)] = background[flare.astype(bool)]
            log.info("restored the background around the old garment")
    elif fill == "inpaint":
        out = cv2.inpaint(image, garment * 255, 7, cv2.INPAINT_TELEA)
    else:  # blur
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=max(h / 40.0, 5.0))
        out = np.where(garment[:, :, None].astype(bool), blurred, image)

    ok, encoded = cv2.imencode(".png", out)
    if not ok:
        raise MaskError("failed to encode the masked image")

    log.info(
        "masked region=%s shape=%s fill=%s band=%d-%d px",
        region, shape, fill, top, bottom,
    )
    return encoded.tobytes()


def region_for(
    category: str, prompt_label: str, depth: str = "auto"
) -> str | None:
    """Pick the garment region from the selected category and scenario.

    *depth* of ``torso`` limits an upper-body mask to the shirt area above the
    hips, leaving a long garment's lower half untouched. That protects the
    colour of what is worn underneath, at the risk of the old hem surviving.

    Returns None when masking should be skipped, which is the case for layering
    scenarios: a jacket or coat is worn *over* the existing clothes, so erasing
    them would destroy what we are meant to keep.
    """
    person_outfit, _, target = prompt_label.partition("__to__")
    if target in ("jacket", "coat"):
        return None

    if category == "lower-body":
        return "lower"
    if category == "full-body":
        return "full"
    if category == "upper-body":
        if depth == "torso":
            return "upper"
        # A knee-length kurta has to be erased past the knee, otherwise its hem
        # survives and the model copies that length onto the new garment.
        return "upper_long" if person_outfit == "kurta_shalwar" else "upper"
    return None
