"""Flask UI for the Flux virtual-try-on model.

Routes:
    GET  /                  — render the form
    GET  /api/categories    — list categories + prompts (JSON, for the UI)
    POST /api/generate      — accept a form, call Flux, return JSON
"""
from __future__ import annotations

import base64
import logging
import random
import traceback

from flask import Flask, jsonify, render_template, request

import flux_client
import garment_mask
import prompts as prompts_mod
# import head_crop

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

log = logging.getLogger("flux-app")


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.get("/api/categories")
def api_categories():
    return jsonify({"categories": prompts_mod.discover()})


@app.post("/api/generate")
def api_generate():
    """Accept the form, build the payload, call Flux, return the response.

    The browser sends:
        category:    str (e.g. "upper-garment")
        prompt_label: str (e.g. "prompt_01")
        image_a:     File   OR  image_a_url: str
        image_b:     File   OR  image_b_url: str
        num_images_per_prompt: int (optional, default 1)
        num_inference_steps:   int (optional, default 30)
        guidance_scale:        float (optional, default 7.5)
        seed:                  int (optional, blank => server picks)
        width, height:         int (optional, defaults 1024)
    """
    try:
        category = (request.form.get("category") or "").strip()
        if not category:
            return jsonify({"error": "category is required"}), 400

        prompt_label = (request.form.get("prompt_label") or "").strip()
        prompt_text = prompts_mod.get_prompt(category, prompt_label) if prompt_label else None
        if prompt_text is None:
            prompt_text = prompts_mod.get_first_prompt(category)
        if prompt_text is None:
            return jsonify({"error": f"no prompt found for category: {category}"}), 400

        log.info("category=%s prompt=%s", category, prompt_label or "(default)")

        # Masking erases the garment the person is currently wearing, so the
        # model has no silhouette to copy when the new garment is a different
        # length. Off by default: it is a preprocessing step worth A/B testing.
        mask_region = None
        mask_shape = (request.form.get("mask_shape") or "body").strip()
        if request.form.get("mask_garment") in ("1", "true", "on"):
            depth = (request.form.get("mask_depth") or "auto").strip()
            mask_region = garment_mask.region_for(category, prompt_label, depth)
            if mask_region is None:
                log.info("masking skipped: not applicable to %s", prompt_label)

        # crop_head = request.form.get("crop_head") in ("1", "true", "on")
        # images_b64 = _collect_two_images(crop_head_b=crop_head)
        images_b64 = _collect_two_images(
            mask_region=mask_region, mask_shape=mask_shape
        )
        if images_b64 is None:
            return jsonify({"error": "two images are required (file or URL for each)"}), 400

        # Optional advanced controls
        def _opt_int(name: str) -> int | None:
            v = request.form.get(name)
            return int(v) if v not in (None, "") else None

        def _opt_float(name: str) -> float | None:
            v = request.form.get(name)
            return float(v) if v not in (None, "") else None

        overrides: dict = {}
        for k in ("num_images_per_prompt", "num_inference_steps", "width", "height"):
            if (v := _opt_int(k)) is not None:
                overrides[k] = v
        if (g := _opt_float("guidance_scale")) is not None:
            overrides["guidance_scale"] = g

        # Always pin a seed. Comparing two prompts is only meaningful when the
        # sampling noise is held constant, so when the user leaves it blank we
        # pick one and report it back for reuse.
        seed = _opt_int("seed")
        if seed is None:
            seed = random.randrange(2**31 - 1)
        overrides["seed"] = seed

        result = flux_client.generate(prompt_text, images_b64, **overrides)
        result["seed"] = seed
        result["prompt_label"] = prompt_label or "(default)"
        if mask_region:
            result["masked_image_a"] = images_b64[0]
        # if crop_head and images_b64 and len(images_b64) > 1:
        #     result["cropped_image_b"] = images_b64[1]
        return jsonify(result)

    except flux_client.FluxError as e:
        log.warning("Flux error: %s", e)
        return jsonify({"error": str(e), "body": e.body}), 502
    except Exception as e:  # surface to the UI as a toast
        log.error("Unhandled: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


def _collect_two_images(
    *, mask_region: str | None = None, mask_shape: str = "silhouette"
) -> list[str] | None:
    """Read exactly two images (file or URL) from the form and base64 them.

    If *mask_region* is set, image A has its current garment painted out before
    encoding, so the model cannot copy the old silhouette.

    If *crop_head_b* is True, image B is cropped below the first detected face before encoding.
    """
    out: list[str] = []
    for slot in ("image_a", "image_b"):
        raw_bytes: bytes | None = None
        f = request.files.get(slot)
        if f and f.filename:
            raw_bytes = f.read()
        else:
            url = (request.form.get(f"{slot}_url") or "").strip()
            if url:
                try:
                    raw_bytes = base64.b64decode(
                        flux_client.download_url_as_b64(url)
                    )
                except Exception as e:
                    log.warning("Failed to download %s: %s", url, e)
                    return None

        if raw_bytes is None:
            return None  # slot empty

        if slot == "image_a" and mask_region:
            try:
                raw_bytes = garment_mask.build_agnostic(
                    raw_bytes, mask_region, shape=mask_shape
                )
            except Exception as e:
                log.warning("garment masking failed, using original: %s", e)

        # Apply the face-based crop to image B if requested.
        # if slot == "image_b" and crop_head_b:
        #     log.info("Applying face-based crop to image B...")
        #     try:
        #         raw_bytes = head_crop.crop_head_from_bytes(raw_bytes)
        #         log.info("Face-based crop applied.")
        #     except Exception as e:
        #         log.warning("Face-based crop failed, using original: %s", e)

        out.append(base64.b64encode(raw_bytes).decode("ascii"))

    return out if len(out) == 2 else None


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
