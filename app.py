"""Automatic Flask UI for the Flux virtual-try-on model.

Routes:
    GET  /                  — render the form
    GET  /api/categories    — expose the internal automatic taxonomy
    POST /api/classify      — classify one image by source/reference role
    POST /api/generate      — accept a form, call Flux, return JSON
"""
from __future__ import annotations

import base64
import logging
import traceback
import time
from io import BytesIO
from math import isfinite

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

import flux_client
import clothing_classifier
import clothing_taxonomy
import dynamic_prompts

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

log = logging.getLogger("flux-app")

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_INPUT_SIDE = 2048


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.get("/api/categories")
def api_categories():
    """Expose automatic categories for diagnostics or future clients."""

    return jsonify({"categories": clothing_taxonomy.public_taxonomy()})


@app.post("/api/classify")
def api_classify():
    """Classify a single uploaded image using SigLIP.

    Accepts:
        image: File (multipart upload)
        role: "source" or "reference" (default: "reference")

    Returns JSON:
        { "results": [ {label, score, peak, structure, confident}, ... ],
          "top": { label, score, structure, confident },
          "elapsed": float }
    """
    try:
        f = request.files.get("image")
        if not f or not f.filename:
            return jsonify({"error": "no image uploaded"}), 400

        raw_bytes = f.stream.read(MAX_IMAGE_BYTES + 1)
        if not raw_bytes:
            return jsonify({"error": "empty image file"}), 400
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            return jsonify({
                "error": (
                    f"image exceeds the "
                    f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB limit"
                )
            }), 400

        role = (request.form.get("role") or "reference").strip().lower()
        if role not in ("source", "reference"):
            return jsonify({"error": "role must be 'source' or 'reference'"}), 400

        normalized = _normalize_image(raw_bytes, "image")
        t0 = time.perf_counter()
        results = clothing_classifier.classify_clothing(normalized, role=role)
        elapsed = round(time.perf_counter() - t0, 3)

        if not results:
            return jsonify({"error": "classification failed"}), 500

        return jsonify({
            "role": role,
            "results": results,
            "top": results[0],
            "elapsed": elapsed,
        })

    except RequestEntityTooLarge:
        return jsonify({"error": "request exceeds the 25 MB limit"}), 413
    except clothing_classifier.ClassificationError as e:
        log.error("Classify service error: %s", e)
        return jsonify({"error": str(e)}), 503
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.error("Classify error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.post("/api/generate")
def api_generate():
    """Automatically classify both uploads, build a prompt, and call Flux.

    The browser sends:
        image_a:     File (source person)
        image_b:     File (garment or complete outfit reference)
        num_images_per_prompt: int (optional, default 1)
        num_inference_steps:   int (optional, default 30)
        guidance_scale:        float (optional, default 7.5)
        seed:                  int (optional, blank => server picks)
        width, height:         int (optional, inferred from person aspect ratio)
    """
    t_start = time.perf_counter()
    try:
        images_raw = _collect_two_images()
        raw_a, raw_b = images_raw
        images_b64 = [
            base64.b64encode(raw).decode("ascii") for raw in images_raw
        ]

        t_source_classify = time.perf_counter()
        results_a = clothing_classifier.classify_clothing(raw_a, role="source")
        source_classify_elapsed = time.perf_counter() - t_source_classify

        t_reference_classify = time.perf_counter()
        results_b = clothing_classifier.classify_clothing(raw_b, role="reference")
        reference_classify_elapsed = (
            time.perf_counter() - t_reference_classify
        )
        classify_elapsed = source_classify_elapsed + reference_classify_elapsed

        if not results_b:
            return jsonify({
                "error": (
                    "The garment reference could not be analyzed. Upload a clear "
                    "image showing one garment or one complete outfit."
                )
            }), 422

        source_top = results_a[0] if results_a else {
            "label": "unknown",
            "score": 0.0,
            "category": "source-outfit",
            "subcategory": "Unknown",
            "structure": "unknown",
            "confident": False,
        }
        garment_top = results_b[0]

        classify_results = {
            "person": _classification_summary(
                source_top,
                elapsed=source_classify_elapsed,
            ),
            "garment": _classification_summary(
                garment_top,
                elapsed=reference_classify_elapsed,
            ),
        }
        prompt_text = dynamic_prompts.build_prompt_from_results(
            source_top,
            garment_top,
        )

        log.info(
            "Automatic routing: source=%s (%.1f%%), target=%s > %s (%.1f%%)",
            source_top["label"],
            source_top.get("score", 0) * 100,
            garment_top.get("category", "unknown"),
            garment_top["label"],
            garment_top.get("score", 0) * 100,
        )

        overrides = _generation_overrides(raw_a)

        result = flux_client.generate(prompt_text, images_b64, **overrides)
        t_total = time.perf_counter() - t_start

        result["classification"] = classify_results
        if "timings" not in result:
            result["timings"] = {}
        timings = result["timings"]
        timings["classifier_person"] = round(source_classify_elapsed, 3)
        timings["classifier_garment"] = round(
            reference_classify_elapsed,
            3,
        )
        timings["classifier_total"] = round(classify_elapsed, 3)
        timings["classify"] = timings["classifier_total"]

        raw_flux_inference = timings.get(
            "flux_inference",
            timings.get("poll", 0),
        )
        try:
            flux_inference = float(raw_flux_inference)
        except (TypeError, ValueError):
            flux_inference = 0.0
        if not isfinite(flux_inference) or flux_inference < 0:
            flux_inference = 0.0
        timings.setdefault("flux_inference", round(flux_inference, 2))
        timings.setdefault("flux_inference_source", "client_poll")
        timings["ai_inference_total"] = round(
            classify_elapsed + flux_inference,
            3,
        )
        timings["overall_inference"] = timings["ai_inference_total"]
        timings["overall_total"] = round(t_total, 2)
        result["prompt_used"] = prompt_text
        result["generation_settings"] = overrides

        return jsonify(result)

    except RequestEntityTooLarge:
        return jsonify({"error": "request exceeds the 25 MB limit"}), 413
    except clothing_classifier.ClassificationError as e:
        log.error("Classification service error: %s", e)
        return jsonify({"error": str(e)}), 503
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except flux_client.FluxError as e:
        log.warning("Flux error: %s", e)
        return jsonify({"error": str(e), "body": e.body}), 502
    except Exception as e:  # surface to the UI as a toast
        log.error("Unhandled: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


def _classification_summary(
    result: dict,
    *,
    elapsed: float | None = None,
) -> dict:
    """Return only stable routing fields to the browser."""

    fields = (
        "label",
        "category",
        "subcategory",
        "structure",
        "score",
        "margin",
        "runner_up",
        "confident",
    )
    summary = {
        field: result.get(field)
        for field in fields
        if field in result
    }
    if elapsed is not None:
        summary["elapsed"] = round(elapsed, 3)
    return summary


def _collect_two_images() -> list[bytes]:
    """Read and normalize the required source and reference uploads."""

    out: list[bytes] = []
    for slot in ("image_a", "image_b"):
        f = request.files.get(slot)
        if not f or not f.filename:
            label = "person photo" if slot == "image_a" else "garment reference"
            raise ValueError(f"{label} is required")

        raw_bytes = f.stream.read(MAX_IMAGE_BYTES + 1)
        if not raw_bytes:
            raise ValueError(f"{slot} is empty")
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise ValueError(
                f"{slot} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit"
            )

        out.append(_normalize_image(raw_bytes, slot))

    return out


def _normalize_image(raw_bytes: bytes, label: str) -> bytes:
    """Validate, orient, resize, and encode an upload as a real RGB PNG."""

    try:
        with Image.open(BytesIO(raw_bytes)) as opened:
            width, height = opened.size
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"{label} is too large; maximum is {MAX_IMAGE_PIXELS:,} pixels"
                )
            if min(width, height) < 128:
                raise ValueError(
                    f"{label} is too small; each side must be at least 128 pixels"
                )
            if label == "image_a" and max(width, height) / min(width, height) > 2:
                raise ValueError(
                    "person photo aspect ratio is too extreme; use an image "
                    "between 1:2 and 2:1"
                )

            image = ImageOps.exif_transpose(opened)
            image.load()
            if max(image.size) > MAX_INPUT_SIDE:
                image.thumbnail(
                    (MAX_INPUT_SIDE, MAX_INPUT_SIDE),
                    Image.Resampling.LANCZOS,
                )

            if image.mode in ("RGBA", "LA") or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                image = image.convert("RGB")

            output = BytesIO()
            image.save(output, format="PNG", compress_level=3)
            return output.getvalue()
    except ValueError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(f"{label} is not a valid supported image") from exc


def _recommended_generation_dimensions(person_image: bytes) -> tuple[int, int]:
    """Choose Flux dimensions that preserve Image 1's aspect ratio."""

    with Image.open(BytesIO(person_image)) as image:
        width, height = image.size

    if width >= height:
        output_width = 1024
        output_height = round((1024 * height / width) / 64) * 64
    else:
        output_height = 1024
        output_width = round((1024 * width / height) / 64) * 64

    return max(512, output_width), max(512, output_height)


def _generation_overrides(person_image: bytes) -> dict:
    """Apply reproducible defaults and validate optional API overrides."""

    width, height = _recommended_generation_dimensions(person_image)
    values: dict = {
        "num_images_per_prompt": 1,
        "num_inference_steps": 30,
        "guidance_scale": 7.5,
        "width": width,
        "height": height,
    }

    integer_ranges = {
        "num_images_per_prompt": (1, 4),
        "num_inference_steps": (10, 80),
        "width": (512, 1536),
        "height": (512, 1536),
        "seed": (0, 2**32 - 1),
    }
    for name, (minimum, maximum) in integer_ranges.items():
        raw = request.form.get(name)
        if raw in (None, ""):
            continue
        try:
            parsed = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if not minimum <= parsed <= maximum:
            raise ValueError(
                f"{name} must be between {minimum} and {maximum}"
            )
        if name in ("width", "height") and parsed % 8:
            raise ValueError(f"{name} must be divisible by 8")
        values[name] = parsed

    raw_guidance = request.form.get("guidance_scale")
    if raw_guidance not in (None, ""):
        try:
            guidance = float(raw_guidance)
        except ValueError as exc:
            raise ValueError("guidance_scale must be a number") from exc
        if not isfinite(guidance) or not 1.0 <= guidance <= 20.0:
            raise ValueError("guidance_scale must be between 1 and 20")
        values["guidance_scale"] = guidance

    return values


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
