"""Flask UI for the Flux virtual-try-on model.

Routes:
    GET  /                  — render the form
    GET  /api/categories    — list categories + prompts (JSON, for the UI)
    POST /api/classify      — classify a single uploaded image (SigLIP)
    POST /api/generate      — accept a form, call Flux, return JSON
"""
from __future__ import annotations

import base64
import logging
import traceback
import time
from flask import Flask, jsonify, render_template, request

import flux_client
import prompts as prompts_mod
import clothing_classifier
import dynamic_prompts

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

log = logging.getLogger("flux-app")


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.get("/api/categories")
def api_categories():
    return jsonify({"categories": prompts_mod.discover()})


@app.post("/api/classify")
def api_classify():
    """Classify a single uploaded image using SigLIP.

    Accepts:
        image: File (multipart upload)

    Returns JSON:
        { "results": [ {label, score, peak, structure, confident}, ... ],
          "top": { label, score, structure, confident },
          "elapsed": float }
    """
    try:
        f = request.files.get("image")
        if not f or not f.filename:
            return jsonify({"error": "no image uploaded"}), 400

        raw_bytes = f.read()
        if not raw_bytes:
            return jsonify({"error": "empty image file"}), 400

        t0 = time.perf_counter()
        results = clothing_classifier.classify_clothing(raw_bytes)
        elapsed = round(time.perf_counter() - t0, 3)

        if not results:
            return jsonify({"error": "classification failed"}), 500

        return jsonify({
            "results": results,
            "top": results[0],
            "elapsed": elapsed,
        })

    except Exception as e:
        log.error("Classify error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.post("/api/generate")
def api_generate():
    """Accept the form, build the payload, call Flux, return the response.

    The browser sends:
        category:    str (e.g. "upper-garment") — optional if auto-classify
        image_a:     File   OR  image_a_url: str
        image_b:     File   OR  image_b_url: str
        auto_classify: str ("1" to enable SigLIP auto-classification)
        num_images_per_prompt: int (optional, default 1)
        num_inference_steps:   int (optional, default 30)
        guidance_scale:        float (optional, default 7.5)
        seed:                  int (optional, blank => server picks)
        width, height:         int (optional, defaults 1024)
    """
    t_start = time.perf_counter()
    try:
        images_b64 = _collect_two_images()
        if images_b64 is None:
            return jsonify({"error": "two images are required (file or URL for each)"}), 400

        # ------------------------------------------------------------------
        # Determine the prompt: auto-classify or manual category
        # ------------------------------------------------------------------
        auto_classify = request.form.get("auto_classify") in ("1", "true", "on")
        classify_results = {}

        if auto_classify:
            # Decode both images and classify them
            raw_a = base64.b64decode(images_b64[0])
            raw_b = base64.b64decode(images_b64[1])

            t_classify_start = time.perf_counter()
            results_a = clothing_classifier.classify_clothing(raw_a)
            results_b = clothing_classifier.classify_clothing(raw_b)

            person_class = results_a[0]["label"] if results_a else "unknown"
            garment_class = results_b[0]["label"] if results_b else "unknown"

            classify_results = {
                "person": {
                    "label": person_class,
                    "score": results_a[0]["score"] if results_a else 0,
                    "structure": results_a[0].get("structure", "unknown") if results_a else "unknown",
                    "confident": results_a[0].get("confident", False) if results_a else False,
                },
                "garment": {
                    "label": garment_class,
                    "score": results_b[0]["score"] if results_b else 0,
                    "structure": results_b[0].get("structure", "unknown") if results_b else "unknown",
                    "confident": results_b[0].get("confident", False) if results_b else False,
                },
            }

            prompt_text = dynamic_prompts.build_prompt(person_class, garment_class)
            log.info(
                "Auto-classify: person=%s (%.1f%%), garment=%s (%.1f%%)",
                person_class, classify_results["person"]["score"] * 100,
                garment_class, classify_results["garment"]["score"] * 100,
            )
        else:
            # Fall back to manual category selection
            category = (request.form.get("category") or "").strip()
            if not category:
                return jsonify({"error": "category is required (or enable auto-classify)"}), 400

            prompt_text = prompts_mod.get_first_prompt(category)
            if prompt_text is None:
                return jsonify({"error": f"no prompt found for category: {category}"}), 400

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
        if (s := _opt_int("seed")) is not None:
            overrides["seed"] = s

        result = flux_client.generate(prompt_text, images_b64, **overrides)
        t_total = time.perf_counter() - t_start

        # Attach classification info and the prompt used to the response
        if classify_results:
            result["classification"] = classify_results
            if "timings" not in result:
                result["timings"] = {}
            result["timings"]["classify"] = round(time.perf_counter() - t_classify_start, 2)
        
        if "timings" not in result:
            result["timings"] = {}
        result["timings"]["overall_total"] = round(t_total, 2)
        
        result["prompt_used"] = prompt_text

        return jsonify(result)

    except flux_client.FluxError as e:
        log.warning("Flux error: %s", e)
        return jsonify({"error": str(e), "body": e.body}), 502
    except Exception as e:  # surface to the UI as a toast
        log.error("Unhandled: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


def _collect_two_images() -> list[str] | None:
    """Read exactly two images (file or URL) from the form and base64 them.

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

        out.append(base64.b64encode(raw_bytes).decode("ascii"))

    return out if len(out) == 2 else None


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
