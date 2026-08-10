"""Client for the Flux `/generate-multi` async pipeline.

Real protocol (verified by probing http://35.224.54.129:5000):

    POST  /generate-multi           multipart/form-data
                                    fields: prompt (str),
                                           images[] (one file part per image),
                                           num_images_per_prompt, num_inference_steps,
                                           guidance_scale, seed, width, height
                                    -> 2xx {"job_id": "...", "status": "queued"}

    GET   /status/<job_id>          -> {"status": "queued"|"processing"|"completed",
                                        "download_url": "http://.../download/<id>.png"}

    GET   <download_url>            raw PNG bytes

This module POSTs the form, polls `/status/<job_id>` until completed, then
downloads every output PNG and returns it base64-encoded as
`{"images": [...], "job_id": "..."}`. That shape is what the frontend
already renders from.
"""
from __future__ import annotations

import base64
import time
from math import isfinite
from typing import Any

import requests


FLUX_BASE = "http://35.224.54.129:5000"
GENERATE_URL = f"{FLUX_BASE}/generate-multi"

SUBMIT_TIMEOUT_S = 60
STATUS_TIMEOUT_S = 15
DOWNLOAD_TIMEOUT_S = 60
POLL_INTERVAL_S = 2.0
MAX_POLL_S = 300.0  # up to ~5 minutes per generation


# Form fields accepted by the upstream's POST /generate-multi.
SCALAR_FIELDS = (
    "num_images_per_prompt",
    "num_inference_steps",
    "guidance_scale",
    "seed",
    "width",
    "height",
)


class FluxError(RuntimeError):
    """Raised when the Flux endpoint or its job pipeline returns an error."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"Flux returned {status}: {body[:500]}")
        self.status = status
        self.body = body


def generate(prompt: str, images_b64: list[str], **overrides: Any) -> dict:
    """Submit a job, wait for completion, and return `{"images": [...], "job_id"}`.

    `images_b64` is a list of base64-encoded image strings (no data: URI prefix).
    Any kwarg whose name is in `SCALAR_FIELDS` is forwarded as a form field.
    """
    if not prompt:
        raise FluxError(400, "prompt is required")
    if not images_b64 or len(images_b64) < 1:
        raise FluxError(400, "at least one image is required")

    total_start = time.perf_counter()

    form_data: dict[str, Any] = {"prompt": prompt}
    for k in SCALAR_FIELDS:
        if k in overrides and overrides[k] not in (None, ""):
            form_data[k] = overrides[k]

    # Each image goes in as its own file part under the key "images".
    # Python's requests accepts repeated keys via a list of tuples.
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    for i, b64 in enumerate(images_b64):
        if not b64:
            continue
        try:
            raw = base64.b64decode(b64, validate=False)
        except Exception as e:
            raise FluxError(400, f"image {i} is not valid base64: {e}")
        files.append(("images", (f"input_{i}.png", raw, "image/png")))

    if not files:
        raise FluxError(400, "no decodable images provided")

    # ── 1. Submit ────────────────────────────────────────────────────────
    submit_start = time.perf_counter()
    submit_resp = requests.post(
        GENERATE_URL,
        data=form_data,
        files=files,
        timeout=SUBMIT_TIMEOUT_S,
    )
    submit_time = time.perf_counter() - submit_start

    if not submit_resp.ok:
        raise FluxError(submit_resp.status_code, submit_resp.text)
    try:
        submit_body = submit_resp.json()
    except ValueError:
        raise FluxError(502, f"submit returned non-JSON: {submit_resp.text[:300]}")

    job_id = submit_body.get("job_id")
    if not job_id:
        raise FluxError(502, f"submit returned no job_id: {submit_body}")

    # ── 2. Poll ──────────────────────────────────────────────────────────
    poll_start = time.perf_counter()
    download_urls, reported_inference = _poll_for_completion(job_id)
    poll_time = time.perf_counter() - poll_start

    # ── 3. Download each output image and base64-encode it ───────────────
    download_start = time.perf_counter()
    images_out: list[str] = []
    for url in download_urls:
        try:
            images_out.append(download_url_as_b64(url))
        except Exception as e:
            raise FluxError(502, f"failed to download {url}: {e}")
    download_time = time.perf_counter() - download_start
    total_time = time.perf_counter() - total_start

    flux_inference = (
        reported_inference
        if reported_inference is not None
        else poll_time
    )
    return {
        "images": images_out,
        "job_id": job_id,
        "timings": {
            "submit": round(submit_time, 2),
            "poll": round(poll_time, 2),
            "flux_inference": round(flux_inference, 2),
            "flux_inference_source": (
                "upstream"
                if reported_inference is not None
                else "client_poll"
            ),
            "download": round(download_time, 2),
            "total": round(total_time, 2),
        }
    }


def _poll_for_completion(job_id: str) -> tuple[list[str], float | None]:
    """Return output URLs and any model-reported inference duration."""
    status_url = f"{FLUX_BASE}/status/{job_id}"
    deadline = time.monotonic() + MAX_POLL_S
    last_payload: dict[str, Any] = {}

    while True:
        if time.monotonic() > deadline:
            raise FluxError(504, f"job {job_id} did not complete within {MAX_POLL_S:.0f}s")

        try:
            r = requests.get(status_url, timeout=STATUS_TIMEOUT_S)
        except requests.RequestException as e:
            # Transient — back off slightly and retry.
            time.sleep(POLL_INTERVAL_S)
            continue
        if not r.ok:
            raise FluxError(r.status_code, r.text)

        try:
            payload = r.json()
        except ValueError:
            raise FluxError(502, f"/status returned non-JSON: {r.text[:200]}")

        last_payload = payload if isinstance(payload, dict) else {}
        status = last_payload.get("status")

        if status == "failed" or "error" in last_payload:
            raise FluxError(502, f"upstream job failed: {last_payload}")

        if status == "completed":
            url = last_payload.get("download_url")
            if not url:
                raise FluxError(502, f"completed without download_url: {last_payload}")
            # Upstream has returned either one URL or a list of URLs.
            if isinstance(url, list):
                return url, _extract_inference_seconds(last_payload)
            return [url], _extract_inference_seconds(last_payload)

        # Anything else (queued / processing / unknown) -> wait and retry.
        time.sleep(POLL_INTERVAL_S)


def _extract_inference_seconds(payload: dict[str, Any]) -> float | None:
    """Read common upstream timing fields, returning seconds when available."""

    second_keys = (
        "inference_time",
        "inference_seconds",
        "generation_time",
        "generation_seconds",
        "processing_time",
    )
    millisecond_keys = (
        "inference_ms",
        "generation_ms",
        "processing_ms",
    )
    containers = [payload]
    nested = payload.get("timings")
    if isinstance(nested, dict):
        containers.append(nested)

    for container in containers:
        for key in second_keys:
            if key in container:
                value = _nonnegative_float(container[key])
                if value is not None:
                    return value
        for key in millisecond_keys:
            if key in container:
                value = _nonnegative_float(container[key])
                if value is not None:
                    return value / 1000
    return None


def _nonnegative_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) and parsed >= 0 else None


def download_url_as_b64(url: str) -> str:
    """Download an HTTP(S) image and return it base64-encoded (no prefix)."""
    r = requests.get(url, timeout=DOWNLOAD_TIMEOUT_S)
    r.raise_for_status()
    return base64.b64encode(r.content).decode("ascii")
