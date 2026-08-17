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
import logging
import time
from typing import Any

import requests


log = logging.getLogger(__name__)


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

    form_data: dict[str, Any] = {"prompt": prompt}
    extras = {
        k: overrides[k]
        for k in SCALAR_FIELDS
        if overrides.get(k) not in (None, "")
    }
    form_data.update(extras)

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
    log.info("submitting job with %s", extras or "upstream defaults")
    submit_resp = requests.post(
        GENERATE_URL,
        data=form_data,
        files=files,
        timeout=SUBMIT_TIMEOUT_S,
    )
    # Nobody remembers whether the upstream accepts the scalar fields. If it
    # rejects the request outright, fall back to prompt + images so a bad knob
    # never blocks a generation.
    if not submit_resp.ok and extras and 400 <= submit_resp.status_code < 500:
        log.warning(
            "upstream rejected scalar fields (%s: %s); retrying without them",
            submit_resp.status_code,
            submit_resp.text[:200],
        )
        submit_resp = requests.post(
            GENERATE_URL,
            data={"prompt": prompt},
            files=files,
            timeout=SUBMIT_TIMEOUT_S,
        )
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
    download_urls = _poll_for_completion(job_id)

    # ── 3. Download each output image and base64-encode it ───────────────
    images_out: list[str] = []
    for url in download_urls:
        try:
            images_out.append(download_url_as_b64(url))
        except Exception as e:
            raise FluxError(502, f"failed to download {url}: {e}")

    return {"images": images_out, "job_id": job_id}


def _poll_for_completion(job_id: str) -> list[str]:
    """Poll `/status/<job_id>` until completed/failed. Return list of download URLs."""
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
                return url
            return [url]

        # Anything else (queued / processing / unknown) -> wait and retry.
        time.sleep(POLL_INTERVAL_S)


def download_url_as_b64(url: str) -> str:
    """Download an HTTP(S) image and return it base64-encoded (no prefix)."""
    r = requests.get(url, timeout=DOWNLOAD_TIMEOUT_S)
    r.raise_for_status()
    return base64.b64encode(r.content).decode("ascii")
