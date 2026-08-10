// Automatic Flux Try-On client. No category or prompt selection is required.
(() => {
  const $ = (id) => document.getElementById(id);
  const MAX_FILE_BYTES = 12 * 1024 * 1024;

  const state = {
    fileA: null,
    fileB: null,
    previewA: null,
    previewB: null,
    resultsCount: 0,
    generating: false,
  };

  function toast(message, variant = "danger") {
    const host = $("toast-host");
    const el = document.createElement("div");
    el.className = `toast align-items-center text-bg-${variant} border-0`;
    el.setAttribute("role", "alert");
    el.innerHTML = `
      <div class="d-flex">
        <div class="toast-body"></div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto"
                data-bs-dismiss="toast" aria-label="Close"></button>
      </div>`;
    el.querySelector(".toast-body").textContent = message;
    host.appendChild(el);
    const instance = new bootstrap.Toast(el, { delay: 6000 });
    instance.show();
    el.addEventListener("hidden.bs.toast", () => el.remove());
  }

  function escapeHtml(value) {
    const div = document.createElement("div");
    div.textContent = String(value ?? "");
    return div.innerHTML;
  }

  function updateSubmitState() {
    $("submit").disabled = state.generating || !state.fileA || !state.fileB;
  }

  function bindImageSlot(slot) {
    const upperSlot = slot.toUpperCase();
    const fileInput = $(`image-${slot}`);
    const slotEl = document.querySelector(`.image-slot[data-slot="${slot}"]`);
    const stateKey = `file${upperSlot}`;
    const previewKey = `preview${upperSlot}`;

    fileInput.addEventListener("change", () => {
      const file = fileInput.files[0] || null;

      if (state[previewKey]) {
        URL.revokeObjectURL(state[previewKey]);
        state[previewKey] = null;
      }

      if (!file) {
        state[stateKey] = null;
        slotEl.innerHTML = `<span class="placeholder">No image selected</span>`;
        updateSubmitState();
        return;
      }

      if (file.type && !file.type.startsWith("image/")) {
        fileInput.value = "";
        state[stateKey] = null;
        toast("Please select a valid image file.", "warning");
        updateSubmitState();
        return;
      }
      if (file.size > MAX_FILE_BYTES) {
        fileInput.value = "";
        state[stateKey] = null;
        toast("Each image must be 12 MB or smaller.", "warning");
        updateSubmitState();
        return;
      }

      state[stateKey] = file;
      const objectUrl = URL.createObjectURL(file);
      state[previewKey] = objectUrl;
      slotEl.innerHTML = "";
      const image = document.createElement("img");
      image.alt = slot === "a" ? "Person preview" : "Garment reference preview";
      image.src = objectUrl;
      slotEl.appendChild(image);
      fileInput.classList.remove("is-invalid");
      updateSubmitState();
    });
  }

  function validate() {
    let valid = true;
    if (!state.fileA) {
      $("image-a").classList.add("is-invalid");
      valid = false;
    }
    if (!state.fileB) {
      $("image-b").classList.add("is-invalid");
      valid = false;
    }
    if (!valid) {
      toast("Upload both the person photo and clothing reference.", "warning");
    }
    return valid;
  }

  $("gen-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!validate() || state.generating) return;

    state.generating = true;
    $("image-a").disabled = true;
    $("image-b").disabled = true;
    updateSubmitState();
    $("status").innerHTML = `
      <span class="spinner-border" role="status"></span>
      Analyzing the clothing and generating the try-on…`;

    const formData = new FormData();
    formData.append("image_a", state.fileA);
    formData.append("image_b", state.fileB);

    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        body: formData,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.error || `Server returned ${response.status}`);
      }
      renderResults(data);
      $("status").textContent = "Try-on complete.";
    } catch (error) {
      toast(error.message || `Generation failed: ${error}`, "danger");
      $("status").textContent = "";
    } finally {
      state.generating = false;
      $("image-a").disabled = false;
      $("image-b").disabled = false;
      updateSubmitState();
      window.setTimeout(() => {
        if (!state.generating) $("status").textContent = "";
      }, 3000);
    }
  });

  function renderResults(data) {
    const images = extractImages(data);
    if (!images.length) {
      toast("Generation completed, but no result image was returned.", "warning");
      return;
    }

    $("no-results").style.display = "none";
    renderAutomaticRouting(data.classification, data.timings, data.prompt_used);

    images.forEach((base64Image, index) => {
      window.setTimeout(() => {
        state.resultsCount += 1;
        const resultNumber = state.resultsCount;
        const column = document.createElement("div");
        column.className = "col-12";

        const timing = data.timings || {};
        const aiTotal = timing.ai_inference_total ?? timing.overall_inference;
        const timingHtml = aiTotal !== undefined
          ? `<div class="mt-2 px-1 d-flex flex-wrap gap-1">
               <span class="badge bg-secondary">
                 Overall AI inference: ${escapeHtml(aiTotal)}s
               </span>
               <span class="badge bg-light text-dark border">
                 Image transfer excluded
               </span>
             </div>`
          : "";

        column.innerHTML = `
          <div class="card">
            <div class="card-body p-2">
              <img alt="Virtual try-on result ${resultNumber}"
                   src="data:image/png;base64,${base64Image}">
              ${timingHtml}
              <div class="d-flex justify-content-between align-items-center mt-2 px-1">
                <small class="text-secondary">Result #${resultNumber}</small>
                <a class="btn btn-sm btn-outline-primary"
                   download="try-on-${resultNumber}.png"
                   href="data:image/png;base64,${base64Image}">Download</a>
              </div>
            </div>
          </div>`;
        $("results").prepend(column);
      }, index * 200);
    });
  }

  function formatScore(value) {
    const score = Number(value);
    return Number.isFinite(score) ? `${(score * 100).toFixed(1)}%` : "—";
  }

  function formatSeconds(value) {
    const seconds = Number(value);
    return Number.isFinite(seconds) ? `${seconds.toFixed(3)}s` : "—";
  }

  function classifierRow(title, result, elapsed) {
    if (!result) return "";
    const confidenceClass = result.confident ? "confidence-good" : "confidence-low";
    const confidenceLabel = result.confident ? "Confident" : "Low confidence";
    const detected = result.subcategory || result.label || "Unknown";

    return `
      <div class="analysis-row">
        <div class="analysis-label">
          <strong>${escapeHtml(title)}</strong>
          <span>${escapeHtml(detected)}</span>
        </div>
        <div class="analysis-metrics">
          <span class="metric-pill ${confidenceClass}">
            ${escapeHtml(confidenceLabel)}
          </span>
          <span class="metric-pill">
            Confidence score: ${escapeHtml(formatScore(result.score))}
          </span>
          <span class="metric-pill">
            Inference: ${escapeHtml(formatSeconds(elapsed))}
          </span>
        </div>
      </div>`;
  }

  function renderAutomaticRouting(classification, timings = {}, promptUsed = "") {
    const summary = $("routing-summary");
    const person = classification?.person;
    const garment = classification?.garment;
    if (!person && !garment) {
      summary.hidden = true;
      return;
    }

    const categoryNames = {
      "upper-garment": "Upper garment",
      "lower-garment": "Lower garment",
      "full-outfit": "Full outfit",
    };
    const category = garment
      ? (categoryNames[garment.category] || garment.category || "Unknown")
      : "Unknown";
    const sourceElapsed = person?.elapsed ?? timings.classifier_person;
    const garmentElapsed = garment?.elapsed ?? timings.classifier_garment;
    const fluxElapsed = timings.flux_inference ?? timings.poll;
    const aiTotal = timings.ai_inference_total ?? timings.overall_inference;
    const fluxTimingNote = timings.flux_inference_source === "upstream"
      ? "model-reported inference"
      : "queue + inference estimate";

    summary.innerHTML = `
      <div class="analysis-heading">
        <span class="routing-icon" aria-hidden="true">✓</span>
        <div>
          <strong>Automatic analysis</strong>
          <div class="analysis-route">
            Target route: ${escapeHtml(category)}
            ${garment ? ` › ${escapeHtml(garment.subcategory || garment.label)}` : ""}
          </div>
        </div>
      </div>
      <div class="analysis-grid">
        ${classifierRow("Image 1 classifier · person", person, sourceElapsed)}
        ${classifierRow("Image 2 classifier · garment", garment, garmentElapsed)}
        <div class="analysis-row">
          <div class="analysis-label">
            <strong>Flux model inference</strong>
            <span>${escapeHtml(fluxTimingNote)}</span>
          </div>
          <div class="analysis-metrics">
            <span class="metric-pill metric-primary">
              ${escapeHtml(formatSeconds(fluxElapsed))}
            </span>
          </div>
        </div>
        <div class="analysis-row analysis-total">
          <div class="analysis-label">
            <strong>Overall AI inference</strong>
            <span>classifier + Flux; image upload/download excluded</span>
          </div>
          <div class="analysis-metrics">
            <span class="metric-pill metric-primary">
              ${escapeHtml(formatSeconds(aiTotal))}
            </span>
          </div>
        </div>
      </div>
      ${promptUsed ? `
      <div class="mt-3">
        <strong>Generated Prompt</strong>
        <pre class="bg-light p-2 rounded small text-secondary border mt-1 mb-0" style="white-space: pre-wrap;">${escapeHtml(promptUsed)}</pre>
      </div>` : ""}
      `;
    summary.hidden = false;
  }

  function extractImages(data) {
    if (!data) return [];
    if (Array.isArray(data.images)) {
      return data.images.map(stripDataUri).filter(Boolean);
    }
    if (Array.isArray(data.results)) {
      return data.results.map(stripDataUri).filter(Boolean);
    }
    if (typeof data.image === "string") {
      return [stripDataUri(data.image)].filter(Boolean);
    }
    return [];
  }

  function stripDataUri(value) {
    if (typeof value !== "string") return null;
    const marker = value.indexOf("base64,");
    return marker >= 0 ? value.slice(marker + 7) : value;
  }

  $("clear-results").addEventListener("click", () => {
    $("results").innerHTML = "";
    $("no-results").style.display = "block";
    $("routing-summary").hidden = true;
    state.resultsCount = 0;
  });

  bindImageSlot("a");
  bindImageSlot("b");
  updateSubmitState();
})();
