// Flux Try-On — client logic.
// One file, no build step. Uses vanilla DOM + fetch + Bootstrap (already loaded).

(() => {
  const $ = (id) => document.getElementById(id);

  // ── State ────────────────────────────────────────────────────────────
  const state = {
    categories: [],          // [{name, prompts: [{label, text}]}]
    selectedCategory: null,
    fileA: null,             // File | null
    fileB: null,
    classifyA: null,         // {label, score, structure, confident} | null
    classifyB: null,
    resultsCount: 0,
  };

  // ── Toasts ───────────────────────────────────────────────────────────
  function toast(message, variant = "danger") {
    const host = $("toast-host");
    const el = document.createElement("div");
    el.className = `toast align-items-center text-bg-${variant} border-0`;
    el.setAttribute("role", "alert");
    el.innerHTML = `
      <div class="d-flex">
        <div class="toast-body"></div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto"
                data-bs-dismiss="toast"></button>
      </div>`;
    el.querySelector(".toast-body").textContent = message;
    host.appendChild(el);
    const t = new bootstrap.Toast(el, { delay: 6000 });
    t.show();
    el.addEventListener("hidden.bs.toast", () => el.remove());
  }

  // ── Auto-classify toggle ─────────────────────────────────────────────
  function isAutoClassify() {
    return $("auto-classify").checked;
  }

  function updateAutoClassifyUI() {
    const auto = isAutoClassify();
    const catSelect = $("category");
    const hint = $("category-hint");
    const info = $("auto-detect-info");

    if (auto) {
      catSelect.classList.add("auto-dimmed");
      hint.textContent = "(auto-detected)";
      info.style.display = "";
    } else {
      catSelect.classList.remove("auto-dimmed");
      hint.textContent = "";
      info.style.display = "none";
    }
  }

  $("auto-classify").addEventListener("change", updateAutoClassifyUI);

  // ── Category & prompt loading ────────────────────────────────────────
  async function loadCategories() {
    try {
      const r = await fetch("/api/categories");
      const data = await r.json();
      state.categories = data.categories || [];
    } catch (e) {
      toast(`Failed to load categories: ${e}`, "danger");
      state.categories = [];
    }
    renderCategorySelect();
    updateAutoClassifyUI();
  }

  function renderCategorySelect() {
    const sel = $("category");
    sel.innerHTML = "";
    if (!state.categories.length) {
      sel.innerHTML = `<option value="" selected disabled>
        No categories found — create a folder under prompts/ and add .txt files
      </option>`;
      sel.disabled = true;
      $("prompt-preview").textContent = "";
      return;
    }
    sel.disabled = false;
    const ph = document.createElement("option");
    ph.value = ""; ph.textContent = "— choose —"; ph.disabled = true; ph.selected = true;
    sel.appendChild(ph);
    for (const c of state.categories) {
      const o = document.createElement("option");
      o.value = c.name; o.textContent = c.name;
      sel.appendChild(o);
    }
  }

  $("category").addEventListener("change", (e) => {
    state.selectedCategory = e.target.value;
    const cat = state.categories.find(c => c.name === state.selectedCategory);
    if (cat && cat.prompts.length > 0) {
      $("prompt-preview").textContent = cat.prompts[0].text;
    } else {
      $("prompt-preview").textContent = "";
    }
  });

  // ── SigLIP classification ────────────────────────────────────────────
  function showClassifySpinner(slot) {
    const el = $(`classify-${slot}-result`);
    el.innerHTML = `
      <span class="classify-badge confident">
        <span class="spinner-border" role="status"></span>
        Classifying…
      </span>`;
  }

  function showClassifyResult(slot, result, elapsed) {
    const el = $(`classify-${slot}-result`);
    if (!result) {
      el.innerHTML = "";
      return;
    }
    const cls = result.confident !== false ? "confident" : "uncertain";
    const icon = result.confident !== false ? "✓" : "⚠";
    const pct = (result.score * 100).toFixed(1);
    const label = slot === "a" ? "Wearing" : "Garment";
    const timing = elapsed ? ` · ${elapsed}s` : "";
    el.innerHTML = `
      <span class="classify-badge ${cls}">
        <span class="classify-icon">${icon}</span>
        ${label}: <strong>${result.label}</strong>
        <small>(${pct}% · ${result.structure}${timing})</small>
      </span>`;
  }

  async function classifyImage(file, slot) {
    if (!isAutoClassify()) return;
    if (!file) return;

    showClassifySpinner(slot);
    try {
      const fd = new FormData();
      fd.append("image", file);
      const r = await fetch("/api/classify", { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) {
        showClassifyResult(slot, null);
        toast(`Classification failed: ${data.error}`, "warning");
        return;
      }
      const top = data.top;
      if (slot === "a") {
        state.classifyA = top;
      } else {
        state.classifyB = top;
      }
      showClassifyResult(slot, top, data.elapsed);

      // Update prompt preview if both are classified
      updateDynamicPromptPreview();
    } catch (err) {
      showClassifyResult(slot, null);
      console.warn("Classification error:", err);
    }
  }

  function updateDynamicPromptPreview() {
    if (!isAutoClassify()) return;
    if (state.classifyA && state.classifyB) {
      $("prompt-preview").textContent =
        `[Dynamic prompt will be built on the server]\n\n` +
        `Person (Image A): ${state.classifyA.label} (${state.classifyA.structure})\n` +
        `Garment (Image B): ${state.classifyB.label} (${state.classifyB.structure})\n\n` +
        `The server will generate a transition-specific prompt when you click Generate.`;
    }
  }

  // ── Image previews (file or URL) ─────────────────────────────────────
  function bindImageSlot(slot) {
    const fileInput = $(`image-${slot}`);
    const urlInput = $(`image-${slot}-url`);
    const slotEl = document.querySelector(`.image-slot[data-slot="${slot}"]`);

    const showPlaceholder = () => {
      slotEl.innerHTML = `<span class="placeholder">No image</span>`;
    };
    const showImage = (src) => {
      slotEl.innerHTML = `<img alt="slot ${slot}" src="${src}">`;
    };

    showPlaceholder();

    fileInput.addEventListener("change", () => {
      const f = fileInput.files[0];
      if (!f) return;
      if (slot === "a") state.fileA = f; else state.fileB = f;
      urlInput.value = "";  // file takes precedence
      const reader = new FileReader();
      reader.onload = () => showImage(reader.result);
      reader.readAsDataURL(f);

      // Auto-classify on upload
      classifyImage(f, slot);
    });

    urlInput.addEventListener("change", () => {
      const u = urlInput.value.trim();
      if (!u) { showPlaceholder(); return; }
      if (slot === "a") state.fileA = null; else state.fileB = null;
      fileInput.value = "";
      showImage(u);  // browser will load directly; backend will re-fetch & base64
      // URL-based images are classified server-side during generate
      showClassifyResult(slot, null);
      if (slot === "a") state.classifyA = null;
      else state.classifyB = null;
    });
  }

  // ── Submit ───────────────────────────────────────────────────────────
  $("gen-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!validate()) return;

    const submitBtn = $("submit");
    const status = $("status");
    submitBtn.disabled = true;
    status.innerHTML = `<span class="spinner-border" role="status"></span> Generating…`;

    try {
      const fd = new FormData();

      // Auto-classify mode
      if (isAutoClassify()) {
        fd.append("auto_classify", "1");
      } else {
        fd.append("category", state.selectedCategory);
      }

      if (state.fileA) fd.append("image_a", state.fileA);
      else if ($("image-a-url").value.trim())
        fd.append("image_a_url", $("image-a-url").value.trim());
      if (state.fileB) fd.append("image_b", state.fileB);
      else if ($("image-b-url").value.trim())
        fd.append("image_b_url", $("image-b-url").value.trim());

      const r = await fetch("/api/generate", { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) {
        toast(data.error || `Server returned ${r.status}`, "danger");
        status.textContent = "";
        return;
      }
      renderResults(data);
      status.textContent = "Done.";
    } catch (err) {
      toast(`Network error: ${err}`, "danger");
      status.textContent = "";
    } finally {
      submitBtn.disabled = false;
      setTimeout(() => { status.textContent = ""; }, 2000);
    }
  });

  function validate() {
    let ok = true;
    const fail = (id, msg) => {
      const el = $(id);
      el.classList.add("is-invalid");
      if (msg) toast(msg, "warning");
      ok = false;
    };
    // Clear previous
    ["category", "image-a", "image-b",
      "image-a-url", "image-b-url"].forEach(id => $(id).classList.remove("is-invalid"));

    // Category is only required if auto-classify is off
    if (!isAutoClassify() && !state.selectedCategory) {
      fail("category", "Pick a category or enable auto-detect.");
    }

    const aOk = state.fileA || $("image-a-url").value.trim();
    const bOk = state.fileB || $("image-b-url").value.trim();
    if (!aOk) fail("image-a", "Image A is required (file or URL).");
    if (!bOk) fail("image-b", "Image B is required (file or URL).");

    return ok;
  }

  // ── Results ──────────────────────────────────────────────────────────
  function renderResults(data) {
    const host = $("results");
    $("no-results").style.display = "none";

    const imgs = extractImages(data);

    // Show the prompt that was actually used
    if (data.prompt_used) {
      $("prompt-preview").textContent = data.prompt_used;
      // Open the details element so user can see it
      const details = $("prompt-preview").closest("details");
      if (details) details.open = true;
    }

    // Update classification badges from generate response
    if (data.classification) {
      if (data.classification.person) {
        state.classifyA = data.classification.person;
        showClassifyResult("a", data.classification.person);
      }
      if (data.classification.garment) {
        state.classifyB = data.classification.garment;
        showClassifyResult("b", data.classification.garment);
      }
    }

    if (!imgs.length) {
      toast("Generation succeeded but no images were found in the response.", "warning");
      console.warn("Flux response:", data);
      return;
    }

    imgs.forEach((b64, i) => {
      // Stagger reveals for a streamed feel.
      setTimeout(() => {
        const col = document.createElement("div");
        col.className = "col-12";

        let timingHtml = '';
        if (data.timings) {
          const tTotal = data.timings.overall_total ? data.timings.overall_total : data.timings.total;
          const tClassify = data.timings.classify ? `<span class="badge bg-light text-dark border">Classify: ${data.timings.classify}s</span>` : '';
          timingHtml = `
            <div class="mt-2 px-1 d-flex flex-wrap gap-1 align-items-center">
              <span class="badge bg-secondary">Total: ${tTotal}s</span>
              ${tClassify}
              <span class="badge bg-light text-dark border">Inference: ${data.timings.poll}s</span>
              <span class="badge bg-light text-dark border">Upload: ${data.timings.submit}s</span>
              <span class="badge bg-light text-dark border">Download: ${data.timings.download}s</span>
            </div>
          `;
        }

        let classifyHtml = '';
        if (data.classification) {
          const p = data.classification.person;
          const g = data.classification.garment;
          if (p && g) {
            classifyHtml = `
              <div class="mt-1 px-1">
                <small class="text-secondary">
                  ${p.label} → ${g.label}
                </small>
              </div>`;
          }
        }

        col.innerHTML = `
          <div class="card">
            <div class="card-body p-2">
              <img alt="result ${++state.resultsCount}" src="data:image/png;base64,${b64}">
              ${classifyHtml}
              ${timingHtml}
              <div class="d-flex justify-content-between align-items-center mt-2 px-1">
                <small class="text-secondary">#${state.resultsCount}</small>
                <a class="btn btn-sm btn-outline-primary"
                   download="flux-${state.resultsCount}.png"
                   href="data:image/png;base64,${b64}">Download</a>
              </div>
            </div>
          </div>`;
        host.prepend(col);
      }, i * 250);
    });
  }

  function extractImages(data) {
    // Try a few common shapes; the first one that yields a list wins.
    if (!data) return [];
    if (Array.isArray(data.images)) {
      return data.images
        .map(stripDataUri)
        .filter(Boolean);
    }
    if (Array.isArray(data.results)) {
      return data.results
        .map(stripDataUri)
        .filter(Boolean);
    }
    if (Array.isArray(data)) {
      return data.map(stripDataUri).filter(Boolean);
    }
    if (typeof data.image === "string") return [stripDataUri(data.image)].filter(Boolean);
    return [];
  }

  function stripDataUri(s) {
    if (typeof s !== "string") return null;
    const i = s.indexOf("base64,");
    return i >= 0 ? s.slice(i + 7) : s;
  }

  $("clear-results").addEventListener("click", () => {
    $("results").innerHTML = "";
    $("no-results").style.display = "block";
    state.resultsCount = 0;
  });

  // ── Init ─────────────────────────────────────────────────────────────
  bindImageSlot("a");
  bindImageSlot("b");
  loadCategories();
})();
