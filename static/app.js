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
    });

    urlInput.addEventListener("change", () => {
      const u = urlInput.value.trim();
      if (!u) { showPlaceholder(); return; }
      if (slot === "a") state.fileA = null; else state.fileB = null;
      fileInput.value = "";
      showImage(u);  // browser will load directly; backend will re-fetch & base64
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
      fd.append("category", state.selectedCategory);
      if (state.fileA) fd.append("image_a", state.fileA);
      else if ($("image-a-url").value.trim())
        fd.append("image_a_url", $("image-a-url").value.trim());
      if (state.fileB) fd.append("image_b", state.fileB);
      else if ($("image-b-url").value.trim())
        fd.append("image_b_url", $("image-b-url").value.trim());

      // Face crop toggle
      if ($("crop-head").checked) fd.append("crop_head", "1");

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

    if (!state.selectedCategory) fail("category", "Pick a category.");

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

    // Decode the response into a list of base64 images. The exact field name
    // depends on the server; this is the most common shape and is easy to
    // adjust here if the real one is different.
    const imgs = extractImages(data);

    if (data.cropped_image_b) {
      const col = document.createElement("div");
      col.className = "col-12 mb-3";
      col.innerHTML = `
        <div class="card border-info">
          <div class="card-header bg-info text-white py-1 small fw-bold">Preprocessing: Cropped Below Face</div>
          <div class="card-body p-2 text-center">
            <img alt="Cropped Below Face" src="data:image/png;base64,${data.cropped_image_b}" class="img-fluid" style="max-height: 400px; object-fit: contain;">
          </div>
        </div>`;
      host.prepend(col);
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
          timingHtml = `
            <div class="mt-2 px-1 d-flex flex-wrap gap-1 align-items-center">
              <span class="badge bg-secondary">Total: ${data.timings.total}s</span>
              <span class="badge bg-light text-dark border">Inference: ${data.timings.poll}s</span>
              <span class="badge bg-light text-dark border">Upload: ${data.timings.submit}s</span>
              <span class="badge bg-light text-dark border">Download: ${data.timings.download}s</span>
            </div>
          `;
        }

        col.innerHTML = `
          <div class="card">
            <div class="card-body p-2">
              <img alt="result ${++state.resultsCount}" src="data:image/png;base64,${b64}">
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
