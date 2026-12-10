(() => {
  const $ = (id) => document.getElementById(id);

  const root = document.documentElement;
  const themeToggle = $("themeToggle");
  const statusDot = $("statusDot");
  const statusText = $("statusText");

  const uploadStage = $("uploadStage");
  const resultsStage = $("resultsStage");
  const dropzone = $("dropzone");
  const fileInput = $("fileInput");
  const uploadIdle = $("uploadIdle");
  const uploadScanning = $("uploadScanning");
  const scanPreview = $("scanPreview");
  const errorBanner = $("errorBanner");
  const errorText = $("errorText");

  const resetBtn = $("resetBtn");
  const downloadReportBtn = $("downloadReportBtn");

  const qualityBanner = $("qualityBanner");
  const qualityText = $("qualityText");

  const riskCard = $("riskCard");
  const gaugeArc = $("gaugeArc");
  const thresholdTick = $("thresholdTick");
  const gaugeValue = $("gaugeValue");
  const riskBadge = $("riskBadge");
  const verdictTitle = $("verdictTitle");
  const verdictMessage = $("verdictMessage");
  const riskMeterFill = $("riskMeterFill");
  const riskMeterMarker = $("riskMeterMarker");
  const thresholdLabel = $("thresholdLabel");

  const camCaption = $("camCaption");
  const imgOriginal = $("imgOriginal");
  const imgOverlay = $("imgOverlay");
  const compareStage = $("compareStage");
  const compareBase = $("compareBase");
  const compareOverlay = $("compareOverlay");
  const compareTopWrap = $("compareTopWrap");
  const compareHandle = $("compareHandle");
  const blendBase = $("blendBase");
  const blendHeatmap = $("blendHeatmap");
  const opacityRange = $("opacityRange");
  const opacityValue = $("opacityValue");

  const segButtons = Array.from(document.querySelectorAll(".seg-btn"));
  const panes = {
    split: $("paneSplit"),
    compare: $("paneCompare"),
    blend: $("paneBlend"),
  };

  let lastResult = null;
  let isUploading = false;
  let comparePercent = 50;

  const API_BASE = (window.SKINLESIONAI_API_URL || "").replace(/\/+$/, "");
  const apiUrl = (path) => `${API_BASE}${path}`;

  // --- Theme Persistence ---
  const savedTheme = localStorage.getItem("skinlesionai-theme");
  if (savedTheme === "light" || savedTheme === "dark") {
    root.setAttribute("data-theme", savedTheme);
  }
  themeToggle.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("skinlesionai-theme", next);
  });

  // --- Health Check ---
  async function checkHealth() {
    try {
      const res = await fetch(apiUrl("/api/health"));
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      if (data.status === "ok") {
        statusDot.classList.add("ready");
        const dev = (data.device || "cpu").toUpperCase();
        statusText.textContent = `Model Ready • ${dev}`;
      } else {
        statusText.textContent = "Loading Model...";
      }
    } catch {
      statusText.textContent = API_BASE ? "Backend Waking / Offline" : "Connect Backend API";
    }
  }
  checkHealth();

  // --- Upload Helpers ---
  function showError(msg) {
    errorText.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.classList.add("hidden");
    errorText.textContent = "";
  }

  function setScanningState(scanning, previewUrl = null) {
    isUploading = scanning;
    if (scanning) {
      if (previewUrl) scanPreview.src = previewUrl;
      uploadIdle.classList.add("hidden");
      uploadScanning.classList.remove("hidden");
    } else {
      uploadScanning.classList.add("hidden");
      uploadIdle.classList.remove("hidden");
    }
  }

  async function handleFile(file) {
    if (!file || isUploading) return;
    clearError();

    const previewUrl = URL.createObjectURL(file);
    setScanningState(true, previewUrl);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(apiUrl("/api/analyze"), {
        method: "POST",
        body: formData,
      });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || "Analysis failed. Please try another image.");
      }

      lastResult = payload;
      renderResult(payload);
      uploadStage.classList.add("hidden");
      resultsStage.classList.remove("hidden");
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      showError(err.message || "Unexpected error while analyzing the image.");
    } finally {
      setScanningState(false);
      URL.revokeObjectURL(previewUrl);
      fileInput.value = "";
    }
  }

  // Click / Keyboard / Drag & Drop / Paste
  dropzone.addEventListener("click", () => {
    if (!isUploading) fileInput.click();
  });

  dropzone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !isUploading) {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  window.addEventListener("paste", (e) => {
    if (isUploading) return;
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          if (!resultsStage.classList.contains("hidden")) {
            resultsStage.classList.add("hidden");
            uploadStage.classList.remove("hidden");
          }
          handleFile(file);
          break;
        }
      }
    }
  });

  // --- Render Results ---
  function animateCounter(el, targetPct) {
    const duration = 700;
    const start = performance.now();
    function tick(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = `${(targetPct * eased).toFixed(1)}%`;
      if (t < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  function renderResult(data) {
    const prob = Math.max(0, Math.min(1, data.probability));
    const pct = prob * 100;
    const threshPct = Math.round(data.threshold * 100);

    // Quality warning
    if (!data.quality.is_good && data.quality.warnings.length > 0) {
      qualityText.innerHTML = `<strong>Image quality notice:</strong> ${data.quality.warnings.join(" ")}`;
      qualityBanner.classList.remove("hidden");
    } else {
      qualityBanner.classList.add("hidden");
    }

    // Risk card state
    riskCard.setAttribute("data-risk", data.risk_level);
    riskBadge.textContent =
      data.risk_level === "high"
        ? "High Priority Screening"
        : data.risk_level === "borderline"
        ? "Moderate / Borderline"
        : "Low Risk";
    verdictTitle.textContent = data.verdict_title;
    verdictMessage.textContent = data.verdict_message;

    // SVG radial gauge (circumference = 2 * pi * 64 = 402.12)
    const circumference = 2 * Math.PI * 64;
    gaugeArc.style.strokeDashoffset = circumference;
    requestAnimationFrame(() => {
      gaugeArc.style.strokeDashoffset = circumference * (1 - prob);
    });
    thresholdTick.style.transform = `rotate(${data.threshold * 360}deg)`;
    animateCounter(gaugeValue, pct);

    // Linear meter
    riskMeterFill.style.width = "0%";
    requestAnimationFrame(() => {
      riskMeterFill.style.width = `${pct.toFixed(1)}%`;
    });
    riskMeterMarker.style.left = `${(data.threshold * 100).toFixed(1)}%`;
    thresholdLabel.textContent = `Threshold: ${threshPct}%`;

    // Images & XAI caption
    camCaption.textContent = data.cam_caption;
    imgOriginal.src = data.images.original;
    imgOverlay.src = data.images.overlay;
    compareBase.src = data.images.processed;
    compareOverlay.src = data.images.overlay;
    blendBase.src = data.images.processed;
    blendHeatmap.src = data.images.heatmap;

    setComparePosition(50);
    opacityRange.value = 50;
    blendHeatmap.style.opacity = "0.50";
    opacityValue.textContent = "50%";
    switchMode("split");
  }

  // --- Mode Switcher ---
  function switchMode(mode) {
    segButtons.forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    Object.entries(panes).forEach(([key, pane]) => {
      pane.classList.toggle("hidden", key !== mode);
    });
  }

  segButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });

  // --- Interactive Compare Slider ---
  function setComparePosition(pct) {
    comparePercent = Math.max(0, Math.min(100, pct));
    compareTopWrap.style.clipPath = `inset(0 ${100 - comparePercent}% 0 0)`;
    compareHandle.style.left = `${comparePercent}%`;
    compareHandle.setAttribute("aria-valuenow", String(Math.round(comparePercent)));
  }

  function updateCompareFromPointer(clientX) {
    const rect = compareStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setComparePosition(pct);
  }

  let draggingCompare = false;
  compareStage.addEventListener("pointerdown", (e) => {
    draggingCompare = true;
    compareStage.setPointerCapture(e.pointerId);
    updateCompareFromPointer(e.clientX);
  });
  compareStage.addEventListener("pointermove", (e) => {
    if (draggingCompare) updateCompareFromPointer(e.clientX);
  });
  compareStage.addEventListener("pointerup", () => {
    draggingCompare = false;
  });
  compareHandle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") setComparePosition(comparePercent - 4);
    if (e.key === "ArrowRight") setComparePosition(comparePercent + 4);
  });

  // --- Live Blend Opacity ---
  opacityRange.addEventListener("input", () => {
    const val = Number(opacityRange.value);
    blendHeatmap.style.opacity = String(val / 100);
    opacityValue.textContent = `${val}%`;
  });

  // --- Reset ---
  resetBtn.addEventListener("click", () => {
    resultsStage.classList.add("hidden");
    uploadStage.classList.remove("hidden");
    clearError();
  });

  // --- Download Report PNG ---
  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = src;
    });
  }

  downloadReportBtn.addEventListener("click", async () => {
    if (!lastResult) return;
    try {
      const [origImg, overImg] = await Promise.all([
        loadImage(lastResult.images.original),
        loadImage(lastResult.images.overlay),
      ]);

      const canvas = document.createElement("canvas");
      canvas.width = 1200;
      canvas.height = 820;
      const ctx = canvas.getContext("2d");

      // Background
      ctx.fillStyle = "#0b1120";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Header
      ctx.fillStyle = "#f8fafc";
      ctx.font = "700 28px Inter, sans-serif";
      ctx.fillText("SkinLesionAI — Screening Report", 48, 58);

      const accentColor =
        lastResult.risk_level === "high"
          ? "#f43f5e"
          : lastResult.risk_level === "borderline"
          ? "#f59e0b"
          : "#10b981";

      ctx.fillStyle = accentColor;
      ctx.font = "700 22px Inter, sans-serif";
      const pctText = `${(lastResult.probability * 100).toFixed(1)}%`;
      const threshText = `${Math.round(lastResult.threshold * 100)}%`;
      ctx.fillText(
        `${lastResult.verdict_title}  •  Score: ${pctText} (Threshold: ${threshText})`,
        48,
        96
      );

      ctx.fillStyle = "#94a3b8";
      ctx.font = "400 16px Inter, sans-serif";
      ctx.fillText(lastResult.verdict_message.slice(0, 125), 48, 126);

      // Images
      const boxY = 165;
      const boxSize = 520;
      const leftX = 48;
      const rightX = 632;

      const drawContained = (img, x, y, size) => {
        ctx.fillStyle = "#020617";
        ctx.fillRect(x, y, size, size);
        const scale = Math.min(size / img.width, size / img.height);
        const w = img.width * scale;
        const h = img.height * scale;
        ctx.drawImage(img, x + (size - w) / 2, y + (size - h) / 2, w, h);
        ctx.strokeStyle = "rgba(148,163,184,0.25)";
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, size, size);
      };

      drawContained(origImg, leftX, boxY, boxSize);
      drawContained(overImg, rightX, boxY, boxSize);

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "600 16px Inter, sans-serif";
      ctx.fillText("Uploaded Image", leftX, boxY + boxSize + 30);
      ctx.fillText(`Model Attention Map (${lastResult.cam_method})`, rightX, boxY + boxSize + 30);

      ctx.fillStyle = "#64748b";
      ctx.font = "400 13px Inter, sans-serif";
      ctx.fillText(
        "Disclaimer: Research screening tool only. Does not replace an in-person dermatologist consultation or provide a medical diagnosis.",
        48,
        785
      );

      const link = document.createElement("a");
      link.download = `SkinLesionAI_Report_${Date.now()}.png`;
      link.href = canvas.toDataURL("image/png");
      link.click();
    } catch {
      showError("Could not generate report image.");
    }
  });
})();
