document.addEventListener("DOMContentLoaded", () => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const browseBtn = document.getElementById("browseBtn");
  const replaceBtn = document.getElementById("replaceBtn");
  const removeBtn = document.getElementById("removeBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");

  const previewContainer = document.getElementById("previewContainer");
  const imagePreview = document.getElementById("imagePreview");
  const fileNameDisplay = document.getElementById("fileNameDisplay");
  const fileDetailsDisplay = document.getElementById("fileDetailsDisplay");
  const feedbackBanner = document.getElementById("feedbackBanner");

  const resultsStatusBadge = document.getElementById("resultsStatusBadge");
  const resultsEmptyState = document.getElementById("resultsEmptyState");
  const predictedClassValue = document.getElementById("predictedClassValue");
  const navLinks = document.querySelectorAll(".nav-link");

  const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png"];
  const ALLOWED_MIME_TYPES = ["image/jpeg", "image/png"];
  const EXPECTED_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"];
  const DEFAULT_ANALYZE_LABEL = "Analyze MRI";
  const LOADING_ANALYZE_LABEL = "Analyzing MRI image...";

  let selectedFile = null;
  let previewObjectUrl = null;
  let isAnalyzing = false;
  let activeRequestId = 0;
  let activeAbortController = null;

  function showFeedback(message, type) {
    feedbackBanner.textContent = message;
    feedbackBanner.classList.remove("is-hidden", "is-error", "is-info");
    feedbackBanner.classList.add(type === "error" ? "is-error" : "is-info");
  }

  function clearFeedback() {
    feedbackBanner.textContent = "";
    feedbackBanner.classList.add("is-hidden");
    feedbackBanner.classList.remove("is-error", "is-info");
  }

  function formatFileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function clampPercent(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return 0;
    return Math.min(100, Math.max(0, value));
  }

  function isSupportedImage(file) {
    if (!file) return false;
    const lowerName = (file.name || "").toLowerCase();
    const hasValidExt = ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
    const hasValidMime = !file.type || ALLOWED_MIME_TYPES.includes(file.type);
    return hasValidExt && hasValidMime;
  }

  function revokePreviewUrl() {
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
  }

  function setResultsBadge(text, isReady) {
    resultsStatusBadge.textContent = text;
    resultsStatusBadge.classList.remove("status-ready", "status-idle");
    resultsStatusBadge.classList.add(isReady ? "status-ready" : "status-idle");
  }

  function resetResults() {
    resultsEmptyState.classList.remove("is-hidden");
    predictedClassValue.textContent = "—";
    EXPECTED_CLASSES.forEach((clsName) => {
      const scoreEl = document.querySelector(`[data-score="${clsName}"]`);
      const barEl = document.querySelector(`[data-bar="${clsName}"]`);
      if (scoreEl) scoreEl.textContent = "—";
      if (barEl) barEl.style.width = "0%";
    });
  }

  function cancelActiveRequest() {
    activeRequestId += 1;
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    isAnalyzing = false;
    analyzeBtn.textContent = DEFAULT_ANALYZE_LABEL;
  }

  function resetSelection(keepFeedback = false) {
    cancelActiveRequest();
    selectedFile = null;
    fileInput.value = "";
    revokePreviewUrl();
    imagePreview.removeAttribute("src");
    fileNameDisplay.textContent = "—";
    fileDetailsDisplay.textContent = "";
    previewContainer.classList.add("is-hidden");
    dropzone.classList.remove("is-hidden");
    analyzeBtn.disabled = true;

    resetResults();
    setResultsBadge("Awaiting Scan", false);

    if (!keepFeedback) {
      clearFeedback();
    }
  }

  function handleSelectedFile(file) {
    if (!file) return;

    if (!isSupportedImage(file)) {
      resetSelection(true);
      showFeedback(
        "Unsupported file format. Please choose a valid JPG, JPEG, or PNG MRI image.",
        "error"
      );
      return;
    }

    cancelActiveRequest();
    clearFeedback();
    resetResults();
    revokePreviewUrl();
    selectedFile = file;
    previewObjectUrl = URL.createObjectURL(file);

    imagePreview.onload = () => {
      const dims = `${imagePreview.naturalWidth} × ${imagePreview.naturalHeight} px`;
      fileDetailsDisplay.textContent = `${dims} • ${formatFileSize(file.size)}`;
    };
    imagePreview.onerror = () => {
      resetSelection(true);
      showFeedback("Unable to preview the selected image file.", "error");
    };

    imagePreview.src = previewObjectUrl;
    fileNameDisplay.textContent = file.name;
    fileDetailsDisplay.textContent = formatFileSize(file.size);

    dropzone.classList.add("is-hidden");
    previewContainer.classList.remove("is-hidden");
    analyzeBtn.disabled = false;
    setResultsBadge("Ready to Analyze", true);
  }

  function validatePredictionPayload(data) {
    if (!data || typeof data !== "object") {
      throw new Error("Received an invalid response from the prediction server.");
    }
    if (data.status !== "success" || data.prediction_connected !== true) {
      throw new Error(
        typeof data.message === "string" && data.message.trim()
          ? data.message
          : "Prediction could not be completed."
      );
    }
    if (
      typeof data.predicted_class !== "string" ||
      !EXPECTED_CLASSES.includes(data.predicted_class) ||
      typeof data.predicted_label !== "string" ||
      !data.predicted_label.trim() ||
      typeof data.predicted_score_percent !== "number" ||
      !Number.isFinite(data.predicted_score_percent)
    ) {
      throw new Error("Prediction response is missing required summary fields.");
    }
    if (!Array.isArray(data.scores) || data.scores.length !== EXPECTED_CLASSES.length) {
      throw new Error("Prediction response is missing scores for all four classes.");
    }

    const seenClasses = new Set();
    for (const entry of data.scores) {
      if (
        !entry ||
        typeof entry !== "object" ||
        typeof entry.class_name !== "string" ||
        !EXPECTED_CLASSES.includes(entry.class_name) ||
        typeof entry.score_percent !== "number" ||
        !Number.isFinite(entry.score_percent)
      ) {
        throw new Error("Prediction response contains malformed class score entries.");
      }
      seenClasses.add(entry.class_name);
    }

    if (seenClasses.size !== EXPECTED_CLASSES.length) {
      throw new Error("Prediction response did not include all four expected classes.");
    }
  }

  function renderPredictionResults(data) {
    resultsEmptyState.classList.add("is-hidden");
    const topPercent = clampPercent(data.predicted_score_percent);
    predictedClassValue.textContent = `${data.predicted_label} (${topPercent.toFixed(2)}%)`;

    data.scores.forEach((entry) => {
      const pct = clampPercent(entry.score_percent);
      const scoreEl = document.querySelector(`[data-score="${entry.class_name}"]`);
      const barEl = document.querySelector(`[data-bar="${entry.class_name}"]`);
      if (scoreEl) {
        scoreEl.textContent = `${pct.toFixed(2)}%`;
      }
      if (barEl) {
        barEl.style.width = `${pct}%`;
      }
    });

    setResultsBadge("Analysis Complete", true);
  }

  function buildHttpErrorMessage(statusCode, payload) {
    const safeMsg =
      payload && typeof payload === "object" && typeof payload.message === "string"
        ? payload.message.trim()
        : "";

    if (statusCode === 413) {
      return safeMsg || "Uploaded file exceeds the 10 MB size limit.";
    }
    if (statusCode === 400) {
      return safeMsg || "Invalid upload. Please choose a valid JPG, JPEG, or PNG image.";
    }
    if (statusCode >= 500) {
      return "Model inference failed on the server. Please try again with a valid MRI image.";
    }
    return safeMsg || `Request failed with HTTP status ${statusCode}.`;
  }

  async function submitForPrediction() {
    if (isAnalyzing) return;

    if (!selectedFile) {
      showFeedback("Please select a valid JPG, JPEG, or PNG MRI image first.", "error");
      return;
    }

    activeRequestId += 1;
    const requestId = activeRequestId;
    activeAbortController = typeof AbortController !== "undefined" ? new AbortController() : null;

    isAnalyzing = true;
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = LOADING_ANALYZE_LABEL;
    resetResults();
    setResultsBadge("Analyzing...", true);
    showFeedback(LOADING_ANALYZE_LABEL, "info");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
        signal: activeAbortController ? activeAbortController.signal : undefined,
      });

      let payload = null;
      try {
        payload = await response.json();
      } catch (_jsonError) {
        payload = null;
      }

      if (requestId !== activeRequestId) {
        return;
      }

      if (!response.ok) {
        const err = new Error(buildHttpErrorMessage(response.status, payload));
        err.isHandled = true;
        throw err;
      }

      if (payload === null) {
        const err = new Error("Server returned malformed or empty JSON.");
        err.isHandled = true;
        throw err;
      }

      validatePredictionPayload(payload);
      renderPredictionResults(payload);
      showFeedback(
        "Analysis complete. Displayed values are softmax model scores for educational and research purposes only.",
        "info"
      );
    } catch (error) {
      if (requestId !== activeRequestId || (error && error.name === "AbortError")) {
        return;
      }
      resetResults();
      setResultsBadge("Analysis Failed", false);

      const message =
        error && error.isHandled
          ? error.message
          : error && error.name === "TypeError"
            ? "Unable to reach the prediction server. Please ensure the Flask app is running."
            : error && error.message
              ? error.message
              : "An unexpected error occurred while analyzing the MRI image.";
      showFeedback(message, "error");
    } finally {
      if (requestId === activeRequestId) {
        isAnalyzing = false;
        activeAbortController = null;
        analyzeBtn.textContent = DEFAULT_ANALYZE_LABEL;
        analyzeBtn.disabled = !selectedFile;
      }
    }
  }

  function openFilePicker() {
    fileInput.click();
  }

  // Navigation active state feedback
  navLinks.forEach((link) => {
    link.addEventListener("click", () => {
      navLinks.forEach((item) => item.classList.remove("active"));
      link.classList.add("active");
    });
  });

  // Browse and Replace buttons
  browseBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    openFilePicker();
  });

  replaceBtn.addEventListener("click", openFilePicker);

  removeBtn.addEventListener("click", () => {
    resetSelection(false);
  });

  // Click or keyboard activation on dropzone
  dropzone.addEventListener("click", openFilePicker);
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openFilePicker();
    }
  });

  fileInput.addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    handleSelectedFile(file);
  });

  // Drag-and-drop events
  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const droppedFiles = event.dataTransfer && event.dataTransfer.files;
    if (droppedFiles && droppedFiles.length > 0) {
      handleSelectedFile(droppedFiles[0]);
    }
  });

  // Analyze MRI button connected to POST /predict
  analyzeBtn.addEventListener("click", submitForPrediction);
});
