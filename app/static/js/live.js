/* Live camera screen.
 *
 * The browser reads the webcam, crops the square shown by the on-screen target
 * and posts that crop to /api/predict.  Only one request is in flight at a
 * time, so a slow CPU lowers the effective rate instead of queueing frames and
 * growing memory.  The model labels the crop; it does not detect objects. */
(() => {
  "use strict";

  const stage = document.querySelector("[data-stage]");
  if (!stage) return;

  const video = stage.querySelector("[data-video]");
  const message = stage.querySelector("[data-stage-message]");
  const startButton = document.querySelector("[data-start]");
  const stopButton = document.querySelector("[data-stop]");
  const fpsSelect = document.querySelector("[data-fps]");
  const labelEl = document.querySelector("[data-live-label]");
  const confEl = document.querySelector("[data-live-conf]");
  const latencyEl = document.querySelector("[data-live-latency]");
  const framesEl = document.querySelector("[data-live-frames]");
  const statusEl = document.querySelector("[data-live-status]");
  const bars = Array.from(document.querySelectorAll("[data-bar]"));
  const overlay = document.querySelector("[data-overlay]");
  const regionList = document.querySelector("[data-live-regions]");

  const COLORS = { plastic: "#d8202c", paper: "#1f6feb", other: "#8a6413", nothing: "#6e747c" };
  const REGION_EVERY = 3;    // run the tiled pass on every third tick
  const CROP_RATIO = 0.56;   // matches the on-screen target square
  const CROP_PIXELS = 320;   // what the model receives
  const JPEG_QUALITY = 0.72;
  const MAX_FAILURES = 5;

  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d", { willReadFrequently: false });

  let stream = null;
  let running = false;
  let inFlight = false;
  let failures = 0;
  let frames = 0;
  let ticks = 0;
  let timer = null;
  let regionsBusy = false;

  function setStatus(text) {
    statusEl.textContent = text;
  }

  function explain(error) {
    if (!window.isSecureContext) {
      return "The camera needs localhost or HTTPS.";
    }
    if (error && error.name === "NotAllowedError") {
      return "Camera permission was denied. Allow it in the browser settings and try again.";
    }
    if (error && error.name === "NotFoundError") {
      return "No camera is available on this device.";
    }
    return `Could not start the camera: ${error && error.message ? error.message : "unknown error"}`;
  }

  async function start() {
    if (running) return;
    startButton.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: "environment" } },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();
      running = true;
      failures = 0;
      stage.classList.add("is-live");
      startButton.hidden = true;
      stopButton.hidden = false;
      setStatus("Live");
      loop();
    } catch (error) {
      message.hidden = false;
      message.textContent = explain(error);
      setStatus("Idle");
    } finally {
      startButton.disabled = false;
    }
  }

  function stop() {
    running = false;
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
    }
    video.srcObject = null;
    clearOverlay();
    stage.classList.remove("is-live");
    message.hidden = false;
    message.textContent = "Camera off";
    startButton.hidden = false;
    stopButton.hidden = true;
    setStatus("Idle");
  }

  function cropFrame() {
    const width = video.videoWidth;
    const height = video.videoHeight;
    const side = Math.round(Math.min(width, height) * CROP_RATIO);
    const sx = Math.round((width - side) / 2);
    const sy = Math.round((height - side) / 2);
    canvas.width = CROP_PIXELS;
    canvas.height = CROP_PIXELS;
    context.drawImage(video, sx, sy, side, side, 0, 0, CROP_PIXELS, CROP_PIXELS);
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
  }

  function render(payload) {
    labelEl.textContent = payload.label_display;
    labelEl.classList.remove("is-idle");
    confEl.textContent = `${(payload.confidence * 100).toFixed(1)}%`;
    payload.scores.forEach((score) => {
      const row = bars.find((item) => item.dataset.bar === score.key);
      if (!row) return;
      row.classList.toggle("is-top", score.is_top);
      row.querySelector(".bar-fill").style.width = `${(score.probability * 100).toFixed(2)}%`;
      row.querySelector(".bar-value").textContent = `${(score.probability * 100).toFixed(1)}%`;
    });
    latencyEl.textContent = `${payload.inference_ms.toFixed(1)} ms`;
  }

  function clearOverlay() {
    if (!overlay) return;
    const context2d = overlay.getContext("2d");
    if (context2d) context2d.clearRect(0, 0, overlay.width, overlay.height);
  }

  function frameBlob(width = 640) {
    const ratio = video.videoHeight / video.videoWidth;
    const canvasFrame = document.createElement("canvas");
    canvasFrame.width = width;
    canvasFrame.height = Math.round(width * ratio);
    canvasFrame.getContext("2d").drawImage(video, 0, 0, canvasFrame.width, canvasFrame.height);
    return new Promise((resolve) => canvasFrame.toBlob(resolve, "image/jpeg", 0.7));
  }

  function drawRegions(regions, frameWidth, frameHeight) {
    if (!overlay) return;
    const rect = video.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    overlay.width = Math.round(rect.width * dpr);
    overlay.height = Math.round(rect.height * dpr);
    const ctx = overlay.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    // the video is displayed with object-fit: cover
    const scale = Math.max(rect.width / frameWidth, rect.height / frameHeight);
    const offsetX = (rect.width - frameWidth * scale) / 2;
    const offsetY = (rect.height - frameHeight * scale) / 2;

    regions.forEach((region) => {
      if (!region.confident || region.empty) return;
      const [x1, y1, x2, y2] = region.box;
      const left = x1 * scale + offsetX;
      const top = y1 * scale + offsetY;
      const width = (x2 - x1) * scale;
      const height = (y2 - y1) * scale;
      const color = COLORS[region.label] || COLORS.plastic;
      ctx.lineWidth = 2;
      ctx.strokeStyle = color;
      ctx.strokeRect(left, top, width, height);
      const text = `${region.label_display} ${(region.confidence * 100).toFixed(0)}%`;
      ctx.font = "600 12px Inter, system-ui, sans-serif";
      const padding = 4;
      const textWidth = ctx.measureText(text).width;
      const tagTop = Math.max(0, top - 18);
      ctx.fillStyle = color;
      ctx.fillRect(left, tagTop, textWidth + padding * 2, 18);
      ctx.fillStyle = "#fff";
      ctx.fillText(text, left + padding, tagTop + 13);
    });
  }

  function renderRegions(payload) {
    if (!regionList) return;
    const confident = payload.regions.filter((region) => region.confident && !region.empty).slice(0, 5);
    if (!confident.length) {
      regionList.innerHTML = '<li class="muted">Nothing here - no material region above threshold</li>';
      return;
    }
    regionList.innerHTML = "";
    confident.forEach((region) => {
      const item = document.createElement("li");
      const name = document.createElement("span");
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = COLORS[region.label] || COLORS.plastic;
      name.appendChild(swatch);
      name.appendChild(document.createTextNode(region.label_display));
      const value = document.createElement("span");
      value.className = "value";
      value.textContent = `${(region.confidence * 100).toFixed(0)}%`;
      item.appendChild(name);
      item.appendChild(value);
      regionList.appendChild(item);
    });
  }

  async function analyzeRegions() {
    if (regionsBusy || !running || !video.videoWidth) return;
    regionsBusy = true;
    try {
      const blob = await frameBlob();
      if (blob) {
        const body = new FormData();
        body.append("file", blob, "frame.jpg");
        body.append("max_tiles", "6");
        body.append("tile_fraction", "0.5");
        body.append("overlap", "0.15");
        body.append("threshold", "0.6");
        body.append("include_overlay", "false");
        const response = await fetch("/api/analyze", { method: "POST", body });
        if (response.ok) {
          const payload = await response.json();
          drawRegions(payload.regions, payload.image.width, payload.image.height);
          renderRegions(payload);
        }
      }
    } catch (error) {
      /* a dropped tiled pass is not fatal: the next tick tries again */
    } finally {
      regionsBusy = false;
    }
  }

  async function tick() {
    if (!running) return;
    const started = performance.now();

    if (!inFlight && video.videoWidth) {
      inFlight = true;
      try {
        const blob = await cropFrame();
        if (blob) {
          const body = new FormData();
          body.append("file", blob, "frame.jpg");
          body.append("thumbnail", "false");
          const response = await fetch("/api/predict", { method: "POST", body });
          if (response.ok) {
            render(await response.json());
            frames += 1;
            framesEl.textContent = String(frames);
            failures = 0;
          } else {
            failures += 1;
          }
        }
      } catch (error) {
        failures += 1;
      } finally {
        inFlight = false;
      }
      if (failures >= MAX_FAILURES) {
        stop();
        message.hidden = false;
        message.textContent = "The model returned repeated errors; the stream was stopped.";
        return;
      }
    }

    ticks += 1;
    if (ticks % REGION_EVERY === 0) analyzeRegions();

    const fps = Number(fpsSelect.value) || 4;
    const elapsed = performance.now() - started;
    timer = setTimeout(tick, Math.max(0, 1000 / fps - elapsed));
  }

  function loop() {
    if (!running) return;
    tick();
  }

  startButton.addEventListener("click", start);
  stopButton.addEventListener("click", stop);
  window.addEventListener("beforeunload", stop);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && running) stop();
  });
})();
