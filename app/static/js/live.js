/* Live camera screen.
 *
 * The browser reads the webcam, sends the whole frame to /api/detect and draws
 * the returned boxes over the video.  Each box is one object, labelled with its
 * own material and probability; a frame with no waste draws nothing and says so.
 *
 * Only one request is in flight at a time, so a slow CPU lowers the effective
 * rate instead of queueing frames and growing memory. */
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
  const latencyEl = document.querySelector("[data-live-latency]");
  const framesEl = document.querySelector("[data-live-frames]");
  const statusEl = document.querySelector("[data-live-status]");
  const overlay = document.querySelector("[data-overlay]");
  const objectList = document.querySelector("[data-live-objects]");

  const COLORS = { plastic: "#d8202c", paper: "#1f6feb", other: "#8a6413" };
  const FRAME_WIDTH = 640;
  const JPEG_QUALITY = 0.7;
  const MAX_FAILURES = 5;

  let stream = null;
  let running = false;
  let inFlight = false;
  let failures = 0;
  let frames = 0;
  let timer = null;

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
      message.hidden = true;
      startButton.hidden = true;
      stopButton.hidden = false;
      setStatus("Live");
      tick();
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

  function frameBlob() {
    const ratio = video.videoHeight / video.videoWidth;
    const canvasFrame = document.createElement("canvas");
    canvasFrame.width = FRAME_WIDTH;
    canvasFrame.height = Math.round(FRAME_WIDTH * ratio);
    canvasFrame.getContext("2d").drawImage(video, 0, 0, canvasFrame.width, canvasFrame.height);
    return new Promise((resolve) => canvasFrame.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
  }

  function clearOverlay() {
    if (!overlay) return;
    const ctx = overlay.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function drawObjects(objects, frameWidth, frameHeight) {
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

    objects.forEach((object) => {
      const [x1, y1, x2, y2] = object.box;
      const left = x1 * scale + offsetX;
      const top = y1 * scale + offsetY;
      const width = (x2 - x1) * scale;
      const height = (y2 - y1) * scale;
      const color = COLORS[object.label] || COLORS.other;
      ctx.lineWidth = 2;
      ctx.strokeStyle = color;
      ctx.strokeRect(left, top, width, height);
      const text = `${object.label_display} ${(object.confidence * 100).toFixed(0)}%`;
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

  function renderList(objects) {
    if (!objectList) return;
    if (!objects.length) {
      objectList.innerHTML = '<li class="muted">Nothing here — no object above the threshold</li>';
      return;
    }
    objectList.innerHTML = "";
    objects.slice(0, 6).forEach((object) => {
      const item = document.createElement("li");
      const name = document.createElement("span");
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = COLORS[object.label] || COLORS.other;
      name.appendChild(swatch);
      name.appendChild(document.createTextNode(object.label_display));
      const value = document.createElement("span");
      value.className = "value";
      value.textContent = `${(object.confidence * 100).toFixed(0)}%`;
      item.appendChild(name);
      item.appendChild(value);
      objectList.appendChild(item);
    });
  }

  function render(payload) {
    const objects = payload.objects || [];
    labelEl.classList.remove("is-idle");
    labelEl.textContent = payload.nothing_found
      ? "Nothing detected"
      : (objects.length === 1 ? "1 object" : `${objects.length} objects`);
    latencyEl.textContent = `${payload.inference_ms.toFixed(1)} ms`;
    drawObjects(objects, payload.image.width, payload.image.height);
    renderList(objects);
  }

  async function tick() {
    if (!running) return;
    const started = performance.now();

    if (!inFlight && video.videoWidth) {
      inFlight = true;
      try {
        const blob = await frameBlob();
        if (blob) {
          const body = new FormData();
          body.append("file", blob, "frame.jpg");
          body.append("annotated", "false");
          const response = await fetch("/api/detect", { method: "POST", body });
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

    const fps = Number(fpsSelect.value) || 4;
    const elapsed = performance.now() - started;
    timer = setTimeout(tick, Math.max(0, 1000 / fps - elapsed));
  }

  startButton.addEventListener("click", start);
  stopButton.addEventListener("click", stop);
  window.addEventListener("beforeunload", stop);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && running) stop();
  });
})();
