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
  let timer = null;

  function setStatus(text) {
    statusEl.textContent = text;
  }

  function explain(error) {
    if (!window.isSecureContext) {
      return "الكاميرا محتاجة الصفحة تتفتح من localhost أو HTTPS.";
    }
    if (error && error.name === "NotAllowedError") {
      return "المتصفح رفض إذن الكاميرا. افتح إذن الكاميرا من إعدادات الموقع وجرّب تاني.";
    }
    if (error && error.name === "NotFoundError") {
      return "مفيش كاميرا متاحة على الجهاز ده.";
    }
    return `مش قادر أشغّل الكاميرا: ${error && error.message ? error.message : "خطأ غير معروف"}`;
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
      setStatus("شغالة");
      loop();
    } catch (error) {
      message.hidden = false;
      message.textContent = explain(error);
      setStatus("مقفول");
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
    stage.classList.remove("is-live");
    message.hidden = false;
    message.textContent = "الكاميرا مقفولة — اضغط «تشغيل الكاميرا»";
    startButton.hidden = false;
    stopButton.hidden = true;
    setStatus("مقفول");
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
    labelEl.textContent = payload.label_ar;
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
        message.textContent = "الموديل بيرجّع أخطاء متكررة، فوقفت البث.";
        return;
      }
    }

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
