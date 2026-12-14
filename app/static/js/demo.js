/* Upload screen: preview the chosen image, then swap in the server-rendered
   result card.  The result markup lives in one place (the Jinja partial), so
   the JavaScript path and the no-JavaScript path can never drift apart. */
(() => {
  "use strict";

  const form = document.querySelector("[data-demo-form]");
  if (!form) return;

  const input = form.querySelector('input[type="file"]');
  const dropzone = form.querySelector("[data-dropzone]");
  const preview = form.querySelector("[data-preview]");
  const previewImg = form.querySelector("[data-preview-img]");
  const previewName = form.querySelector("[data-preview-name]");
  const previewSize = form.querySelector("[data-preview-size]");
  const submit = form.querySelector("[data-submit]");
  const resetButton = form.querySelector("[data-reset]");
  const slot = document.querySelector("[data-result-slot]");
  const emptyState = slot ? slot.innerHTML : "";
  let objectUrl = null;

  function setBusy(busy) {
    submit.disabled = busy;
    submit.textContent = busy ? "Classifying…" : "Classify image";
    dropzone.style.pointerEvents = busy ? "none" : "";
  }

  function showFile(file) {
    if (!file) return;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    previewImg.src = objectUrl;
    previewName.textContent = file.name;
    previewSize.textContent = `${Math.max(1, Math.round(file.size / 1024))} KB`;
    preview.hidden = false;
    submit.disabled = false;
    resetButton.hidden = false;
  }

  function clearFile() {
    input.value = "";
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    previewImg.removeAttribute("src");
    preview.hidden = true;
    resetButton.hidden = true;
    submit.disabled = true;
    if (slot) slot.innerHTML = emptyState;
  }

  input.addEventListener("change", () => showFile(input.files[0]));

  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });
  ["dragleave", "dragend", "drop"].forEach((name) => {
    dropzone.addEventListener(name, () => dropzone.classList.remove("is-dragover"));
  });
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    const file = event.dataTransfer && event.dataTransfer.files[0];
    if (!file) return;
    try {
      const transfer = new DataTransfer();
      transfer.items.add(file);
      input.files = transfer.files;
    } catch (error) {
      // Some browsers refuse a synthetic FileList: classify it directly.
      classify(file);
      return;
    }
    showFile(file);
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const file = input.files[0];
    if (file) classify(file);
  });

  resetButton.addEventListener("click", clearFile);

  async function classify(file) {
    setBusy(true);
    const body = new FormData();
    body.append("file", file, file.name);
    try {
      const response = await fetch("/predict", { method: "POST", body });
      const html = await response.text();
      const parsed = new DOMParser().parseFromString(html, "text/html");
      const fresh = parsed.querySelector("[data-result-slot]");
      if (slot && fresh) slot.innerHTML = fresh.innerHTML;
    } catch (error) {
      if (slot) {
        slot.innerHTML =
          '<div class="alert" role="alert">Could not reach the server. Check that it is running and try again.</div>';
      }
    } finally {
      setBusy(false);
    }
  }
})();
