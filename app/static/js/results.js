/* Results screen: switch the confusion matrix between the three models. */
(() => {
  "use strict";

  const tabs = Array.from(document.querySelectorAll("[data-confusion]"));
  const image = document.querySelector("[data-confusion-image]");
  if (!tabs.length || !image) return;

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((item) => item.classList.remove("is-active"));
      tab.classList.add("is-active");
      image.src = tab.dataset.confusion;
    });
  });
})();
