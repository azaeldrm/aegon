// Theme toggle and copy buttons. The page works without this file; the saved theme is applied in <head>.
(() => {
  const root = document.documentElement;
  const button = document.querySelector(".toggle");
  const meta = document.querySelector('meta[name="theme-color"]');
  const sync = () => {
    const light = root.dataset.theme === "light";
    const label = light ? "Switch to dark theme" : "Switch to light theme";
    button.setAttribute("aria-label", label);
    button.title = label;
    meta.content = light ? "#F2F1EB" : "#101113";
  };
  button.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
    try { localStorage.setItem("aegon-theme", root.dataset.theme); } catch { /* private mode: lasts for this visit */ }
    sync();
  });
  sync();

  for (const copy of document.querySelectorAll(".copy")) {
    const label = copy.querySelector("span");
    const text = label.textContent;
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(copy.parentElement.querySelector("code").textContent);
        label.textContent = "Copied";
      } catch {
        label.textContent = "Select the text to copy it";
      }
      setTimeout(() => { label.textContent = text; }, 2000);
    });
  }
})();
