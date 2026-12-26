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
    try { localStorage.setItem("aegon-theme", root.dataset.theme); } catch { }
    sync();
  });
  sync();

  const tabs = [...document.querySelectorAll('.langs [role="tab"]')];
  const choose = (tab, focus) => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      const panel = document.getElementById(t.getAttribute("aria-controls"));
      panel.hidden = !on;
      if (on) {
        panel.classList.remove("swap");
        void panel.offsetWidth;
        panel.classList.add("swap");
      }
    }
    if (focus) tab.focus();
  };
  for (const t of tabs) {
    document.getElementById(t.getAttribute("aria-controls")).hidden = t.getAttribute("aria-selected") !== "true";
    t.addEventListener("click", () => choose(t, false));
    t.addEventListener("keydown", (e) => {
      const i = tabs.indexOf(t);
      const next = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      choose(tabs[(next + tabs.length) % tabs.length], true);
    });
  }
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
