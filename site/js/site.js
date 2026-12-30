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

  const docs = root.dataset.page === "docs";
  const instant = (top) => scrollTo({ top, behavior: "instant" });

  const tablist = (list, changed) => {
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    const panel = (t) => document.getElementById(t.getAttribute("aria-controls"));
    const choose = (tab, { focus = false, swap = true, silent = false } = {}) => {
      for (const t of tabs) {
        const on = t === tab;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        const p = panel(t);
        p.hidden = !on;
        p.classList.remove("swap");
        if (on && swap) {
          void p.offsetWidth;
          p.classList.add("swap");
        }
      }
      if (focus) tab.focus();
      if (changed && !silent) changed(tab);
    };
    for (const t of tabs) {
      panel(t).hidden = t.getAttribute("aria-selected") !== "true";
      t.addEventListener("click", () => choose(t));
      t.addEventListener("keydown", (e) => {
        const i = tabs.indexOf(t);
        const next = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
        if (next === undefined) return;
        e.preventDefault();
        choose(tabs[(next + tabs.length) % tabs.length], { focus: true });
      });
    }
    return choose;
  };

  const rail = document.querySelector(".rail");
  if (rail) tablist(rail);

  const langs = document.querySelector(".langs");
  const picks = [...document.querySelectorAll(".pick button")];
  let section = "#quickstart";
  const mark = () => {
    const current = section === "#quickstart" ? `#${root.dataset.stack}` : section;
    for (const a of document.querySelectorAll(".toc a")) {
      if (a.hash === current) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
    }
  };
  const follow = (stack) => {
    root.dataset.stack = stack;
    mark();
    for (const b of picks) b.setAttribute("aria-pressed", String(b.dataset.stack === stack));
    for (const a of document.querySelectorAll(".alt")) a.hidden = a.dataset.for !== stack;
  };
  const stackOf = (tab) => tab.id.slice(4);
  const chooseStack = tablist(langs, (tab) => {
    if (!docs) return;
    follow(stackOf(tab));
    history.replaceState(null, "", `#${stackOf(tab)}`);
  });
  const stackTab = (name) => [...langs.children].find((t) => stackOf(t) === name);

  if (docs) {
    for (const b of picks) b.addEventListener("click", () => {
      const before = b.getBoundingClientRect().top;
      root.style.overflowAnchor = "none";
      chooseStack(stackTab(b.dataset.stack), { swap: false });
      instant(scrollY + b.getBoundingClientRect().top - before);
      requestAnimationFrame(() => requestAnimationFrame(() => { root.style.overflowAnchor = ""; }));
    });

    const open = (jump) => {
      const tab = stackTab(location.hash.slice(1));
      if (!tab) return;
      chooseStack(tab, { silent: true, swap: jump });
      follow(stackOf(tab));
      if (jump) document.getElementById("quickstart").scrollIntoView();
      spy();
    };
    addEventListener("hashchange", () => open(true));

    const toc = document.querySelector(".toc");
    const links = [...toc.querySelectorAll("a")];
    for (const a of links) a.addEventListener("click", () => { if (stackTab(a.hash.slice(1)) && a.hash === location.hash) open(true); });
    const marks = links.filter((a) => !stackTab(a.hash.slice(1))).map((a) => ({ a, el: document.getElementById(a.hash.slice(1)) }));
    let shown = null;
    const spy = () => {
      const line = Math.min(innerHeight * 0.3, 200);
      const end = Math.ceil(scrollY + innerHeight) >= root.scrollHeight - 2;
      let now = marks[0];
      for (const m of marks) if (end || m.el.getBoundingClientRect().top <= line) now = m;
      if (now === shown) return;
      shown = now;
      const group = now.a.closest(".toc > ul > li");
      section = now.a.hash;
      mark();
      for (const li of toc.firstElementChild.children) li.classList.toggle("on", li === group);
      if (toc.scrollWidth > toc.clientWidth) toc.scrollTo({ left: group.offsetLeft - 16, behavior: "instant" });
    };
    let queued = false;
    const later = () => { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; spy(); }); };
    addEventListener("scroll", later, { passive: true });
    addEventListener("resize", later);
    follow("kotlin");
    open(false);
    const linked = marks.find((m) => m.a.hash === location.hash);
    if (linked) linked.el.scrollIntoView({ behavior: "instant" });
    spy();
  }

  const write = async (text) => {
    try { await navigator.clipboard.writeText(text); return true; } catch {
      const area = document.createElement("textarea");
      area.value = text;
      area.readOnly = true;
      area.style.cssText = "position:fixed;top:0;left:0;opacity:0";
      document.body.append(area);
      area.select();
      const ok = document.execCommand("copy");
      area.remove();
      return ok;
    }
  };
  for (const copy of document.querySelectorAll(".copy")) {
    const label = copy.querySelector("span");
    const text = label.textContent;
    copy.addEventListener("click", async () => {
      label.textContent = await write(copy.parentElement.querySelector("code").textContent) ? "Copied" : "Select the text to copy it";
      copy.focus({ preventScroll: true });
      setTimeout(() => { label.textContent = text; }, 2000);
    });
  }
})();
