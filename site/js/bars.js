(() => {
  const chart = document.querySelector(".bars");
  if (!chart) return;
  const MODELS = JSON.parse(document.getElementById("bench-data").textContent);
  const ENGINES = { cpu: { legend: "llama.cpp (CPU)", tip: "llama.cpp" }, gpu: { legend: "Aegon GPU", tip: "GPU" }, npu: { legend: "Aegon NPU", tip: "NPU" } };
  const IDS = Object.keys(ENGINES);
  const METRICS = {
    prefill: { unit: "tok/s", best: "Fastest", than: "vs<br>llama.cpp", how: "Longer is faster.", own: "fastest result", dp: (v) => v >= 100 ? 0 : 1 },
    decode: { unit: "tok/s", best: "Fastest", than: "vs<br>llama.cpp", how: "Longer is faster.", own: "fastest result", dp: () => 1 },
    ram: { unit: "GiB", best: "Lowest", than: "less than<br>llama.cpp", how: "Shorter is better. Peak RAM is the larger of two readings: how far the phone’s available memory drops, and how much the process holds.", own: "highest figure", dp: () => 2 },
  };
  const state = { metric: "decode", scale: "model" };
  const root = document.documentElement;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const controls = [...document.querySelectorAll("#benchmarks [data-set] button")];
  const fmt = (v, m) => { const d = METRICS[m].dp(v); return v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }); };
  const isMapped = (model, m) => !!model.cpuIsMappedFile?.includes(m);

  const rowOf = (model) => {
    const m = state.metric, ram = m === "ram", mapped = isMapped(model, m), bound = !!model.cpuIsUpperBound?.includes(m);
    const val = (id) => model[id][m];
    const best = (ram ? val("npu") < val("gpu") : val("npu") > val("gpu")) ? "npu" : "gpu";
    const shared = Math.max(...MODELS.flatMap((x) => IDS.filter((id) => !(id === "cpu" && isMapped(x, m))).map((id) => x[id][m])));
    const domain = state.scale === "shared" ? shared : Math.max(...IDS.map(val));
    const marks = IDS.map((id) => ({
      id, v: val(id), b: Math.min(1, val(id) / domain), mapped: id === "cpu" && mapped,
      text: id === "cpu" && bound ? `<${val(id)}` : id === "cpu" && mapped ? String(val(id)) : fmt(val(id), m),
    })).sort((a, b) => a.v - b.v);
    let from = 0;
    for (const k of marks) { k.a = from; from = k.b; }
    const x = ram ? val("cpu") / val(best) : val(best) / val("cpu");
    return { model, m, marks, end: from, best: marks.find((k) => k.id === best), ratio: mapped ? null : bound ? `>${Math.floor(x)}×` : `${x.toFixed(1)}×`, note: model.note?.[m] };
  };

  const rowHtml = (r, n) => {
    const others = r.marks.filter((k) => k !== r.best), unit = METRICS[r.m].unit;
    const safe = (t) => t.replace("<", "&lt;");
    const say = r.marks.map((k) => `${ENGINES[k.id].legend} ${k.text.replace("<", "under ")} ${unit}`).join(", ");
    return `<div class="row" data-n="${n}">
      <div class="nm"><svg class="emb" viewBox="0 0 48 48" aria-hidden="true"><use href="#fam-${r.model.family}"/></svg><div><b>${r.model.name}</b>${r.model.kind ? `<small>${r.model.kind}</small>` : ""}</div></div>
      <div class="strip" role="img" aria-label="${r.model.name}: ${say}">
        <div class="track"><div class="fill">${r.marks.map((k) => `<i class="${k.id}${k.mapped ? " mapped" : ""}" style="--a:${k.a};--b:${k.b}"></i>`).join("")}</div>${others.map((k) => `<i class="tick" data-at="${k.b}" style="left:calc(${k.b * 100}% - 1px)"></i>`).join("")}<i class="end ${r.best.id}" style="left:${r.best.b * 100}%"></i></div>
        <span class="tip up" data-at="${r.best.b}">${ENGINES[r.best.id].tip} <b>${r.best.text}</b></span>
        ${others.map((k) => `<span class="tip dn" data-at="${k.b}">${ENGINES[k.id].tip} <b>${safe(k.text)}</b>${k.mapped ? " mapped" : ""}</span>`).join("")}
      </div>
      <div class="best"><b>${r.best.text}</b><small>${unit}</small><span class="${r.best.id}"><i class="sw"></i>${ENGINES[r.best.id].tip}</span></div>
      <div class="ratio${r.ratio ? "" : " no"}">${r.ratio ?? "—"}</div>
      ${r.note ? `<p class="rn">${r.note}</p>` : ""}</div>`;
  };

  const place = () => {
    for (const strip of chart.querySelectorAll(".strip")) {
      const W = strip.clientWidth, up = strip.querySelector(".up");
      up.style.left = `${Math.max(0, up.dataset.at * W - up.offsetWidth)}px`;
      const dn = [...strip.querySelectorAll(".dn")].map((el) => ({ el, w: el.offsetWidth, x: el.dataset.at * W }));
      for (const d of dn) d.l = Math.max(0, d.x - d.w);
      for (let i = 1; i < dn.length; i++) dn[i].l = Math.max(dn[i].l, dn[i - 1].l + dn[i - 1].w + 16);
      let limit = W;
      for (let i = dn.length - 1; i >= 0; i--) { dn[i].l = Math.min(dn[i].l, limit - dn[i].w); limit = dn[i].l - 16; }
      for (const d of dn) d.el.style.left = `${d.l}px`;
    }
  };

  const NOISE = "▓▒░█#%/";
  const scramble = (text, p) => [...text].map((ch, i) => i < Math.floor(p * text.length) || !/\d/.test(ch) ? ch : NOISE[Math.floor(Math.random() * NOISE.length)]).join("");
  let rows = [], ticket = 0, waiting = false;
  const paint = (at) => {
    for (const row of chart.querySelectorAll(".row")) {
      const r = rows[row.dataset.n], p = at(+row.dataset.n), front = p * r.end, done = p >= 1;
      row.classList.toggle("run", !done);
      row.querySelector(".fill").style.setProperty("--f", done ? 1 : front);
      row.querySelector(".end").style.left = `${(done ? r.best.b : Math.min(front, r.best.b)) * 100}%`;
      row.querySelector(".best b").textContent = done ? r.best.text : scramble(r.best.text, p);
      for (const el of row.querySelectorAll("[data-at]")) el.classList.toggle("wait", !done && front < +el.dataset.at);
    }
  };
  const DUR = 760, GAP = 60, STEPS = 12;
  const moving = () => root.dataset.motion === "on" && !calm.matches;
  const rest = () => { ticket++; waiting = false; paint(() => 1); };
  const play = () => {
    rest();
    if (!moving()) return;
    const mine = ticket, t0 = performance.now();
    const frame = (now) => {
      if (ticket !== mine) return;
      const t = (n) => Math.max(0, Math.min(1, (now - t0 - n * GAP) / DUR));
      paint((n) => t(n) >= 1 ? 1 : Math.floor(t(n) * STEPS) / STEPS);
      if (t(rows.length - 1) < 1) requestAnimationFrame(frame);
    };
    paint(() => 0);
    requestAnimationFrame(frame);
  };

  const render = () => {
    const m = METRICS[state.metric];
    rows = MODELS.map(rowOf);
    document.querySelector("#benchmarks .ramfoot").hidden = state.metric !== "ram";
    chart.innerHTML = `<div class="hd"><div><div class="lgd">${IDS.map((id) => `<span class="${id}"><i class="sw"></i>${ENGINES[id].legend}</span>`).join("")}</div><p class="hint">${m.how} Every colour is measured from zero to where it ends. ${state.scale === "shared" ? "All models share one scale." : `Each bar is scaled to that model’s ${m.own}.`}</p></div><span>${m.best}</span><span>${m.than}</span></div><div class="rows">${rows.map(rowHtml).join("")}</div>`;
    for (const b of controls) b.setAttribute("aria-pressed", String(state[b.parentElement.dataset.set] === b.dataset.v));
    place();
    rest();
  };

  for (const b of controls) b.addEventListener("click", () => { state[b.parentElement.dataset.set] = b.dataset.v; render(); play(); });
  new MutationObserver(() => { if (!moving()) rest(); }).observe(root, { attributes: true, attributeFilter: ["data-motion"] });
  calm.addEventListener("change", () => { if (calm.matches) rest(); });
  new ResizeObserver(place).observe(chart);

  render();
  if (moving() && chart.getBoundingClientRect().top > innerHeight * 0.6) {
    waiting = true;
    paint(() => 0);
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); if (waiting) play(); } }, { rootMargin: "0px 0px -30% 0px" });
    io.observe(chart);
  }
  document.fonts.ready.then(place);
})();
