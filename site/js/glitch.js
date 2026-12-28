(() => {
  const root = document.documentElement;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const FRAME = 1000 / 24;
  const on = () => root.dataset.motion === "on" && !reduce.matches;
  const listeners = [];
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

  const rng = (seed) => () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const rand = rng(Date.now() & 0xffff);

  const runner = (tick) => {
    let raf = 0, last = 0;
    const loop = (now) => {
      raf = requestAnimationFrame(loop);
      const dt = clamp(now - last, 0, 50);
      last = now;
      tick(dt);
    };
    return {
      set(go) {
        go = go && on() && !document.hidden;
        if (go && !raf) { last = performance.now(); raf = requestAnimationFrame(loop); }
        if (!go && raf) { cancelAnimationFrame(raf); raf = 0; }
      },
    };
  };
  const watch = (el, cb, rootMargin = "0px") => new IntersectionObserver(([e]) => cb(e.isIntersecting), { rootMargin }).observe(el);

  const NOISE = "▓▒░█#%/";
  const scramble = (text, p) => {
    const done = Math.floor(clamp(p, 0, 1) * text.length);
    let out = text.slice(0, done);
    for (let i = done; i < text.length; i++) out += /\d/.test(text[i]) ? NOISE[Math.floor(rand() * NOISE.length)] : text[i];
    return out;
  };

  const colors = {};
  const readColors = () => {
    const cs = getComputedStyle(root);
    for (const k of ["bg", "line", "text", "text-muted", "signal", "signal-text", "bar-2", "bar-3", "surface", "ch-a", "ch-b"]) colors[k] = cs.getPropertyValue("--" + k).trim();
  };
  readColors();
  let decoding = root.classList.contains("decode") && on() && !document.hidden;

  const decoder = () => {
    if (!root.classList.contains("decode")) { decoding = false; return; }
    if (!on() || document.hidden) { decoding = false; root.classList.remove("decode"); return; }
    const canvas = document.createElement("canvas");
    canvas.className = "decoder";
    canvas.setAttribute("aria-hidden", "true");
    document.body.append(canvas);
    const ctx = canvas.getContext("2d");
    const GLYPHS = "▓▒░█#%/<>=+:01";
    const HOLD = 1000;
    const TOTAL = HOLD + 930;
    let W = 0, H = 0, cell = 14, cols = 0, rows = 0, x0 = 0, y0 = 0, cells = [];
    const layout = () => {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      W = canvas.clientWidth; H = canvas.clientHeight;
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      cell = clamp(Math.round(Math.min(W, H) / 38), 11, 18);
      cols = Math.floor((W - 12) / cell); rows = Math.ceil(H / cell);
      x0 = (W - cols * cell) / 2; y0 = 0;
      cells = Array.from({ length: cols * rows }, (_, i) => {
        const r = Math.floor(i / cols), c = i % cols;
        const sweep = r / rows * 0.7 + Math.abs(c / cols - 0.5) * 0.18;
        return { at: HOLD + sweep * 640 + rand() * 230, g: Math.floor(rand() * GLYPHS.length), lit: rand() < 0.05 };
      });
      ctx.font = `500 ${Math.round(cell * 0.82)}px ${getComputedStyle(root).getPropertyValue("--font-mono") || "monospace"}`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
    };
    layout();
    let t = 0, acc = FRAME, shift = new Float32Array(0);
    const draw = () => {
      if (shift.length !== rows) shift = new Float32Array(rows);
      shift.fill(0);
      if (t > 120 && t < HOLD + 680 && rand() < (t < HOLD ? 0.3 : 0.45)) {
        const band = Math.floor(rand() * rows), len = 1 + Math.floor(rand() * 4), dx = (rand() < 0.5 ? -1 : 1) * cell * (1 + Math.floor(rand() * 3));
        for (let r = band; r < Math.min(rows, band + len); r++) shift[r] = dx;
      }
      ctx.clearRect(0, 0, W, H);
      for (let r = 0; r < rows; r++) {
        const y = y0 + r * cell, dx = shift[r];
        let runStart = -1;
        for (let c = 0; c <= cols; c++) {
          const k = c < cols ? cells[r * cols + c] : null;
          const covered = k && t < k.at;
          if (covered && runStart < 0) runStart = c;
          if (!covered && runStart >= 0) {
            const left = runStart === 0 ? 0 : x0 + runStart * cell + dx, right = c === cols ? W : x0 + c * cell + dx;
            ctx.fillStyle = colors.bg; ctx.fillRect(left, y, right - left, cell);
            runStart = -1;
          }
        }
        for (let c = 0; c < cols; c++) {
          const k = cells[r * cols + c], left = t - k.at;
          if (left >= 0 && left > 70) continue;
          const x = x0 + c * cell + cell / 2 + dx, cy = y + cell / 2;
          if (rand() < 0.3) k.g = Math.floor(rand() * GLYPHS.length);
          if (t < HOLD && rand() < 0.004) k.lit = !k.lit;
          const ch = GLYPHS[k.g];
          if (left >= 0) {
            ctx.fillStyle = colors["ch-a"]; ctx.fillText(ch, x - 1.5, cy);
            ctx.fillStyle = colors["ch-b"]; ctx.fillText(ch, x + 1.5, cy);
            ctx.fillStyle = colors["signal-text"]; ctx.fillText(ch, x, cy);
          } else if (k.at - t < 110) {
            ctx.fillStyle = colors["signal-text"]; ctx.fillText(ch, x, cy);
          } else {
            ctx.fillStyle = k.lit ? colors["text-muted"] : colors.line;
            ctx.fillText(ch, x, cy);
          }
        }
      }
    };
    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      r.set(false);
      canvas.remove();
      root.classList.remove("decode");
      removeEventListener("resize", layout);
      decoding = false;
      for (const f of listeners) f();
    };
    const r = runner((dt) => {
      t += dt; acc += dt;
      if (t >= TOTAL) { finish(); return; }
      if (acc < FRAME) return;
      acc = 0;
      draw();
    });
    draw();
    root.classList.remove("decode");
    addEventListener("resize", layout);
    r.set(true);
    setTimeout(finish, TOTAL + 1500);
    listeners.push(() => { if (!on()) finish(); });
    document.addEventListener("visibilitychange", () => { if (document.hidden) finish(); });
  };

  const button = document.querySelector(".motion");
  const syncButton = () => {
    const m = on();
    button.setAttribute("aria-pressed", String(m));
    button.disabled = reduce.matches;
    const label = reduce.matches ? "Motion is off: your system asks for reduced motion" : m ? "Turn motion off" : "Turn motion on";
    button.setAttribute("aria-label", label);
    button.title = label;
  };
  const changed = () => { syncButton(); for (const f of listeners) f(); };
  button.addEventListener("click", () => {
    root.dataset.motion = on() ? "off" : "on";
    try { localStorage.setItem("aegon-motion", root.dataset.motion); } catch (e) { void e; }
    changed();
  });
  reduce.addEventListener("change", () => {
    let saved = null;
    try { saved = localStorage.getItem("aegon-motion"); } catch { saved = null; }
    root.dataset.motion = reduce.matches || saved === "off" ? "off" : "on";
    changed();
  });
  document.addEventListener("visibilitychange", () => { for (const f of listeners) f(); });
  new MutationObserver(() => { readColors(); for (const f of listeners) f(true); }).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
  syncButton();

  const top = document.querySelector(".top");
  const mark = document.querySelector(".gmark");
  const numbers = [...document.querySelectorAll(".stats .sc")].map((el) => ({ el, text: el.textContent }));
  if (top && mark) {
    const SLICES = 14;
    let built = null;
    const build = () => {
      if (built) return built;
      const svg = () => '<svg viewBox="0 0 100 100"><use href="#mark-b"/></svg>';
      const make = (cls) => { const d = document.createElement("div"); d.className = cls; d.innerHTML = svg(); mark.append(d); return d; };
      const a = make("ch a"), b = make("ch b");
      const slices = [];
      for (let i = 0; i < SLICES; i++) {
        const s = make("sl");
        s.style.clipPath = `inset(${(i / SLICES) * 100}% -40% ${((SLICES - i - 1) / SLICES) * 100}% -40%)`;
        slices.push(s);
      }
      built = { a, b, slices };
      return built;
    };
    const show = (frame) => {
      const g = build();
      const w = mark.clientWidth;
      mark.classList.add("glitching");
      g.slices.forEach((s, i) => {
        const o = frame.off[i] || 0;
        s.style.display = "";
        s.style.visibility = frame.hide && frame.hide[i] ? "hidden" : "";
        s.style.transform = `translateX(${(o * w).toFixed(1)}px)`;
      });
      g.a.style.display = g.b.style.display = frame.split ? "" : "none";
      g.a.style.transform = `translateX(${(-frame.split * w).toFixed(1)}px)`;
      g.b.style.transform = `translateX(${(frame.split * w).toFixed(1)}px)`;
    };
    const clean = () => {
      mark.classList.remove("glitching");
      if (!built) return;
      for (const el of [built.a, built.b, ...built.slices]) el.style.display = "none";
    };
    const bootFrames = [];
    const BOOT = 14;
    for (let f = 0; f < BOOT; f++) {
      const amp = 0.4 * (1 - f / BOOT) ** 1.4;
      const off = [], hide = [];
      for (let i = 0; i < SLICES; i++) {
        const settled = rand() < f / BOOT;
        off.push(settled ? 0 : (rand() < 0.5 ? -1 : 1) * amp * (0.3 + rand()));
        hide.push(f < 3 && rand() < 0.6 - f * 0.2);
      }
      bootFrames.push({ off, hide, split: f < BOOT - 1 ? 0.012 + 0.02 * (1 - f / BOOT) : 0 });
    }
    const EYE = [0, 0, 0, 1, 1, 0, 1];
    const tearFrames = () => {
      const frames = [];
      const n = 2 + Math.floor(rand() * 3);
      const rows = new Set();
      while (rows.size < 2 + Math.floor(rand() * 3)) rows.add(Math.floor(rand() * SLICES));
      for (let f = 0; f < n; f++) {
        const off = [];
        for (let i = 0; i < SLICES; i++) off.push(rows.has(i) || rows.has(i - 1) ? (rand() < 0.5 ? -1 : 1) * (0.04 + rand() * 0.09) : 0);
        frames.push({ off, split: 0.008 + rand() * 0.012 });
      }
      return frames;
    };
    let t = 0, booted = !on(), nextTear = 3500 + rand() * 2500, tear = null, tearAt = 0, lastFrame = -1, visible = false;
    if (!booted) { mark.classList.add("dark"); for (const n of numbers) n.el.textContent = scramble(n.text, 0); }
    const settleNumbers = () => { for (const n of numbers) n.el.textContent = n.text; };
    const finishBoot = () => { booted = true; clean(); mark.classList.remove("dark"); settleNumbers(); };
    const r = runner((dt) => {
      t += dt;
      const f = Math.floor(t / FRAME);
      if (f === lastFrame) return;
      lastFrame = f;
      if (!booted) {
        if (f < BOOT) show(bootFrames[f]);
        else if (f === BOOT) clean();
        const e = f - BOOT - 2;
        if (e >= 0 && e < EYE.length) mark.classList.toggle("dark", !EYE[e]);
        const p = (t - 250) / 900;
        for (const n of numbers) n.el.textContent = p < 0 ? scramble(n.text, 0) : scramble(n.text, p);
        if (e >= EYE.length && p >= 1) finishBoot();
        return;
      }
      if (!tear && t >= nextTear) { tear = tearFrames(); tearAt = f; }
      if (tear) {
        const i = f - tearAt;
        if (i < tear.length) show(tear[i]);
        else { clean(); tear = null; nextTear = t + 3000 + rand() * 3000; }
      }
    });
    const update = () => {
      if (!on()) { if (!booted) finishBoot(); if (tear) { tear = null; clean(); } }
      top.classList.toggle("vis", visible && !document.hidden);
      r.set(visible && !decoding);
    };
    watch(top, (v) => { visible = v; update(); });
    listeners.push(update);
  }

  const sections = [...document.querySelectorAll("main > section")];
  const seen = new WeakSet();
  for (const s of sections) {
    if (s.getBoundingClientRect().top < innerHeight) seen.add(s);
    watch(s, (v) => {
      if (!v || seen.has(s)) return;
      seen.add(s);
      if (!on()) return;
      const band = document.createElement("div");
      band.className = "band";
      band.setAttribute("aria-hidden", "true");
      const h = Math.min(s.clientHeight, 520);
      const place = () => { band.style.top = `${Math.floor(rand() * h * 0.8 + 20)}px`; band.style.height = `${8 + Math.floor(rand() * 18)}px`; };
      place();
      s.append(band);
      s.classList.add("cut");
      setTimeout(place, FRAME);
      setTimeout(() => { band.remove(); s.classList.remove("cut"); }, FRAME * 2 + 20);
    }, "0px 0px -35% 0px");
  }


  const flickers = [...document.querySelectorAll("h1, main h2, .five .ic, .five h3, .fam .emb, .fam h3")];
  if (flickers.length) {
    const inView = new Set();
    const io = new IntersectionObserver((es) => { for (const e of es) e.isIntersecting ? inView.add(e.target) : inView.delete(e.target); });
    for (const el of flickers) io.observe(el);
    const hit = (el) => {
      if (!on() || el.classList.contains("gl")) return;
      el.classList.add("gl");
      setTimeout(() => el.classList.remove("gl"), 190);
    };
    let timer = 0;
    const next = () => {
      clearTimeout(timer);
      if (!on() || document.hidden) return;
      timer = setTimeout(() => {
        const pool = [...inView];
        if (pool.length) {
          hit(pool[Math.floor(rand() * pool.length)]);
          if (pool.length > 3 && rand() < 0.35) hit(pool[Math.floor(rand() * pool.length)]);
        }
        next();
      }, 1400 + rand() * 2200);
    };
    for (const el of document.querySelectorAll("main h2, .five li, .fam")) {
      el.addEventListener("pointerenter", () => { hit(el.matches("li") ? el.querySelector(".ic") : el.matches(".fam") ? el.querySelector(".emb") : el); });
    }
    listeners.push(next);
    next();
  }

  const speeds = document.querySelector(".speeds");
  if (speeds) {
    const bars = [...speeds.querySelectorAll(".v i")];
    const rows = [...speeds.querySelectorAll(".row")];
    const stagger = () => {
      const m = speeds.dataset.mode;
      rows.forEach((row) => {
        const k = Number(getComputedStyle(row).getPropertyValue(`--o-${m}`)) || 0;
        row.querySelectorAll(`[data-m="${m}"] i`).forEach((b, j) => b.style.setProperty("--k", k + j * 0.3));
      });
    };
    stagger();
    const vals = [...speeds.querySelectorAll(".row .v b")].map((b) => {
      const node = b.firstChild;
      const span = document.createElement("span");
      span.className = "sc";
      span.textContent = node.textContent;
      b.replaceChild(span, node);
      return { el: span, text: span.textContent };
    });
    let pending = on() && speeds.getBoundingClientRect().top > innerHeight * 0.6;
    if (pending) speeds.classList.add("armed");
    let st = 0;
    const r = runner((dt) => {
      st += dt;
      const p = (st - 80) / 700;
      for (const v of vals) v.el.textContent = scramble(v.text, p);
      if (p >= 1) r.set(false);
    });
    let start = 0;
    const go = () => {
      pending = false;
      speeds.classList.remove("armed");
      if (!on()) return;
      speeds.classList.remove("fill");
      void speeds.offsetWidth;
      speeds.classList.add("fill");
      st = 0;
      r.set(true);
      clearTimeout(start);
      start = setTimeout(() => speeds.classList.remove("fill"), 600 + (rows.length + 1) * 45 + 100);
    };
    watch(speeds, (v) => { if (v && pending) go(); }, "0px 0px -40% 0px");
    listeners.push(() => {
      if (!on()) {
        pending = false;
        clearTimeout(start);
        speeds.classList.remove("armed", "fill");
        r.set(false);
        for (const v of vals) v.el.textContent = v.text;
      }
    });
    const seg = document.querySelector(".seg.mode");
    if (seg) {
      const buttons = [...seg.querySelectorAll("button")];
      for (const btn of buttons) btn.addEventListener("click", () => {
        if (speeds.dataset.mode === btn.dataset.mode) return;
        speeds.dataset.mode = btn.dataset.mode;
        for (const o of buttons) o.setAttribute("aria-pressed", String(o === btn));
        stagger();
        if (on()) go();
      });
    }
  }

  const rig = document.querySelector(".rig");
  if (!rig) return;
  const buttons = [...rig.querySelectorAll("[data-step]")];
  const panes = [...rig.querySelectorAll("[data-pane]")];
  const out = (pane, k) => pane.querySelector(`[data-o="${k}"]`);
  const fit = (canvas) => {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  };

  const prefill = (() => {
    const pane = panes[0], canvas = pane.querySelector("canvas");
    const N = 727, CHUNK = 128, RATE = 1270, LEAD = 500;
    const RUN = (N / RATE) * 1000;
    const CHUNKS = Math.ceil(N / CHUNK);
    const r = rng(7);
    const widths = Array.from({ length: N }, () => 0.45 + r() * 0.55);
    const tOut = out(pane, "t"), cOut = out(pane, "c");
    let layout = null;
    const draw = (t) => {
      const { ctx, w, h } = fit(canvas);
      if (!layout || layout.w !== w || layout.h !== h) {
        let s = Math.sqrt((w * h) / N);
        let cols, rows;
        do { cols = Math.floor(w / s); rows = Math.ceil(N / cols); if (rows * s > h) s *= 0.97; } while (rows * s > h);
        layout = { w, h, s, cols };
      }
      const { s, cols } = layout;
      const ms = clamp(t - LEAD, 0, RUN);
      const done = (ms / 1000) * RATE;
      const k = Math.min(CHUNKS - 1, Math.floor(done / CHUNK));
      const finished = ms >= RUN;
      const c0 = k * CHUNK, c1 = Math.min(N, c0 + CHUNK);
      const head = finished ? N : c0 + Math.floor(((done - c0) / (c1 - c0)) * (c1 - c0));
      for (let i = 0; i < N; i++) {
        const x = (i % cols) * s, y = Math.floor(i / cols) * s;
        const cw = Math.max(1, (s - 2) * widths[i]), ch = Math.max(1, s * 0.5);
        let col;
        if (finished || i < c0) col = colors["text-muted"];
        else if (i < c1 && t >= LEAD) col = i < head ? colors.text : i === head ? colors.signal : null;
        else col = colors.line;
        if (col) { ctx.fillStyle = col; ctx.fillRect(x, y + (s - ch) / 2, cw, ch); }
        else { ctx.strokeStyle = colors["signal-text"]; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + (s - ch) / 2 + 0.5, cw - 1, ch - 1); }
      }
      if (!finished && t >= LEAD) {
        const row = Math.floor(head / cols);
        ctx.fillStyle = colors.signal;
        ctx.fillRect(0, row * s + s - 1, w, 1);
      }
      tOut.textContent = `${(ms / 1000).toFixed(2)} s`;
      cOut.textContent = `${t < LEAD ? 0 : finished ? CHUNKS : k + 1}/${CHUNKS}`;
    };
    return { dur: LEAD + RUN + 2600, period: LEAD + RUN + 2000, draw, final: () => draw(LEAD + RUN + 1) };
  })();


  const tokenize = (text) => {
    const parts = text.match(/\s*[A-Za-z’-]+|\s*[^\sA-Za-z]/g);
    const out2 = [];
    for (const p of parts) {
      const word = p.trim();
      if (word.length > 7) { const cut = p.length - Math.ceil(word.length / 2); out2.push(p.slice(0, cut), p.slice(cut)); }
      else out2.push(p);
    }
    return out2;
  };

  const decode = (() => {
    const pane = panes[1];
    const ANSWER = "An NPU is a processor built for the maths inside neural networks. It does many small multiply-adds at once and uses little power while it works. That is why a phone can run a language model on its own, without sending what you type to a server.";
    const POOL = [" the", " a", " fast", " chip", " and", " to", " it", " more", " very", " model", " on", " so"];
    const tokens = tokenize(ANSWER);
    const RATE = 41.0, LEAD = 450, HOLD = 2600, AGE_LOCK = 170, AGE_OK = 420, AGE_CHK = 110;
    const r = rng(23);
    const rounds = [];
    let at = LEAD;
    for (let i = 0; i < tokens.length;) {
      const k = r() < 0.2 ? 2 : 3;
      const roll = r();
      const a = Math.min(roll < 0.18 ? 0 : roll < 0.4 ? 1 : roll < 0.65 ? 2 : k, tokens.length - i);
      const commit = Math.min(a + 1, tokens.length - i);
      const guesses = tokens.slice(i, i + a);
      for (let j = a; j < k && i + j < tokens.length; j++) {
        let w;
        do w = POOL[Math.floor(r() * POOL.length)]; while (j === a && w.trim() === tokens[i + a].trim());
        guesses.push(/^\s/.test(tokens[i + j]) ? w : w.trim());
      }
      const end = at + (commit / RATE) * 1000;
      rounds.push({ start: at, end, i, a, commit, guesses });
      at = end;
      i += commit;
    }
    const END = at;
    out(pane, "full").textContent = ANSWER;
    const ty = pane.querySelector(".ty"), ans = pane.querySelector(".ans"), nOut = out(pane, "n");
    const span = (text, c) => { const s = document.createElement("span"); s.className = `t ${c}`; s.textContent = text; return s; };
    const cursor = () => { const c = document.createElement("i"); c.className = "cur"; return c; };
    const check = () => {
      const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      s.setAttribute("viewBox", "0 0 24 24");
      s.setAttribute("class", "chk");
      s.innerHTML = '<path d="M4.5 12.5 L9.5 17.5 L19.5 6.5" fill="none" stroke="currentColor" stroke-width="2.5"/>';
      return s;
    };
    const ghosts = new Set();
    const clearGhosts = () => { for (const g of ghosts) g.remove(); ghosts.clear(); };
    const smear = (els) => {
      if (!on()) return;
      const box = ans.getBoundingClientRect();
      for (const el of els) {
        const rc = el.getBoundingClientRect();
        if (!rc.width) continue;
        const g = span("", "no smear ghost");
        g.dataset.t = el.textContent;
        g.setAttribute("aria-hidden", "true");
        g.style.left = `${(rc.left - box.left).toFixed(1)}px`;
        g.style.top = `${(rc.top - box.top).toFixed(1)}px`;
        ans.append(g);
        ghosts.add(g);
        setTimeout(() => { g.remove(); ghosts.delete(g); }, 340);
      }
    };
    let sig = "", judged = -1, pending = [];
    const render = (t) => {
      let cur = 0;
      while (cur < rounds.length && rounds[cur].end <= t) cur++;
      const live = t >= LEAD && cur < rounds.length ? rounds[cur] : null;
      const done = cur > 0 ? rounds[cur - 1].i + rounds[cur - 1].commit : 0;
      const recent = [];
      for (let k = cur - 1; k >= 0; k--) {
        const age = t - rounds[k].end;
        if (age >= AGE_OK) break;
        recent.unshift({ round: rounds[k], age });
      }
      const plainTo = recent.length ? recent[0].round.i : done;
      const key = `${cur}|${recent.map((x) => (x.age < AGE_CHK ? 2 : x.age < AGE_LOCK ? 1 : 0)).join("")}`;
      if (key === sig) return;
      sig = key;
      ty.textContent = "";
      if (plainTo) ty.append(span(tokens.slice(0, plainTo).join(""), ""));
      for (const { round, age } of recent) {
        const kept = tokens.slice(round.i, round.i + round.a).join("");
        if (kept) ty.append(span(kept, age < AGE_LOCK ? "ok lock" : "ok"));
        if (age < AGE_CHK && round.a) ty.append(check());
        const own = tokens.slice(round.i + round.a, round.i + round.commit).join("");
        if (own) ty.append(span(own, ""));
      }
      ty.append(cursor());
      pending = [];
      if (live) for (const [j, g] of live.guesses.entries()) { const s = span(g, "g"); if (j >= live.a) pending.push(s); ty.append(s); }
      nOut.textContent = String(done);
    };
    const draw = (t) => {
      let cur = 0;
      while (cur < rounds.length && rounds[cur].end <= t) cur++;
      if (cur < judged) { judged = -1; clearGhosts(); }
      if (cur > judged && judged >= 0 && cur - judged <= 2) smear(pending);
      judged = cur;
      render(t);
    };
    const pick = rounds.findIndex((x, k) => k > rounds.length * 0.72 && x.a > 0 && x.a < x.guesses.length);
    const finalFrame = () => {
      clearGhosts();
      sig = "";
      judged = -1;
      const round = rounds[pick];
      ty.textContent = "";
      ty.append(span(tokens.slice(0, round.i).join(""), ""));
      ty.append(span(tokens.slice(round.i, round.i + round.a).join(""), "ok lock"));
      ty.append(check());
      ty.append(cursor());
      for (const g of round.guesses.slice(round.a)) ty.append(span(g, "no"));
      nOut.textContent = String(round.i + round.a);
    };
    return { dur: END + HOLD, period: END + HOLD, draw, final: finalFrame, reset: () => { sig = ""; judged = -1; clearGhosts(); } };
  })();

  const steps = [prefill, decode];
  let cur = 0, st = 0, auto = true, rigVisible = false;
  const prog = rig.querySelector(".prog");
  const go = (i) => {
    cur = i;
    st = 0;
    buttons.forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
    panes.forEach((p, k) => { p.hidden = k !== i; });
    if (steps[i].reset) steps[i].reset();
    if (on()) steps[i].draw(0); else steps[i].final();
  };
  const rr = runner((dt) => {
    st += dt;
    const s = steps[cur];
    if (auto && st >= s.dur) { go((cur + 1) % steps.length); return; }
    s.draw(auto ? st : st % s.period);
    prog.style.setProperty("--p", auto ? (Math.floor((st / s.dur) * 40) / 40).toFixed(3) : 0);
  });
  buttons.forEach((b, i) => b.addEventListener("click", () => {
    auto = false;
    rig.classList.add("manual");
    go(i);
  }));
  const updateRig = (themeOnly) => {
    rig.classList.toggle("run", on());
    if (!on() || themeOnly === true) {
      const s = steps[cur];
      if (on()) { if (s.reset) s.reset(); s.draw(auto ? st : st % s.period); } else s.final();
    }
    rr.set(rigVisible);
  };
  new ResizeObserver(() => updateRig(true)).observe(rig.querySelector(".stage"));
  watch(rig, (v) => { rigVisible = v; updateRig(); }, "-40% 0px -40% 0px");
  listeners.push(updateRig);
  go(0);

  const PROCS = [
    { name: "HEXAGON", prefill: 1270, pre: "1,270", decode: 41.0, mem: "1.39" },
    { name: "VULKAN", prefill: 658.3, pre: "658.3", decode: 37.8, mem: "2.48" },
  ];
  const PROMPT = 512, OUTPUT = 128;
  for (const p of PROCS) p.wait = (PROMPT / p.prefill) * 1000;
  const lines = PROCS.map((p, k) => {
    const r = rng(101 + k);
    const STEP = 4, knots = [];
    let v = 0;
    for (let i = 0; i <= OUTPUT / STEP; i++) {
      v = v * 0.6 + (r() - 0.5) * 0.45;
      knots.push(1 + v + (r() < 0.08 ? 0.5 + r() * 0.4 : 0));
    }
    const raw = Array.from({ length: OUTPUT + 1 }, (_, i) => {
      const a = Math.floor(i / STEP), f = (i % STEP) / STEP;
      return knots[a] + ((knots[a + 1] ?? knots[a]) - knots[a]) * f;
    });
    const mean = raw.reduce((a, b) => a + b, 0) / raw.length;
    return raw.map((x) => clamp((x / mean) * p.decode, 4, 98));
  });
  const lineColor = (k) => (k === 1 ? colors["bar-2"] : root.dataset.theme === "light" ? colors["ch-a"] : colors.signal);
  const drawChart = (canvas, upto) => {
    const { ctx, w, h } = fit(canvas);
    const L = 26, B = 14, T = 4, R = 4;
    const ph = h - B - T, pw = w - L - R;
    ctx.font = `11px ${getComputedStyle(canvas).fontFamily.includes("JetBrains") ? "JetBrains Mono" : "monospace"}`;
    ctx.fillStyle = colors["text-muted"];
    ctx.textBaseline = "middle";
    for (const y of [0, 50, 100]) {
      const py = T + ph - (y / 100) * ph;
      ctx.fillText(String(y), 0, py);
      ctx.fillStyle = colors.line;
      ctx.fillRect(L, Math.round(py), pw, 1);
      ctx.fillStyle = colors["text-muted"];
    }
    ctx.textBaseline = "alphabetic";
    for (const x of [0, 32, 64, 96, 128]) {
      const tx = L + (x / OUTPUT) * pw;
      const label = String(x);
      const lw = ctx.measureText(label).width;
      ctx.fillText(label, clamp(tx - lw / 2, L - 2, w - lw), h - 1);
    }
    upto.forEach((n, k) => {
      if (n < 2) return;
      ctx.strokeStyle = lineColor(k);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = L + (i / OUTPUT) * pw, y = T + ph - (lines[k][i] / 100) * ph;
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      }
      ctx.stroke();
      if (n <= OUTPUT) {
        const i = n - 1;
        ctx.fillStyle = lineColor(k);
        ctx.beginPath();
        ctx.arc(L + (i / OUTPUT) * pw, T + ph - (lines[k][i] / 100) * ph, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  };
  const drawSpark = (canvas, k, n) => {
    const { ctx, w, h } = fit(canvas);
    if (k < 0 || n < 2) return;
    const y = (v) => h - 2 - (v / 100) * (h - 4);
    ctx.strokeStyle = colors["text-muted"];
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(y(PROCS[k].decode)) + 0.5);
    ctx.lineTo(w, Math.round(y(PROCS[k].decode)) + 0.5);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = lineColor(k);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < n; i++) { const x = (i / OUTPUT) * w; if (i) ctx.lineTo(x, y(lines[k][i])); else ctx.moveTo(x, y(lines[k][i])); }
    ctx.stroke();
  };

  const fitLine = (el) => {
    if (!el.dataset.full) el.dataset.full = el.textContent;
    const full = el.dataset.full;
    el.textContent = full;
    if (!el.clientWidth || el.scrollWidth <= el.clientWidth) return;
    let n = full.length;
    while (n > 1 && el.scrollWidth > el.clientWidth) el.textContent = full.slice(0, --n).trimEnd() + "…";
  };
  const fitAll = (el) => { for (const x of el.querySelectorAll(".tt b, .tt small, .comp .in")) fitLine(x); };

  const phone = (el, dur, draw) => {
    const o = (k) => el.querySelector(`[data-o="${k}"]`);
    const pin = el.querySelector(".pin");
    const tapEl = el.querySelector(".tap");
    const tap = (target, press = true) => {
      if (!tapEl) return;
      if (!target) { tapEl.classList.remove("on", "press"); return; }
      const a = pin.getBoundingClientRect(), b = target.getBoundingClientRect();
      const to = `translate(${(b.left - a.left + b.width / 2).toFixed(0)}px, ${(b.top - a.top + b.height / 2).toFixed(0)}px)`;
      if (!tapEl.classList.contains("on")) {
        tapEl.classList.add("jump");
        tapEl.style.transform = to;
        void tapEl.offsetWidth;
        tapEl.classList.remove("jump");
      } else if (tapEl.style.transform !== to) tapEl.style.transform = to;
      tapEl.classList.add("on");
      tapEl.classList.toggle("press", press);
    };
    const api = draw(o, tap);
    let t = 0, last = -1, visible = false;
    const show = (time) => { last = Math.floor(time / FRAME); api.draw(time); };
    const r = runner((dt) => {
      if (t + dt >= dur && el.onPhoneEnd) { t = dur - 1; show(t); el.onPhoneEnd(); return; }
      t = (t + dt) % dur;
      if (Math.floor(t / FRAME) !== last) show(t);
    });
    const update = (themeOnly) => {
      fitAll(el);
      if (!on()) { tap(null); api.draw(dur - 1, true); }
      else if (themeOnly === true) show(t);
      r.set(visible);
    };
    el.phoneDur = dur;
    el.phoneTime = () => t;
    el.phoneReset = () => { t = 0; last = -1; if (on()) show(0); };
    watch(el, (v) => { visible = v; update(); }, "-30% 0px -30% 0px");
    new ResizeObserver(() => update(true)).observe(el);
    listeners.push(update);
    fitAll(el);
    if (on()) show(0); else api.draw(dur - 1, true);
  };

  const at = (t, a, b) => t >= a && t < b;

  const setupEl = document.querySelector('[data-ph="setup"]');
  if (setupEl) phone(setupEl, 4500, (o, tap) => {
    const rows = [...setupEl.querySelectorAll(".mrow")], tiles = [...setupEl.querySelectorAll(".tile")];
    const note = o("note"), run = o("run");
    const SAME = note.textContent, NONE = "Choose at least one processor.";
    const TAPS = [[850, rows[0]], [1550, tiles[0]], [2250, tiles[1]], [3050, run]];
    const PRESS = 200, LINGER = 120, SHOW = 200, HIDE = 3600;
    return {
      draw(t) {
        const sel = t >= TAPS[0][0] + 100 ? 0 : 1;
        rows.forEach((r, i) => r.classList.toggle("sel", i === sel));
        const ticks = [t >= TAPS[1][0] + 100, t >= TAPS[2][0] + 100, false];
        tiles.forEach((x, i) => x.classList.toggle("on", ticks[i]));
        const any = ticks.some(Boolean);
        note.textContent = any ? SAME : NONE;
        run.classList.toggle("off", !any);
        run.classList.toggle("press", at(t, TAPS[3][0] + 100, TAPS[3][0] + 450));
        const next = t < SHOW + 150 ? [Infinity, run] : TAPS.find(([s]) => t < s + PRESS + LINGER) || TAPS[TAPS.length - 1];
        tap(at(t, SHOW, HIDE) ? next[1] : null, at(t, next[0], next[0] + PRESS));
      },
    };
  });

  const liveEl = document.querySelector('[data-ph="live"]');
  const READY = 200, COOL = 650, SKIP = 300, END_HOLD = 2000;
  const plan = [];
  {
    let s = 0;
    PROCS.forEach((p, k) => {
      const write = (OUTPUT / p.decode) * 1000;
      plan.push({ k, start: s, read: s + READY, write: s + READY + p.wait, done: s + READY + p.wait + write });
      s += READY + p.wait + write;
      if (k < PROCS.length - 1) { plan.push({ k: k + 1, cool: true, start: s, done: s + COOL }); s += COOL; }
    });
    plan.total = s + END_HOLD;
  }
  if (liveEl) phone(liveEl, plan.total, (o, tap) => {
    const rows = [...liveEl.querySelectorAll(".wr")];
    const pill = o("pill"), ratebox = o("ratebox"), clockBox = o("clock").closest(".big");
    const prefillMet = o("prefill").closest(".met");
    const SCALE = 1000;
    return {
      draw(t) {
        let ph = plan.find((x) => t < x.done) || plan[plan.length - 1];
        if (t >= plan[plan.length - 1].done) ph = plan[plan.length - 1];
        const p = PROCS[ph.k];
        const cooling = !!ph.cool;
        if (cooling) delete pill.dataset.p; else pill.dataset.p = String(ph.k);
        o("pname").textContent = p.name;
        o("cname").textContent = cooling ? `next: ${p.name}` : p.name;
        o("nums").hidden = cooling;
        o("coolbox").hidden = !cooling;
        o("skip").hidden = !cooling;
        o("spark").hidden = cooling;
        const ended = t >= ph.done;
        if (cooling) {
          o("cool").textContent = String(Math.floor((t - ph.start) / 1000));
          tap(at(t, ph.start + SKIP, ph.start + SKIP + 260) ? o("skip") : null);
        } else tap(null);
        const stage = cooling ? "cool" : t < ph.read ? "start" : t < ph.write ? "read" : "write";
        o("clock").textContent = stage === "start" ? "0.000" : ((Math.min(t, ph.write) - ph.read) / 1000).toFixed(3);
        o("clabel").textContent = stage === "start" ? "getting ready" : stage === "read" ? "prefill" : "to first token";
        clockBox.classList.toggle("hot", stage === "start" || stage === "read");
        ratebox.classList.toggle("hot", stage === "write");
        o("rate").textContent = stage === "write" ? p.decode.toFixed(2) : "—";
        o("prefill").textContent = stage === "write" ? p.pre : "—";
        prefillMet.classList.toggle("act", stage === "read");
        o("mem").textContent = stage === "write" ? p.mem : "—";
        const written = stage === "write" ? (ended ? OUTPUT + 1 : Math.floor(((t - ph.write) / 1000) * p.decode) + 1) : 0;
        if (!cooling) drawSpark(o("spark"), ph.k, written);
        const upto = PROCS.map((_, k) => (k < ph.k || (k === ph.k && cooling) ? (cooling && k === ph.k ? 0 : OUTPUT + 1) : k === ph.k ? written : 0));
        drawChart(o("chart"), upto);
        rows.forEach((row, k) => {
          let v = 0, txt = "—";
          const done = k < ph.k || (k === ph.k && !cooling && stage === "write");
          if (done) { v = PROCS[k].wait; txt = `${(PROCS[k].wait / 1000).toFixed(2)} s`; }
          else if (k === ph.k && !cooling && stage !== "start") { v = t - ph.read; txt = `${(v / 1000).toFixed(2)} s`; }
          else if (k === ph.k && !cooling) { txt = "0.00 s"; }
          row.querySelector(".tr i").style.setProperty("--v", (v / SCALE).toFixed(3));
          row.querySelector("b").textContent = txt;
        });
      },
    };
  });

  const resultsEl = document.querySelector('[data-ph="results"]');
  if (resultsEl) phone(resultsEl, 8200, (o) => {
    const rows = [...resultsEl.querySelectorAll(".wr")];
    const groups = [...resultsEl.querySelectorAll(".grp")].map((g) => {
      const bars = [...g.querySelectorAll(".gb")].map((b) => ({ i: b.querySelector("i"), b: b.querySelector("b"), text: b.querySelector("b").textContent }));
      const nums = bars.map((x) => parseFloat(x.text.replace(/,/g, "")));
      const max = Math.max(...nums.filter((n) => !Number.isNaN(n)), 0);
      bars.forEach((x, k) => { x.v = Number.isNaN(nums[k]) ? 0 : nums[k] / max; });
      return bars;
    });
    const START = 300, EACH = 750, DRAW = 600;
    return {
      draw(t) {
        const upto = PROCS.map((_, k) => Math.round(clamp((t - START - k * EACH) / DRAW, 0, 1) * (OUTPUT + 1)));
        drawChart(o("chart"), upto);
        PROCS.forEach((p, k) => {
          const q = clamp((t - START - k * EACH - 150) / 500, 0, 1);
          const stepped = Math.floor(q * 6) / 6;
          rows[k].querySelector(".tr i").style.setProperty("--v", ((p.wait / 1000) * stepped).toFixed(3));
          rows[k].querySelector("b").textContent = q > 0 ? `${(p.wait / 1000).toFixed(2)} s` : "";
          for (const g of groups) {
            const x = g[k];
            x.i.style.setProperty("--v", (x.v * stepped).toFixed(3));
            x.b.textContent = q <= 0 ? "" : x.v ? scramble(x.text, q) : x.text;
          }
        });
      },
    };
  });

  const chatEl = document.querySelector('[data-ph="chat"]');
  if (chatEl) {
    const ANSWER = "Sunlight holds every colour, and the air scatters short blue waves much more than long red ones. So wherever you look away from the sun, that scattered blue light is what reaches your eyes.";
    const RATE = PROCS[0].decode;
    const tokens = tokenize(ANSWER);
    const SEND = 1250, FIRST = 1800, STREAM = (tokens.length / RATE) * 1000, HOLD = 4500;
    phone(chatEl, FIRST + STREAM + HOLD, (o, tap) => {
      const title = o("title"), TITLE = title.dataset.full || title.textContent;
      const cells = [...chatEl.querySelectorAll(".think i")];
      const rateEls = [...o("pill").querySelectorAll(".dot, [data-o='prate']")];
      const ans = o("ans");
      let shown = -1, fitKey = "";
      return {
        draw(t) {
          const sent = t >= SEND;
          o("empty").hidden = sent;
          o("conv").hidden = !sent;

          tap(at(t, SEND - 300, SEND - 40) ? o("sug") : null);
          const thinking = sent && t < FIRST;
          o("think").hidden = !thinking;
          cells.forEach((c, i) => c.classList.toggle("on", Math.floor(t / 180) % 3 === i));
          const n = t < FIRST ? 0 : clamp(Math.floor(((t - FIRST) / 1000) * RATE) + 1, 0, tokens.length);
          const streaming = n > 0 && n < tokens.length;
          for (const e of rateEls) e.hidden = n === 0;
          const want = sent ? TITLE : "New chat", key = `${want}|${n === 0}`;
          if (fitKey !== key) { fitKey = key; title.dataset.full = want; fitLine(title); fitLine(title.parentElement.querySelector("small")); }
          o("pill").classList.toggle("live", streaming);
          if (n !== shown || streaming) {
            shown = n;
            ans.textContent = tokens.slice(0, n).join("");
            if (streaming) { const c = document.createElement("i"); c.className = "cur"; ans.append(c); }
          }
          o("stats").hidden = n < tokens.length;
          o("line").textContent = `${tokens.length} tok · ${RATE.toFixed(2)} tok/s · HEXAGON`;
        },
      };
    });
  }

  const bench = document.querySelector(".bench");
  if (bench) {
    const tabs = [...bench.querySelectorAll("[data-bstep]")];
    const bpanes = [...bench.querySelectorAll("[data-bpane]")];
    const slots = ["setup", "live", "results", "chat"].map((k) => bench.querySelector(`[data-ph="${k}"]`));
    const tabOf = [0, 0, 1, 2];
    const bprog = bench.querySelector(".prog");
    let slot = 0, bauto = true;
    const layout = () => {
      const tab = tabOf[slot];
      tabs.forEach((b, k) => b.setAttribute("aria-pressed", String(k === tab)));
      bpanes.forEach((p, k) => { p.hidden = k !== tab; });
      slots.forEach((el, k) => { el.hidden = on() && tabOf[k] === tab && k !== slot; });
    };
    const pick = (k) => {
      slot = k;
      layout();
      slots[k].phoneReset();
    };
    const tabDur = (tab) => slots.reduce((a, el, k) => a + (tabOf[k] === tab ? el.phoneDur : 0), 0);
    slots.forEach((el, k) => {
      el.onPhoneEnd = () => {
        const tab = tabOf[k];
        const nk = bauto ? (k + 1) % slots.length : tabOf[k + 1] === tab ? k + 1 : slots.findIndex((_, j) => tabOf[j] === tab);
        pick(nk);
      };
    });
    const bp = runner(() => {
      const tab = tabOf[slot];
      let done = slots[slot].phoneTime();
      for (let k = 0; k < slot; k++) if (tabOf[k] === tab) done += slots[k].phoneDur;
      bprog.style.setProperty("--p", bauto ? (Math.floor((done / tabDur(tab)) * 40) / 40).toFixed(3) : 0);
    });
    let benchVisible = false;
    watch(bench, (v) => { benchVisible = v; bp.set(v); }, "-30% 0px -30% 0px");
    tabs.forEach((b, i) => b.addEventListener("click", () => {
      bauto = false;
      bench.classList.add("manual");
      pick(tabOf.indexOf(i));
    }));
    listeners.push(() => { layout(); bp.set(benchVisible); });
    layout();
  }
  decoder();
})();
