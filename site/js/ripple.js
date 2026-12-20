// A ripple that passes through the hexagons behind the opening section. It is drawn on the same grid as
// assets/backdrop/plate-web-*.svg, which stays underneath and is all you see without this file.
(() => {
  const top = document.querySelector(".top");
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!top || !ctx) return;
  canvas.className = "ripple";
  canvas.setAttribute("aria-hidden", "true");

  // The backdrop's own numbers: a 1600 x 1050 picture, tiles 107.387 apart, rows 93 apart, odd rows shifted by half.
  const W = 1600, H = 1050, STEP = 107.387, ROW = 93;
  const SHAPE = [[0, -62], [53.69, -31], [53.69, 31], [0, 62], [-53.69, 31], [-53.69, -31]];
  // Same direction as the backdrop's fade, but never below a quarter, so the wave can be followed across the page.
  const fade = (x, y) => {
    const t = (x * 1600 + (y - 651) * -252) / (1600 * 1600 + 252 * 252);
    return .25 + .75 * Math.min(1, Math.max(0, (t - .2) / .6));
  };
  const tiles = [];
  for (let r = 0; r <= 12; r++) for (let c = 0; c <= 15; c++) {
    const x = c * STEP + (r % 2 ? STEP / 2 : 0), y = r * ROW;
    tiles.push({ x, y, k: fade(x, y) });
  }

  const STARTS = [[.77, .35], [.97, .88], [.64, .09], [.9, .55]]; // where each wave begins, in turn, as a share of what is visible
  const EVERY = 4600, WIDTH = 150;
  const CALM = 1, END = 2.2; // seconds: a ripple starts to die down, then is completely still until the next drop
  // Like a drop landing in water: the ring bursts outwards, then settles to a steady pace.
  const spread = (s) => 380 * s + 190 * (1 - Math.exp(-s / .45));
  const LOOK = {
    dark: { up: "255,255,255", down: "0,0,0", rim: "244,212,56", fill: .075, dip: .3, edge: .3, line: .42 },
    light: { up: "255,255,255", down: "94,90,72", rim: "138,114,0", fill: .75, dip: .13, edge: .9, line: .34 },
  };

  let frame = 0, last = 0, clock = 0, visible = false, w = 0, h = 0, scale = 1, dx = 0, dy = 0, ratio = 1;
  const size = () => {
    w = top.clientWidth;
    h = top.clientHeight;
    ratio = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    scale = Math.max(w / W, h / H); // background-size: cover, centred
    dx = (w - W * scale) / 2;
    dy = (h - H * scale) / 2;
  };
  const path = (t, from, to, inset) => {
    ctx.beginPath();
    for (let i = from; i <= to; i++) {
      const [x, y] = SHAPE[i % 6];
      ctx[i === from ? "moveTo" : "lineTo"](t.x + x * inset, t.y + y * inset);
    }
  };
  // A crest with a weaker ring following it, fading with distance from where the drop landed.
  const height = (t, drop) => {
    const off = (Math.hypot(t.x - drop.x, t.y - drop.y) - drop.front) / WIDTH;
    if (off > 1.5 || off < -4) return 0;
    const envelope = off > 0 ? Math.exp(-off * off * 2) : Math.exp(off / 1.3);
    return Math.cos(off * 2.9) * envelope * drop.power;
  };
  const draw = () => {
    const look = LOOK[document.documentElement.dataset.theme === "light" ? "light" : "dark"];
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const age = clock % EVERY / 1000;
    if (age >= END) return;
    const [u, v] = STARTS[Math.floor(clock / EVERY) % STARTS.length];
    const front = spread(age), left = Math.min(1, (END - age) / (END - CALM));
    const drop = {
      x: (u * w - dx) / scale, y: (v * h - dy) / scale, front,
      power: Math.min(1, front / 80) / (1 + front / 1500) * left * left * (3 - 2 * left),
    };
    ctx.setTransform(scale * ratio, 0, 0, scale * ratio, dx * ratio, dy * ratio);
    for (const t of tiles) {
      const a = height(t, drop) * t.k;
      if (Math.abs(a) < .012) continue;
      path(t, 0, 6, 1);
      ctx.fillStyle = a > 0 ? `rgba(${look.up},${a * look.fill})` : `rgba(${look.down},${-a * look.dip})`;
      ctx.fill();
      if (a < .05) continue;
      path(t, 4, 7, .95); // the raised tile catches light on its upper edges
      ctx.lineWidth = 2;
      ctx.strokeStyle = `rgba(${look.up},${a * a * look.edge})`;
      ctx.stroke();
      path(t, 0, 6, .985);
      ctx.closePath();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = `rgba(${look.rim},${a * a * look.line})`;
      ctx.stroke();
    }
  };
  const tick = (now) => {
    // After a pause, carry on from where it stopped. The first frame can be stamped slightly before `last`.
    clock += Math.max(0, Math.min(50, now - last));
    last = now;
    draw();
    frame = requestAnimationFrame(tick);
  };
  const update = () => {
    cancelAnimationFrame(frame);
    frame = 0;
    if (still.matches) { canvas.remove(); return; }
    if (!canvas.isConnected) { top.prepend(canvas); size(); }
    if (visible && !document.hidden) { last = performance.now(); frame = requestAnimationFrame(tick); }
  };
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; update(); }).observe(top);
  new ResizeObserver(() => { if (canvas.isConnected) { size(); draw(); } }).observe(top);
  document.addEventListener("visibilitychange", update);
  still.addEventListener("change", update);
})();
