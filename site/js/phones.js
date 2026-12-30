import { chartHtml } from "./phones-view.js";

const chart = document.querySelector(".phones-chart");
const data = JSON.parse(document.getElementById("phone-data").textContent);
const root = document.documentElement;
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const controls = [...document.querySelectorAll("#compare [data-set] button")];
const state = { metric: "prefill", engine: "auto" };
const moving = () => root.dataset.motion === "on" && !calm.matches;
const NOISE = "▓▒░█#%/";
const scramble = (text, p) => [...text].map((ch, i) => i < Math.floor(p * text.length) || !/\d/.test(ch) ? ch : NOISE[Math.floor(Math.random() * NOISE.length)]).join("");
const DUR = 760, GAP = 60, STEPS = 12;
let ticket = 0, waiting = false;

const paint = (at) => [...chart.querySelectorAll(".row")].forEach((row, n) => {
  const p = at(n), done = p >= 1;
  row.classList.toggle("run", !done);
  for (const fill of row.querySelectorAll(".fill")) fill.style.setProperty("--f", p);
  for (const end of row.querySelectorAll(".end")) end.style.left = `${Math.min(p, +end.dataset.b) * 100}%`;
  for (const v of row.querySelectorAll("[data-v]")) v.textContent = done ? v.dataset.v : scramble(v.dataset.v, p);
});
const rest = () => { ticket++; waiting = false; paint(() => 1); };
const play = () => {
  rest();
  if (!moving()) return;
  const mine = ticket, start = performance.now(), last = data.models.length - 1;
  const frame = (now) => {
    if (ticket !== mine) return;
    const t = (n) => Math.max(0, Math.min(1, (now - start - n * GAP) / DUR));
    paint((n) => t(n) >= 1 ? 1 : Math.floor(t(n) * STEPS) / STEPS);
    if (t(last) < 1) requestAnimationFrame(frame);
  };
  paint(() => 0);
  requestAnimationFrame(frame);
};
const render = () => {
  chart.innerHTML = chartHtml(data, state.metric, state.engine);
  for (const b of controls) b.setAttribute("aria-pressed", String(state[b.parentElement.dataset.set] === b.dataset.v));
  rest();
};
for (const b of controls) b.addEventListener("click", () => { state[b.parentElement.dataset.set] = b.dataset.v; render(); play(); });
new MutationObserver(() => { if (!moving()) rest(); }).observe(root, { attributes: true, attributeFilter: ["data-motion"] });
calm.addEventListener("change", () => { if (calm.matches) rest(); });

if (moving() && chart.getBoundingClientRect().top > innerHeight * 0.6) {
  waiting = true;
  paint(() => 0);
  const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); if (waiting) play(); } }, { rootMargin: "0px 0px -30% 0px" });
  io.observe(chart);
}
