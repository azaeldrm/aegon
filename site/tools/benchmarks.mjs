import fs from "node:fs";

const page = new URL("../index.html", import.meta.url);
const { models } = JSON.parse(fs.readFileSync(new URL("benchmarks.json", import.meta.url), "utf8"));
const MODES = [["hexagon", "Hexagon NPU", "hx", "NPU only"], ["vulkan", "Vulkan GPU", "vk", "GPU only"]];
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const num = (v) => (Number(v) >= 1000 ? Number(v).toLocaleString("en-US") : v);

for (const m of models) {
  if (!m.name || !MODES.some(([mode]) => m[mode])) throw new Error(`A model needs a name and at least one mode: ${JSON.stringify(m)}`);
  for (const [mode] of MODES) {
    const d = m[mode];
    if (!d) continue;
    for (const k of ["reads", "writes", ...["load", "memory"].filter((x) => x in d)])
      if (!/^\d+(\.\d+)?$/.test(d[k] ?? "")) throw new Error(`${m.name} ${mode}: every value must be a number in quotes, got ${k}=${JSON.stringify(d[k])}`);
    if ("note" in d && typeof d.note !== "string") throw new Error(`${m.name} ${mode}: note must be text`);
  }
  if (!/^\d+(\.\d+)?$/.test(m.size ?? "")) throw new Error(`${m.name}: size must be a number in quotes`);
}

const KINDS = [["reads", "Prefill"], ["writes", "Decode"]];
const top = (list) => Math.max(...list.map(Number));
const most = Object.fromEntries(MODES.map(([mode]) => [mode, Object.fromEntries(KINDS.map(([k]) => [k, top(models.filter((m) => m[mode]).map((m) => m[mode][k]))]))]));
const rank = Object.fromEntries(MODES.map(([mode]) => {
  const order = models.filter((m) => m[mode]).sort((a, b) => b[mode].reads - a[mode].reads).map((m) => m.name);
  return [mode, (m) => (m[mode] ? order.indexOf(m.name) + 1 : models.length + 1)];
}));

const row = (m) => {
  const order = MODES.map(([mode, , cls]) => `--o-${cls}:${rank[mode](m)}`).join(";");
  const notes = MODES.filter(([mode]) => m[mode]?.note).map(([mode, , cls]) => `<small class="nt" data-m="${cls}">${esc(m[mode].note)}</small>`).join("");
  const cells = MODES.map(([mode, , cls]) => {
    const d = m[mode];
    if (!d) return `<span class="none" data-m="${cls}">${MODES.find(([o]) => m[o])[3]}</span>`;
    const fig = ([k]) => `<span class="v ${cls}" data-m="${cls}"><b>${num(d[k])}<small> tok/s</small></b><i style="--v:${(d[k] / most[mode][k]).toFixed(4)}"></i></span>`;
    const mem = `<span class="v mem ${cls}" data-m="${cls}"><b>${d.memory ?? "—"}<small>${d.memory ? " GB" : ""}</small></b></span>`;
    return KINDS.map(fig).join("") + mem;
  }).join("");
  return `        <div class="row" style="${order}"><div class="n"><strong>${esc(m.name)}</strong>${notes}</div>${cells}</div>`;
};

const OPEN = '<div class="seg mode"';
const html = fs.readFileSync(page, "utf8");
const from = html.indexOf(OPEN), list = html.indexOf('<div class="speeds"', from);
if (from < 0 || list < 0) throw new Error("index.html has lost its benchmarks toggle or list");
const divTag = /<\/?div\b[^>]*>/g;
divTag.lastIndex = list;
let depth = 0, to = -1;
for (let m; (m = divTag.exec(html));) {
  depth += m[0].startsWith("</") ? -1 : 1;
  if (depth === 0) { to = divTag.lastIndex; break; }
}
if (to < 0) throw new Error("index.html has an unclosed benchmarks list");
let next = `${html.slice(0, from)}<div class="seg mode" role="group" aria-label="Processor">${MODES.map(([, label, cls], i) => `<button type="button" data-mode="${cls}" aria-pressed="${i ? "false" : "true"}">${label}</button>`).join("")}</div>
      <div class="speeds" data-mode="hx">
        <div class="hd" aria-hidden="true"><span></span><span>Prefill</span><span>Decode</span><span>Memory</span></div>
${models.map(row).join("\n")}
      </div>${html.slice(to)}`;

const figure = (m) => {
  const [mode, label] = MODES.find(([o]) => m[o]);
  return `${num(m[mode].writes)} tok/s${mode === "hexagon" ? "" : ` <em>${label.split(" ")[1]}</em>`}`;
};
const byName = Object.fromEntries(models.map((m) => [m.name, m]));
next = next.replace(/(<span class="fig" data-model="([^"]+)">)(?:[^<]|<em>[^<]*<\/em>)*(<\/span>)/g, (_, open, name, close) => `${open}${byName[name] ? figure(byName[name]) : "Not benchmarked yet."}${close}`);

if (process.argv.includes("--check")) {
  if (next !== html) { console.error("index.html is out of date: run node tools/benchmarks.mjs"); process.exit(1); }
} else if (next !== html) fs.writeFileSync(page, next);
console.log(`${models.length} models`);
