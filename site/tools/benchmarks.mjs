import fs from "node:fs";

const page = new URL("../index.html", import.meta.url);
const { models } = JSON.parse(fs.readFileSync(new URL("benchmarks.json", import.meta.url), "utf8"));
const ENGINES = [["cpu", "llama.cpp (CPU)"], ["gpu", "Aegon GPU"], ["npu", "Aegon NPU"]];
const METRICS = [["decode", "Decode, tok/s", () => 1], ["prefill", "Prefill, tok/s", (v) => (v >= 100 ? 0 : 1)], ["ram", "Peak RAM, GiB", () => 2]];
const DIGITS = Object.fromEntries(METRICS.map(([k, , digits]) => [k, digits]));
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const num = (v, k) => v.toLocaleString("en-US", { minimumFractionDigits: DIGITS[k](v), maximumFractionDigits: DIGITS[k](v) });

for (const m of models) {
  if (!m.name || !m.family || !(m.npu || m.gpu)) throw new Error(`A model needs a name, a family and Aegon figures: ${JSON.stringify(m)}`);
  if (/[<>&"]/.test(`${m.name}${m.family}${m.kind ?? ""}${Object.values(m.note ?? {}).join("")}`)) throw new Error(`${m.name}: text must not contain < > & or a straight double quote`);
  for (const [id] of ENGINES) {
    if (!m[id]) continue;
    for (const [k] of METRICS) if (!(typeof m[id][k] === "number" && m[id][k] > 0)) throw new Error(`${m.name} ${id}: ${k} must be a number above zero, got ${JSON.stringify(m[id][k])}`);
  }
  if (m.cpu && !(m.npu && m.gpu)) throw new Error(`${m.name}: a model with llama.cpp figures needs NPU and GPU figures too`);
}

const charted = models.filter((m) => m.cpu);
const cell = (m, id, k) => {
  if (id === "cpu" && m.cpuIsUpperBound?.includes(k)) return `&lt;${m.cpu[k]}`;
  if (id === "cpu" && m.cpuIsMappedFile?.includes(k)) return `${m.cpu[k]} mapped`;
  return num(m[id][k], k);
};
const table = ([k, title]) => `<table><caption>${title}</caption><thead><tr><th scope="col">Model</th>${ENGINES.map(([, label]) => `<th scope="col">${label}</th>`).join("")}</tr></thead><tbody>${charted.map((m) => `<tr><th scope="row">${esc(m.name)}</th>${ENGINES.map(([id]) => `<td>${cell(m, id, k)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
const figure = (m) => `${num((m.npu ?? m.gpu).decode, "decode")} tok/s${m.npu ? "" : " <em>GPU</em>"}`;

const html = fs.readFileSync(page, "utf8");
let next = html;
const swap = (pattern, body, what) => {
  if (!pattern.test(next)) throw new Error(`index.html has lost its ${what}`);
  next = next.replace(pattern, (_, open, close) => `${open}${body}${close}`);
};
swap(/(<script type="application\/json" id="bench-data">)[^<]*(<\/script>)/, JSON.stringify(charted), "chart data");
swap(/(<div class="nums">)[\s\S]*?(<\/div>)/, METRICS.map(table).join(""), "tables for pages without JavaScript");

const byName = Object.fromEntries(models.map((m) => [m.name, m]));
const placed = new Set();
next = next.replace(/(<span class="fig" data-model="([^"]+)">)(?:[^<]|<em>[^<]*<\/em>)*(<\/span>)/g, (_, open, name, close) => {
  if (!byName[name]) throw new Error(`benchmarks.json has no figures for ${name}`);
  placed.add(name);
  return `${open}${figure(byName[name])}${close}`;
});
for (const m of models) if (!placed.has(m.name)) throw new Error(`${m.name} is missing from Model families in index.html`);

const onNpu = models.filter((m) => m.npu);
const best = (k) => onNpu.reduce((a, b) => ((k === "ram" ? b.npu.ram < a.npu.ram : b.npu[k] > a.npu[k]) ? b : a));
for (const [k, label] of [["prefill", "tok/s prefill"], ["decode", "tok/s decode"], ["ram", "GiB of RAM"]]) {
  const m = best(k), value = num(m.npu[k], k);
  const opening = new RegExp(`<dt>${label}<br>[^<]*</dt>(<dd[^>]*>)<span class="vh">[^<]*</span><span class="sc" aria-hidden="true">[^<]*</span>`);
  if (!opening.test(next)) throw new Error(`index.html has lost its opening figure for ${label}`);
  next = next.replace(opening, (_, dd) => `<dt>${label}<br>${esc(m.name)}</dt>${dd}<span class="vh">${value}</span><span class="sc" aria-hidden="true">${value}</span>`);
}

if (process.argv.includes("--check")) {
  if (next !== html) { console.error("index.html is out of date: run node tools/benchmarks.mjs"); process.exit(1); }
} else if (next !== html) fs.writeFileSync(page, next);
console.log(`${models.length} models, ${charted.length} in the chart`);
