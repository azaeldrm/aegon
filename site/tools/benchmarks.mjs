// Write the speed list in index.html from benchmarks.json.
//   node tools/benchmarks.mjs           update index.html
//   node tools/benchmarks.mjs --check   fail if index.html is out of date
import fs from "node:fs";

const page = new URL("../index.html", import.meta.url);
const { models } = JSON.parse(fs.readFileSync(new URL("benchmarks.json", import.meta.url), "utf8"));
const MODES = [["hybrid", "Hybrid", "hy"], ["vulkan", "Vulkan", "vk"], ["hexagon", "Hexagon", "hx"]];
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const num = (v) => (Number(v) >= 1000 ? Number(v).toLocaleString("en-US") : v); // 1270 → 1,270

for (const m of models) {
  if (!m.name || !MODES.some(([mode]) => m[mode])) throw new Error(`A model needs a name and at least one mode: ${JSON.stringify(m)}`);
  for (const v of [m.size, ...MODES.flatMap(([mode]) => (m[mode] ? ["reads", "writes", ...["load", "memory"].filter((k) => k in m[mode])].map((k) => m[mode][k]) : []))])
    if (!/^\d+(\.\d+)?$/.test(v ?? "")) throw new Error(`${m.name}: every value must be a number in quotes, got ${JSON.stringify(v)}`);
  if ("note" in m && typeof m.note !== "string") throw new Error(`${m.name}: note must be text`);
}

const modesOf = (m) => MODES.filter(([mode]) => m[mode]);
const KINDS = [["reads", "Prefill", "How fast it reads your prompt"], ["writes", "Decode", "How fast it writes the answer"]];
const shown = (m) => MODES.find(([mode]) => mode === (m.row ?? "hybrid")); // the row itself: Hybrid unless the model names another
const top = (list) => Math.max(...list.map(Number));
const most = Object.fromEntries(KINDS.map(([k]) => [k, top(models.map((m) => m[shown(m)[0]][k]))]));
const share = (v, max) => `style="--v:${(v / max).toFixed(4)}"`;

const row = (m) => {
  const [mode, label, cls] = shown(m);
  const figure = ([k]) => `<span class="v ${cls}"><b>${num(m[mode][k])}<small> tok/s</small></b><i ${share(m[mode][k], most[k])}></i></span>`;
  const bars = ([k, title, text]) => {
    const max = top(modesOf(m).map(([o]) => m[o][k])); // inside a model the bars compare its own modes
    return `          <div><h3>${title}</h3><p>${text}</p>
${modesOf(m).map(([o, name, c]) => `            <div class="r ${c}"><span>${name}</span><i ${share(m[o][k], max)}></i><b>${num(m[o][k])}<small> tok/s</small></b></div>`).join("\n")}
          </div>`;
  };
  return `        <details name="model">
          <summary><span class="n"><strong>${esc(m.name)}</strong><small>${label}</small></span>${KINDS.map(figure).join("")}</summary>
          <div class="modes">
${KINDS.map(bars).join("\n")}${m.note ? `\n            <p class="nb">${esc(m.note)}</p>` : ""}
          </div>
        </details>`;
};

const OPEN = '<div class="speeds" data-benchmarks>';
const html = fs.readFileSync(page, "utf8");
const from = html.indexOf(OPEN);
if (from < 0) throw new Error("index.html has lost its benchmarks container");
const divTag = /<\/?div\b[^>]*>/g;
divTag.lastIndex = from;
let depth = 0, to = -1;
for (let m; (m = divTag.exec(html));) {
  depth += m[0].startsWith("</") ? -1 : 1;
  if (depth === 0) { to = divTag.lastIndex; break; }
}
if (to < 0) throw new Error("index.html has an unclosed benchmarks container");
const next = `${html.slice(0, from)}${OPEN}
        <div class="hd" aria-hidden="true"><span></span><span>Prefill</span><span>Decode</span></div>
${models.map(row).join("\n")}
      </div>${html.slice(to)}`;

if (process.argv.includes("--check")) {
  if (next !== html) { console.error("index.html is out of date: run node site/tools/benchmarks.mjs"); process.exit(1); }
} else if (next !== html) fs.writeFileSync(page, next);
console.log(`${models.length} models`);
