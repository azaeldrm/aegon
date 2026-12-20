// Write the speed list in index.html from benchmarks.json.
//   node tools/benchmarks.mjs           update index.html
//   node tools/benchmarks.mjs --check   fail if index.html is out of date
import fs from "node:fs";

const page = new URL("../index.html", import.meta.url);
const { models } = JSON.parse(fs.readFileSync(new URL("benchmarks.json", import.meta.url), "utf8"));
const MODES = [["hexagon", "Hexagon", "hx"], ["vulkan", "Vulkan", "vk"], ["hybrid", "Hybrid", "hy"]];
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");

for (const m of models) {
  if (!m.name || !MODES.some(([mode]) => m[mode])) throw new Error(`A model needs a name and at least one mode: ${JSON.stringify(m)}`);
  for (const v of [m.size, ...MODES.flatMap(([mode]) => (m[mode] ? ["reads", "writes", "copies", ...["load", "memory"].filter((k) => k in m[mode])].map((k) => m[mode][k]) : []))])
    if (!/^\d+(\.\d+)?$/.test(v ?? "")) throw new Error(`${m.name}: every value must be a number in quotes, got ${JSON.stringify(v)}`);
}

const modesOf = (m) => MODES.filter(([mode]) => m[mode]);
const KINDS = [["writes", "Writing speed", "How fast the answer appears"], ["reads", "Reading speed", "How fast it takes in your prompt"]];
const OPENED = [...KINDS, ["copies", "Copying speed", "When the answer repeats your text"]]; // only inside an opened model
const shown = (m) => MODES.find(([mode]) => mode === (m.row ?? "vulkan")); // the row itself: Vulkan unless the model names another
const top = (list) => Math.max(...list.map(Number));
const most = Object.fromEntries(KINDS.map(([k]) => [k, top(models.map((m) => m[shown(m)[0]][k]))]));
const share = (v, max) => `style="--v:${(v / max).toFixed(4)}"`;

const row = (m) => {
  const [mode, label, cls] = shown(m);
  const figure = ([k]) => `<span class="v ${cls}"><b>${m[mode][k]}</b><i ${share(m[mode][k], most[k])}></i></span>`;
  const bars = ([k, title, text]) => {
    const max = top(modesOf(m).map(([o]) => m[o][k])); // inside a model the bars compare its own modes
    return `          <div><h3>${title}</h3><p>${text}</p>
${modesOf(m).map(([o, name, c]) => `            <div class="r ${c}"><span>${name}</span><i ${share(m[o][k], max)}></i><b>${m[o][k]}</b></div>`).join("\n")}
          </div>`;
  };
  return `        <details name="model">
          <summary><span class="n"><strong>${esc(m.name)}</strong><small>${label}</small></span>${KINDS.map(figure).join("")}</summary>
          <div class="modes">
${OPENED.map(bars).join("\n")}
          </div>
        </details>`;
};

const START = "<!-- benchmarks: written by tools/benchmarks.mjs -->", END = "<!-- /benchmarks -->";
const html = fs.readFileSync(page, "utf8");
const from = html.indexOf(START), to = html.indexOf(END);
if (from < 0 || to < from) throw new Error("index.html has lost its benchmarks markers");
const next = `${html.slice(0, from)}${START}
      <div class="speeds">
        <div class="hd" aria-hidden="true"><span>In tok/s</span><span>Writes</span><span>Reads</span></div>
${models.map(row).join("\n")}
      </div>
      ${html.slice(to)}`;

if (process.argv.includes("--check")) {
  if (next !== html) { console.error("index.html is out of date: run node site/tools/benchmarks.mjs"); process.exit(1); }
} else if (next !== html) fs.writeFileSync(page, next);
console.log(`${models.length} models`);
