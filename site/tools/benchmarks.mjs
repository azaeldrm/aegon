// Write the speed charts and the full table in index.html from benchmarks.json.
//   node tools/benchmarks.mjs           update index.html
//   node tools/benchmarks.mjs --check   fail if index.html is out of date
import fs from "node:fs";

const page = new URL("../index.html", import.meta.url);
const { models } = JSON.parse(fs.readFileSync(new URL("benchmarks.json", import.meta.url), "utf8"));
const MODES = [["hexagon", "Hexagon", "hx"], ["vulkan", "Vulkan", "vk"], ["hybrid", "Hybrid", "hy"]];
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");

for (const m of models) {
  if (!m.name || !MODES.some(([mode]) => m[mode])) throw new Error(`A model needs a name and at least one mode: ${JSON.stringify(m)}`);
  for (const v of [m.size, ...MODES.flatMap(([mode]) => (m[mode] ? ["reads", "writes", ...["load", "memory"].filter((k) => k in m[mode])].map((k) => m[mode][k]) : []))])
    if (!/^\d+(\.\d+)?$/.test(v ?? "")) throw new Error(`${m.name}: every value must be a number in quotes, got ${JSON.stringify(v)}`);
}

const cell = (v, unit) => (v ? `<td>${v} ${unit}</td>` : `<td class="none">–</td>`);
const modesOf = (m) => MODES.filter(([mode]) => m[mode]);
const chart = (title, text, key) => {
  const max = models.flatMap((m) => modesOf(m).map(([mode]) => m[mode][key])).reduce((a, b) => (+b > +a ? b : a));
  const rows = models.map((m) => `            <li><p>${esc(m.name)}</p>
${modesOf(m).map(([mode, label, cls]) => `              <div class="r ${cls}"><span>${label}</span><span class="bar"><i style="--v:${m[mode][key]}"></i><b>${m[mode][key]}</b></span></div>`).join("\n")}
            </li>`);
  return `        <figure class="chart" style="--max:${max}">
          <figcaption><strong>${title}</strong>${text}</figcaption>
          <ul>
${rows.join("\n")}
          </ul>
        </figure>`;
};
const table = models.map((m) => `        <tbody>
          <tr class="grp"><th colspan="5" scope="rowgroup">${esc(m.name)}<span>${m.size} GB</span></th></tr>
${modesOf(m).map(([mode, label]) => `          <tr><th scope="row">${label}</th>${cell(m[mode].load, "s")}${cell(m[mode].memory, "GB")}<td>${m[mode].reads}</td><td class="w">${m[mode].writes}</td></tr>`).join("\n")}
        </tbody>`);

const START = "<!-- benchmarks: written by tools/benchmarks.mjs -->", END = "<!-- /benchmarks -->";
const html = fs.readFileSync(page, "utf8");
const from = html.indexOf(START), to = html.indexOf(END);
if (from < 0 || to < from) throw new Error("index.html has lost its benchmarks markers");
const next = `${html.slice(0, from)}${START}
      <div class="charts">
${chart("Writing speed", "How fast the answer appears, in tok/s. Longer is faster.", "writes")}
${chart("Reading speed", "How fast it takes in your prompt, in tok/s. Longer is faster. The scale differs from the writing chart.", "reads")}
      </div>
      <table class="tbl full">
        <caption><strong>All the numbers</strong>The same speeds, with how long each model takes to load and the most memory it uses. A dash means it wasn’t measured.</caption>
        <thead><tr><th scope="col">Mode</th><th scope="col">Load</th><th scope="col">Memory</th><th scope="col">Reads</th><th scope="col">Writes</th></tr></thead>
${table.join("\n")}
      </table>
      ${html.slice(to)}`;

if (process.argv.includes("--check")) {
  if (next !== html) { console.error("index.html is out of date: run node site/tools/benchmarks.mjs"); process.exit(1); }
} else if (next !== html) fs.writeFileSync(page, next);
console.log(`${models.length} models`);
