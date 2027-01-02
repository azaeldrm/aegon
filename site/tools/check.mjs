import fs from "node:fs";
import { spawnSync } from "node:child_process";
import http from "node:http";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const home = process.env.HOME;
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT ?? `${home}/.npm/_npx/e41f203b7505f1fb/node_modules/playwright`);
const executablePath = process.env.CHROME ?? `${home}/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome`;
const port = Number(process.env.PORT ?? 8798);
const origin = `http://127.0.0.1:${port}`;
const shots = process.argv.includes("--shots") ? path.resolve(process.argv[process.argv.indexOf("--shots") + 1]) : null;
if (shots) fs.mkdirSync(shots, { recursive: true });

const SIZES = [[320, 640], [360, 780], [390, 844], [768, 1024], [1024, 768], [1280, 800], [1440, 900], [1920, 1080]];
const BANNED = /gguf|\bpack(s|ed|ing|er)?\b|keep raw|q2_m|hugging\s*face|\bfastest\b|\bbeats?\b/i;
const REMOVED_INDEX = /CPU match|DP4A|Q4_K_M|Q2_K|41\.0\s*tok\/s|timed out|slightly slower|freed background|storage instead|performance cores|128-token|MemAvailable/i;
const REMOVED_BENCH = /swap|margin|identical|worded|limit|too big|earlier build|crash|DP4A|CPU match|not tested on/i;
const STACKS = ["kotlin", "expo", "flutter", "c"];
const PHONE_TABS = ["all", "s24", "flip4", "s21fe"];
const { models } = JSON.parse(fs.readFileSync(path.join(site, "tools/benchmarks.json"), "utf8"));
const CHARTED = models.filter((m) => m.cpu);
const DOC_VERSION = fs.readFileSync(path.join(site, "docs.html"), "utf8").match(/<html [^>]*data-version="([^"]+)"/)?.[1] ?? "";
if (!/^\d+\.\d+\.\d+[\w.-]*$/.test(DOC_VERSION)) throw new Error(`invalid docs.html data-version: ${DOC_VERSION}`);
const EXPECTED_FOOTER = `All documentation|v${DOC_VERSION} downloads|Source on GitHub|MIT licence`;
const EXPECTED_CATALOG = [
  ["LFM3-1.7B", "lfm3-1.7b", "XS", "6 GB", "0.98 GB", "NPU, GPU or CPU"],
  ["MiniCPM5-2B", "minicpm5-2b", "XS", "6 GB", "1.42 GB", "NPU, GPU or CPU"],
  ["Nemotron-Dory2.0-4B (XS)", "nemotron-dory2.0-4b-xs", "XS", "6 GB", "1.49 GB", "NPU, GPU or CPU"],
  ["Qwen3.5-2B", "qwen3.5-2b", "XS", "6 GB", "1.73 GB", "NPU, GPU or CPU"],
  ["Qwen3.5-4B (XS)", "qwen3.5-4b-xs", "XS", "6 GB", "2.17 GB", "NPU, GPU or CPU"],
  ["Gemma 4 E2B (XS)", "gemma-4-e2b-xs", "XS", "6 GB", "2.50 GB", "NPU, GPU or CPU"],
  ["Granite 4.2 3B", "granite-4.2-3b", "S", "8 GB", "2.06 GB", "NPU, GPU or CPU"],
  ["Gemma 4 E4B (S)", "gemma-4-e4b-s", "S", "8 GB", "3.58 GB", "NPU, GPU or CPU"],
  ["MiniCPM5-15B-A2.5B (S)", "minicpm5-15b-a2.5b-s", "S", "8 GB", "4.38 GB", "NPU, GPU or CPU"],
  ["Nemotron-Dory2.0-4B", "nemotron-dory2.0-4b", "M", "12 GB", "2.28 GB", "NPU, GPU or CPU"],
  ["Gemma 4 E2B", "gemma-4-e2b", "M", "12 GB", "2.95 GB", "NPU, GPU or CPU"],
  ["Granite 4.2 8B (M)", "granite-4.2-8b-m", "M", "12 GB", "2.96 GB", "NPU, GPU or CPU"],
  ["Qwen3.5-4B", "qwen3.5-4b", "M", "12 GB", "3.06 GB", "NPU, GPU or CPU"],
  ["MiniCPM5-15B-A2.5B (M)", "minicpm5-15b-a2.5b-m", "M", "12 GB", "5.40 GB", "NPU, GPU or CPU"],
  ["Qwen4-35B-A3B (M)", "qwen4-35b-a3b-m", "M", "12 GB", "17.3 GB", "NPU, GPU or CPU"],
  ["Gemma 4 E4B", "gemma-4-e4b", "L", "12 GB", "4.55 GB", "NPU, GPU or CPU"],
  ["Granite 4.2 8B", "granite-4.2-8b", "L", "12 GB", "4.95 GB", "GPU or CPU"],
  ["MiniCPM5-15B-A2.5B (L)", "minicpm5-15b-a2.5b-l", "L", "16 GB", "6.84 GB", "NPU, GPU or CPU"],
  ["Qwen4-35B-A3B", "qwen4-35b-a3b", "L", "12 GB", "18.5 GB", "NPU, GPU or CPU"],
];
const TYPES = { html: "text/html; charset=utf-8", css: "text/css", js: "text/javascript", svg: "image/svg+xml", webp: "image/webp", woff2: "font/woff2", apk: "application/vnd.android.package-archive", txt: "text/plain" };
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, origin).pathname).replace(/^\/aegon\//, "/");
  if (p.endsWith("/")) p += "index.html";
  const file = path.join(site, p);
  if (!file.startsWith(site + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) { res.writeHead(404).end(); return; }
  res.writeHead(200, { "content-type": TYPES[path.extname(file).slice(1)] ?? "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});

function audit({ banned, phone, yellowInks = 4 }) {
  const bad = [];
  const root = document.documentElement;
  const name = (e) => `${e.tagName.toLowerCase()}${typeof e.className === "string" && e.className ? "." + e.className.split(" ")[0] : ""} "${(e.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 30)}"`;
  const shown = (e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && !e.closest(".vh, .skip, .sprite") && (!e.closest("thead") || getComputedStyle(e.closest("thead")).position !== "absolute");
  if (root.scrollWidth > innerWidth) bad.push(`horizontal overflow ${root.scrollWidth} > ${innerWidth}`);

  const rgb = (c) => { const m = c.match(/rgba?\(([^)]+)\)/); if (!m) return null; const [r, g, b, a = 1] = m[1].split(/[ ,/]+/).map(Number); return { r, g, b, a }; };
  const lum = ({ r, g, b }) => { const f = (v) => ((v /= 255) <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4); return .2126 * f(r) + .7152 * f(g) + .0722 * f(b); };
  const surface = (e) => { for (let a = e; a; a = a.parentElement) { const c = rgb(getComputedStyle(a).backgroundColor); if (c && c.a > .5) return c; } return { r: 255, g: 255, b: 255 }; };
  const yellow = ({ r, g, b }) => r > 110 && g > 90 && b < 90 && r - b > 80 && Math.abs(r - g) < 60;

  const texts = [];
  let yellowInk = 0;
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = walker.nextNode());) {
    const e = n.parentElement;
    if (!n.data.trim() || /^(SCRIPT|STYLE|TITLE)$/.test(e.tagName) || !shown(e)) continue;
    const cs = getComputedStyle(e), ink = rgb(cs.color), bg = surface(e), size = parseFloat(cs.fontSize);
    const [hi, lo] = [lum(ink), lum(bg)].sort((a, b) => b - a);
    const large = size >= 24 || (size >= 18.66 && cs.fontWeight >= 700);
    if ((hi + .05) / (lo + .05) < (large ? 3 : 4.5)) bad.push(`contrast ${((hi + .05) / (lo + .05)).toFixed(2)}: ${name(e)}`);
    if (size < 12) bad.push(`text below 12px: ${name(e)}`);
    if (yellow(bg)) { yellowInk++; if (cs.color !== "rgb(16, 17, 19)") bad.push(`ink on yellow ${cs.color}: ${name(e)}`); }
    const range = document.createRange(); range.selectNodeContents(n);
    for (const r of range.getClientRects()) {
      if (r.width < 1) continue;
      const head = e.closest("h1, h2, h3");
      if (!e.closest("pre") && !(head && (head.classList.contains("gl") || head.getAnimations().length))) {
        if (r.left < -1 || r.right > innerWidth + 1) bad.push(`text past the edge: ${name(e)}`);
        for (let a = e; a && a !== document.body; a = a.parentElement) {
          const box = a.getBoundingClientRect();
          if (!["inline", "contents"].includes(getComputedStyle(a).display) && (r.right > box.right + 1.5 || r.left < box.left - 1.5)) { bad.push(`text leaves ${name(a)}: ${name(e)}`); break; }
        }
        texts.push({ e, l: r.left, r: r.right, t: r.top + r.height * .2, b: r.bottom - r.height * .2 });
      }
    }
  }
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
    const a = texts[i], b = texts[j];
    if (a.e !== b.e && Math.min(a.r, b.r) - Math.max(a.l, b.l) > 1 && Math.min(a.b, b.b) - Math.max(a.t, b.t) > 1) bad.push(`overlap: ${name(a.e)} / ${name(b.e)}`);
  }
  for (const u of document.querySelectorAll("svg:not(.sprite)")) {
    if (!shown(u) || !yellow(surface(u.parentElement))) continue;
    yellowInk++;
    if (getComputedStyle(u).color !== "rgb(16, 17, 19)") bad.push(`icon on yellow: ${name(u.parentElement)}`);
  }
  if (yellowInk < yellowInks) bad.push(`only ${yellowInk} inks found on yellow, expected ${yellowInks}`);

  if (phone) for (const e of document.querySelectorAll("a, button")) {
    if (!shown(e) || (e.tagName === "A" && e.closest("p, caption"))) continue;
    const r = e.getBoundingClientRect();
    if (r.width < 43.5 || r.height < 43.5) bad.push(`touch target ${r.width.toFixed(0)}x${r.height.toFixed(0)}: ${name(e)}`);
  }
  for (const i of document.images) {
    if (!i.alt || !i.getAttribute("width") || !i.getAttribute("height")) bad.push(`image without alt or size: ${i.src}`);
    if (shown(i) && !i.naturalWidth) bad.push(`image not loaded: ${i.src}`);
  }
  if (banned) {
    const words = [document.title, document.body.innerText, ...[...document.querySelectorAll("[content], [alt], [aria-label], [title]")].flatMap((e) => ["content", "alt", "aria-label", "title"].map((k) => e.getAttribute(k) ?? ""))].join("\n").replaceAll("aegon_pack_file()", "").replace(document.querySelector(".byo")?.innerText ?? "\u0000", "").replace(document.querySelector(".bars .hd")?.innerText ?? "\u0000", "");
    const hit = words.match(new RegExp(banned, "i"));
    if (hit) bad.push(`banned wording: ${hit[0]}`);
  }
  return bad;
}

const browser = await chromium.launch({ executablePath });

async function open({ theme, url = "/", ...options }) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, ...options });
  const page = await context.newPage();
  const bad = [];
  page.on("console", (m) => { if (["error", "warning"].includes(m.type())) bad.push(`console: ${m.text()}`); });
  page.on("pageerror", (e) => bad.push(`page error: ${e.message}`));
  page.on("requestfailed", (r) => bad.push(`request failed: ${r.url()}`));
  page.on("response", (r) => { if (r.status() >= 400) bad.push(`${r.status()}: ${r.url()}`); });
  page.on("request", (r) => { if (!r.url().startsWith(origin) && !r.url().startsWith("data:")) bad.push(`other host: ${r.url()}`); });
  if (theme) await context.addInitScript((t) => { if (!localStorage.getItem("aegon-theme")) localStorage.setItem("aegon-theme", t); }, theme);
  await page.goto(origin + url);
  return { context, page, bad };
}
const bg = (page) => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
const DARK = "rgb(16, 17, 19)", LIGHT = "rgb(242, 241, 235)";
const settle = async (page) => {
  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  for (let y = 0; y < height; y += 600) { await page.evaluate((y) => scrollTo({ top: y, behavior: "instant" }), y); await page.waitForTimeout(30); }
  await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" }));
  await page.waitForLoadState("networkidle");
  await page.evaluate(async () => { await document.fonts.ready; for (const i of document.images) if (i.offsetParent) await i.decode(); });
};

const cases = [];
for (const base of ["/", "/aegon/"]) cases.push([`docs links under ${base}`, async () => {
  const { context, page, bad } = await open({ url: `${base}docs.html` });
  await settle(page);
  const links = await page.evaluate(() => [...document.querySelectorAll("a[href]")].map((a) => ({ raw: a.getAttribute("href"), full: a.href })));
  const index = await (await context.request.get(origin + base)).text();
  for (const { raw, full } of links) {
    if (/^https:\/\/(github\.com\/azaeldrm\/aegon|huggingface\.co\/)/.test(raw)) continue;
    if (!full.startsWith(origin + base)) { bad.push(`link leaves ${base}: ${raw}`); continue; }
    if ((await context.request.get(full)).status() !== 200) bad.push(`dead link ${raw}`);
    const id = raw.split("#")[1];
    if (id && !(raw.startsWith("#") ? await page.locator(`[id="${id}"], [id="tab-${id}"]`).count() : index.includes(`id="${id}"`))) bad.push(`no target for ${raw}`);
  }
  await context.close();
  return bad;
}]);
for (const base of ["/", "/aegon/"]) cases.push([`links and download under ${base}`, async () => {
  const { context, page, bad } = await open({ url: base });
  await settle(page);
  const links = await page.evaluate(() => [...document.querySelectorAll("a[href]")].map((a) => ({ raw: a.getAttribute("href"), full: a.href })));
  const source = "https://github.com/azaeldrm/aegon";
  const own = links.filter((l) => l.raw !== source && !l.raw.startsWith(`${source}/`));
  for (const { raw, full } of own) {
    if (!full.startsWith(origin + base)) bad.push(`link leaves ${base}: ${raw}`);
    if (raw.startsWith("#") && !await page.locator(`[id="${raw.slice(1)}"]`).count()) bad.push(`no target for ${raw}`);
    if (!raw.startsWith("#") && !raw.startsWith("downloads/") && (await context.request.get(full)).status() !== 200) bad.push(`dead link ${raw}`);
  }
  const relHref = await page.locator("[data-release-link]").first().getAttribute("href");
  if (relHref !== `downloads/aegon-bench-${DOC_VERSION}.apk`) bad.push(`unexpected release link ${relHref}`);
  if (await page.locator("[data-release]").count()) bad.push("old bottom APK metadata box is still present");
  if (relHref) {
    const apkPath = path.join(site, relHref);
    if (fs.existsSync(apkPath) && fs.statSync(apkPath).isFile()) {
      const res = await context.request.get(await page.locator("[data-release-link]").first().evaluate((a) => a.href));
      if (res.status() !== 200) bad.push(`dead release link ${relHref}`);
      else if ((await res.body()).length === 0) bad.push("empty release APK");
    }
  }
  await context.close();
  return bad;
}]);
for (const [width, height] of SIZES) for (const theme of ["dark", "light"]) cases.push([`${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, viewport: { width, height }, isMobile: phone, hasTouch: phone });
  await settle(page);
  if (await bg(page) !== (theme === "dark" ? DARK : LIGHT)) bad.push("wrong theme");
  bad.push(...await page.evaluate(audit, { banned: BANNED.source, phone }));
  if (await page.locator("#method").count()) bad.push("removed #method section present");
  const hit = (await page.evaluate(() => document.body.innerText)).match(REMOVED_INDEX);
  if (hit) bad.push(`removed wording on index: ${hit[0]}`);
  if (shots) await page.screenshot({ path: path.join(shots, `${theme}-${width}x${height}.png`), fullPage: true });
  await context.close();
  return bad;
}]);

for (const [width, height] of [[390, 844], [1280, 800]]) cases.push([`no JavaScript ${width}x${height}`, async () => {
  const context = await browser.newContext({ javaScriptEnabled: false, colorScheme: "light", viewport: { width, height } });
  const page = await context.newPage();
  await page.goto(origin);
  const bad = [];
  if (await page.locator(".toggle").isVisible()) bad.push("theme toggle shows but cannot work");
  if (await page.locator(".copy").first().isVisible()) bad.push("copy button shows but cannot work");
  for (const s of await page.locator("section, h1, h2, h3, .tbl, pre, footer").all()) if (!await s.isVisible()) bad.push("hidden content");
  if (await page.locator(".ctl").isVisible()) bad.push("chart controls show but cannot work");
  if (await page.locator(".langs").isVisible()) bad.push("developer tabs show but cannot work");
  if (await page.locator(".way:visible").count() !== 4) bad.push("not every developer panel shows without JavaScript");
  if (await page.locator(".nums table:visible").count() !== 3) bad.push("the three figure tables do not show without JavaScript");
  if (await page.locator(".nums tbody tr").count() !== CHARTED.length * 3) bad.push("a charted model is missing from the tables");
  if (await page.locator(".fam:visible").count() !== 6) bad.push("not every model family shows without JavaScript");
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) bad.push("horizontal overflow");
  await page.goto(`${origin}/benchmarks.html`);
  if (await page.locator(".way:visible").count() !== 4) bad.push("benchmarks: not every table shows without JavaScript");
  if (await page.locator(".phones-chart .row:visible").count() !== 7) bad.push("benchmarks: chart rows missing without JavaScript");
  if (await page.locator(".pctl .seg:visible").count()) bad.push("benchmarks: controls show without JavaScript");
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) bad.push("benchmarks: horizontal overflow");
  await page.goto(`${origin}/docs.html`);
  if (await page.locator(".way:visible").count() !== 4) bad.push("docs: not every stack shows without JavaScript");
  if (await page.locator(".copy").first().isVisible()) bad.push("docs: copy button shows but cannot work");
  if (await page.locator("body").evaluate((b) => getComputedStyle(b).backgroundColor) !== DARK) bad.push("not dark");
  await context.close();
  return bad;
}]);

cases.push(["charts match benchmarks.json", async () => {
  const run = spawnSync(process.execPath, [path.join(site, "tools/benchmarks.mjs"), "--check"], { encoding: "utf8" });
  return run.status === 0 ? [] : [run.stderr.trim()];
}]);

const readChart = (page) => page.evaluate(() => [...document.querySelectorAll(".bars .row")].map((r) => ({
  name: r.querySelector(".nm b").textContent,
  tips: [...r.querySelectorAll(".tip")].map((t) => t.textContent).sort(),
  best: r.querySelector(".best b").textContent,
  engine: r.querySelector(".best span").textContent,
  ratio: r.querySelector(".ratio").textContent,
  end: parseFloat(r.querySelector(".end").style.left),
  widths: Object.fromEntries([...r.querySelectorAll(".fill i")].map((i) => [i.classList[0], Number(i.style.getPropertyValue("--b"))])),
})));
const shownAs = (v, metric) => { const d = metric === "ram" ? 2 : metric === "decode" ? 1 : v >= 100 ? 0 : 1; return v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }); };
const chartFaults = (rows, metric, scale) => {
  const bad = [], top = Math.max(...CHARTED.flatMap((m) => ["cpu", "gpu", "npu"].filter((id) => !(id === "cpu" && m.cpuIsMappedFile?.includes(metric))).map((id) => m[id][metric])));
  if (rows.map((r) => r.name).join() !== CHARTED.map((m) => m.name).join()) return [`${metric}: rows are ${rows.map((r) => r.name)}`];
  rows.forEach((r, i) => {
    const m = CHARTED[i], ram = metric === "ram", at = `${metric} ${scale} ${m.name}`;
    const id = (ram ? m.npu.ram < m.gpu.ram : m.npu[metric] > m.gpu[metric]) ? "npu" : "gpu";
    if (r.engine !== id.toUpperCase() || r.best !== shownAs(m[id][metric], metric)) bad.push(`${at}: best is ${r.engine} ${r.best}`);
    for (const k of ["gpu", "npu"]) if (!r.tips.includes(`${k.toUpperCase()} ${shownAs(m[k][metric], metric)}`)) bad.push(`${at}: no label for ${k}, got ${r.tips}`);
    if (!r.tips.some((t) => t.startsWith("llama.cpp ") && t.includes(String(m.cpu[metric]).replace(/\.0$/, "")) || t === `llama.cpp ${shownAs(m.cpu[metric], metric)}`)) bad.push(`${at}: no label for llama.cpp, got ${r.tips}`);
    const mapped = m.cpuIsMappedFile?.includes(metric), bound = m.cpuIsUpperBound?.includes(metric), x = ram ? m.cpu.ram / m[id].ram : m[id][metric] / m.cpu[metric];
    if (r.ratio !== (mapped ? "—" : bound ? `>${Math.floor(x)}×` : `${x.toFixed(x < 1.1 ? 2 : 1)}×`)) bad.push(`${at}: ratio ${r.ratio}`);
    const full = scale === "shared" ? top : Math.max(m.cpu[metric], m.gpu[metric], m.npu[metric]);
    for (const k of ["cpu", "gpu", "npu"]) if (Math.abs(r.widths[k] - Math.min(1, m[k][metric] / full)) > 0.001) bad.push(`${at}: ${k} bar ends at ${r.widths[k]}`);
    if (Math.abs(r.end - (m[id][metric] / full) * 100) > 0.1) bad.push(`${at}: marker at ${r.end}%`);
  });
  return bad;
};
for (const [width, height] of [[320, 640], [360, 780], [390, 844], [768, 1024], [1024, 768], [1280, 800]]) for (const theme of ["dark", "light"]) cases.push([`chart ${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, viewport: { width, height }, reducedMotion: "reduce" });
  await settle(page);
  bad.push(...await page.evaluate(() => [...document.querySelectorAll(".stats div")].flatMap((d) => {
    const text = document.createRange(); text.selectNodeContents(d.querySelector("dd"));
    const v = text.getBoundingClientRect(), l = d.querySelector("dt").getBoundingClientRect();
    return v.right > l.left && v.left < l.right && v.bottom > l.top + 1 && v.top < l.bottom - 1 ? [`headline number runs into its label: ${d.querySelector("dd").textContent}`] : [];
  })));
  for (const metric of ["decode", "prefill", "ram"]) for (const scale of ["model", "shared"]) {
    await page.locator(`.ctl [data-v="${metric}"]`).click();
    await page.locator(`.ctl [data-v="${scale}"]`).click();
    if (await page.locator('.ctl [aria-pressed="true"]').evaluateAll((b) => b.map((x) => x.dataset.v).join()) !== `${metric},${scale}`) bad.push(`${metric} ${scale}: wrong buttons pressed`);
    bad.push(...chartFaults(await readChart(page), metric, scale));
    if (metric === "decode" && scale === "model") {
      const badges = (await page.locator("#benchmarks .row .ratio").allTextContents()).join(" ");
      if (badges !== "1.3× 1.05× 1.6× 1.5× >93×") bad.push(`unexpected decode badges: ${badges}`);
    }
    bad.push(...(await page.evaluate(audit, { banned: BANNED.source, phone })).map((b) => `${metric} ${scale}: ${b}`));
    if (shots) await page.locator("#benchmarks").screenshot({ path: path.join(shots, `chart-${metric}-${scale}-${theme}-${width}.png`) });
  }
  await context.close();
  return bad;
}]);

for (const [width, height] of [[320, 640], [390, 844], [768, 1024], [1280, 800]]) for (const theme of ["dark", "light"]) cases.push([`model families ${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, viewport: { width, height }, reducedMotion: "reduce" });
  await settle(page);
  const tabs = page.locator('.rail [role="tab"]');
  if (await tabs.count() !== 6) bad.push(`${await tabs.count()} families`);
  const seen = [];
  for (let i = 0; i < await tabs.count(); i++) {
    await tabs.nth(i).click();
    const openPane = await page.evaluate(() => [...document.querySelectorAll(".fam")].filter((f) => f.checkVisibility({ visibilityProperty: true })).map((f) => f.id));
    if (openPane.join() !== await tabs.nth(i).getAttribute("aria-controls")) bad.push(`family ${i} shows ${openPane}`);
    seen.push(...await page.locator(`#${openPane[0]} .fig`).evaluateAll((e) => e.map((f) => [f.dataset.model, f.textContent])));
    bad.push(...(await page.evaluate(audit, { banned: BANNED.source, phone })).map((b) => `${openPane}: ${b}`));
    if (shots) await page.locator("#models").screenshot({ path: path.join(shots, `${openPane[0]}-${theme}-${width}.png`) });
  }
  for (const m of models) {
    const want = `${shownAs((m.npu ?? m.gpu).decode, "decode")} tok/s${m.npu ? "" : " GPU"}`;
    if (seen.find(([n]) => n === m.name)?.[1] !== want) bad.push(`${m.name} should show ${want}`);
  }
  await tabs.first().focus();
  await page.keyboard.press("End");
  if (await tabs.last().getAttribute("aria-selected") !== "true") bad.push("End does not choose the last family");
  await context.close();
  return bad;
}]);

for (const [width, height] of [[320, 640], [390, 844], [768, 1024], [1280, 800], [1920, 1080]]) for (const theme of ["dark", "light"]) cases.push([`benchmarks page ${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, url: "/benchmarks.html", viewport: { width, height }, reducedMotion: "reduce" });
  await settle(page);
  if (await bg(page) !== (theme === "dark" ? DARK : LIGHT)) bad.push("wrong theme");
  if (await page.locator(".flag, .rn, .say, #method, a[href*='.json']").count()) bad.push("removed parts present on benchmarks page");
  for (const e of ["auto", "npu", "gpu"]) for (const m of ["prefill", "decode", "ram"]) {
    await page.click(`[data-v="${m}"]`);
    await page.click(`[data-v="${e}"]`);
    const hexes = await page.locator(".phones-chart .end").count();
    if (hexes !== (m === "ram" ? 0 : 7)) bad.push(`${m} ${e}: ${hexes} hexagons`);
    const faults = await page.evaluate((eng) => {
      const out = [], q = (s) => [...document.querySelectorAll(`.phones-chart ${s}`)];
      for (const v of q(".v")) {
        const n = v.querySelector("[data-v]");
        if (n ? !v.querySelector(".sw") || n.textContent !== n.dataset.v : v.textContent.trim()) out.push(`cell ${v.textContent}`);
        if (n && v.scrollWidth > v.clientWidth + 1) out.push(`cell too narrow ${n.textContent}`);
      }
      for (const r of q(".row")) {
        const b = [...r.querySelectorAll(".fill i")].map((i) => i.getBoundingClientRect().width / i.closest(".track").clientWidth);
        if (Math.abs(Math.max(...b) - 1) > 0.001) out.push("longest bar stops short");
      }
      if (eng !== "auto" && q(`.fill i:not(.${eng})`).length) out.push("wrong engine");
      if (new Set(q(".rows .ln").map((l) => l.offsetHeight)).size !== 1) out.push("row heights differ");
      return [...new Set(out)];
    }, e);
    bad.push(...faults.map((f) => `${m} ${e}: ${f}`));
    bad.push(...(await page.evaluate(audit, { phone, yellowInks: 0 })).map((b) => `${m} ${e}: ${b}`));
  }
  await page.click('[data-v="prefill"]');
  await page.click('[data-v="auto"]');
  for (const t of PHONE_TABS) {
    await page.click(`#tab-${t}`);
    if (await page.locator(".way:visible").count() !== 1) bad.push(`tab ${t}: expected 1 visible panel`);
    const hit = (await page.evaluate(() => document.body.innerText)).match(REMOVED_BENCH);
    if (hit) bad.push(`tab ${t}: removed wording ${hit[0]}`);
  }
  if (shots) await page.screenshot({ path: path.join(shots, `benchmarks-${theme}-${width}x${height}.png`), fullPage: true });
  await context.close();
  return bad;
}]);

for (const [reducedMotion, [width, height]] of [["no-preference", [1280, 800]], ["no-preference", [390, 844]], ["reduce", [390, 844]]]) cases.push([`page decodes on landing, ${reducedMotion} ${width}x${height}`, async () => {
  const { context, page, bad } = await open({ theme: "dark", viewport: { width, height }, reducedMotion });
  const early = await page.evaluate(() => { const c = document.querySelector("canvas.decoder"); if (!c) return null; const r = c.getBoundingClientRect(); return { w: r.width, h: r.height, vw: innerWidth, vh: innerHeight }; });
  if (reducedMotion === "reduce") { if (early) bad.push("the page decodes with reduced motion"); }
  else if (!early) bad.push("no decode on landing");
  else if (early.w !== early.vw || early.h !== early.vh) bad.push(`decode does not fill the screen: ${early.w}x${early.h} on ${early.vw}x${early.vh}`);
  await page.waitForTimeout(800);
  if (reducedMotion !== "reduce" && !await page.locator("canvas.decoder").count()) bad.push("decode ended before 0.8 s: it should hold");
  if (reducedMotion !== "reduce" && !await page.evaluate(() => document.querySelector(".gmark").classList.contains("dark") && /[▓▒░█#%/]/.test(document.querySelector(".stats .sc").textContent))) bad.push("the hero intro started under the decode");
  await page.waitForTimeout(1900);
  if (await page.locator("canvas.decoder").count()) bad.push("decode still on screen after 2.7 s");
  if (await page.evaluate(() => document.documentElement.classList.contains("decode"))) bad.push("the cover is still up");
  await context.close();
  return bad;
}]);

for (const [width, height] of [[360, 780], [768, 1024], [1280, 800]]) for (const theme of ["dark", "light"]) cases.push([`developer tabs ${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, viewport: { width, height }, reducedMotion: "reduce" });
  await page.waitForLoadState("networkidle");
  await context.addInitScript(() => { Object.defineProperty(navigator, "clipboard", { value: { writeText: async (t) => { window.copied = t; } } }); });
  await page.reload();
  await settle(page);
  if (await page.locator('.langs [role="tab"]').count() !== STACKS.length) bad.push("not four developer tabs");
  for (const way of STACKS) {
    await page.locator(`#tab-${way}`).click();
    if (await page.locator(`#tab-${way}`).getAttribute("aria-selected") !== "true") bad.push(`${way}: tab not selected`);
    const shown = await page.evaluate(() => [...document.querySelectorAll(".way")].filter((p) => !p.hidden && p.offsetParent).map((p) => p.id));
    if (shown.join() !== `way-${way}`) bad.push(`${way}: panels shown ${shown.join() || "none"}`);
    if (await page.locator(`#way-${way} .btn`).getAttribute("href") !== `docs.html#${way}`) bad.push(`${way}: the guide button opens the wrong stack`);
    const copies = page.locator(`#way-${way} .copy`);
    if (!await copies.count()) bad.push(`${way}: no copy buttons`);
    for (let i = 0; i < await copies.count(); i++) if (!await copies.nth(i).isVisible()) bad.push(`${way}: copy button ${i} hidden`);
    const last = copies.last();
    await last.click();
    if (!await last.locator("span").filter({ hasText: "Copied" }).waitFor({ timeout: 2000 }).then(() => true, () => false)) bad.push(`${way}: copy button did not say Copied`);
    const want = await last.evaluate((b) => b.parentElement.querySelector("code").textContent);
    if (await page.evaluate(() => window.copied) !== want) bad.push(`${way}: copied text is not the code`);
    bad.push(...(await page.evaluate(audit, { banned: BANNED.source, phone })).map((b) => `${way}: ${b}`));
    if (shots) await page.locator("#developers").screenshot({ path: path.join(shots, `dev-${way}-${theme}-${width}.png`) });
  }
  await context.close();
  return bad;
}]);

cases.push(["developer tabs work from the keyboard", async () => {
  const { context, page, bad } = await open({ theme: "dark" });
  const sel = () => page.evaluate(() => [document.querySelector('.langs [aria-selected="true"]').id, document.activeElement.id]);
  await page.locator("#tab-kotlin").focus();
  for (const [key, want] of [["ArrowRight", "tab-expo"], ["ArrowRight", "tab-flutter"], ["End", "tab-c"], ["ArrowRight", "tab-kotlin"], ["ArrowLeft", "tab-c"], ["Home", "tab-kotlin"]]) {
    await page.keyboard.press(key);
    const [on, focused] = await sel();
    if (on !== want || focused !== want) bad.push(`${key}: selected ${on}, focus on ${focused}, wanted ${want}`);
  }
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Tab");
  if (!await page.evaluate(() => document.activeElement.closest("#way-expo"))) bad.push("Tab from the tabs does not reach the open panel");
  const tabStops = await page.evaluate(() => [...document.querySelectorAll('.langs [role="tab"]')].filter((t) => t.tabIndex === 0).length);
  if (tabStops !== 1) bad.push(`${tabStops} tabs in the Tab order`);
  await context.close();
  return bad;
}]);

cases.push(["choosing a measurement refills the bars", async () => {
  const { context, page, bad } = await open({ theme: "dark", viewport: { width: 1280, height: 800 }, reducedMotion: "no-preference" });
  await settle(page);
  await page.locator(".ctl").evaluate((e) => e.scrollIntoView({ block: "start", behavior: "instant" }));
  await page.waitForTimeout(1800);
  bad.push(...chartFaults(await readChart(page), "decode", "model"));
  await page.locator('.ctl [data-v="prefill"]').click();
  await page.waitForTimeout(150);
  if (!await page.locator(".bars .row.run").count()) bad.push("bars do not refill");
  const mid = (await readChart(page)).map((r) => r.best).join();
  await page.waitForTimeout(1600);
  const end = await readChart(page);
  if (mid === end.map((r) => r.best).join()) bad.push("numbers do not scramble");
  if (await page.locator(".bars .row.run, .bars .wait").count()) bad.push("bars are still filling");
  bad.push(...chartFaults(end, "prefill", "model"));
  await page.locator('.ctl [data-v="ram"]').click();
  await page.waitForTimeout(100);
  await page.locator(".motion").click();
  await page.waitForTimeout(50);
  bad.push(...chartFaults(await readChart(page), "ram", "model").map((b) => `motion off mid-fill: ${b}`));
  await context.close();
  return bad;
}]);

for (const [width, height] of SIZES) for (const theme of ["dark", "light"]) cases.push([`docs ${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, url: "/docs.html", viewport: { width, height }, reducedMotion: "reduce" });
  await page.waitForLoadState("networkidle");
  await context.addInitScript(() => { Object.defineProperty(navigator, "clipboard", { value: { writeText: async (t) => { window.copied = t; } } }); });
  await page.reload();
  await settle(page);
  if (await bg(page) !== (theme === "dark" ? DARK : LIGHT)) bad.push("wrong theme");
  if (await page.locator("html").getAttribute("data-version") !== DOC_VERSION) bad.push(`docs.html data-version is not ${DOC_VERSION}`);
  const catalogRows = await page.locator("#catalog + p + table tbody tr").evaluateAll((rows) =>
    rows.map((row) => [...row.querySelectorAll("th, td")].map((cell) => cell.textContent.trim())),
  );
  if (catalogRows.length !== EXPECTED_CATALOG.length) bad.push(`docs catalog has ${catalogRows.length} rows, expected ${EXPECTED_CATALOG.length}`);
  else EXPECTED_CATALOG.forEach((want, i) => {
    if (catalogRows[i].join("|") !== want.join("|")) bad.push(`docs catalog row ${i}: got ${catalogRows[i].join("|")}, expected ${want.join("|")}`);
  });
  if ((await page.evaluate(() => document.body.innerText)).includes("smaller 18.5 GB file")) bad.push("obsolete Qwen4 note still in docs");
  for (const stack of STACKS) {
    await page.locator(`#tab-${stack}`).click();
    const at = await page.evaluate(() => ({ ways: [...document.querySelectorAll(".way")].filter((w) => w.checkVisibility()).map((w) => w.id).join(), hash: location.hash, samples: [...new Set([...document.querySelectorAll(".alt")].filter((a) => a.checkVisibility()).map((a) => a.dataset.for))].join() }));
    if (at.ways !== `way-${stack}` || at.hash !== `#${stack}` || at.samples !== stack) bad.push(`${stack}: ${JSON.stringify(at)}`);
    if (await page.locator(`#way-${stack} .how > li`).count() !== 3) bad.push(`${stack}: not three steps`);
    const copy = page.locator(`#way-${stack} .copy`).last();
    await copy.click();
    await copy.locator("span").filter({ hasText: "Copied" }).waitFor({ timeout: 2000 }).catch(() => bad.push(`${stack}: copy button did not say Copied`));
    if (await page.evaluate(() => window.copied) !== await copy.evaluate((b) => b.parentElement.querySelector("code").textContent)) bad.push(`${stack}: copied text is not the code`);
    bad.push(...(await page.evaluate(audit, { phone, yellowInks: 0 })).map((b) => `${stack}: ${b}`));
    if (shots) await page.screenshot({ path: path.join(shots, `docs-${stack}-${theme}-${width}.png`), fullPage: true });
  }
  await context.close();
  return bad;
}]);

for (const width of [390, 1280]) cases.push([`docs outline has one marker at ${width}`, async () => {
  const { context, page, bad } = await open({ theme: "dark", url: "/docs.html#flutter", viewport: { width, height: 800 }, reducedMotion: "reduce" });
  await page.waitForLoadState("networkidle");
  const marked = () => page.evaluate(() => ({ now: [...document.querySelectorAll(".toc [aria-current]")].map((a) => a.hash.slice(1)), group: document.querySelector(".toc > ul > .on > a").hash.slice(1) }));
  const top = async () => { await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" })); await page.waitForTimeout(80); };
  if ((await marked()).now.join() !== "flutter") bad.push(`#flutter marks ${(await marked()).now}`);
  for (const stack of STACKS) {
    await top();
    await page.locator(`#tab-${stack}`).click();
    if ((await marked()).now.join() !== stack) bad.push(`tab ${stack} marks ${(await marked()).now}`);
    if (width > 960) {
      await page.locator("#tab-kotlin").click();
      await page.locator(`.toc a[href="#${stack}"]`).click();
      await page.waitForTimeout(80);
      if (await page.locator(`#tab-${stack}`).getAttribute("aria-selected") !== "true") bad.push(`outline ${stack} does not choose the tab`);
    }
    const height = await page.evaluate(() => document.documentElement.scrollHeight);
    for (let y = 0; y < height; y += 700) {
      await page.evaluate((y) => scrollTo({ top: y, behavior: "instant" }), y);
      await page.waitForTimeout(40);
      const m = await marked();
      if (m.now.length !== 1 || (m.group === "quickstart" ? m.now[0] !== stack : STACKS.includes(m.now[0]))) bad.push(`${stack} at ${y}: ${m.group} marks ${m.now}`);
    }
  }
  await context.close();
  return bad;
}]);

cases.push(["docs decode is short and motion is remembered", async () => {
  const { context, page, bad } = await open({ theme: "dark", url: "/docs.html" });
  if (!await page.locator("canvas.decoder").count()) bad.push("no decode on the docs page");
  await page.waitForTimeout(1900);
  if (await page.locator("canvas.decoder").count()) bad.push("decode still on screen after 1.9 s");
  await page.locator(".motion").click();
  await page.goto(`${origin}/`);
  if (await page.evaluate(() => document.documentElement.dataset.motion) !== "off") bad.push("motion off does not carry over from the docs");
  await context.close();
  return bad;
}]);

for (const reducedMotion of ["no-preference", "reduce"]) cases.push([`motion with ${reducedMotion}`, async () => {
  const { context, page, bad } = await open({ theme: "dark", viewport: { width: 1280, height: 800 }, reducedMotion });
  const state = () => page.evaluate(() => document.documentElement.dataset.motion);
  await page.waitForTimeout(5000);
  const clean = () => page.evaluate(() => !document.querySelector(".gmark").classList.contains("glitching") && !document.querySelector(".gmark").classList.contains("dark"));
  if (!await clean()) bad.push("the mark has not settled 5 s after load");
  const nums = await page.evaluate(() => [...document.querySelectorAll(".stats .sc")].map((e) => e.textContent).join("|"));
  const byName = Object.fromEntries(models.map((m) => [m.name, m]));
  if (nums !== [shownAs(byName["Gemma 4 E2B"].npu.prefill, "prefill"), shownAs(byName["LFM3-1.7B"].npu.decode, "decode"), shownAs(byName["LFM3-1.7B"].npu.ram, "ram")].join("|")) bad.push(`hero numbers did not settle: ${nums}`);
  if (reducedMotion === "reduce") {
    if (await state() !== "off") bad.push("motion is on with reduced motion");
    if (!await page.locator(".motion").isDisabled()) bad.push("motion button is enabled with reduced motion");
  } else {
    if (await state() !== "on") bad.push("motion is not on by default");
    await page.locator("#how .rig").scrollIntoViewIfNeeded();
    await page.waitForTimeout(400);
    const a = await page.locator(".rig [data-o=t]").textContent();
    await page.waitForTimeout(500);
    const b = await page.locator(".rig [data-o=t]").textContent();
    if (a === b) bad.push(`the prefill timer does not run: ${a}`);
    await page.locator(".rig [data-step='1']").click();
    await page.waitForTimeout(6000);
    if (await page.locator(".rig [data-step='1']").getAttribute("aria-pressed") !== "true") bad.push("a clicked step does not stay chosen");
    await page.locator(".motion").click();
    if (await state() !== "off") bad.push("motion button does not turn motion off");
    await page.reload();
    if (await state() !== "off") bad.push("motion off is not remembered");
    if (!await clean()) bad.push("the mark glitches with motion off");
  }
  await context.close();
  return bad;
}]);

cases.push(["how it works keeps locked height and draft speed", async () => {
  const { context, page, bad } = await open({ theme: "dark", viewport: { width: 1280, height: 800 }, reducedMotion: "reduce" });
  await settle(page);
  const heights = [];
  for (const i of [0, 1, 0]) {
    await page.click(`#how [data-step="${i}"]`);
    heights.push(await page.evaluate(() => `${document.querySelector("#how .rig").getBoundingClientRect().height}/${document.querySelector("#how").getBoundingClientRect().height}`));
  }
  if (new Set(heights).size !== 1) bad.push(`#how height moves: ${heights.join(", ")}`);
  const howText = await page.locator("#how").textContent();
  if (!howText?.includes("46.7 tok/s")) bad.push("missing 46.7 tok/s draft figure in #how");
  if (/41\.0/.test(howText ?? "")) bad.push("stale 41.0 figure in #how");
  await context.close();
  return bad;
}]);

cases.push(["stepper and phone screens are in place", async () => {
  const { context, page, bad } = await open({ theme: "dark" });
  const n = await page.evaluate(() => ({
    steps: document.querySelectorAll(".rig [data-step]").length,
    panes: document.querySelectorAll(".rig [data-pane]").length,
    phones: [...document.querySelectorAll("#app .ph")].map((e) => [e.dataset.ph, e.getAttribute("role"), (e.getAttribute("aria-label") ?? "").length, e.querySelector(".pin").getAttribute("aria-hidden")]),
    images: document.querySelectorAll("#app img").length,
    btabs: document.querySelectorAll(".bench [data-bstep]").length,
    bpanes: [...document.querySelectorAll(".bench [data-bpane]")].map((p) => p.hidden),
  }));
  if (n.btabs !== 3 || n.bpanes.join() !== "false,true,true") bad.push(`Aegon Bench has ${n.btabs} tabs, panes hidden ${n.bpanes}`);
  if (n.steps !== 2 || n.panes !== 2) bad.push(`stepper has ${n.steps} steps and ${n.panes} panes, expected 2`);
  if (n.phones.map((p) => p[0]).join() !== "setup,live,results,chat") bad.push(`phone screens: ${n.phones.map((p) => p[0])}`);
  for (const [name, role, label, hidden] of n.phones) if (role !== "img" || label < 40 || hidden !== "true") bad.push(`${name}: needs role img, a description and hidden insides`);
  if (n.images) bad.push(`${n.images} images left in Aegon Bench`);
  await context.close();
  return bad;
}]);

for (const [width, height] of [[390, 844], [1280, 800]]) for (const theme of ["dark", "light"]) cases.push([`animations mid-frame ${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, viewport: { width, height }, isMobile: phone, hasTouch: phone });
  await settle(page);
  const center = (sel) => page.locator(sel).evaluate((e) => e.scrollIntoView({ block: "center", behavior: "instant" }));
  await center(".rig");
  await page.locator(".rig [data-step='1']").click();
  let guesses = 0, kept = 0;
  for (let i = 0; i < 10; i++) {
    await page.waitForTimeout(180);
    const s = await page.evaluate(() => [document.querySelectorAll(".rig .t.g").length, document.querySelectorAll(".rig .t.ok").length]);
    guesses += s[0]; kept += s[1];
    bad.push(...await page.evaluate(audit, { banned: BANNED.source, phone }));
  }
  if (!guesses || !kept) bad.push(`decode shows no guesses (${guesses}) or kept words (${kept})`);
  const TAB = { setup: 0, live: 0, results: 1, chat: 2 };
  for (const [name, waits] of [["setup", [300, 1300, 1300, 1300]], ["live", [400, 2000, 3000, 3000, 3000]], ["results", [500, 1200, 1500]], ["chat", [700, 700, 700, 900, 2000, 2000, 2000]]]) {
    await center(".bench");
    if (name !== "live") await page.locator(`.bench [data-bstep='${TAB[name]}']`).click();
    else await page.locator('[data-ph="live"]:not([hidden])').waitFor({ timeout: 9000 }).catch(() => bad.push("the run test step does not move on from setup to running"));
    if (await page.locator(`[data-ph="${name}"]`).isHidden()) bad.push(`${name} is hidden on its own tab`);
    await center(`[data-ph="${name}"]`);
    const seen = new Set();
    for (const w of waits) {
      await page.waitForTimeout(w);
      seen.add(await page.locator(`[data-ph="${name}"] .pin`).evaluate((e) => e.innerText));
      bad.push(...await page.evaluate(audit, { banned: BANNED.source, phone }));
    }
    if (seen.size < 2) bad.push(`${name} screen does not move`);
  }
  if (shots) await page.locator("#app").screenshot({ path: path.join(shots, `app-${theme}-${width}.png`) });
  await context.close();
  return bad.filter((b) => !/^text leaves .*: h[1-3]\.gl /.test(b));
}]);

cases.push(["phone screens with reduced motion", async () => {
  const { context, page, bad } = await open({ theme: "dark", viewport: { width: 1280, height: 800 }, reducedMotion: "reduce" });
  await settle(page);
  for (const name of ["live", "results", "chat"]) {
    await page.locator(`.bench [data-bstep='${{ live: 0, results: 1, chat: 2 }[name]}']`).click();
    const el = page.locator(`[data-ph="${name}"]`);
    if (await el.isHidden()) bad.push(`${name} is hidden with reduced motion`);
    await el.evaluate((e) => e.scrollIntoView({ block: "center", behavior: "instant" }));
    const a = await el.locator(".pin").evaluate((e) => e.innerText);
    await page.waitForTimeout(700);
    if (a !== await el.locator(".pin").evaluate((e) => e.innerText)) bad.push(`${name} moves with reduced motion`);
  }
  const f = await page.evaluate(() => ({
    ticks: document.querySelectorAll('[data-ph="setup"] .tile.on').length,
    model: document.querySelector('[data-ph="setup"] .mrow.sel b').textContent,
    rate: document.querySelector('[data-ph="live"] [data-o="rate"]').textContent,
    decode: [...document.querySelectorAll('[data-ph="results"] [data-g="decode"] .gb b')].map((b) => b.textContent).join(),
    line: document.querySelector('[data-ph="chat"] [data-o="line"]').textContent,
    stats: !document.querySelector('[data-ph="chat"] [data-o="stats"]').hidden,
    rig: [document.querySelectorAll(".rig .t.ok").length, document.querySelectorAll(".rig .t.no").length],
  }));
  if (f.ticks !== 2 || f.model !== "gemma-4-e2b") bad.push(`setup final frame: ${f.ticks} ticked, ${f.model}`);
  if (f.rate !== "24.17") bad.push(`running final frame shows ${f.rate}`);
  if (f.decode !== "25.21,24.17") bad.push(`results final frame shows ${f.decode}`);
  if (!f.stats || !/tok · 25\.21 tok\/s · HEXAGON$/.test(f.line)) bad.push(`chat final frame: ${f.line}`);
  bad.push(...await page.evaluate(audit, { banned: BANNED.source, phone: false }));
  await page.locator(".rig").evaluate((e) => e.scrollIntoView({ block: "center", behavior: "instant" }));
  await page.locator(".rig [data-step='1']").click();
  const rig = await page.evaluate(() => [document.querySelectorAll(".rig .t.ok").length, document.querySelectorAll(".rig .t.no").length]);
  if (!rig[0] || !rig[1]) bad.push(`decode static frame shows no kept or dropped words: ${rig}`);
  await context.close();
  return bad;
}]);

cases.push(["shared footer matches across all pages", async () => {
  const feet = new Set(), bad = [];
  for (const name of ["index", "benchmarks", "docs"]) {
    const { context, page, bad: pbad } = await open({ theme: "dark", url: `/${name}.html`, reducedMotion: "reduce" });
    await settle(page);
    const f = await page.evaluate(() => {
      const e = document.querySelector("footer");
      return { html: e.innerHTML, links: [...e.querySelectorAll("a")].map((x) => x.textContent).join("|"), stray: document.querySelectorAll("main .links").length };
    });
    feet.add(f.html);
    if (f.links !== EXPECTED_FOOTER) bad.push(`${name} footer links: ${f.links}`);
    if (f.stray) bad.push(`${name} has stray main .links`);
    bad.push(...pbad);
    await context.close();
  }
  if (feet.size !== 1) bad.push("footer differs between index, benchmarks and docs");
  return bad;
}]);

cases.push(["theme toggle", async () => {
  const { context, page, bad } = await open({ colorScheme: "light" });
  if (await bg(page) !== DARK) bad.push("does not start dark when the system is light");
  await page.locator(".toggle").click();
  if (await bg(page) !== LIGHT) bad.push("toggle does not switch to light");
  await page.waitForLoadState("networkidle");
  await page.reload();
  if (await bg(page) !== LIGHT) bad.push("light is not remembered");
  await page.keyboard.press("Tab");
  if (!await page.locator(".skip").evaluate((e) => e === document.activeElement && e.getBoundingClientRect().top >= 0)) bad.push("skip link is not first or not visible on focus");
  await page.locator(".toggle").focus();
  await page.keyboard.press("Enter");
  if (await bg(page) !== DARK) bad.push("toggle does not work from the keyboard");
  await context.close();
  return bad;
}]);
for (const theme of ["dark", "light"]) cases.push([`first frames ${theme}`, async () => {
  const { context, page, bad } = await open({ theme, colorScheme: theme === "dark" ? "light" : "dark" });
  await page.route(/\.(css|js)$/, async (r) => { await new Promise((ok) => setTimeout(ok, 500)); await r.continue(); });
  await page.waitForLoadState("networkidle");
  const cdp = await context.newCDPSession(page);
  const frames = [];
  cdp.on("Page.screencastFrame", (f) => { frames.push(f.data); cdp.send("Page.screencastFrameAck", { sessionId: f.sessionId }).catch(() => {}); });
  await cdp.send("Page.startScreencast", { format: "png", everyNthFrame: 1 });
  await page.reload();
  await page.waitForTimeout(1200);
  await cdp.send("Page.stopScreencast");
  const reader = await context.newPage();
  const levels = await reader.evaluate(async (frames) => {
    const out = [];
    for (const f of frames) {
      const img = new Image(); img.src = `data:image/png;base64,${f}`; await img.decode();
      const c = new OffscreenCanvas(1, 1).getContext("2d"); c.drawImage(img, 4, img.height / 2, 1, 1, 0, 0, 1, 1);
      out.push(c.getImageData(0, 0, 1, 1).data[0]);
    }
    return out;
  }, frames);
  if (!levels.length) bad.push("no frames captured");
  if (levels.some((v) => (theme === "dark" ? v > 60 : v < 200))) bad.push(`wrong-theme frame: ${levels}`);
  await context.close();
  return bad;
}]);

cases.push(["docs and index use uniform -XS/-S/-M/-L model URLs and filenames", async () => {
  const bad = [];
  const docsHtml = fs.readFileSync(path.join(site, "docs.html"), "utf8");
  const indexHtml = fs.readFileSync(path.join(site, "index.html"), "utf8");
  const wantUrl = "https://huggingface.co/AegonInfer/Qwen3.5-2B-XS-aegon/resolve/main/Qwen3.5-2B-XS.aegon";
  if (!docsHtml.includes(wantUrl)) bad.push(`docs.html missing ${wantUrl}`);
  if (!indexHtml.includes('"Qwen3.5-2B-XS.aegon"')) bad.push('index.html missing "Qwen3.5-2B-XS.aegon"');
  for (const name of ["index.html", "benchmarks.html", "docs.html"]) {
    const html = fs.readFileSync(path.join(site, name), "utf8");
    if (/-q4\.aegon|-fitq\.aegon/.test(html)) bad.push(`${name} contains stale -q4.aegon or -fitq.aegon`);
    if (html.includes("azaeldrm.github.io")) bad.push(`${name} contains stale azaeldrm.github.io URL`);
    if (!html.includes('property="og:image" content="https://aegoninfer.dev/assets/og.jpg"')) bad.push(`${name} missing aegoninfer.dev og:image`);
  }
  return bad;
}]);

cases.push(["marks are the design's files", async () => {
  const html = fs.readFileSync(path.join(site, "index.html"), "utf8");
  return [["mark-s", "dragon-b-small"], ["lockup", "lockup-b"], ["mark-b", "dragon-b"]].flatMap(([id, file]) => {
    const shapes = (s) => s.match(/ (?:points|d|fill|fill-rule)="[^"]+"/g).join();
    const inline = html.match(new RegExp(`<symbol id="${id}"[^>]*>([\\s\\S]*?)</symbol>`))[1];
    const source = fs.readFileSync(path.join(site, `assets/mark/${file}.svg`), "utf8").replace(/^<svg[^>]*>/, "");
    return shapes(inline) === shapes(source) ? [] : [`inline ${id} differs from ${file}.svg`];
  });
}]);

await new Promise((ok, no) => server.once("error", no).listen(port, "127.0.0.1", ok));
let failed = 0;
const queue = [...cases];
try {
  await Promise.all(Array.from({ length: 6 }, async () => {
    for (let c; (c = queue.shift());) {
      let bad;
      try { bad = [...new Set(await c[1]())]; } catch (e) { bad = [`check crashed: ${e.message.split("\n")[0]}`]; }
      if (bad.length) failed++;
      console.log(`${bad.length ? "FAIL" : "ok  "} ${c[0]}${bad.slice(0, 12).map((b) => `\n       ${b}`).join("")}`);
    }
  }));
} finally {
  await browser.close();
  server.close();
}
console.log(`\n${cases.length - failed} of ${cases.length} cases passed`);
process.exit(failed ? 1 : 0);
