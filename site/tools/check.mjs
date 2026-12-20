// Browser checks for the site. Serves it on 127.0.0.1:8798 (PORT) at / and /aegon/, then stops.
//   node tools/check.mjs [--shots <dir>]
// PLAYWRIGHT = path to a playwright package, CHROME = path to a Chrome binary.
import crypto from "node:crypto";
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

const SIZES = [[360, 780], [390, 844], [768, 1024], [1024, 768], [1280, 800], [1440, 900], [1920, 1080]];
const BANNED = /gguf|\bpack(s|ed|ing|er)?\b|keep raw|q2_m|hugging\s*face|\bfastest\b|\bbeats?\b/i;
const TYPES = { html: "text/html; charset=utf-8", css: "text/css", js: "text/javascript", svg: "image/svg+xml", webp: "image/webp", woff2: "font/woff2", apk: "application/vnd.android.package-archive", txt: "text/plain" };

const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, origin).pathname).replace(/^\/aegon\//, "/");
  if (p.endsWith("/")) p += "index.html";
  const file = path.join(site, p);
  if (!file.startsWith(site + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) { res.writeHead(404).end(); return; }
  res.writeHead(200, { "content-type": TYPES[path.extname(file).slice(1)] ?? "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});

// Runs in the page: layout, colour and wording problems as a list of strings.
function audit({ banned, phone }) {
  const bad = [];
  const root = document.documentElement;
  const name = (e) => `${e.tagName.toLowerCase()}${typeof e.className === "string" && e.className ? "." + e.className.split(" ")[0] : ""} "${(e.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 30)}"`;
  const shown = (e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && !e.closest(".vh, .skip, .sprite");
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
      if (!e.closest("pre")) {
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
  if (yellowInk < 4) bad.push(`only ${yellowInk} inks found on yellow, expected the two yellow buttons`);

  if (phone) for (const e of document.querySelectorAll("a, button")) {
    if (!shown(e) || (e.tagName === "A" && e.closest("p, caption"))) continue; // links inside sentences are exempt
    const r = e.getBoundingClientRect();
    if (r.width < 43.5 || r.height < 43.5) bad.push(`touch target ${r.width.toFixed(0)}x${r.height.toFixed(0)}: ${name(e)}`);
  }
  for (const i of document.images) {
    if (!i.alt || !i.getAttribute("width") || !i.getAttribute("height")) bad.push(`image without alt or size: ${i.src}`);
    if (shown(i) && !i.naturalWidth) bad.push(`image not loaded: ${i.src}`);
  }
  const words = [document.title, document.body.innerText, ...[...document.querySelectorAll("[content], [alt], [aria-label], [title]")].flatMap((e) => ["content", "alt", "aria-label", "title"].map((k) => e.getAttribute(k) ?? ""))].join("\n").replaceAll("aegon_pack_file()", "");
  const hit = words.match(new RegExp(banned, "i"));
  if (hit) bad.push(`banned wording: ${hit[0]}`);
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
  // scroll through so the lazy images load the way they do for a reader
  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  for (let y = 0; y < height; y += 600) { await page.evaluate((y) => scrollTo({ top: y, behavior: "instant" }), y); await page.waitForTimeout(30); }
  await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" }));
  await page.waitForLoadState("networkidle");
  await page.evaluate(async () => { await document.fonts.ready; for (const i of document.images) if (i.offsetParent) await i.decode(); });
};

const cases = [];
for (const [width, height] of SIZES) for (const theme of ["dark", "light"]) cases.push([`${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, viewport: { width, height }, isMobile: phone, hasTouch: phone });
  await settle(page);
  if (await bg(page) !== (theme === "dark" ? DARK : LIGHT)) bad.push("wrong theme");
  bad.push(...await page.evaluate(audit, { banned: BANNED.source, phone }));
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
  for (const s of await page.locator("section, h1, h2, h3:not(details *), .tbl, pre, footer").all()) if (!await s.isVisible()) bad.push("hidden content");
  for (const d of await page.locator("details").all()) { // these must open without JavaScript
    await d.locator("summary").click();
    if (!await d.locator(".modes").isVisible()) bad.push("a model does not open");
  }
  if (await page.locator("body").evaluate((b) => getComputedStyle(b).backgroundColor) !== DARK) bad.push("not dark");
  await context.close();
  return bad;
}]);

for (const base of ["/", "/aegon/"]) cases.push([`links and download under ${base}`, async () => {
  const { context, page, bad } = await open({ url: base });
  await settle(page);
  const links = await page.evaluate(() => [...document.querySelectorAll("a[href]")].map((a) => ({ raw: a.getAttribute("href"), full: a.href })));
  // The source link is the only one allowed to leave the site. It is not fetched: the repository may still be private.
  const source = "https://github.com/azaeldrm/aegon";
  const own = links.filter((l) => l.raw !== source);
  for (const { raw, full } of own) {
    if (!full.startsWith(origin + base)) bad.push(`link leaves ${base}: ${raw}`);
    if (raw.startsWith("#") && !await page.locator(`[id="${raw.slice(1)}"]`).count()) bad.push(`no target for ${raw}`);
    if (!raw.startsWith("#") && (await context.request.get(full)).status() !== 200) bad.push(`dead link ${raw}`);
  }
  const apk = await (await context.request.get(await page.locator("[data-release-link]").first().evaluate((a) => a.href))).body();
  if (crypto.createHash("sha256").update(apk).digest("hex") !== await page.locator('[data-release="sha256"]').textContent()) bad.push("the download does not match the SHA-256 on the page");
  if (apk.length.toLocaleString("en-US") !== await page.locator('[data-release="bytes"]').textContent()) bad.push("the download does not match the size on the page");
  await context.close();
  return bad;
}]);

cases.push(["charts match benchmarks.json", async () => {
  const run = spawnSync(process.execPath, [path.join(site, "tools/benchmarks.mjs"), "--check"], { encoding: "utf8" });
  return run.status === 0 ? [] : [run.stderr.trim()];
}]);

for (const [width, height] of [[360, 780], [768, 1024], [1280, 800]]) for (const theme of ["dark", "light"]) cases.push([`speeds opened ${theme} ${width}x${height}`, async () => {
  const phone = width < 600;
  const { context, page, bad } = await open({ theme, viewport: { width, height }, reducedMotion: "reduce" });
  await settle(page);
  const rows = page.locator(".speeds summary"), count = await rows.count();
  if (!count) bad.push("no models");
  bad.push(...await page.evaluate(() => [...document.querySelectorAll(".stats div")].flatMap((d) => {
    const text = document.createRange(); text.selectNodeContents(d.querySelector("dd"));
    const v = text.getBoundingClientRect(), l = d.querySelector("dt").getBoundingClientRect();
    return v.right > l.left && v.left < l.right && v.bottom > l.top + 1 && v.top < l.bottom - 1 ? [`headline number runs into its label: ${d.querySelector("dd").textContent}`] : [];
  })));
  for (let i = 0; i < count; i++) {
    await rows.nth(i).click();
    if (await page.locator(".speeds [open]").count() !== 1) bad.push(`row ${i}: not exactly one model open`);
    bad.push(...await page.evaluate(audit, { banned: BANNED.source, phone }));
    if (shots && i === 2) await page.locator("#benchmarks").screenshot({ path: path.join(shots, `speeds-${theme}-${width}.png`) });
  }
  await context.close();
  return bad;
}]);

for (const [width, height] of [[390, 844], [1440, 900]]) for (const reducedMotion of ["no-preference", "reduce"]) cases.push([`ripple ${width}x${height}, motion ${reducedMotion}`, async () => {
  const { context, page, bad } = await open({ theme: "dark", viewport: { width, height }, reducedMotion });
  const lit = () => page.evaluate(() => document.querySelector(".ripple")?.toDataURL() ?? null);
  await page.waitForTimeout(1200);
  const first = await lit();
  await page.waitForTimeout(500);
  const second = await lit();
  if (reducedMotion === "reduce") { if (first !== null) bad.push("the ripple runs with reduced motion"); }
  else {
    if (!first || first === second) bad.push("the ripple does not move");
    await page.locator("#developers").scrollIntoViewIfNeeded();
    await page.waitForTimeout(900);
    const away = await lit();
    await page.waitForTimeout(300);
    if (away !== await lit()) bad.push("the ripple keeps drawing off screen");
  }
  await context.close();
  return bad;
}]);

cases.push(["ripple ends before the next one", async () => {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  await page.addInitScript(() => { // step the clock by hand
    let t = 0, queue = [];
    performance.now = () => t;
    window.requestAnimationFrame = (f) => queue.push(f);
    window.cancelAnimationFrame = () => { queue = []; };
    window.stepTo = (ms) => { while (t < ms) { t += 20; const run = queue; queue = []; run.forEach((f) => f(t)); } };
  });
  await page.goto(origin + "/");
  await page.waitForSelector(".ripple");
  await page.waitForTimeout(200);
  const bad = await page.evaluate(() => {
    const c = document.querySelector(".ripple"), still = [];
    const copy = new OffscreenCanvas(c.width, c.height).getContext("2d", { willReadFrequently: true });
    for (let ms = 100; ms <= 9200; ms += 100) {
      stepTo(ms);
      copy.clearRect(0, 0, c.width, c.height); copy.drawImage(c, 0, 0);
      if (!copy.getImageData(0, 0, c.width, c.height).data.some((v) => v)) still.push(ms);
    }
    const quiet = still.filter((ms) => ms < 4500).length * 100;
    const moves = !still.includes(500) && !still.includes(5100);
    return [...(moves ? [] : ["no ripple at 0.5 s or 5.1 s"]), ...(quiet >= 2000 ? [] : [`only ${quiet} ms still between ripples`])];
  });
  await context.close();
  return bad;
}]);

cases.push(["theme toggle", async () => {
  const { context, page, bad } = await open({ colorScheme: "light" });
  if (await bg(page) !== DARK) bad.push("does not start dark when the system is light");
  await page.locator(".toggle").click();
  if (await bg(page) !== LIGHT) bad.push("toggle does not switch to light");
  await page.waitForLoadState("networkidle"); // a reload would cancel the light backdrops mid-request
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

// Slow the CSS and JS down, reload, and look at every frame Chrome paints.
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

cases.push(["marks are the design's files", async () => {
  const html = fs.readFileSync(path.join(site, "index.html"), "utf8");
  return [["mark-s", "dragon-b-small"], ["lockup", "lockup-b"]].flatMap(([id, file]) => {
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
