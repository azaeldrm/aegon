import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
const home = process.env.HOME;
const { chromium } = createRequire(import.meta.url)(`${home}/.npm/_npx/e41f203b7505f1fb/node_modules/playwright`);
const browser = await chromium.launch({ executablePath: `${home}/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome` });
const base = process.env.BASE ?? "http://localhost:8788/";
const out = path.resolve(process.argv[2]);
fs.mkdirSync(out, { recursive: true });
const only = process.argv[3];
const errors = [];
for (const [w, h] of [[1280, 800], [390, 844]]) for (const theme of ["dark", "light"]) {
  const tag = `${theme}-${w}`;
  if (only && !tag.includes(only)) continue;
  const phone = w < 600;
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, isMobile: phone, hasTouch: phone, deviceScaleFactor: 1 });
  await ctx.addInitScript((t) => localStorage.setItem("aegon-theme", t), theme);
  const page = await ctx.newPage();
  page.on("console", (m) => { if (["error", "warning"].includes(m.type())) errors.push(`${tag} console: ${m.text()}`); });
  page.on("pageerror", (e) => errors.push(`${tag} page error: ${e.message}`));
  const t0 = Date.now();
  await page.goto(base);
  const at = async (ms, name, sel = ".top") => {
    const wait = ms - (Date.now() - t0);
    if (wait > 0) await page.waitForTimeout(wait);
    await page.locator(sel).screenshot({ path: path.join(out, `${tag}-${name}.png`) });
  };
  for (const ms of [120, 260, 420, 640, 1600]) await at(ms, `boot-${ms}`);
  await page.locator("#benchmarks .speeds").scrollIntoViewIfNeeded();
  await page.evaluate(() => scrollBy(0, -120));
  let s0 = Date.now();
  for (const ms of [120, 350, 1700]) { const d = ms - (Date.now() - s0); if (d > 0) await page.waitForTimeout(d); await page.locator(".speeds").screenshot({ path: path.join(out, `${tag}-speeds-${ms}.png`) }); }
  await page.locator(".speeds summary").nth(1).click();
  await page.waitForTimeout(20);
  await page.locator(".speeds details").nth(1).screenshot({ path: path.join(out, `${tag}-tear-a.png`) });
  await page.waitForTimeout(400);
  await page.locator(".speeds details").nth(1).screenshot({ path: path.join(out, `${tag}-tear-settled.png`) });
  await page.locator(".rig").scrollIntoViewIfNeeded();
  const plan = { 0: [650, 820, 1050, 2000], 1: [300, 900, 1500, 2600], 2: [600, 1000, 1500, 2200, 3500] };
  for (const [step, times] of Object.entries(plan)) {
    await page.locator(`.rig [data-step="${step}"]`).click();
    const c0 = Date.now();
    for (const ms of times) { const d = ms - (Date.now() - c0); if (d > 0) await page.waitForTimeout(d); await page.locator(".rig").screenshot({ path: path.join(out, `${tag}-step${step}-${ms}.png`) }); }
  }
  const phones = { setup: [100, 1600, 2600, 3500], live: [200, 2500, 6000, 8500, 12500, 16500, 23000], results: [300, 1300, 2700, 5000], chat: [1000, 1500, 2300, 3300] };
  for (const [name, times] of Object.entries(phones)) {
    const el = page.locator(`[data-ph="${name}"]`);
    await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" }));
    await page.waitForTimeout(60);
    await el.evaluate((e) => e.scrollIntoView({ block: "center", behavior: "instant" }));
    const p0 = Date.now();
    for (const ms of times) { const d = ms - (Date.now() - p0); if (d > 0) await page.waitForTimeout(d); await el.screenshot({ path: path.join(out, `${tag}-${name}-${ms}.png`) }); }
  }
  await page.locator(".motion").click();
  for (const name of Object.keys(phones)) {
    const el = page.locator(`[data-ph="${name}"]`);
    await el.evaluate((e) => e.scrollIntoView({ block: "center", behavior: "instant" }));
    await el.screenshot({ path: path.join(out, `${tag}-${name}-static.png`) });
  }
  await page.locator(".rig").evaluate((e) => e.scrollIntoView({ block: "center", behavior: "instant" }));
  await page.locator('.rig [data-step="2"]').click();
  await page.locator(".rig").screenshot({ path: path.join(out, `${tag}-step2-static.png`) });
  await page.locator(".motion").click();
  await page.screenshot({ path: path.join(out, `${tag}-full.png`), fullPage: true });
  await ctx.close();
}
if (process.env.TEAR) {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await ctx.newPage();
  await page.goto(base);
  await page.waitForFunction(() => { const g = document.querySelector(".gmark"); return g.classList.contains("glitching") && performance.now() > 3000; }, null, { timeout: 15000, polling: "raf" });
  await page.locator(".gmark").screenshot({ path: path.join(out, "dark-1280-tear-mark.png") });
  await page.waitForTimeout(400);
  await page.locator(".gmark").screenshot({ path: path.join(out, "dark-1280-tear-mark-after.png") });
  await ctx.close();
}
await browser.close();
console.log(errors.length ? errors.join("\n") : "no console errors");
