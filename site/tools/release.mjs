import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const [apk, version] = process.argv.slice(2);
if (!apk || !/^\d+\.\d+\.\d+[\w.-]*$/.test(version ?? "")) {
  console.error("Usage: node tools/release.mjs <apk> <version>   (version like 0.3.0)");
  process.exit(1);
}
const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const page = path.join(site, "index.html");
const benchPage = path.join(site, "benchmarks.html");
const docsPage = path.join(site, "docs.html");
const data = fs.readFileSync(apk);
const name = `aegon-bench-${version}.apk`;
const values = {
  version,
  size: `${(data.length / 1e6).toFixed(1)} MB`,
  bytes: data.length.toLocaleString("en-US"),
  sha256: crypto.createHash("sha256").update(data).digest("hex"),
};

const docs = fs.readFileSync(docsPage, "utf8");
const documented = docs.match(/<html [^>]*data-version="([^"]+)"/)?.[1];
if (!documented) throw new Error("docs.html does not say which version it documents; nothing was changed");

let html = fs.readFileSync(page, "utf8");
const bench = fs.readFileSync(benchPage, "utf8");
if (documented !== version) html = html.replaceAll(documented, version);
const swap = (pattern, replacement, what, required = true) => {
  let n = 0;
  html = html.replace(pattern, (_, before) => { n++; return before + replacement; });
  if (required && !n) throw new Error(`index.html has no place for the ${what}; nothing was changed`);
};
for (const [key, value] of Object.entries(values)) swap(new RegExp(`(data-release="${key}">)[^<]*`, "g"), value, key, false);
swap(/(data-release-link href=")[^"]*/g, `downloads/${name}`, "download link", true);

fs.mkdirSync(path.join(site, "downloads"), { recursive: true });
fs.writeFileSync(path.join(site, "downloads", name), data);
fs.writeFileSync(page, html);
if (documented !== version) {
  fs.writeFileSync(benchPage, bench.replaceAll(documented, version));
  fs.writeFileSync(docsPage, docs.replaceAll(documented, version));
}
console.log(`downloads/${name}\n${values.size} (${values.bytes} bytes)\nsha256 ${values.sha256}`);
