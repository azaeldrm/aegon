// Put an APK into the site and write its version, size and SHA-256 into index.html.
//   node tools/release.mjs <apk> <version>
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const [apk, version] = process.argv.slice(2);
if (!apk || !/^\d+\.\d+\.\d+[\w.-]*$/.test(version ?? "")) {
  console.error("Usage: node tools/release.mjs <apk> <version>   (version like 0.1.0)");
  process.exit(1);
}
const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const page = path.join(site, "index.html");
const data = fs.readFileSync(apk);
const name = `aegon-bench-${version}.apk`;
const values = {
  version,
  size: `${(data.length / 1e6).toFixed(1)} MB`,
  bytes: data.length.toLocaleString("en-US"),
  sha256: crypto.createHash("sha256").update(data).digest("hex"),
};

let html = fs.readFileSync(page, "utf8");
const swap = (pattern, replacement, what) => {
  let n = 0;
  html = html.replace(pattern, (_, before) => { n++; return before + replacement; });
  if (!n) throw new Error(`index.html has no place for the ${what}; nothing was changed`);
};
for (const [key, value] of Object.entries(values)) swap(new RegExp(`(data-release="${key}">)[^<]*`, "g"), value, key);
swap(/(data-release-link href=")[^"]*/g, `downloads/${name}`, "download link");

fs.mkdirSync(path.join(site, "downloads"), { recursive: true });
fs.writeFileSync(path.join(site, "downloads", name), data);
fs.writeFileSync(page, html);
console.log(`downloads/${name}\n${values.size} (${values.bytes} bytes)\nsha256 ${values.sha256}`);
