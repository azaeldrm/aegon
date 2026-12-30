# Aegon website

Plain HTML, CSS and a little JS. No build step, no dependencies, no requests to other hosts. All paths are relative, so it works at a domain root (`aegoninfer.dev` via `site/CNAME`) or under a path such as `/aegon/`.

Pages:
- `index.html`: overview, S24 Ultra benchmark chart, model families, how it works, Aegon Bench preview, developer quickstarts.
- `benchmarks.html`: three-phone comparison (Galaxy S24 Ultra, Z Flip 4, S21 FE) across NPU and GPU, plus per-phone result tables.
- `docs.html`: developer guides for Kotlin, Expo, Flutter, and C/CLI, plus the full model catalog.

## Serve

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory site
```

## Update the release

```bash
node site/tools/release.mjs <path to the APK> <version>
```

This copies the APK to `site/downloads/aegon-bench-<version>.apk`, updates the `data-release-link` button in `index.html`, updates any `data-release` fields if present, and moves the version strings and release links across `index.html`, `benchmarks.html` and `docs.html` (skipping version-string rewriting when the version already matches `data-version` in `docs.html`, while still copying the APK and updating `data-release-link`). Commit the updated HTML files; the APK is gitignored. Delete older APKs from `downloads/` yourself.

## Benchmark figures

All S24 Ultra speeds and memory figures live in `site/tools/benchmarks.json`: tok/s for `prefill` and `decode`, GiB for `ram`, with one object per engine (`cpu` is llama.cpp, `gpu` and `npu` are Aegon). After a change, run:

```bash
node site/tools/benchmarks.mjs
```

This rewrites four things in `index.html`: the opening hero best-in-category figures, the data behind the chart, the plain tables shown without JavaScript, and the decode figure beside each model in Model families (marked GPU when the model has no NPU figures). `--check` only compares.

- A model with a `cpu` object appears in the chart, in file order, and needs `gpu` and `npu` too. The others appear only in Model families. Every model needs an entry in Model families.
- `cpuIsUpperBound` lists measurements where llama.cpp only gave an upper limit (shown as `<`). `cpuIsMappedFile` lists measurements where its figure is a file mapped from storage, not RAM used, so the chart gives no ratio.
- The How it works demo, the phone screens (`PROCS` in `js/glitch.js`), the three-phone data/static fallback chart/result tables in `benchmarks.html` (`#phone-data` and `#phones`/`#results`) and `assets/og.jpg` are edited by hand.

`js/bars.js` draws the S24 Ultra chart on `index.html`. `js/phones.js` and `js/phones-view.js` draw the three-phone chart on `benchmarks.html`.

## Developer docs

`docs.html` has the full guides and model catalog; Developers in `index.html` shows only the main calls and links to them. Its code must match the API of the version in `data-version` on the `<html>` element. `release.mjs` replaces that version across all three pages, so read the samples again before each release.

## Check

```bash
node site/tools/check.mjs --shots /tmp/aegon-site-shots
```

Needs Playwright and Chrome; set `PLAYWRIGHT` and `CHROME` if they are not in the default places. It uses port 8798 (`PORT` changes it). If `site/downloads/aegon-bench-0.3.0.apk` exists, it verifies that the link resolves; when the APK is absent, that check is skipped so the suite passes out of the box.

## Publish

`.github/workflows/site.yml` puts the site on GitHub Pages at `aegoninfer.dev` (`site/CNAME`). It only runs when started by hand, and is skipped while the repository is private.

1. Make the repository public, with this folder, `LICENSE` and the workflow on its default branch.
2. In Settings → Pages, set Source to **GitHub Actions**.
3. Push a version tag such as `v0.3.0`. `release-apk.yml` builds the APK and attaches it to the release.
4. In Actions → **Publish website**, choose Run workflow and enter that tag.

The workflow downloads the APK from the release, writes it into `site/downloads/`, updates `index.html`, `benchmarks.html` and `docs.html`, points the source links at the repository, and copies `index.html`, `benchmarks.html`, `docs.html`, `CNAME`, `.nojekyll`, `css/`, `js/`, `assets/` and `downloads/`. Repeat steps 3 and 4 for each new version.

## Content rules

- Every number comes from `BENCHMARKS.md` (Section 0, `f2b78af`). All figures are plain decode without a draft model, on a Samsung S24 Ultra (plus Z Flip 4 and S21 FE on `benchmarks.html`) with a 4,096-token context, apart from these:
  - Granite 4.2 8B (GPU only) appears only in Model families.
  - The Decode step of How it works shows drafting, so it uses Qwen3.5-2B with its draft model (`46.7 tok/s`), and says so.
- Yellow is the NPU, white (black in the light theme) the GPU and grey llama.cpp, whichever one leads. The hexagon marks the best one.
- Models under 5 tok/s decode on the phone stay off the page.
- Marks, icons, backdrops and fonts are copied unchanged from the design deck. The marks and icons are also inlined at the top of `index.html`; update both together.
