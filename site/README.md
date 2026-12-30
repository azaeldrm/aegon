# Aegon website

Plain HTML, CSS and a little JS. No build step, no dependencies, no requests to other hosts. All paths are relative, so it works at a domain root or under a path such as `/aegon/`.

## Serve

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory site
```

## Update the release

```bash
node site/tools/release.mjs <path to the APK> <version>
```

This copies the APK to `site/downloads/aegon-bench-<version>.apk`, writes the version, size and SHA-256 into `index.html`, and moves the developer samples and links in `index.html` and `docs.html` to the new version. Commit both pages; the APK is gitignored. Delete older APKs from `downloads/` yourself.

## Benchmark figures

All speeds and memory figures live in `site/tools/benchmarks.json`: tok/s for `prefill` and `decode`, GiB for `ram`, with one object per engine (`cpu` is llama.cpp, `gpu` and `npu` are Aegon). After a change, run:

```bash
node site/tools/benchmarks.mjs
```

This rewrites three things in `index.html`: the data behind the chart, the plain tables shown without JavaScript, and the decode figure beside each model in Model families (marked GPU when the model has no NPU figures). `--check` only compares, and also fails when an opening figure is out of step.

- A model with a `cpu` object appears in the chart, in file order, and needs `gpu` and `npu` too. The others appear only in Model families. Every model needs an entry in Model families.
- `kind` is the short line under the name. `note` holds one line per measurement, shown under the bar.
- `cpuIsUpperBound` lists measurements where llama.cpp only gave an upper limit (shown as `<`). `cpuIsMappedFile` lists measurements where its figure is a file mapped from storage, not RAM used, so the chart gives no ratio.
- The opening figures, the How it works demo, the phone screens (`PROCS` in `js/glitch.js`) and `assets/og.jpg` are edited by hand.

`js/bars.js` draws the chart.

## Developer docs

`docs.html` has the full guides; Developers in `index.html` shows only the main calls and links to them. Its code must match the API of the version in `data-version` on the `<html>` element. `release.mjs` replaces that version in both pages, so read the samples again before each release.

## Check

```bash
node site/tools/check.mjs --shots /tmp/aegon-site-shots
```

Needs Playwright and Chrome; set `PLAYWRIGHT` and `CHROME` if they are not in the default places. It also needs the APK in `downloads/`. It uses port 8798 (`PORT` changes it).

## Publish

The site is not published yet. `.github/workflows/site.yml` puts it on GitHub Pages. It only runs when started by hand, and is skipped while the repository is private. The page says the source is on GitHub, so publish it together with the source.

1. Make the repository public, with this folder, `LICENSE` and the workflow on its default branch.
2. In Settings → Pages, set Source to **GitHub Actions**.
3. Push a version tag such as `v0.1.0`. `release-apk.yml` builds the APK and attaches it to the release.
4. In Actions → **Publish website**, choose Run workflow and enter that tag.

The workflow downloads the APK from the release, writes its version, size and SHA-256 into the page, and points the source links at the repository. The result is at `https://<owner>.github.io/<repository>/`. Repeat steps 3 and 4 for each new version.

## Content rules

- Every number comes from `BENCHMARKS.md`. All figures are plain decode without a draft model, on a Samsung S24 Ultra with a 4,096-token context, a prompt of 512 to 595 tokens and 128 tokens written, apart from these:
  - Granite 4.2 8B (GPU only) comes from an earlier run (section O1), and appears only in Model families.
  - llama.cpp ran Qwen4-35B-A3B from a Q2_K file with a 128-token prompt.
  - The Decode step of How it works shows drafting, so it uses Gemma 4 E2B with its draft model (section X4), and says so.
- `ram` is the larger of the drop in available memory and the process's own memory with swap, sampled every 200 ms.
- Yellow is the NPU, white (black in the light theme) the GPU and grey llama.cpp, whichever one leads. The hexagon marks the best one.
- Models under 5 tok/s decode on the phone stay off the page.
- Marks, icons, backdrops and fonts are copied unchanged from the design deck. The marks and icons are also inlined at the top of `index.html`; update both together.
