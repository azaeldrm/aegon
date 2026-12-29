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

This copies the APK to `site/downloads/aegon-bench-<version>.apk` and writes the version, size and SHA-256 into `index.html`. Commit `index.html`; the APK is gitignored. Delete older APKs from `downloads/` yourself.

## Add a model to the charts

Add it to `site/tools/benchmarks.json` (sizes and memory in GiB, as in `BENCHMARKS.md`, load in seconds, speeds in tok/s; leave out a mode, a load time or a memory figure that wasn't measured), then run:

```bash
node site/tools/benchmarks.mjs
```

This rewrites the speed list and the decode figure beside each model in Model families (marked GPU when the model has no NPU figures) in `index.html`. Each model has a `hexagon` and/or `vulkan` object (reads, writes, memory, optional load and a short `note` shown under the name in that mode). A toggle above the list switches every row between the two processors; rows sort by the prefill of the chosen processor, and a model without that processor sits at the end, marked "GPU only" or "NPU only". The opening figures are edited by hand.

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

The workflow downloads the APK from the release, writes its version, size and SHA-256 into the page, and points the source link at the repository. The result is at `https://<owner>.github.io/<repository>/`. Repeat steps 3 and 4 for each new version.

## Content rules

- Every number comes from `BENCHMARKS.md`, mostly its section 0: `reads` is prefill, `writes` is prose decode with the model's drafter where one helps on prose, otherwise plain prose decode. Grounded decode is left out. Some Vulkan rows (and Hexagon prefill on Qwen3.5-4B) were measured with the q4 file. Per model:
  - Gemma 4 E2B on Hexagon: prefill with HMX (section V, 727-token prompt); decode and memory are Q4 with its drafter on a cool phone (section X4). The opening figures use the same numbers.
  - Qwen3.5-2B, Qwen3.5-4B and Gemma 4 E4B on Hexagon: decode and memory are Q4 with the drafter (section X4).
  - LFM3-1.7B, MiniCPM5-2B, Granite 4.2 3B/8B: section O1 (`q4`), needle prefill and plain prose decode, because n-gram drafting barely helps on prose and their DSpark drafters are slower there on the phone (LFM3's DSpark figures from section T are in its note). Granite 4.2 8B runs only on Vulkan.
  - MiniCPM5-15B-A2.5B: section U2 (`q2_m`, 12 experts), prefill on the 543-token prompt and decode on the short prompt, with 5.8–6.6 GiB free. Its note gives the free memory and the U3 speed with about 5 GiB free.
  - Qwen4-35B-A3B on Hexagon: the BF16 mixed two-pool file of section R, the 588-token run (prefill 10.01, decode 6.51), which sits inside the 6.2–6.7 tok/s of everyday answers. The 30-token counting run (9.45) is in its note. Its Vulkan figures are from the older `Q2_G32` file.
- A `note` appears as one short line under the model name, only while its processor is selected. Use it only for what a single number hides; keep test conditions and before-and-after engine results off the page otherwise.
- Models under 5 tok/s decode on the phone stay off the page. `memory` is peak RSS, in GiB where `BENCHMARKS.md` gives MiB. Load times in the JSON are from older runs.
- Marks, icons, backdrops and fonts are copied unchanged from the design deck. The marks and icons are also inlined at the top of `index.html`; update both together.
