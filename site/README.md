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

This rewrites the speed list in `index.html`. Keep the models in the JSON ordered by the prefill speed of their shown row, fastest first. Each row shows the Hybrid result, or the mode named in the model's `row`, and opens to compare the modes. Sizes, load times and memory stay in the JSON as a record; the page does not show them. Keep the conditions as close as possible; the page leaves them out, and `BENCHMARKS.md` records them. The opening figures and the profile sizes are edited by hand.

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

- Every number comes from `BENCHMARKS.md`. The speeds come from its section 0: `reads` is prefill, `writes` is prose + drafter (plain decode for Qwen4-35B-A3B, which has no drafter). LFM3-1.7B, MiniCPM5-2B and Granite 4.2 3B/8B come from section O1 (`q4`): `reads` is needle prefill, `writes` is plain prose decode, because n-gram drafting barely helps on prose and their DSpark drafters are slower there on the phone; `memory` is peak RSS. Granite 4.2 8B runs only on Vulkan. Models under 5 tok/s decode on the phone stay off the page. Grounded decode is left out; some Vulkan rows there (and Hexagon prefill on Qwen3.5-4B) were measured with the q4 file. Qwen4-35B-A3B on Hexagon uses the 4 KiB-aligned `Q2_G64` file with `O_DIRECT` and the RAM tier (sections 0 and P), for both prefill and decode; its Vulkan figures are from the `Q2_G32` file. Load times and memory in the JSON are from older runs. Leave test conditions and before-and-after engine results off the page.
- Marks, icons, backdrops and fonts are copied unchanged from the design deck. The marks and icons are also inlined at the top of `index.html`; update both together.
