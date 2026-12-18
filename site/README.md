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

This copies the APK to `site/downloads/aegon-chat-<version>.apk` and writes the version, size and SHA-256 into `index.html`. Commit `index.html`; the APK is gitignored. Delete older APKs from `downloads/` yourself.

## Check

```bash
node site/tools/check.mjs --shots /tmp/aegon-site-shots
```

Needs Playwright and Chrome; set `PLAYWRIGHT` and `CHROME` if they are not in the default places. It also needs the APK in `downloads/`. It uses port 8798 (`PORT` changes it).

## Publish

Upload the whole `site/` folder, **including `downloads/*.apk`**. A publish made from a git checkout alone has no APK, so the download button would lead nowhere: run `release.mjs` first. `.nojekyll` is there for GitHub Pages.

## Content rules

- Every number comes from `BENCHMARKS.md`. The first table is section 2c, the second is section 2.G. They were measured under different conditions, so don't merge them.
- Marks, icons, backdrops and fonts are copied unchanged from the design deck. The marks and icons are also inlined at the top of `index.html`; update both together.
