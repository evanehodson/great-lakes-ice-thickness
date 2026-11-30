# Great Lakes ice thickness, 1950–2025

An animated map of **modelled** lake ice thickness for Lake Superior, Lake
Michigan, Lake Huron and the Michigan inland lakes of 10 ha and larger, for the
75 seasons 1950/51 – 2024/25.

**Live map:** <https://evanehodson.github.io/great-lakes-ice-thickness/>

> Model guidance, not a measurement. This is not a safety product and must never
> be used to judge whether ice is safe.

## What it shows

Ice thickness per pixel, from a fitted three-constant growth and melt model:

```
h = max(0, k · sqrt(max(0, S − C1 · ln d)) − m · P)
```

| Constant | Value | Meaning |
|---|---|---|
| `k` | 1.6865 | growth rate |
| `C1` | 34.38 | depth term, `ln d` with `d` in metres |
| `m` | 0.3318 | melt per thaw degree-hour |
| `C0` | 0 | fitted to zero and fixed |

`S` is cumulative freezing degree-days from 1 October, `P` is cumulative positive
degree-hours over 1 March – 31 July, both on a 0.1° ERA5 grid; `d` comes from a
static bathymetry raster. The ramp runs dark navy (0 cm) to white (≥ 20.32 cm =
8 in). Out-of-scope water (Erie, Ontario, St Clair, connecting rivers) is drawn
as flat dark water and never as ice.

Fit: train RMSE 13.4 cm; held-out 11.2 cm, MAE 8.7 cm, bias +1.4 cm, R² 0.556.
See `reports/model-v1.md` for the full method and `reports/STATUS.md` for the
current state, including open concerns.

## Controls

Play/pause (`Space`), season slider, speed, arrow keys to step frames, drag to
pan, `+`/`−` to zoom, `Fit` or double click to reset. The wheel zooms once you
are zoomed in and scrolls the page at the fitted view, so the notes below stay
reachable; `Ctrl`/`Cmd` + wheel always zooms. `?season=1966` opens that season.
The page opens on 1 February of the most recent season because a season starts
ice-free and would look empty.

Inland lakes fade in between about 1.8× and 3.2× zoom: at statewide view a 10 ha
lake is about 0.3 px, so its honest average would read as noise.

On a phone the page uses a half-resolution layer set (0.95 MB instead of 2.3 MB)
so the PNG decode does not exhaust the tab's memory. `?lite=1` forces that path
on a desktop; `?diag=1` shows a device report on the page itself, which is the
only practical way to see a handset's WebGL limits without a console.

## Run locally

```powershell
$env:PYTHONIOENCODING="utf-8"
python python\serve_web.py
```

Then open <http://127.0.0.1:8000/>. It must be served over HTTP, not opened from
`file://`, because the page fetches its data. Requires a browser with WebGL2 and
`DecompressionStream`.

## Layout

| Path | Contents |
|---|---|
| `web/` | the viewer (published to Pages) and its generated textures and fields |
| `python/` | every build, fit, verification and serving script |
| `reports/` | `STATUS.md` (single source of truth), `model-v1.md`, figures |
| `data/` | inputs and derived rasters — **not committed**, about 10 GB |

`web/fields/` (85 MB of per-season files) and `web/layers/` (2.2 MB of textures)
are committed on purpose: they are the build output that makes the page work
without shipping the 10 GB of source data.

## Publishing

The site is published from the `gh-pages` branch, which contains the contents of
`web/` at its root. To republish after changing the viewer or rebuilding the
fields:

```powershell
git push origin main
git branch -D gh-pages
git subtree split --prefix web -b gh-pages
git push -f origin gh-pages
```

Then, if the site still 404s, force a build:
`POST /repos/{owner}/{repo}/pages/builds`.

Assets are cached for about ten minutes. When changing the viewer, bump the
`?v=` query on `style.css` and `app.js` in `web/index.html` so a phone that has
the old page cached fetches the new one.

`web/.nojekyll` must stay: without it Pages runs Jekyll over the 87 MB of PNG
and gzip files and the build stalls for ten minutes, serving 404 until it
finishes.

`.github/workflows/pages.yml` is kept as an alternative Actions-based deploy, but
the branch deploy is what the live site uses: uploading an 87 MB artifact through
`deploy-pages` stalled for over twenty minutes, while the branch publishes in a
couple of minutes. The workflow is manual-only for that reason.
