# Great Lakes ice thickness viewer

An animated map of modelled lake ice thickness for Lake Superior, Lake
Michigan, Lake Huron and Michigan inland lakes ≥ 10 ha, 1950/51–2024/25.

**This is model guidance, not a measurement. It is not a safety product and
must never be used to judge whether ice is safe.**

## Run it

The page fetches its layers, so it must be served over HTTP; opening
`index.html` from disk will not work.

```powershell
$env:PYTHONIOENCODING="utf-8"
cd C:\Users\evane\OneDrive\Desktop\CREATE\Map_Art\ice
python python\serve_web.py
```

Then open <http://127.0.0.1:8000/>.

The server binds to `127.0.0.1` only. To view it from a phone or another
computer on the same network, run `python python\serve_web.py --host 0.0.0.0`
and open `http://<this-machine-LAN-IP>:8000/`.

Requirements: a browser with WebGL2 and `DecompressionStream` (Chrome/Edge 80+,
Firefox 113+, Safari 16.4+). The page shows a readable error, with a copyable
device report, if either is missing.

## Controls

| Control | Action |
|---|---|
| Play / Pause, `Space` | start or stop the animation |
| Season slider | jump to any of the 75 seasons |
| Speed | 0.5×, 1×, 2×, 4× (frames advance at 12 fps at 1×) |
| `←` / `→` | step one frame |
| `+` / `−` buttons | zoom in and out around the centre |
| `Fit`, double click | return to the fitted view |
| Drag | pan |
| Wheel | zooms once you are zoomed in; at the fitted view it scrolls the page, so the notes below stay reachable |
| `Ctrl`/`Cmd` + wheel | zoom from any state |

On a touch screen, one finger scrolls the page at the fitted view and pans once
zoomed in; pinch zooms. The `+`/`−`/`Fit` buttons do the same without a gesture.

`?season=1966` in the URL opens that season. The page opens on **1 February of
the most recent season**, not on 1 October, because a season starts with no ice
anywhere and would look empty.

Inland lakes fade in between about 1.8× and 3.2× zoom. At the statewide view a
10 ha lake is about 0.3 px, so its honest average would read as noise; zoom in
to see them.

## Page structure

`#stage` is a full-viewport map. Below it, `#notebook` is a short document:
Method, Results, Read more. The view is sized from the canvas aspect ratio, not
from the raster extent, so the map reaches every edge with no letterbox; the
shader paints land wherever the view runs past the data. Drawing stops while the
map is scrolled out of view.

Portrait phones stack the title and legend at the top and the hint, disclaimer
and controls at the bottom. Short screens (phone landscape) switch those two
groups to flex rows, so the controls can never land on top of the disclaimer.

## What is drawn

- In-scope water is shaded by the fitted v2 model
  `h = max(0, k·sqrt(max(0, S − C1·ln d)) − m·P)` with `k = 1.6865`,
  `C1 = 34.38`, `m = 0.3318`, `d` from the static depth texture and `S`, `P`
  from the current frame.
- The ramp runs dark navy (0) to white (≥ 20.32 cm = 8 in).
- Out-of-scope water (Erie, Ontario, St Clair, the connecting rivers) is flat
  dark water and is never shaded as ice.
- Land is near-black; labels are a muted light blue.

## Data flow

```
data/derived/era5/cfdd_YYYY.npz   S, 0.1 deg, 3-day steps
data/derived/pdd/pdd_YYYY.npz     P, same grid
        │  python/build_web_fields.py
        ▼
web/fields/season_YYYY.bin.gz     gzip; "ICEF1\0\0\0" + uint32 n,h,w
                                  (20-byte header), then S frames, then P frames
web/fields/manifest.json          grid, model constants, frame dates

data/derived/rasters/             3" canonical depth + mask tiles
        │  python/build_web_layers.py
        ▼
web/layers/gl_cov.png             coverage, 0/255
web/layers/gl_dep.png             depth code; 255 = out-of-scope water
web/layers/inland_cov.png
web/layers/inland_dep.png
web/layers/*_m.png                half-resolution copies for phones
web/layers/manifest.json          bounds, step, decode rules, mobile variant
```

Why coverage **and** depth instead of one byte: a single mipmapped byte averages
land `0` with deep-water `200` into a plausible mid-depth and paints a bright
halo around every shoreline. Two channels average honestly, and the shader
recovers `code = dep·255/cov`; coverage then blends the shoreline against land.

Season files are 1 Oct → 30 Jun. S resets on 1 October, P is defined 1 March –
31 July, and stopping at 30 June avoids the August step where P returns to zero
while S is still large. Seasons are fetched on demand, the next two prefetched,
and four kept in GPU memory (three on a phone).

## Phones

A phone gets the half-resolution layer set listed under `mobile` in
`layers/manifest.json` (12 arc-second; 0.95 MB instead of 2.3 MB, 13 MB of raw
pixels instead of 105 MB). The full-resolution files are 35 MB and 70 MB after
PNG decode; decoding and then halving them in JavaScript was the memory spike
that lost the WebGL context on a handset. The phone files are already the size
that will be uploaded, so no decode-then-halve pass is needed.

`?lite=1` forces the phone path on a desktop, so the code path can be exercised
without a handset. It is not a substitute for trying it on the phone.

`?diag=1` prints a device report over the map: WebGL2 support, GPU renderer and
limits, canvas size, which layer files were chosen, bytes fetched, decode and
season times, and the current season/frame. Open
`https://evanehodson.github.io/great-lakes-ice-thickness/?diag=1` on a phone and
the report can be read (and copied) on the screen itself.

## Files

| File | Purpose |
|---|---|
| `index.html` | markup, legend, controls, disclaimer |
| `style.css` | dark UI, portrait and landscape phone layouts |
| `app.js` | WebGL2 renderer, season streaming, zoom/pan, labels, diagnostics |
| `favicon.svg`, `favicon.ico`, `favicon-32.png`, `apple-touch-icon.png` | tab and home-screen icon |
| `fields/` | per-season S/P, 85 MB total (build output) |
| `layers/` | 6" coverage + depth textures, 2.3 MB, plus 0.95 MB phone copies |

## Checks

- `python python\verify_rasters.py` reads the 3" product back from PNG and
  checks it against the shoreline gate.
- `python python\validate_shader.py --samples shader_samples.json` compares GPU
  pixels with a Python reference. See `reports/model-v1.md` §9 for the result.
- `python python\make_favicon.py` regenerates every icon size.
- When checking the page itself, use a **composited** screenshot or
  `document.elementFromPoint()`. `canvas.toDataURL()` and `gl.readPixels()` see
  only the canvas, so they cannot detect a DOM element drawn over it — an empty
  full-screen error panel once covered the whole map while both looked perfect.
