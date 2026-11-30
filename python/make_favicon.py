"""Draw the page icon: a white ice floe on the map's night-blue field.

Writes the raster sizes browsers actually ask for:

  web/favicon.svg         modern browsers, scales to any size
  web/favicon-32.png      tab icon fallback
  web/favicon.ico         16 / 32 / 48 px, for Safari and older browsers
  web/apple-touch-icon.png  180 px, opaque, for iOS home-screen bookmarks

The mark is drawn at 8x and downsampled, so the edges stay clean at 16 px.

Run:  $env:PYTHONIOENCODING="utf-8"; python python/make_favicon.py
"""

from __future__ import annotations

import pathlib

from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB = ROOT / "web"

NAVY = (8, 17, 31, 255)
ICE = (238, 246, 253, 255)
UNDER = (127, 182, 221, 255)
CRACK = (8, 17, 31, 110)

# 64-unit design grid.
FLOE = [(9, 39), (18, 31), (28, 35), (37, 27), (55, 38), (55, 46), (9, 46)]
UNDERSIDE = [(9, 44), (55, 44), (55, 46), (9, 46)]

SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" aria-label="Ice floe">
  <rect width="64" height="64" rx="15" fill="#08111f"/>
  <path d="M9 39 L18 31 L28 35 L37 27 L55 38 L55 46 L9 46 Z" fill="#eef6fd"/>
  <path d="M9 44 H55 V46 H9 Z" fill="#7fb6dd"/>
</svg>
"""


def draw(size: int, rounded: bool) -> Image.Image:
    s = 8
    n = size * s
    img = Image.new("RGBA", (n, n), NAVY if not rounded else (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    k = n / 64.0
    if rounded:
        d.rounded_rectangle([0, 0, n - 1, n - 1], radius=15 * k, fill=NAVY)
    d.polygon([(x * k, y * k) for x, y in FLOE], fill=ICE)
    d.polygon([(x * k, y * k) for x, y in UNDERSIDE], fill=UNDER)
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "favicon.svg").write_text(SVG, encoding="utf-8")

    draw(32, rounded=True).save(WEB / "favicon-32.png", format="PNG", optimize=True)
    # iOS masks the corners itself; an opaque square avoids black corners.
    draw(180, rounded=False).save(WEB / "apple-touch-icon.png", format="PNG",
                                  optimize=True)
    draw(256, rounded=True).save(
        WEB / "favicon.ico", format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48)])

    for name in ("favicon.svg", "favicon-32.png", "apple-touch-icon.png",
                 "favicon.ico"):
        p = WEB / name
        print(f"{name:24s} {p.stat().st_size:>7,} bytes")


if __name__ == "__main__":
    main()
