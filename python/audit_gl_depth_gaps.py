"""Audit Great Lakes depth gaps: pixels whose own bathy tile has no water.

The product mask is the union of the three NOAA bathy water surfaces
intersected with the HydroLAKES lake polygon.  Depth, however, is read from
the tile that owns the lake code.  Where the tiles overlap or where a lake
extends past the edge of its own tile, the union can mark water that the
owning tile does not cover; those pixels are encoded as the 1 m floor.

The worst case is the Straits of Mackinac: the Huron bathy tile starts at
84.5004 W, but HydroLAKES puts Huron water as far west as 84.98 W.  The
Michigan tile covers that water (its east edge is 84.4996 W) and has real
depths there, so the depth exists -- it is simply read from the other file.

This script measures the gap per lake, identifies which tile supplies the
missing depth, describes the fallback depths, and draws the Straits before
and after repair.  It writes only new diagnostic files; it does not modify
the product rasters or the model.

Run:  $env:PYTHONIOENCODING="utf-8"; python python/audit_gl_depth_gaps.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
RASTERS = DER / "rasters"
DIAG = DER / "diagnostics"
FIG = ROOT / "reports" / "figures"
DIAG.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

LAKES = {1: "Superior", 2: "Michigan", 3: "Huron"}
TIF = {k: ROOT / "data" / "raw" / "bathy" / f"{v.lower()}.tif" for k, v in LAKES.items()}
STEP = 1.0 / 1200.0
SCALE = 40.0
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320
C1 = 34.37919  # fitted depth coefficient, cm per ln(m)


def decode(code: np.ndarray) -> np.ndarray:
    return np.exp(code.astype(np.float64) / SCALE)


def sample(ds, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bathy depth and water flag at points; water is an unmasked value < 0."""
    pts = list(zip(lon.tolist(), lat.tolist()))
    z = np.array([v[0] if not np.ma.is_masked(v) else np.nan
                  for v in ds.sample(pts, masked=True)], dtype=np.float64)
    return np.where(z < 0, -z, np.nan), z


def main() -> None:
    man = json.loads((RASTERS / "manifest.json").read_text(encoding="utf-8"))
    gl = next(l for l in man["layers"] if l["name"] == "gl")
    left, top, step = gl["left"], gl["top"], gl["step"]
    assert abs(step - STEP) < 1e-12

    tifs = {k: rasterio.open(p) for k, p in TIF.items()}
    own_bounds = {k: tuple(float(v) for v in ds.bounds) for k, ds in tifs.items()}

    water_px = {k: 0 for k in LAKES}
    gap_px = {k: 0 for k in LAKES}
    shallow_px = {k: 0 for k in LAKES}
    outside_px = {k: 0 for k in LAKES}
    source = {k: {j: 0 for j in LAKES if j != k} for k in LAKES}
    fallback = {k: [] for k in LAKES}
    lat_sum = {k: 0.0 for k in LAKES}
    per_tile: list[dict] = []
    covered: dict[tuple[int, int, int], int] = {}

    for t in gl["tiles"]:
        mask = np.asarray(Image.open(RASTERS / "gl" / f"mask_r{t['row']}_c{t['col']}.png"))
        dep = np.asarray(Image.open(RASTERS / "gl" / f"depth_r{t['row']}_c{t['col']}.png"))
        code = (mask & 0x7F).astype(np.int16)
        # The 2-px land collar carries the lake code plus the high flag; it is
        # not water and must not be counted as a gap.
        real = (mask & 0x80) == 0
        rows, cols = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
        lon = left + (t["col0"] + cols + 0.5) * step
        lat = top - (t["row0"] + rows + 0.5) * step

        for k in LAKES:
            sel = real & (code == k)
            n = int(sel.sum())
            if not n:
                continue
            water_px[k] += n
            lat_sum[k] += float(lat[sel].sum())
            zero = sel & (dep == 0)
            g = int(zero.sum())
            if not g:
                continue

            glon, glat = lon[zero], lat[zero]
            # A zero code can mean either a genuine depth below 1 m or a hole
            # where the owning tile has no water at all.
            own_d, _ = sample(tifs[k], glon, glat)
            own_water = np.isfinite(own_d)
            shallow_px[k] += int(own_water.sum())
            gap_idx = ~own_water
            g = int(gap_idx.sum())
            if not g:
                continue
            gap_px[k] += g
            per_tile.append(dict(tile=t["row"], col=t["col"], lake=LAKES[k], gap_px=g))

            glon, glat = glon[gap_idx], glat[gap_idx]
            b = own_bounds[k]
            outside = ((glon < b[0]) | (glon > b[2]) | (glat < b[1]) | (glat > b[3]))
            outside_px[k] += int(outside.sum())

            filled = np.full(g, np.nan)
            for j in LAKES:
                if j == k:
                    continue
                d, _ = sample(tifs[j], glon, glat)
                ok = np.isfinite(d) & np.isnan(filled)
                if ok.any():
                    source[k][j] += int(ok.sum())
                    filled[ok] = d[ok]
                    covered[(t["row"], t["col"], j)] = covered.get((t["row"], t["col"], j), 0) + int(ok.sum())
            fallback[k].append(filled[np.isfinite(filled)])

    rows = []
    lines = ["Great Lakes depth-gap audit", ""]
    lines.append("A gap pixel is water in the product mask whose owning bathy tile has")
    lines.append("no coverage there; the product encodes it as the 1 m floor.")
    lines.append("")
    for k, name in LAKES.items():
        area = (water_px[k] * (step * KM_PER_DEG_LAT) *
                (step * KM_PER_DEG_LON_EQ * np.cos(np.radians(lat_sum[k] / water_px[k])))) if water_px[k] else 0.0
        cell = area / water_px[k] if water_px[k] else 0.0
        fb = np.concatenate(fallback[k]) if fallback[k] else np.array([])
        p50 = float(np.percentile(fb, 50)) if fb.size else float("nan")
        p90 = float(np.percentile(fb, 90)) if fb.size else float("nan")
        mx = float(fb.max()) if fb.size else float("nan")
        delta = C1 * np.log(fb) if fb.size else np.array([])
        srcs = ";".join(f"{LAKES[j]}={source[k][j]:,}" for j in LAKES if j != k)
        rows.append(dict(lake=name, water_px=water_px[k], water_km2=round(area, 1),
                         gap_px=gap_px[k], gap_km2=round(gap_px[k] * cell, 1),
                         gap_pct=round(100.0 * gap_px[k] / water_px[k], 2),
                         shallow_under_1m_px=shallow_px[k],
                         outside_own_bounds_px=outside_px[k],
                         fallback_sources=srcs,
                         fallback_p50_m=round(p50, 1), fallback_p90_m=round(p90, 1),
                         fallback_max_m=round(mx, 1),
                         median_depth_term_gain_cd=round(float(np.median(delta)), 0) if delta.size else None))
        lines.append(f"{name}: {water_px[k]:,} water px, {gap_px[k]:,} gap px "
                     f"({100.0 * gap_px[k] / water_px[k]:.2f}%, {gap_px[k] * cell:,.0f} km2)")
        lines.append(f"  genuine water below 1 m (kept at the floor): {shallow_px[k]:,} px")
        lines.append(f"  outside the lake's own tile bounds: {outside_px[k]:,}")
        lines.append(f"  depth supplied by: {srcs or 'none'}")
        if fb.size:
            lines.append(f"  fallback depth m: p50 {p50:.1f}, p90 {p90:.1f}, max {mx:.1f}; "
                         f"median C1*ln(d) regained {np.median(delta):.0f} C-day")
        lines.append("")

    import csv
    with (DIAG / "gl_depth_gaps.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with (DIAG / "gl_depth_gap_tiles.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["tile", "col", "lake", "gap_px"])
        wr.writeheader()
        wr.writerows(sorted(per_tile, key=lambda r: -r["gap_px"]))

    lines.append("Largest gaps by tile (row, col, lake, px):")
    for r in sorted(per_tile, key=lambda r: -r["gap_px"])[:8]:
        lines.append(f"  r{r['tile']} c{r['col']} {r['lake']:<9} {r['gap_px']:>8,}")

    # ---- Straits figure: current product vs repaired, same crop ----
    x0, x1, y0, y1 = -85.40, -84.10, 45.55, 46.25
    gx = np.arange(x0 + step / 2, x1, step)
    gy = np.arange(y1 - step / 2, y0, -step)
    nx, ny = gx.size, gy.size
    prod = np.full((ny, nx), np.nan)
    codes = np.zeros((ny, nx), dtype=np.int16)
    for t in gl["tiles"]:
        c0 = int(round((x0 - left) / step)) - t["col0"]
        c1 = c0 + nx
        r0 = int(round((top - y1) / step)) - t["row0"]
        r1 = r0 + ny
        sc0, sc1 = max(0, c0), min(t["cols"], c1)
        sr0, sr1 = max(0, r0), min(t["rows"], r1)
        if sc0 >= sc1 or sr0 >= sr1:
            continue
        mask = np.asarray(Image.open(RASTERS / "gl" / f"mask_r{t['row']}_c{t['col']}.png"))
        dep = np.asarray(Image.open(RASTERS / "gl" / f"depth_r{t['row']}_c{t['col']}.png"))
        sub = mask[sr0:sr1, sc0:sc1]
        dsub = dep[sr0:sr1, sc0:sc1]
        code = (sub & 0x7F).astype(np.int16)
        sel = code > 0
        prod[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0][sel] = decode(dsub[sel])
        codes[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0][sel] = code[sel]

    repaired = prod.copy()
    for k in LAKES:
        sel = codes == k
        if not sel.any():
            continue
        yy, xx = np.nonzero(sel)
        d, _ = sample(tifs[k], gx[xx], gy[yy])
        own = np.isfinite(d)
        repaired[yy[own], xx[own]] = d[own]
    for k in LAKES:
        sel = (codes == k) & ~np.isfinite(repaired)
        if not sel.any():
            continue
        yy, xx = np.nonzero(sel)
        for j in LAKES:
            if j == k:
                continue
            d, _ = sample(tifs[j], gx[xx], gy[yy])
            ok = np.isfinite(d)
            repaired[yy[ok], xx[ok]] = d[ok]
            yy, xx = yy[~ok], xx[~ok]
            if not yy.size:
                break

    land = codes == 0
    cmap = LinearSegmentedColormap.from_list(
        "depth", ["#0b1932", "#1f4f7a", "#4f93b8", "#cfe8f2", "#ffffff"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6), dpi=150, sharey=True)
    for ax, arr, title in ((axes[0], prod, "Product depth (gap = 1 m floor)"),
                           (axes[1], repaired, "Depth after using the overlapping tile")):
        show = np.where(land, np.nan, arr)
        im = ax.imshow(show, extent=(x0, x1, y0, y1), origin="upper",
                       cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
        ax.set_facecolor("#05090f")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("lon")
        ax.tick_params(labelsize=8)
        ax.set_xlim(-85.0, -84.3)
        ax.set_ylim(45.70, 46.06)
    axes[0].set_ylabel("lat")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("water depth (m)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle("Straits of Mackinac: the Huron tile starts at 84.50 W, "
                 "so the western Huron water had no depth", fontsize=11)
    fig.savefig(FIG / "gl_depth_gap_straits.png", bbox_inches="tight")
    plt.close(fig)

    lines.append("")
    lines.append("Wrote " + str((DIAG / "gl_depth_gaps.csv").relative_to(ROOT)))
    lines.append("Wrote " + str((DIAG / "gl_depth_gap_tiles.csv").relative_to(ROOT)))
    lines.append("Wrote " + str((FIG / "gl_depth_gap_straits.png").relative_to(ROOT)))
    text = "\n".join(lines)
    (DIAG / "gl_depth_gaps.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    for ds in tifs.values():
        ds.close()


if __name__ == "__main__":
    main()
