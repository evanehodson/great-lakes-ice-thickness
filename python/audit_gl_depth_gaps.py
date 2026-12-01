"""Audit Great Lakes depth gaps: water pixels with no depth in any bathy tile.

The product mask is the union of the three NOAA bathy water surfaces
intersected with the HydroLAKES lake polygon.  Depth used to be read only from
the tile that owns the lake code.  Where the tiles overlap or where a lake
extends past the edge of its own tile, the union can mark water that the owning
tile does not cover; those pixels fell to the 1 m floor.

The worst case was the Straits of Mackinac: the Huron bathy tile starts at
84.5004 W, but HydroLAKES puts Huron water as far west as 84.98 W.  The
Michigan tile covers that water (its east edge is 84.4996 W) with real depths.
`build_rasters.py` now falls back to an overlapping tile, so this audit is also
the check that the repair is complete.

Definitions:
- hole: water in the mask with no depth in any tile (a real defect)
- floor: genuine water below 1 m, which the encoding stores as 1 m
- repaired: zero-depth in the pre-fix backup, non-zero in the current product

Writes only diagnostic files; never modifies the product.

Run:  $env:PYTHONIOENCODING="utf-8"; python python/audit_gl_depth_gaps.py
"""

from __future__ import annotations

import csv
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
BACKUP = DER / "backups" / "rasters_pre_gapfix_20261130"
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


def sample(ds, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Positive depth at points; NaN where the tile is land or masked."""
    pts = list(zip(lon.tolist(), lat.tolist()))
    z = np.array([v[0] if not np.ma.is_masked(v) else np.nan
                  for v in ds.sample(pts, masked=True)], dtype=np.float64)
    return np.where(z < 0, -z, np.nan)


def read_crop(src: pathlib.Path, gl: dict, x0: float, x1: float, y0: float, y1: float):
    """Product depth and lake code over a lon/lat box, from a raster directory."""
    left, top, step = gl["left"], gl["top"], gl["step"]
    gx = np.arange(x0 + step / 2, x1, step)
    gy = np.arange(y1 - step / 2, y0, -step)
    nx, ny = gx.size, gy.size
    depth = np.full((ny, nx), np.nan)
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
        mask = np.asarray(Image.open(src / "gl" / f"mask_r{t['row']}_c{t['col']}.png"))
        dep = np.asarray(Image.open(src / "gl" / f"depth_r{t['row']}_c{t['col']}.png"))
        sub = mask[sr0:sr1, sc0:sc1]
        dsub = dep[sr0:sr1, sc0:sc1]
        code = (sub & 0x7F).astype(np.int16)
        real = (sub & 0x80) == 0
        sel = real & (code > 0)
        depth[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0][sel] = decode(dsub[sel])
        codes[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0][sel] = code[sel]
    return depth, codes


def area_km2(px: int, lat_mean: float, step: float) -> float:
    return px * (step * KM_PER_DEG_LAT) * (step * KM_PER_DEG_LON_EQ *
                                           np.cos(np.radians(lat_mean)))


def main() -> None:
    man = json.loads((RASTERS / "manifest.json").read_text(encoding="utf-8"))
    gl = next(l for l in man["layers"] if l["name"] == "gl")
    left, top, step = gl["left"], gl["top"], gl["step"]
    assert abs(step - STEP) < 1e-12

    tifs = {k: rasterio.open(p) for k, p in TIF.items()}

    water_px = {k: 0 for k in LAKES}
    floor_px = {k: 0 for k in LAKES}   # own or overlapping tile has water below 1 m
    hole_px = {k: 0 for k in LAKES}    # no tile has water at all
    lat_sum = {k: 0.0 for k in LAKES}

    for t in gl["tiles"]:
        mask = np.asarray(Image.open(RASTERS / "gl" / f"mask_r{t['row']}_c{t['col']}.png"))
        dep = np.asarray(Image.open(RASTERS / "gl" / f"depth_r{t['row']}_c{t['col']}.png"))
        code = (mask & 0x7F).astype(np.int16)
        # The 2-px land collar carries the lake code plus the high flag; it is
        # not water and must not be counted.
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
            if not zero.any():
                continue

            glon, glat = lon[zero], lat[zero]
            has_water = np.zeros(glon.size, dtype=bool)
            for j in LAKES:
                if has_water.all():
                    break
                need = ~has_water
                if not need.any():
                    break
                d = sample(tifs[j], glon[need], glat[need])
                has_water[np.nonzero(need)[0][np.isfinite(d)]] = True
            floor_px[k] += int(has_water.sum())
            hole_px[k] += int((~has_water).sum())

    # ---- repair check against the pre-fix backup ----
    repaired_px = {k: 0 for k in LAKES}
    still_floor_px = {k: 0 for k in LAKES}
    repaired_lat = {k: 0.0 for k in LAKES}
    repaired_vals = {k: [] for k in LAKES}
    per_tile: list[dict] = []
    if BACKUP.exists():
        for t in gl["tiles"]:
            bm = np.asarray(Image.open(BACKUP / "gl" / f"mask_r{t['row']}_c{t['col']}.png"))
            bd = np.asarray(Image.open(BACKUP / "gl" / f"depth_r{t['row']}_c{t['col']}.png"))
            cm = np.asarray(Image.open(RASTERS / "gl" / f"mask_r{t['row']}_c{t['col']}.png"))
            cd = np.asarray(Image.open(RASTERS / "gl" / f"depth_r{t['row']}_c{t['col']}.png"))
            code = (bm & 0x7F).astype(np.int16)
            real = (bm & 0x80) == 0
            water = real & (code > 0)
            rep = water & (bd == 0) & (cd > 0)
            rows, cols = np.mgrid[0:bm.shape[0], 0:bm.shape[1]]
            lat = top - (t["row0"] + rows + 0.5) * step
            for k in LAKES:
                sel = rep & (code == k)
                n = int(sel.sum())
                if not n:
                    continue
                repaired_px[k] += n
                repaired_lat[k] += float(lat[sel].sum())
                repaired_vals[k].append(decode(cd[sel]))
                per_tile.append(dict(tile=t["row"], col=t["col"], lake=LAKES[k],
                                     repaired_px=n))
            still_floor_px[k] += int((water & (bd == 0) & (cd == 0) & (code == k)).sum())

    rows = []
    lines = ["Great Lakes depth-gap audit", ""]
    lines.append("hole    = water in the mask with no depth in any bathy tile")
    lines.append("floor   = genuine water below 1 m, stored as 1 m by the encoding")
    lines.append("repaired= zero-depth in the pre-fix backup, non-zero now")
    lines.append("")
    for k, name in LAKES.items():
        if not water_px[k]:
            continue
        latm = lat_sum[k] / water_px[k]
        water_km2 = area_km2(water_px[k], latm, step)
        vals = np.concatenate(repaired_vals[k]) if repaired_vals[k] else np.array([])
        p50 = float(np.percentile(vals, 50)) if vals.size else float("nan")
        p90 = float(np.percentile(vals, 90)) if vals.size else float("nan")
        mx = float(vals.max()) if vals.size else float("nan")
        gain = C1 * np.log(vals) if vals.size else np.array([])
        rep_km2 = area_km2(repaired_px[k], repaired_lat[k] / repaired_px[k], step) if repaired_px[k] else 0.0
        rows.append(dict(lake=name, water_px=water_px[k], water_km2=round(water_km2, 1),
                         hole_px=hole_px[k], floor_below_1m_px=floor_px[k],
                         repaired_px=repaired_px[k], repaired_km2=round(rep_km2, 1),
                         repaired_p50_m=round(p50, 1) if vals.size else None,
                         repaired_p90_m=round(p90, 1) if vals.size else None,
                         repaired_max_m=round(mx, 1) if vals.size else None,
                         median_depth_term_gain_cd=round(float(np.median(gain)), 0) if vals.size else None))
        lines.append(f"{name}: {water_px[k]:,} water px ({water_km2:,.0f} km2), "
                     f"{hole_px[k]:,} holes, {floor_px[k]:,} genuine water below 1 m")
        if repaired_px[k]:
            lines.append(f"  repaired: {repaired_px[k]:,} px ({rep_km2:,.0f} km2, "
                         f"{100.0 * repaired_px[k] / water_px[k]:.2f}% of the lake)")
            lines.append(f"  restored depth m: p50 {p50:.1f}, p90 {p90:.1f}, max {mx:.1f}; "
                         f"median C1*ln(d) regained {np.median(gain):.0f} C-day")
        lines.append("")

    with (DIAG / "gl_depth_gaps.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with (DIAG / "gl_depth_gap_tiles.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["tile", "col", "lake", "repaired_px"])
        wr.writeheader()
        wr.writerows(sorted(per_tile, key=lambda r: -r["repaired_px"]))

    if per_tile:
        lines.append("Largest repairs by tile (row, col, lake, px):")
        for r in sorted(per_tile, key=lambda r: -r["repaired_px"])[:8]:
            lines.append(f"  r{r['tile']} c{r['col']} {r['lake']:<9} {r['repaired_px']:>8,}")
        lines.append("")
    lines.append("Total holes (no depth in any tile): " + f"{sum(hole_px.values()):,}")
    lines.append("Total repaired: " + f"{sum(repaired_px.values()):,} px")

    # ---- Straits figure: pre-repair backup vs current product ----
    x0, x1, y0, y1 = -85.40, -84.10, 45.55, 46.25
    after, _ = read_crop(RASTERS, gl, x0, x1, y0, y1)
    if BACKUP.exists():
        before, _ = read_crop(BACKUP, gl, x0, x1, y0, y1)
        before_title = "Before: missing depth stored as 1 m"
        suptitle = ("Straits of Mackinac: the Huron tile starts at 84.50 W; "
                    "the overlapping Michigan tile restores the depth")
    else:
        before = after
        before_title = "Before (backup not found; product shown)"
        suptitle = "Straits of Mackinac: repaired depth"

    cmap = LinearSegmentedColormap.from_list(
        "depth", ["#0b1932", "#1f4f7a", "#4f93b8", "#cfe8f2", "#ffffff"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150, sharey=True)
    for ax, arr, title in ((axes[0], before, before_title),
                           (axes[1], after, "After: depth from the overlapping tile")):
        im = ax.imshow(arr, extent=(x0, x1, y0, y1), origin="upper",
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
    fig.suptitle(suptitle, fontsize=10.5)
    fig.savefig(FIG / "gl_depth_gap_straits.png", bbox_inches="tight")
    plt.close(fig)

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
