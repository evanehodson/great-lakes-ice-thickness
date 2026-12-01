"""Fit one heat-storage parameter against the observed Great Lakes ice extent.

The canonical model has no term for the heat a deep lake stores over the open
water season, so it freezes the Great Lakes basins far beyond what the charts
show.  The smallest addition that cannot disturb the fitted inland model is a
penalty that is exactly zero over the fitted depth range:

    S_eff = S - C1*ln d - C2*max(0, d - 110)          d0 = 110 m
    h     = max(0, k*sqrt(max(0, S_eff)) - m*P)

`k`, `C1`, `m` and the inland train/validation split are frozen and re-read
from `data/derived/model_parameters.csv` / `web/fields/manifest.json`.  With
`d0 = 110 m`, one metre past the deepest training lake (109 m), every fitted
lake keeps its prediction exactly; `C2` is fitted only to observed Great Lakes
extent.  The protocol is pre-registered in `reports/heat-storage-plan.md`.

Observed: NOAA/GLERL daily lake-wide ice cover (see `fetch_glerl_ice.py`).
Modelled: the model evaluated on a 0.04 degree sample of the product depth
raster, at every 3-day frame of each season; the seasonal value is the frame
with the largest ice-covered area, matching `lake_michigan_ice.py`.

The per-frame ice fraction is found in closed form rather than by looping over
`C2`: at a given point, `h > 0` iff `C2 < (S - C1 ln d - (m P / k)^2) / pen`,
so sorting that threshold once gives the fraction for every candidate `C2`.
The closed form is checked against the direct evaluation on the first season.

Outputs:
  data/derived/diagnostics/heat_storage_scan.csv     calibration error by C2
  data/derived/diagnostics/heat_storage_seasons.csv  per lake and season
  data/derived/diagnostics/heat_storage_fit.txt      readable report
  reports/figures/heat_storage_fit.png               scan + validation scatter

Run:
  $env:PYTHONIOENCODING="utf-8"
  python python/fit_heat_storage.py
  python python/fit_heat_storage.py --seasons 1973 1985   # timing check
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glerl_ice_compare as gic          # noqa: E402  (table parsing)
import lake_michigan_ice as lmi         # noqa: E402  (raster + field readers)

ROOT = HERE.parent
DIAG = ROOT / "data" / "derived" / "diagnostics"
FIG = ROOT / "reports" / "figures"

D0 = 110.0                 # metres; one past the deepest training lake
DEEP_M = 100.0             # the "deep centre" metric
STRIDE = 48                # 48 * 3 arc-sec = 0.04 degree sample
CAL_YEARS = range(1973, 2001)     # ice years, inclusive: 28 seasons
VAL_YEARS = range(2001, 2026)     # ice years, inclusive: 25 seasons
LAKES = ("Superior", "Michigan", "Huron")


def lake_samples(lake: str, stride: int = STRIDE) -> dict:
    """Depth and area weight at a regular 0.04 degree sample of one lake."""
    man = lmi.load_manifest()
    gl = next(l for l in man["layers"] if l["name"] == "gl")
    lon0, lon1, lat0, lat1 = lmi.WINDOWS[lake]
    mask, dep, lon, lat = lmi.load_window(gl, lon0, lon1, lat0, lat1)
    sl = slice(None, None, stride)
    m, d = mask[sl, sl], dep[sl, sl]
    lon_s, lat_s = lon[sl], lat[sl]
    code = m.astype(np.int16) & 0x7F
    sel = ((m & lmi.FLAG8) == 0) & (code == lmi.CODES[lake])
    lon2 = np.broadcast_to(lon_s[None, :], m.shape)[sel]
    lat2 = np.broadcast_to(lat_s[:, None], m.shape)[sel]
    return dict(
        lon=lon2, lat=lat2,
        depth=np.exp(d[sel] / 40.0).astype(np.float32),
        w=np.cos(np.deg2rad(lat2)).astype(np.float32),
        cells=int(sel.sum()),
    )


def sample_frames(field: np.ndarray, grid: dict, lon: np.ndarray,
                  lat: np.ndarray) -> np.ndarray:
    """Bilinear sample every frame of a field at the fixed points."""
    out = np.empty((field.shape[0], lon.size), dtype=np.float32)
    for i in range(field.shape[0]):
        out[i] = lmi.bilinear(field[i], grid, lon, lat)
    return out


def _thresholds(Sf, Pf, smp: dict, model: dict) -> np.ndarray:
    """Per point and frame, the C2 above which there is no ice."""
    k = float(model["k"])
    C1 = float(model["C1"])
    m = float(model["m"])
    depth = smp["depth"]
    pen = np.maximum(0.0, depth - D0)[None, :]
    num = Sf - C1 * np.log(depth)[None, :] - (m * Pf / k) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        star = np.where(pen > 0, num / np.where(pen > 0, pen, 1.0),
                        np.where(num > 0, np.inf, -np.inf))
    return star


def fractions(star: np.ndarray, smp: dict, c2s: np.ndarray) -> tuple:
    """Ice fraction for every frame and C2: all cells, deep cells, shelf cells."""
    w = smp["w"]
    deep = smp["depth"] > DEEP_M
    shelf = smp["depth"] < D0
    dw = (w * deep).astype(np.float32)
    sw = (w * shelf).astype(np.float32)
    wsum, dsum, ssum = float(w.sum()), float(dw.sum()), float(sw.sum())
    n = star.shape[0]
    frac = np.empty((n, c2s.size), dtype=np.float32)
    deep_frac = np.zeros((n, c2s.size), dtype=np.float32)
    shelf_frac = np.zeros((n, c2s.size), dtype=np.float32)
    for i in range(n):
        s = star[i]
        order = np.argsort(s)
        sv = s[order]
        ws = w[order]
        cw = np.cumsum(ws, dtype=np.float64) / wsum
        idx = np.searchsorted(sv, c2s, side="right")
        frac[i] = 1.0 - np.where(idx > 0, cw[np.maximum(idx - 1, 0)], 0.0)
        if dsum > 0:
            cwd = np.cumsum(ws * deep[order], dtype=np.float64) / dsum
            deep_frac[i] = 1.0 - np.where(idx > 0, cwd[np.maximum(idx - 1, 0)], 0.0)
        if ssum > 0:
            cws = np.cumsum(ws * shelf[order], dtype=np.float64)
            shelf_frac[i] = (ssum - np.where(idx > 0, cws[np.maximum(idx - 1, 0)], 0.0)) / wsum
    return frac, deep_frac, shelf_frac


def fractions_direct(Sf, Pf, smp: dict, c2s: np.ndarray, model: dict) -> np.ndarray:
    """The slow but obvious evaluation, used only to check the closed form."""
    k, C1, m = float(model["k"]), float(model["C1"]), float(model["m"])
    depth = smp["depth"]
    base = Sf - C1 * np.log(depth)[None, :]
    pen = np.maximum(0.0, depth - D0)[None, :]
    w = smp["w"]
    out = np.empty((Sf.shape[0], c2s.size), dtype=np.float32)
    for j, c2 in enumerate(c2s):
        h = k * np.sqrt(np.maximum(0.0, base - c2 * pen)) - m * Pf
        out[:, j] = ((h > 0) * w).sum(1) / w.sum()
    return out


def season_curves(year: int, samples: dict, c2s: np.ndarray, model: dict) -> dict:
    """Per lake: frame dates, ice fraction and deep fraction for every C2."""
    S, P, frames, grid, _ = lmi.load_season(year)
    out = {"frames": frames}
    for lake, smp in samples.items():
        Sf = sample_frames(S, grid, smp["lon"], smp["lat"])
        Pf = sample_frames(P, grid, smp["lon"], smp["lat"])
        star = _thresholds(Sf, Pf, smp, model)
        out[lake] = fractions(star, smp, c2s)
        out[lake] = out[lake] + (star[:, int(np.argmax(smp["depth"]))].copy(),)
        if year == 1973 and lake == "Superior":
            direct = fractions_direct(Sf, Pf, smp, c2s, model)
            err = float(np.abs(direct - out[lake][0]).max())
            if err > 1e-5:
                raise RuntimeError(f"closed form disagrees with direct: {err}")
    return out


def observed_peaks() -> dict:
    """Ice year -> (peak date, peak %, days with a chart), per lake."""
    peaks = {}
    for lake, stem in gic.LAKES.items():
        daily = gic.parse_daily(gic.fetch(stem))
        peaks[lake] = {}
        for year, obs in daily.items():
            if obs:
                date, pct = max(obs, key=lambda t: t[1])
                peaks[lake][year] = (date, pct)
    return peaks


def per_lake_errors(obs: dict, mod: dict, years) -> dict:
    """bias, MAE, RMSE, r for model minus observed over the given ice years."""
    both = [(obs[y][1], mod[y]) for y in years if y in obs and y in mod]
    if not both:
        return dict(n=0)
    o = np.array([b[0] for b in both], dtype=float)
    p = np.array([b[1] for b in both], dtype=float)
    d = p - o
    return dict(n=len(both), obs_mean=float(o.mean()), mod_mean=float(p.mean()),
                bias=float(d.mean()), mae=float(np.abs(d).mean()),
                rmse=float(np.sqrt((d ** 2).mean())),
                r=float(np.corrcoef(o, p)[0, 1]) if len(both) > 2 else float("nan"))


def sampling_check(peak: dict, i0: int) -> str:
    """Compare the 0.04 degree peaks at C2 = 0 with the full-resolution fv."""
    parts = []
    for lake in LAKES:
        path = DIAG / f"lake_ice_area_{lake.lower()}_all.csv"
        if not path.exists():
            continue
        full = {}
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                full[r["season"]] = float(r["ice_pct"])
        diffs = [abs(float(v[i0]) - full[lab])
                 for y, v in peak[lake].items()
                 for lab in [f"{y - 1}-{str(y)[-2:]}"] if lab in full]
        if diffs:
            parts.append(f"{lake}: {len(diffs)} matched seasons, mean |0.04 deg - "
                         f"3 arc-sec| {np.mean(diffs):.1f} pp, max {np.max(diffs):.1f} pp")
    return "\n".join(parts) if parts else "full-resolution diagnostic not available yet"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seasons", nargs="*", type=int,
                    help="only these season start years (timing check)")
    ap.add_argument("--c2-max", type=float, default=5.0)
    ap.add_argument("--c2-step", type=float, default=0.25)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)

    DIAG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    _S, _P, _frames, _grid, model = lmi.load_season(2024)
    c2s = np.round(np.arange(0.0, args.c2_max + 1e-9, args.c2_step), 4)

    print("heat storage: one parameter beyond the fitted depth range")
    print(f"  k={float(model['k']):.4f} C1={float(model['C1']):.4f} "
          f"m={float(model['m']):.4f}  d0={D0:.0f} m  C2 in "
          f"[{c2s[0]:.2f}, {c2s[-1]:.2f}]")

    samples = {}
    for lake in LAKES:
        samples[lake] = lake_samples(lake)
        print(f"  {lake:9} {samples[lake]['cells']:>6,} sample cells at "
              f"0.04 deg, deepest {samples[lake]['depth'].max():.1f} m")

    years = sorted(args.seasons) if args.seasons else list(range(1972, 2025))
    curves = {}
    for year in years:
        curves[year] = season_curves(year, samples, c2s, model)
        print(f"  season {year}-{str(year + 1)[-2:]}  "
              f"{len(curves[year]['frames'])} frames  "
              f"[{time.time() - t0:.0f} s]")

    # Peak ice area per lake, season and C2.  A season start year Y is the
    # season (Y)-(Y+1); the ice year is Y+1, matching the GLERL columns.
    peak = {lake: {} for lake in LAKES}
    peak_date = {lake: {} for lake in LAKES}
    peak_deep = {lake: {} for lake in LAKES}     # deep fraction at that frame
    peak_shelf = {lake: {} for lake in LAKES}    # shelf-only limit, peak over frames
    peak_idx = {lake: {} for lake in LAKES}
    deepest_star = {lake: {} for lake in LAKES}
    for year in years:
        frames = curves[year]["frames"]
        for lake in LAKES:
            frac, deep_frac, shelf_frac, d_star = curves[year][lake]
            j = frac.argmax(axis=0)
            peak[lake][year + 1] = frac[j, np.arange(c2s.size)] * 100.0
            peak_deep[lake][year + 1] = deep_frac[j, np.arange(c2s.size)] * 100.0
            peak_shelf[lake][year + 1] = float(shelf_frac[:, 0].max()) * 100.0
            peak_date[lake][year + 1] = [frames[k] for k in j]
            peak_idx[lake][year + 1] = j
            deepest_star[lake][year + 1] = d_star

    obs = observed_peaks()
    if args.seasons:
        print("\ntiming check only; not writing the report")
        for lake in LAKES:
            for y in sorted(peak[lake]):
                print(f"  {lake:9} {y} obs {obs[lake].get(y, (None, float('nan')))[1]:5.1f}  "
                      f"C2=0 {peak[lake][y][0]:5.1f}")
        return 0

    i0 = int(np.argmin(np.abs(c2s)))            # C2 = 0
    cal = [y for y in CAL_YEARS if y in peak["Michigan"]]
    val = [y for y in VAL_YEARS if y in peak["Michigan"]]

    # --- calibration scan -------------------------------------------------
    scan_rows = []
    for j, c2 in enumerate(c2s):
        row = {"C2": float(c2)}
        for lake in LAKES:
            e = per_lake_errors(obs[lake], {y: float(peak[lake][y][j]) for y in cal},
                                cal)
            row[lake] = e["mae"]
        row["mean"] = float(np.mean([row[l] for l in LAKES]))
        scan_rows.append(row)
    best = min(scan_rows, key=lambda r: r["mean"])
    jbest = int(np.argmin([r["mean"] for r in scan_rows]))
    c2_best = float(best["C2"])

    # --- leave one lake out ----------------------------------------------
    loo_rows = []
    for held in LAKES:
        others = [l for l in LAKES if l != held]
        k = int(np.argmin([np.mean([r[l] for l in others]) for r in scan_rows]))
        c2_loo = float(c2s[k])
        e_loo = per_lake_errors(obs[held],
                                {y: float(peak[held][y][k]) for y in cal}, cal)
        e_glob = per_lake_errors(obs[held],
                                 {y: float(peak[held][y][jbest]) for y in cal}, cal)
        loo_rows.append(dict(lake=held, c2=c2_loo, mae_loo=e_loo["mae"],
                             bias_loo=e_loo["bias"], mae_global=e_glob["mae"],
                             bias_global=e_glob["bias"]))

    # --- one-shot validation ---------------------------------------------
    val_rows = []
    for lake in LAKES:
        base = per_lake_errors(obs[lake],
                               {y: float(peak[lake][y][i0]) for y in val}, val)
        new = per_lake_errors(obs[lake],
                              {y: float(peak[lake][y][jbest]) for y in val}, val)
        base["lake"], new["lake"] = lake, lake
        val_rows.append((lake, base, new))

    mae0 = float(np.mean([b["mae"] for _, b, _ in val_rows]))
    mae1 = float(np.mean([n["mae"] for _, _, n in val_rows]))
    improve = 1.0 - mae1 / mae0
    bias_worst = max(abs(n["bias"]) - abs(b["bias"]) for _, b, n in val_rows)

    deep0 = np.array([peak_deep[l][y][i0] for l in LAKES for y in val])
    deep1 = np.array([peak_deep[l][y][jbest] for l in LAKES for y in val])
    frozen0 = int((deep0 > 0).sum())
    frozen1 = int((deep1 > 0).sum())
    deepest_frozen0 = sum(
        1 for l in LAKES for y in val
        if deepest_star[l][y][peak_idx[l][y][i0]] > c2s[i0])
    deepest_frozen1 = sum(
        1 for l in LAKES for y in val
        if deepest_star[l][y][peak_idx[l][y][jbest]] > c2_best)

    # --- inland metrics must be unchanged --------------------------------
    inland = inland_check()

    ship = (improve >= 0.30) and (bias_worst <= 5.0) and (frozen1 < len(deep1))

    # --- write the tables -------------------------------------------------
    with (DIAG / "heat_storage_scan.csv").open("w", encoding="utf-8", newline="") as f:
        cols = ["C2"] + list(LAKES) + ["mean"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in scan_rows:
            wr.writerow({c: round(r[c], 2) for c in cols})

    season_rows = []
    for lake in LAKES:
        for y in sorted(peak[lake]):
            season_rows.append(dict(
                lake=lake, ice_year=y, season=f"{y - 1}-{str(y)[-2:]}",
                obs_peak_pct=round(float(obs[lake].get(y, (None, float("nan")))[1]), 1),
                obs_peak_date=obs[lake][y][0].isoformat() if y in obs[lake] else "",
                model_peak0_pct=round(float(peak[lake][y][i0]), 1),
                model_peak0_date=peak_date[lake][y][i0],
                model_peak_pct=round(float(peak[lake][y][jbest]), 1),
                model_peak_date=peak_date[lake][y][jbest],
                deep0_pct=round(float(peak_deep[lake][y][i0]), 1),
                deep_pct=round(float(peak_deep[lake][y][jbest]), 1)))
    with (DIAG / "heat_storage_seasons.csv").open("w", encoding="utf-8", newline="") as f:
        cols = list(season_rows[0].keys())
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(season_rows)

    # --- readable report --------------------------------------------------
    out = []
    out.append("=== Heat storage: C2 fitted to observed Great Lakes ice extent ===")
    out.append(f"frozen k={float(model['k']):.4f} C1={float(model['C1']):.4f} "
               f"m={float(model['m']):.4f}; d0={D0:.0f} m; "
               f"S_eff = S - C1*ln d - C2*max(0, d - d0)")
    out.append(f"sample 0.04 deg, every frame; calibration ice years "
               f"{cal[0]}-{cal[-1]} ({len(cal)}), validation {val[0]}-{val[-1]} ({len(val)})")
    out.append("sampling check at C2 = 0 (coarse grid vs 3 arc-second):")
    out.append("  " + sampling_check(peak, i0).replace("\n", "\n  "))
    out.append("")
    out.append("calibration scan, mean absolute error of the seasonal peak (pp)")
    out.append(f"{'C2':>6} " + "".join(f"{l:>10}" for l in LAKES) + f"{'mean':>9}")
    for r in scan_rows:
        mark = "  <- best" if r is best else ""
        out.append(f"{r['C2']:>6.2f} " + "".join(f"{r[l]:>10.1f}" for l in LAKES)
                   + f"{r['mean']:>9.1f}{mark}")
    out.append("")
    out.append("leave one lake out (C2 chosen on the other two lakes' calibration years)")
    out.append(f"{'held-out':>10} {'C2':>6} {'MAE at LOO C2':>14} {'MAE at global':>14} "
               f"{'bias LOO':>9} {'bias global':>12}")
    for r in loo_rows:
        out.append(f"{r['lake']:>10} {r['c2']:>6.2f} {r['mae_loo']:>14.1f} "
                   f"{r['mae_global']:>14.1f} {r['bias_loo']:>9.1f} "
                   f"{r['bias_global']:>12.1f}")
    out.append("")
    out.append(f"validation (ice years {val[0]}-{val[-1]}, never used in the scan)")
    out.append(f"{'lake':>9} {'n':>3} {'obs':>6} {'C2=0':>6} {'best':>6} "
               f"{'bias0':>6} {'bias':>6} {'MAE0':>6} {'MAE':>6} "
               f"{'RMSE0':>6} {'RMSE':>6} {'r0':>5} {'r':>5}")
    for lake, b, n in val_rows:
        out.append(f"{lake:>9} {b['n']:>3} {b['obs_mean']:>6.1f} {b['mod_mean']:>6.1f} "
                   f"{n['mod_mean']:>6.1f} {b['bias']:>+6.1f} {n['bias']:>+6.1f} "
                   f"{b['mae']:>6.1f} {n['mae']:>6.1f} {b['rmse']:>6.1f} "
                   f"{n['rmse']:>6.1f} {b['r']:>+5.2f} {n['r']:>+5.2f}")
    out.append(f"{'mean MAE':>9} {mae0:>47.1f} {mae1:>6.1f}")
    out.append("")
    out.append(f"deep centre (> {DEEP_M:.0f} m) ice cover at the peak frame, all lakes "
               f"and validation seasons: median {np.median(deep0):.1f}% -> "
               f"{np.median(deep1):.1f}%; seasons with any ice there "
               f"{frozen0}/{len(deep0)} -> {frozen1}/{len(deep1)}")
    out.append(f"deepest sampled cell frozen at the peak frame: "
               f"{deepest_frozen0}/{len(deep0)} -> {deepest_frozen1}/{len(deep1)} seasons")
    out.append(f"peak MAE improvement {100 * improve:+.1f}% "
               f"(threshold >= 30%); worst |bias| change {bias_worst:+.1f} pp "
               f"(threshold <= 5)")
    out.append("")
    out.append(f"family limit: C2 can only remove ice from water deeper than {D0:.0f} m, "
               f"so the shelf sets a floor")
    for lake in LAKES:
        smp = samples[lake]
        shallow = float(smp["w"][smp["depth"] < D0].sum() / smp["w"].sum()) * 100.0
        e = per_lake_errors(obs[lake], {y: peak_shelf[lake][y] for y in val}, val)
        out.append(f"  {lake:9} {shallow:5.1f}% of area below {D0:.0f} m; "
                   f"with the deep water kept ice-free the validation peak MAE "
                   f"would still be {e['mae']:.1f} pp (bias {e['bias']:+.1f})")
    floor = float(np.mean([
        per_lake_errors(obs[lake], {y: peak_shelf[lake][y] for y in val}, val)["mae"]
        for lake in LAKES]))
    out.append(f"  equal-weight mean {floor:.1f} pp; the 30% rule needs {0.70 * mae0:.1f} pp, "
               f"{'reachable' if floor <= 0.70 * mae0 else 'unreachable by this family'}")
    out.append("")
    out.append(inland["text"])
    out.append("")
    out.append(f"VERDICT: {'SHIP' if ship else 'DO NOT SHIP'} C2 = {c2_best:.2f}"
               if ship else
               f"VERDICT: DO NOT SHIP. Best calibration C2 = {c2_best:.2f} "
               f"fails a pre-registered rule above.")
    text = "\n".join(out) + "\n"
    (DIAG / "heat_storage_fit.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    if not args.no_figure:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), dpi=150)
        ax = axes[0, 0]
        for lake in LAKES:
            ax.plot(c2s, [r[lake] for r in scan_rows], lw=1.2, label=lake)
        ax.plot(c2s, [r["mean"] for r in scan_rows], color="k", lw=2, label="lake mean")
        ax.axvline(c2_best, color="#b03a2e", lw=1, ls="--")
        ax.set_xlabel("C2 (deg C day per metre below 110 m)")
        ax.set_ylabel("calibration peak MAE (pp)")
        ax.set_title(f"C2 scan, ice years {cal[0]}-{cal[-1]}", fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=7, frameon=False)
        for ax, lake in zip(axes.flat[1:], LAKES):
            o = np.array([obs[lake][y][1] for y in val if y in obs[lake]])
            p0 = np.array([peak[lake][y][i0] for y in val if y in obs[lake]])
            p1 = np.array([peak[lake][y][jbest] for y in val if y in obs[lake]])
            ax.plot([0, 100], [0, 100], color="#8899aa", lw=1, ls="--")
            ax.scatter(o, p0, s=16, color="#b03a2e", alpha=0.6, label="current")
            ax.scatter(o, p1, s=16, color="#2b6f9e", alpha=0.8,
                       label=f"C2 = {c2_best:.2f}")
            ax.set_xlim(0, 102)
            ax.set_ylim(0, 102)
            ax.set_title(f"Lake {lake}, validation {val[0]}-{val[-1]}", fontsize=10)
            ax.set_xlabel("observed peak ice cover (%)")
            ax.set_ylabel("modelled peak (%)")
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(fontsize=7, frameon=False, loc="lower right")
        fig.suptitle("Heat-storage term: one parameter against observed extent", fontsize=11)
        fig.tight_layout()
        fig.savefig(FIG / "heat_storage_fit.png", bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {(FIG / 'heat_storage_fit.png').relative_to(ROOT)}")

    print(f"elapsed {time.time() - t0:.1f} s")
    return 0


def inland_check() -> dict:
    """Recompute the inland held-out predictions with the new term.

    Every training and validation lake is shallower than d0, so the penalty is
    zero and the predictions must be bit-identical.  Report the recomputed
    metrics next to the frozen ones.
    """
    params = np.genfromtxt(ROOT / "data" / "derived" / "model_parameters.csv",
                           delimiter=",", names=True, dtype=None, encoding="utf-8")
    k, C0, C1, m = (float(params["k"]), float(params["C0"]),
                    float(params["C1"]), float(params["m"]))
    rows = list(csv.DictReader((ROOT / "data" / "derived" /
                                "validation_predictions_v2.csv").open(encoding="utf-8")))
    y = np.array([float(r["total_cm"]) for r in rows])
    d = np.array([float(r["depth_m"]) for r in rows])
    S = np.array([float(r["cfdd"]) for r in rows])
    P = np.array([float(r["pdd"]) for r in rows])

    def metrics(pred):
        res = pred - y
        return dict(rmse=float(np.sqrt((res ** 2).mean())),
                    mae=float(np.abs(res).mean()), bias=float(res.mean()),
                    r2=float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()))

    def evaluate(c2):
        return np.maximum(0.0, k * np.sqrt(np.maximum(
            0.0, S - C0 - C1 * np.log(np.maximum(d, 1.0))
            - c2 * np.maximum(0.0, d - D0))) - m * P)

    base = metrics(evaluate(0.0))
    other = metrics(evaluate(3.0))
    shift = float(np.abs(evaluate(3.0) - evaluate(0.0)).max())
    changed = int((np.abs(evaluate(3.0) - evaluate(0.0)) > 1e-9).sum())
    text = (f"inland held-out n={y.size}, deepest lake {d.max():.1f} m "
            f"(d0 {D0:.0f} m): RMSE {base['rmse']:.2f} cm, MAE {base['mae']:.2f}, "
            f"bias(pred-obs) {base['bias']:+.2f}, R2 {base['r2']:.3f} "
            f"(frozen reference 11.23 / 8.69 / 1.37 magnitude / 0.556)\n"
            f"  recomputed with C2 = 3: RMSE {other['rmse']:.2f}, MAE {other['mae']:.2f}, "
            f"bias {other['bias']:+.2f}; max |change| {shift:.2e} cm over "
            f"{changed} rows (must be 0)")
    return dict(text=text, base=base, other=other, shift=shift)


if __name__ == "__main__":
    sys.exit(main())
