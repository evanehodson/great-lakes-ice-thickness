"""Compare modelled peak ice cover with the GLERL daily Great Lakes record.

The model freezes the deep basins, so the honest test is not another inland
lake but the lakes themselves: how much of each Great Lake is observed to be
ice-covered at its seasonal peak, and how much does the model freeze?

Observed: NOAA/GLERL daily average ice cover by lake, 1973-present
(https://www.glerl.noaa.gov/data/ice/glicd/daily/).  One column per ice year,
one row per calendar day from November to June; `NA` means no chart, which is
not the same as zero.  The files are small text tables and are cached under
data/raw/glerl/.

Modelled: the per-season peak rows written by `lake_michigan_ice.py --all`
(`data/derived/diagnostics/lake_ice_area_{lake}_all.csv`).  Every row is the
frame with the largest ice-covered area that season, which is the right
quantity to compare with an observed seasonal maximum.

Outputs:
  data/derived/diagnostics/glerl_ice_peak.csv
  reports/figures/gl_ice_peak_observed_vs_model.png

Run:  $env:PYTHONIOENCODING="utf-8"; python python/glerl_ice_compare.py
"""

from __future__ import annotations

import csv
import datetime as dt
import pathlib
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "glerl"
DIAG = ROOT / "data" / "derived" / "diagnostics"
FIG = ROOT / "reports" / "figures"
BASE = "https://www.glerl.noaa.gov/data/ice/glicd/daily/"
LAKES = {"Superior": "sup", "Michigan": "mic", "Huron": "hur"}
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
     "Nov", "Dec"], start=1)}


def fetch(name: str) -> pathlib.Path:
    """Download one daily table once and cache it."""
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / f"{name}.txt"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(BASE + f"{name}.txt",
                                 headers={"User-Agent": "ice-map-build"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())
    return dest


def parse_daily(path: pathlib.Path) -> dict[int, list[tuple[dt.date, float]]]:
    """Ice year -> [(date, lake-wide ice cover %), ...] ignoring NA."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    years = [int(y) for y in lines[0].split()]
    out: dict[int, list[tuple[dt.date, float]]] = {y: [] for y in years}
    for ln in lines[1:]:
        parts = ln.split()
        mon, day = parts[0].split("-")
        if mon not in MONTHS:
            continue
        vals = parts[1:]
        if len(vals) != len(years):
            raise RuntimeError(f"{path.name}: {len(vals)} values for {len(years)} years")
        for y, v in zip(years, vals):
            if v.upper() == "NA":
                continue
            # A January-June row belongs to the ice year; Nov-Dec to the year
            # before, which is why the column is named for the January.
            year = y if MONTHS[mon] <= 6 else y - 1
            out[y].append((dt.date(year, MONTHS[mon], int(day)), float(v)))
    return out


def season_label(ice_year: int) -> str:
    return f"{ice_year - 1}-{str(ice_year)[-2:]}"


def load_model(lake: str) -> tuple[dict[str, dict], str]:
    """Modelled peaks by season label, from the best available source."""
    full = DIAG / f"lake_ice_area_{lake.lower()}_all.csv"
    if full.exists():
        with full.open(encoding="utf-8", newline="") as f:
            return {r["season"]: r for r in csv.DictReader(f)}, "3 arc-second diagnostic"
    fit = DIAG / "heat_storage_seasons.csv"
    if fit.exists():
        out = {}
        with fit.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["lake"] == lake:
                    out[r["season"]] = dict(ice_pct=r["model_peak0_pct"],
                                            date=r["model_peak0_date"])
        if out:
            return out, "0.04 deg grid (fit_heat_storage.py)"
    return {}, "none"


def main() -> int:
    DIAG.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    summary: list[str] = []
    for lake, stem in LAKES.items():
        daily = parse_daily(fetch(stem))
        model, source = load_model(lake)

        obs_peaks = {}
        for ice_year, obs in daily.items():
            if not obs:
                continue
            peak_date, peak = max(obs, key=lambda t: t[1])
            obs_peaks[ice_year] = (peak_date, peak, len(obs))

        vals = np.array([v[1] for v in obs_peaks.values()])
        summary.append(
            f"{lake}: observed seasonal peak 1973-{max(obs_peaks) if obs_peaks else '?'} "
            f"n={vals.size}, median {np.median(vals):.1f}%, p90 {np.percentile(vals, 90):.1f}%, "
            f"max {vals.max():.1f}%, fully covered in {int((vals >= 99.5).sum())} seasons"
            if vals.size else f"{lake}: no observed peaks")

        for ice_year, (peak_date, peak, n_obs) in sorted(obs_peaks.items()):
            lab = season_label(ice_year)
            m = model.get(lab)
            rows.append(dict(
                lake=lake, ice_year=ice_year, season=lab,
                obs_peak_pct=round(peak, 1), obs_peak_date=peak_date.isoformat(),
                obs_days=n_obs,
                model_peak_pct=round(float(m["ice_pct"]), 1) if m else "",
                model_peak_date=m["date"] if m else "",
                model_minus_obs=round(float(m["ice_pct"]) - peak, 1) if m else ""))

        if model and obs_peaks:
            both = [(obs_peaks[y][1], float(model[season_label(y)]["ice_pct"]))
                    for y in sorted(obs_peaks)
                    if season_label(y) in model]
            if both:
                o = np.array([b[0] for b in both])
                p = np.array([b[1] for b in both])
                d = p - o
                summary.append(
                    f"  matched {len(both)} seasons [{source}]: model {p.mean():.1f}% vs observed "
                    f"{o.mean():.1f}%, bias {d.mean():+.1f} pp, MAE {np.abs(d).mean():.1f} pp, "
                    f"RMSE {np.sqrt((d ** 2).mean()):.1f} pp, r {np.corrcoef(o, p)[0, 1]:+.2f}")

    out_csv = DIAG / "glerl_ice_peak.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        cols = list(rows[0].keys())
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    text = "\n".join(["GLERL observed peak ice cover vs the model", ""] + summary)
    (DIAG / "glerl_ice_peak.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {out_csv.relative_to(ROOT)}")

    # ---- figure: observed vs modelled seasonal peak, one panel per lake ----
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), dpi=150, sharex=True, sharey=True)
    for ax, lake in zip(axes, LAKES):
        sub = [r for r in rows if r["lake"] == lake and r["model_peak_pct"] != ""]
        o = np.array([r["obs_peak_pct"] for r in sub], dtype=float)
        p = np.array([r["model_peak_pct"] for r in sub], dtype=float)
        ax.plot([0, 100], [0, 100], color="#8aa", lw=1, ls="--")
        ax.scatter(o, p, s=18, alpha=0.75, color="#2b6f9e", edgecolor="none")
        ax.set_xlim(0, 102)
        ax.set_ylim(0, 102)
        ax.set_title(f"Lake {lake}", fontsize=10)
        ax.set_xlabel("observed peak ice cover (%)")
        ax.grid(alpha=0.25, lw=0.5)
        if o.size:
            ax.text(0.04, 0.94, f"n={o.size}\nbias {np.mean(p - o):+.0f} pp",
                    transform=ax.transAxes, va="top", fontsize=8)
    axes[0].set_ylabel("modelled peak ice cover (%)")
    fig.suptitle("Seasonal peak ice cover, 1973 onward: the model fills the basins, "
                 "the charts do not", fontsize=11)
    fig.savefig(FIG / "gl_ice_peak_observed_vs_model.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {(FIG / 'gl_ice_peak_observed_vs_model.png').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
