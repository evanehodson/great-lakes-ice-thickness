"""Peak ice thickness by season and lake, and whether it is trending.

One number per season per lake: the **basin-mean ice thickness**, area-weighted
with cos(latitude), at the frame where that lake's ice-covered area is largest.
That is the same frame and the same weighting as `lake_michigan_ice.py`, so the
series is the quantity the map is showing at its fullest, not an arbitrary date.

**Pre-registered before looking at any result** (2026-11-30, written first and
never changed after seeing the numbers):

- record: seasons 1950-51 to 2024-25, 75 seasons; no gaps, no exclusions;
- low ice year: a season whose basin-mean peak thickness is **below the 25th
  percentile of that lake's own 75-season record** (linear interpolation);
- halves: the first 38 seasons (1950-51 to 1987-88) against the last 37
  (1988-89 to 2024-25);
- tests: two-sided Mann-Kendall at alpha = 0.05 with the tie-corrected
  variance and a continuity correction, Theil-Sen slope with its 95% interval,
  Fisher's exact test on the 2x2 table of low/high years by half, and a
  logistic regression of low-year (yes/no) on year (Wald p, odds ratio per
  decade);
- primary lake: **Michigan**, because it has the most complete diagnostic and
  the largest observed swings; Superior and Huron are reported the same way as
  secondary series. Nothing is chosen after seeing which lake trends best.

The model is forced by ERA5 freezing degree-days, so a trend here is a trend in
the forcing expressed through the ice model, not an independent measurement.
The observed GLERL peak ice cover is run through the same test as a
cross-check, clearly separated.

**Robustness checks, added after the pre-registered result and not used to pick
the headline**: the Hamed-Rao variance correction for serial correlation (a
naive Mann-Kendall p is too optimistic when winters are autocorrelated), a
moving-block bootstrap interval for the Theil-Sen slope, the low-year test at
the 20th and 33rd percentiles as well as the fixed 25th, and the model's own
trend over the GLERL overlap years so the two are compared like for like.

Outputs:
  data/derived/diagnostics/peak_thickness_series.csv
  data/derived/diagnostics/video_peak_frames.csv
  data/derived/diagnostics/video_pulse_frames.csv
  data/derived/diagnostics/peak_thickness_trend.txt
  reports/figures/peak_thickness_trend.png

Run:  $env:PYTHONIOENCODING="utf-8"; python python/peak_thickness_series.py
"""

from __future__ import annotations

import csv
import math
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_heat_storage as fhs          # noqa: E402  (0.04 degree sampling)
import lake_michigan_ice as lmi         # noqa: E402  (raster + field readers)

ROOT = HERE.parent
DIAG = ROOT / "data" / "derived" / "diagnostics"
FIG = ROOT / "reports" / "figures"

SEASONS = list(range(1950, 2025))
LAKES = ("Superior", "Michigan", "Huron")
PRIMARY = "Michigan"
LOW_Q = 0.25
HALF = 38                      # 1950-1987 inclusive, then 1988-2024
ONSET = 0.10                   # mean lake fraction that counts as "ice present"


# --------------------------------------------------------------------------
# the series


def build_series() -> tuple[list[dict], dict]:
    model = lmi.load_season(2024)[4]
    k, C1, m = float(model["k"]), float(model["C1"]), float(model["m"])
    samples = {lake: fhs.lake_samples(lake) for lake in LAKES}
    rows: list[dict] = []
    video = {}
    for year in SEASONS:
        t0 = time.time()
        S, P, frames, grid, _ = lmi.load_season(year)
        per = {}
        for lake, smp in samples.items():
            depth = smp["depth"]
            w = smp["w"]
            wsum = float(w.sum())
            Sf = fhs.sample_frames(S, grid, smp["lon"], smp["lat"])
            Pf = fhs.sample_frames(P, grid, smp["lon"], smp["lat"])
            arg = Sf - C1 * np.log(depth)[None, :]
            h = np.maximum(0.0, k * np.sqrt(np.maximum(arg, 0.0)) - m * Pf)
            frac = (h > 0).astype(np.float32) @ w / wsum
            mean_cm = h @ w / wsum
            j = int(np.argmax(frac))
            per[lake] = dict(frame=j, date=str(frames[j]), ice_pct=100.0 * float(frac[j]),
                             mean_cm=float(mean_cm[j]), frac=frac)
        tot = sum(per[l]["frac"] for l in LAKES) / float(len(LAKES))
        peak_j = int(np.argmax(tot))
        present = np.flatnonzero(tot >= ONSET)
        if present.size:
            bare_j = max(0, int(present[0]) - 1)
            on_j, melt_j = int(present[0]), int(present[-1])
        else:
            bare_j = on_j = melt_j = peak_j
        video[year] = dict(
            frame=peak_j, date=str(frames[peak_j]),
            pulse=[(nm, j, str(frames[j])) for nm, j in
                   (("bare", bare_j), ("first ice", on_j),
                    ("peak", peak_j), ("melt", melt_j))])
        for lake in LAKES:
            p = per[lake]
            rows.append(dict(
                lake=lake, season=f"{year}-{str(year + 1)[-2:]}", year=year,
                date=p["date"], frame=p["frame"],
                ice_pct=round(p["ice_pct"], 1),
                mean_cm=round(p["mean_cm"], 2)))
        summary = "  ".join(
            f"{l[:3]} {per[l]['mean_cm']:5.1f} cm" for l in LAKES)
        print(f"  {year}-{str(year + 1)[-2:]}  {summary}  [{time.time() - t0:.1f} s]")
    return rows, video


# --------------------------------------------------------------------------
# tests


def mann_kendall(y: np.ndarray) -> dict:
    n = y.size
    i, j = np.triu_indices(n, 1)
    s = float(np.sign(y[j] - y[i]).sum())
    _, counts = np.unique(y, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5)
           - float(np.sum(counts * (counts - 1) * (2 * counts + 5)))) / 18.0
    if s > 0:
        z = (s - 1) / math.sqrt(var)
    elif s < 0:
        z = (s + 1) / math.sqrt(var)
    else:
        z = 0.0
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    tau = float(stats.kendalltau(np.arange(n, dtype=float), y).statistic)
    return dict(S=s, z=z, p=p, tau=tau, n=n, var=var)


def hamed_rao(y: np.ndarray, mk: dict) -> dict:
    """Mann-Kendall with the Hamed-Rao variance correction for serial correlation.

    Naive p-values assume independent seasons; winters are not independent, and
    a positive lag-1 autocorrelation inflates S's variance and makes the naive
    test too optimistic.  The lag-1 term is estimated on the Theil-Sen residuals
    (so the trend is not mistaken for persistence), bias-corrected with the
    Salas et al. form, and the AR(1) spectrum is carried through the
    n(n-1)(n-2) weighting.  With no autocorrelation the correction is the
    identity.
    """
    n = y.size
    slope, intercept, _, _ = stats.theilslopes(y, np.arange(n, dtype=float))
    resid = y - (intercept + slope * np.arange(n, dtype=float))
    r1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    r1c = float(np.clip((n * r1 + 2.0) / (n - 4.0), -0.999, 0.999))
    k = np.arange(1, n, dtype=float)
    rho = r1c ** k
    # Hamed & Rao (1998): Var*(S) = Var(S) * n/n*, and the ratio is the factor
    # below.  It is 1 for independent data and > 1 for positive persistence.
    factor = 1.0 + (2.0 / (n * (n - 1) * (n - 2))) * float(
        np.sum((n - k) * (n - k - 1) * (n - k - 2) * rho))
    var = mk["var"] * factor
    s = mk["S"]
    if s > 0:
        z = (s - 1) / math.sqrt(var)
    elif s < 0:
        z = (s + 1) / math.sqrt(var)
    else:
        z = 0.0
    return dict(r1=r1, r1_used=r1c, n_eff=n / factor, factor=factor, z=z,
                p=2.0 * (1.0 - stats.norm.cdf(abs(z))))


def block_bootstrap(y: np.ndarray, x: np.ndarray, block: int = 5,
                    reps: int = 2000, seed: int = 20261130) -> dict:
    """Moving-block bootstrap of the Theil-Sen slope, so autocorrelation widens
    the interval instead of being assumed away."""
    rng = np.random.default_rng(seed)
    n = y.size
    nb = int(math.ceil(n / block))
    slopes = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        slopes[i] = stats.theilslopes(y[idx], x[idx])[0] * 10.0
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return dict(lo_dec=float(lo), hi_dec=float(hi))


def threshold_sensitivity(y: np.ndarray, x: np.ndarray) -> list[dict]:
    """The low-year test at 20, 25 and 33 percent.  25 is the pre-registered
    threshold; the others are reported so the reader can see how much the
    frequency result depends on it."""
    out = []
    for q in (0.20, 0.25, 0.33):
        cut = float(np.percentile(y, 100 * q))
        low = y < cut
        a, b = int(low[:HALF].sum()), int(low[HALF:].sum())
        table = [[a, HALF - a], [b, (75 - HALF) - b]]
        _, fp = stats.fisher_exact(table)
        out.append(dict(q=q, cut=cut, first=a, second=b, fisher_p=float(fp),
                        odds=float(logistic(low.astype(float), x)["odds_decade"]),
                        logit_p=float(logistic(low.astype(float), x)["p"])))
    return out


def theil_sen(y: np.ndarray, x: np.ndarray) -> dict:
    slope, intercept, lo, hi = stats.theilslopes(y, x, 0.95)
    return dict(slope_yr=float(slope), slope_dec=float(slope) * 10.0,
                lo_dec=float(lo) * 10.0, hi_dec=float(hi) * 10.0,
                intercept=float(intercept))


def logistic(y: np.ndarray, x: np.ndarray) -> dict:
    """Low-year on year by Newton-Raphson; Wald test on the year coefficient."""
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(100):
        mu = 1.0 / (1.0 + np.exp(-(X @ b)))
        W = np.clip(mu * (1.0 - mu), 1e-12, None)
        grad = X.T @ (y - mu)
        step = np.linalg.solve(X.T @ (X * W[:, None]), grad)
        b += step
        if np.max(np.abs(step)) < 1e-11:
            break
    cov = np.linalg.inv(X.T @ (X * W[:, None]))
    se = np.sqrt(np.diag(cov))
    z = b / se
    p = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))
    return dict(beta1=float(b[1]), se=float(se[1]), p=float(p[1]),
                odds_decade=float(math.exp(10.0 * b[1])))


def analyse(y: np.ndarray, x: np.ndarray, label: str) -> dict:
    p25 = float(np.percentile(y, 100 * LOW_Q))
    low = y < p25
    first, second = low[:HALF], low[HALF:]
    table = [[int(first.sum()), int((~first).sum())],
             [int(second.sum()), int((~second).sum())]]
    odds, fp = stats.fisher_exact(table)
    mk = mann_kendall(y)
    return dict(
        label=label, n=y.size, p25=p25, median=float(np.median(y)),
        low_first=int(first.sum()), high_first=int((~first).sum()),
        low_second=int(second.sum()), high_second=int((~second).sum()),
        fisher_odds=float(odds), fisher_p=float(fp),
        mk=mk, hr=hamed_rao(y, mk), ts=theil_sen(y, x),
        boot=block_bootstrap(y, x),
        logit=logistic(low.astype(float), x),
        sens=threshold_sensitivity(y, x),
        low=low, p25_threshold=p25)


def observed_crosscheck() -> list[str]:
    """The same trend tests on the GLERL observed peaks, and the model run over
    exactly the same ice years, so the two trends are comparable."""
    path = DIAG / "glerl_ice_peak.csv"
    if not path.exists():
        return ["observed cross-check: glerl_ice_peak.csv not found"]
    out = []
    obs_by_lake: dict[str, list[tuple[int, float]]] = {}
    mod_by_lake: dict[str, dict[int, float]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["obs_peak_pct"] in ("", "nan"):
                continue
            y = int(r["ice_year"])
            obs_by_lake.setdefault(r["lake"], []).append(
                (y, float(r["obs_peak_pct"])))
            if r["model_peak_pct"] not in ("", "nan"):
                mod_by_lake.setdefault(r["lake"], {})[y] = float(r["model_peak_pct"])
    for lake in LAKES:
        obs = sorted(obs_by_lake.get(lake, []))
        if len(obs) < 10:
            continue
        yy = np.array([p[1] for p in obs])
        xx = np.array([p[0] for p in obs], dtype=float)
        a = analyse(yy, xx, f"observed {lake}")
        out.append(f"  {lake:9} observed {a['n']} ice years "
                   f"{int(xx[0])}-{int(xx[-1])}: Mann-Kendall p="
                   f"{a['mk']['p']:.3f}, Theil-Sen {a['ts']['slope_dec']:+.1f} "
                   f"pp/decade [{a['ts']['lo_dec']:+.1f}, "
                   f"{a['ts']['hi_dec']:+.1f}]")
        mod = mod_by_lake.get(lake, {})
        pair = [(y, o, mod[y]) for y, o in obs if y in mod]
        if len(pair) < 10:
            continue
        px = np.array([p[0] for p in pair], dtype=float)
        po = np.array([p[1] for p in pair])
        pm = np.array([p[2] for p in pair])
        b = analyse(pm, px, f"model {lake}")
        r = float(np.corrcoef(po, pm)[0, 1])
        sat = int((pm >= 99.5).sum())
        out.append(f"            model over the {len(pair)} overlap years "
                   f"{int(px[0])}-{int(px[-1])}: r = {r:+.2f}, "
                   f"Mann-Kendall p={b['mk']['p']:.3f}, Theil-Sen "
                   f"{b['ts']['slope_dec']:+.2f} pp/decade "
                   f"[{b['ts']['lo_dec']:+.2f}, {b['ts']['hi_dec']:+.2f}] "
                   f"- saturated at 100% in {sat}/{len(pair)} seasons")
    return out


# --------------------------------------------------------------------------
# main


def main() -> int:
    DIAG.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, video = build_series()

    with (DIAG / "peak_thickness_series.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with (DIAG / "video_peak_frames.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["season", "frame", "date"])
        for year, v in video.items():
            wr.writerow([f"{year}-{str(year + 1)[-2:]}", v["frame"], v["date"]])
    with (DIAG / "video_pulse_frames.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["season", "step", "frame", "date"])
        for year, v in video.items():
            for step, j, date in v["pulse"]:
                wr.writerow([f"{year}-{str(year + 1)[-2:]}", step, j, date])

    results = {}
    for lake in LAKES:
        sub = [r for r in rows if r["lake"] == lake]
        y = np.array([r["mean_cm"] for r in sub])
        x = np.array([r["year"] for r in sub], dtype=float)
        results[lake] = analyse(y, x, lake)

    out = ["=== Basin-mean peak ice thickness, 1950-51 to 2024-25 ===",
           "number: area-weighted mean thickness at the frame of largest ice area",
           f"low ice year: below the {int(LOW_Q * 100)}th percentile of the "
           f"75-season record, fixed before the tests",
           f"halves: 1950-51..1987-88 ({HALF}) vs 1988-89..2024-25 ({75 - HALF})",
           ""]
    out.append(f"{'lake':>9} {'n':>3} {'median':>7} {'p25':>6} {'min':>6} {'max':>6} "
               f"{'first':>7} {'second':>7} {'change':>7}")
    for lake in LAKES:
        a = results[lake]
        sub = [r for r in rows if r["lake"] == lake]
        y = np.array([r["mean_cm"] for r in sub])
        f_mean = float(y[:HALF].mean())
        s_mean = float(y[HALF:].mean())
        out.append(f"{lake:>9} {a['n']:>3} {a['median']:>7.1f} {a['p25']:>6.1f} "
                   f"{y.min():>6.1f} {y.max():>6.1f} {f_mean:>7.1f} {s_mean:>7.1f} "
                   f"{s_mean - f_mean:>+7.1f}")
    out.append("")
    out.append(f"{'lake':>9} {'MK S':>6} {'z':>6} {'p':>6} {'tau':>6}  "
               f"Theil-Sen cm/decade [95% CI]")
    for lake in LAKES:
        a = results[lake]
        pk = "<0.001" if a["mk"]["p"] < 0.001 else f"{a['mk']['p']:.3f}"
        out.append(f"{lake:>9} {a['mk']['S']:>6.0f} {a['mk']['z']:>6.2f} "
                   f"{pk:>6} {a['mk']['tau']:>6.2f}  "
                   f"{a['ts']['slope_dec']:>+7.2f} "
                   f"[{a['ts']['lo_dec']:+.2f}, {a['ts']['hi_dec']:+.2f}]")
    out.append("")
    out.append(f"{'lake':>9} {'low':>4} {'1st half':>9} {'2nd half':>9} "
               f"{'Fisher p':>9} {'OR/decade':>10} {'logit p':>8}")
    for lake in LAKES:
        a = results[lake]
        lp = "<0.001" if a["logit"]["p"] < 0.001 else f"{a['logit']['p']:.3f}"
        out.append(f"{lake:>9} {a['low_first'] + a['low_second']:>4} "
                   f"{a['low_first']:>4}/{HALF:<4} "
                   f"{a['low_second']:>4}/{75 - HALF:<4} "
                   f"{a['fisher_p']:>9.3f} {a['logit']['odds_decade']:>10.2f} "
                   f"{lp:>8}")
    out.append("")
    out.append("serial correlation (consecutive winters are not independent)")
    out.append(f"{'lake':>9} {'lag-1 r':>8} {'n/n*':>6} {'MK p':>7} "
               f"{'Hamed-Rao p':>12}")
    for lake in LAKES:
        a = results[lake]
        pk = "<0.001" if a["mk"]["p"] < 0.001 else f"{a['mk']['p']:.3f}"
        hp = "<0.001" if a["hr"]["p"] < 0.001 else f"{a['hr']['p']:.3f}"
        out.append(f"{lake:>9} {a['hr']['r1']:>+8.2f} "
                   f"{a['hr']['factor']:>6.2f} {pk:>7} {hp:>12}")
    out.append("")
    out.append("Theil-Sen 95% interval: analytic vs moving-block bootstrap, "
               "5-year blocks")
    for lake in LAKES:
        a = results[lake]
        out.append(f"{lake:>9} analytic [{a['ts']['lo_dec']:+.2f}, "
                   f"{a['ts']['hi_dec']:+.2f}]   "
                   f"block [{a['boot']['lo_dec']:+.2f}, {a['boot']['hi_dec']:+.2f}]")
    out.append("")
    out.append("threshold sensitivity (the 25th percentile is the pre-registered cut)")
    out.append(f"{'lake':>9} {'pct':>4} {'cut':>6} {'1st':>5} {'2nd':>5} "
               f"{'Fisher p':>9} {'OR/dec':>7}")
    for lake in LAKES:
        for s in results[lake]["sens"]:
            fp = "<0.001" if s["fisher_p"] < 0.001 else f"{s['fisher_p']:.3f}"
            out.append(f"{lake:>9} {int(100 * s['q']):>4} {s['cut']:>6.1f} "
                       f"{s['first']:>3}/38 {s['second']:>3}/37 {fp:>9} "
                       f"{s['odds']:>7.2f}")
    out.append("")
    out.append("observed cross-check (GLERL peak ice cover, not thickness)")
    out.extend(observed_crosscheck())
    out.append("")

    primary = results[PRIMARY]
    sig = primary["mk"]["p"] < 0.05
    pk = "<0.001" if primary["mk"]["p"] < 0.001 else f"{primary['mk']['p']:.3f}"
    hp = "<0.001" if primary["hr"]["p"] < 0.001 else f"{primary['hr']['p']:.3f}"
    out.append(f"PRIMARY ({PRIMARY}): Mann-Kendall p {pk} "
               f"({'significant' if sig else 'not significant'} at 0.05), "
               f"Hamed-Rao autocorrelation-corrected p {hp}, "
               f"Theil-Sen {primary['ts']['slope_dec']:+.2f} cm/decade "
               f"(block bootstrap {primary['boot']['lo_dec']:+.2f} to "
               f"{primary['boot']['hi_dec']:+.2f}), "
               f"low years {primary['low_first']}/{HALF} -> "
               f"{primary['low_second']}/{75 - HALF} "
               f"(Fisher p = {primary['fisher_p']:.3f}).")
    text = "\n".join(out) + "\n"
    (DIAG / "peak_thickness_trend.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    # ---- figure ----------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=150)
    for ax, lake in zip(axes.flat[:3], LAKES):
        a = results[lake]
        sub = [r for r in rows if r["lake"] == lake]
        y = np.array([r["mean_cm"] for r in sub])
        x = np.array([r["year"] for r in sub], dtype=float)
        ax.axhline(a["p25_threshold"], color="#b03a2e", lw=0.8, ls=":",
                   label="25th percentile")
        ax.scatter(x[~a["low"]], y[~a["low"]], s=14, color="#2b6f9e",
                   alpha=0.8, label="season")
        ax.scatter(x[a["low"]], y[a["low"]], s=22, color="#b03a2e",
                   alpha=0.9, label="low ice year")
        b, c = a["ts"]["slope_yr"], a["ts"]["intercept"]
        ax.plot([x.min(), x.max()], [b * x.min() + c, b * x.max() + c],
                color="#1b4f72", lw=1.4, label="Theil-Sen")
        pk = "p<0.001" if a["mk"]["p"] < 0.001 else f"p={a['mk']['p']:.3f}"
        hp = "p<0.001" if a["hr"]["p"] < 0.001 else f"p={a['hr']['p']:.3f}"
        ax.set_title(f"Lake {lake}: MK {pk}, HR {hp}, "
                     f"{a['ts']['slope_dec']:+.2f} cm/decade", fontsize=8.5)
        ax.set_ylabel("basin-mean peak thickness (cm)")
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax = axes.flat[3]
    width = 0.36
    xs = np.arange(len(LAKES))
    ax.bar(xs - width / 2, [100 * results[l]["low_first"] / HALF for l in LAKES],
           width, color="#7fb3d5", label="1950-1987")
    ax.bar(xs + width / 2, [100 * results[l]["low_second"] / (75 - HALF) for l in LAKES],
           width, color="#b03a2e", label="1988-2024")
    for i, lake in enumerate(LAKES):
        top = max(100 * results[lake]["low_first"] / HALF,
                  100 * results[lake]["low_second"] / (75 - HALF))
        fp = results[lake]["fisher_p"]
        fs = "p<0.001" if fp < 0.001 else ("p<0.01" if fp < 0.01 else f"p={fp:.2f}")
        ax.text(i, top + 2, fs, ha="center", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels(LAKES)
    ax.set_ylabel("low ice years (%)")
    ax.set_ylim(0, 1.18 * max(
        max(100 * results[l]["low_first"] / HALF,
            100 * results[l]["low_second"] / (75 - HALF)) for l in LAKES))
    ax.set_title("Frequency of low ice years", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    fig.suptitle("Basin-mean peak ice thickness, 1950-51 to 2024-25", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "peak_thickness_trend.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {(FIG / 'peak_thickness_trend.png').relative_to(ROOT)}")
    print(f"elapsed {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
