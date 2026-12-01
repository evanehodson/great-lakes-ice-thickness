# Heat storage: a plan for the deep-basin over-prediction

**Status:** proposal, not implemented. Nothing here changes the model or the map
until the gate at the end is approved.

**Written:** 2026-11-30, after the Straits depth repair. The depth field the
term would act on is the repaired one (Lake Michigan deepest cell 277.3 m,
Superior 403.4 m, Huron 227.0 m inside the product mask).

---

## 1. The defect, in numbers

The canonical model is

```
h = max(0, k·sqrt(max(0, S − C1·ln d)) − m·P)
k = 1.6865   C1 = 34.379   m = 0.3318
```

with `S` the freezing degree-days accumulated from 1 October and `P` the
positive degree-hours from 1 March to 31 July. Depth enters only as
`C1·ln d`, which grows very slowly: 0 °C·day at 1 m, 79 at 10 m, 161 at 109 m,
194 at 277 m. A cold winter reaches `S ≈ 320–500`, so once the lake is
deep enough the depth term can no longer keep the centre open. The fit never
saw that regime: the training and validation lakes have median depth 8.7 m,
99th percentile 67 m, and a **maximum of 109 m** ([STATUS](STATUS.md),
`reports/model-v1.md`).

The consequence, from the 75-season per-lake diagnostic
(`diagnostics/lake_ice_area_michigan_all.csv`):

| quantity, Lake Michigan | value |
|---|---|
| seasons peaking at 100% ice cover | **55 of 75 (73%)** |
| seasons peaking below 100% | 20 |
| ice at the deepest cell (277 m) | 0–27 cm, median 19.1 cm |
| deepest cell frozen in seasons at 100% | always |

and against the observed record (§2) the model's seasonal peak is far too
large:

| Lake | observed peak, median | observed peak, p90 | observed peak, max | seasons at 100% |
|---|---|---|---|---|
| Superior | 66.1% | 95.6% | 100.0% | 1 of 54 |
| Michigan | **32.9%** | 71.1% | **93.1%** | **0 of 54** |
| Huron | 64.9% | 96.0% | 98.2% | 0 of 54 |

Lake Michigan has never been charted as completely ice-covered in the 54
seasons of the digital record. The model, by contrast, freezes it completely
in 55 of 75 modelled seasons.

## 2. Observations

The calibration and validation target is **observed ice extent**, not
thickness, because that is what exists for the Great Lakes.

- **GLERL daily lake-wide ice cover, 1973–present** — three plain-text tables
  (`sup.txt`, `mic.txt`, `hur.txt`) from
  <https://www.glerl.noaa.gov/data/ice/glicd/daily/>. One column per ice year
  (named for the January), one row per day from November to June, `NA` where no
  chart exists. Small (tens of KB) and already fetched by
  `python/glerl_ice_compare.py`, which produced the table above.
- **GLERL/NSIDC Daily Great Lakes Ice Concentration, 1973 onward** (G10029,
  DOI [10.7265/krkb-f591](https://doi.org/10.7265/krkb-f591)) — the same charts
  as 1.8 km ASCII grids, by decade:
  `https://www.glerl.noaa.gov/data/ice/glicd/grids/gridYYYY_YYYY.zip`. This is
  the only way to check *where* the ice is (Green Bay frozen while the centre
  is open), not just how much. Downloaded only after the gate.
- **GLERL Great Lakes Ice Thickness Data Base, 1966–1979** (G00803, DOI
  [10.7265/N5KW5CXG](https://doi.org/10.7265/N5KW5CXG)) — weekly thickness and
  stratigraphy at up to 90 stations per winter, with snow depth and ice type.
  Station-based and mostly nearshore, so it cannot constrain the deep basins,
  but it can check that a new term does not break the thickness the model
  already gets right near shore. Small ASCII.
- **Not usable as truth:** ERA5-Land's FLake lake variables. The published
  evaluation of ERA5-Land lake ice finds that it forms full ice cover on the
  Laurentian Great Lakes and overestimates thickness because it omits snow on
  ice (Waterloo thesis, `uwspace.uwaterloo.ca/items/b983d97f-...`). That is the
  same failure mode as this model, so ERA5-Land cannot adjudicate it. It could
  still serve as a *predictor* (mixed-layer temperature), but only with that
  caveat and only if a simpler air-temperature proxy fails.

## 3. Candidate term

The physical statement is simple: before a lake surface can freeze, the water
column must lose the heat it stored during the open-water season. Freezing
degree-days count the cold in the air, not the heat in the water; a deep
mixed layer holds more heat for the same temperature. The model has no term
for that.

**Primary candidate — a deep-water heat-storage penalty that is exactly zero
over the fitted domain:**

```
S_eff = S − C1·ln d − C2·max(0, d − d0)          d0 = 110 m
h     = max(0, k·sqrt(max(0, S_eff)) − m·P)
```

- `d0 = 110 m` is one metre beyond the deepest training lake (109 m), so
  **every training and held-out lake keeps its current prediction exactly**.
  The new term cannot degrade the existing validation by construction.
- `C2` has units °C·day per metre of water deeper than 110 m. At the Michigan
  centre (277 m) the penalty is `167·C2`; at Superior's deepest cell (403 m) it
  is `293·C2`. Keeping the Michigan centre open in a winter with `S = 350`
  needs `C2 ≳ 2.1` before the melt term is counted; `C2 = 3` would also keep
  most of Superior's abyss open while leaving its shallow 66%-of-area ice
  cover intact.
- One new parameter, fitted only to observed Great Lakes extent. `k`, `C1`,
  `m` stay frozen.

This is deliberately an extrapolation, and it is labelled as one: beyond
110 m the thickness output is not validated by any observation, only the
presence/absence of ice is. The alternative — widening the fitted depth
range — would change predictions on lakes that do have thickness data, for
a regime those data cannot resolve.

**Alternative forms, kept for comparison, not recommended first:**

1. `S_eff = S − C1·ln d − C2·min(d, H*)` with `H* ≈ 60 m`. Physically closer to
   a mixed layer that stops deepening, but it changes the prediction for every
   training lake deeper than 60 m (including the 109 m site, the deepest in the
   fit), so it can trade inland skill for Great Lakes skill. Worth a sensitivity
   run, not the primary.
2. `S_eff = S − C1·ln d − C2·max(0, d − d0)·T_open`, where `T_open` is the
   preceding June–October warmth (an ERA5 pull). It adds interannual
   variability in stored heat, which the `S`-only term cannot represent: a
   warm autumn should delay freeze-up for the same winter `S`. More physical,
   two parameters, new data. Consider only if the primary term cannot match
   the observed year-to-year spread.
3. A minimum-thickness rule for stable ice cover (`h > f(d)`). Rejected: it
   changes the ramp and the thickness semantics, and has no heat-storage
   content.

## 4. Protocol (pre-registered, rule-compliant)

The existing inland train/validation split is not touched and is not re-drawn.
The new data are a *separate* record with their own split.

1. **Freeze** `k`, `C1`, `m`, the inland split and the 6″/12″ layers.
2. **Split the Great Lakes record by ice year, not by pixel:**
   calibration 1973–2000 (28 seasons), validation 2001–2025 (25 seasons).
   The split is written down before any fit and never re-drawn.
3. **Pre-register the candidate family and `d0 = 110 m`** before looking at
   calibration results. Any change to the family is recorded as a protocol
   amendment, with the date and the reason.
4. **Primary target:** per-lake seasonal peak ice area, compared with the
   GLERL daily tables on the same dates. Secondary: the fraction of 3-day
   frames where the model and the chart agree on ice/no-ice, using two
   thresholds (≥10% and ≥50% concentration) reported separately because the
   pre-1989 charts are weekly and class-based.
5. **Selection on calibration seasons only:** scan `C2` over 0–5 in steps of
   0.25, one parameter, minimising the equal-weight mean absolute error of the
   three lakes' seasonal peaks (equal weight per lake, not per cell). Report
   leave-one-lake-out across Superior/Michigan/Huron as the uncertainty of a
   three-lake calibration.
6. **Validate once** on 2001–2025 and report, per lake: peak bias, MAE, RMSE,
   correlation, peak timing, the deep-cell ice-free fraction, and the spatial
   pattern if the gridded charts are used. Re-report the unchanged inland
   thickness metrics (`RMSE 11.23 cm`, `MAE 8.69`, `bias +1.37`, `R² 0.556`)
   to show they are identical.
7. **Ship only if all hold:**
   - validation peak MAE improves by at least 30% relative to the current
     model, on the equal-weight three-lake mean;
   - no lake's validation bias worsens by more than 5 percentage points;
   - the deep centre is no longer frozen in every season while the observed
     peak area is still reproduced within the stated error;
   - the inland held-out metrics are unchanged (they must be, by construction).
8. **Otherwise** keep the current model and caption the deep-basin limitation
   in the notebook. A term that matches the area but puts the ice in the wrong
   places is not a fix.

## 5. Risks and limits

- **Weekly, class-based charts before 1989.** The pre-1989 record cannot
  resolve onset timing better than about a week; peak area is more robust than
  peak date. The protocol therefore weights area over timing.
- **Lake-wide area is a weak constraint on pattern.** A single `C2` could
  produce the right total area with ice in the wrong places. That is why the
  gridded charts are a validation requirement, not an optional extra, before
  the term ships.
- **Three lakes is a small calibration set.** Leave-one-lake-out is the honest
  uncertainty statement; a single `C2` for all three may simply not exist. If
  the calibration residuals split by lake (e.g. Michigan wants 3 and Superior
  wants 1), the term is not identifiable from this record and should not ship.
- **Concentration is not thickness.** Matching extent says nothing about ice
  thickness in deep water, which remains unvalidated. The map must keep saying
  so.
- **The 1973 start shortens the record** relative to the 1950–present
  animation. Calibration covers 1973–2025; the term is applied to 1950–1972 as
  an extrapolation in time as well as depth, and the notebook must say that.
- **Snow is still excluded.** G00803 records snow depth; it is not part of this
  plan and must not become a second change in the same step.

## 6. Work items after approval

1. `python/fetch_glerl_ice.py` — cache the daily tables; optional grid download
   with a size report before pulling.
2. `python/fit_heat_storage.py` — the `C2` scan on calibration seasons,
   leave-one-lake-out, and the one-shot validation report; writes
   `diagnostics/heat_storage_fit.csv` and a figure.
3. If it passes: rebuild `web/fields` with the new `S_eff` (the shader only
   needs the new `C2` and `d0` uniforms; the 6″/12″ depth layers do not
   change), re-run `validate_shader.py`, update the Method text, STATUS and
   the notebook's caveat.
4. If it fails: record the failure and the numbers in STATUS, caption the
   limitation, and stop.

## 7. Gate

Approve (a) the data set list in §2, (b) the calibration/validation split and
the pre-registered `d0 = 110 m`, and (c) the ship/no-ship thresholds in §4.7.
Nothing is downloaded at scale, fitted, or deployed before that.

**Approved 2026-11-30 as written.** The fit then ran exactly as pre-registered;
the outcome is §8.

---

## 8. Outcome: do not ship

`python/fetch_glerl_ice.py` and `python/fit_heat_storage.py` (both exit 0) ran
the protocol in §4 without changes: `k`, `C1`, `m` and the inland split frozen,
`C2` scanned over 0–5 in steps of 0.25 on ice years 1973–2000, one validation
pass on 2001–2025. Full tables: `diagnostics/heat_storage_fit.txt`,
`heat_storage_scan.csv`, `heat_storage_seasons.csv`; figure
`reports/figures/heat_storage_fit.png`.

| pre-registered rule | threshold | result |
|---|---|---|
| validation peak MAE improvement, equal-weight three-lake mean | ≥ 30% | **25.8%** (47.0 → 34.8 pp) — **fails** |
| no lake's validation \|bias\| worse | ≤ 5 pp | −3.4 pp — passes |
| deep centre no longer frozen in every season | — | deepest cell 68/75 → **5/75** seasons (passes); > 100 m band 74/75 → 74/75 (fails) |
| inland held-out metrics unchanged | identical | identical to the last digit (0 of 1,110 rows changed) |

**Why the rule fails is structural, not a tuning problem.** `C2` can only remove
ice from water deeper than 110 m, so the shelf sets a floor. Keeping all water
below 110 m ice-free would still leave a validation peak MAE of 28.0 pp on
Superior, 29.8 on Michigan and 28.6 on Huron: mean 28.8 pp against the 32.9 pp
the 30% rule requires. It is barely reachable, and only with biases of −18.9 pp
on Superior but +27.7 on Michigan and +25.5 on Huron, i.e. **one `C2` cannot
satisfy all three lakes**. The calibration scan is monotone all the way to the
edge of the pre-registered range (37.6 → 30.8 pp), so the best `C2` is not
identified inside 0–5 either. Leave-one-lake-out chose 5.00 for all three
held-out lakes for the same reason and therefore does not discriminate.

What the term does do, and why it is still worth recording: at `C2 = 5` the
deepest cell stops freezing in 70 of 75 validation cell-seasons (68/75 → 5/75),
which is the specific complaint that started this. The remaining over-prediction
is on the shelf, where the model freezes every pixel with `h > 0` while the
charts report partial concentration — thinner, broken, wind-driven cover that a
single-pixel thickness model represents as full cover. That is a different
defect from the one this plan was built to test.

Caveat on the target: GLERL's lake-wide percentage is concentration-weighted
area, while the model's "ice area" is the fraction of pixels with `h > 0`. The
two are not identical measures; the model's number is an upper bound on the
concentration-equivalent one, so part of the residual gap is definitional. It
does not change the verdict, because the ship rule was pre-registered on the
area metric.

**Decision: the model is unchanged.** The map still ships the three-constant
v2 model, and the deep-basin over-prediction is stated as a known limitation in
the page's Results section (added 2026-11-30). If the question is reopened, the
next candidate is not another deep-water penalty but a concentration/lead term
on the shelf, which would need the 1.8 km grids (now cached under
`data/raw/glerl/`) and a fresh, separately gated protocol.
