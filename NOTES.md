# Research log

One entry per thing tried: date, what, result, decision. The number of variants
logged here feeds the deflated Sharpe ratio.

**Strategy variants tried so far: 0**

## 2026-12-19 — Scaffold and audit of the source workbook

Audited `FX Monitor.xlsx` (sheets `BBG` and `FFV_Inputs`) and `FFV.R`. Checked
structure, coverage and dating only. No model was fitted and no returns were
computed, for the holdout or any other period.

### Findings

1. **The PPP regressor is spot.** `BBG!LU` (Fair Value PPP) is the 261-day
   average of spot, times `(1 + MX CPI/100/365) / (1 + US CPI/100/365)`. That
   factor is one day of the inflation gap, so it is almost exactly 1. `FFV.R`
   uses this column in both models, which breaks the rule that spot is never a
   regressor.
2. **CPI and remittances are dated by reference month, not release.** Mexican
   CPI for March 2021 (4.67%) appears on 2021-03-31 and US CPI for April 2021
   (4.2%) on 2021-04-30. Both were published the following month. Remittances
   also change at month-end.
3. **CFTC positioning is dated Tuesday.** Every change in `TFC1HLFN` and
   `IMM6MTLL` falls on a Tuesday, but the report comes out on Friday.
4. **Daily history is too short for some drivers.** `FFV_Inputs` starts
   2014-11-05. That is the only daily source in the two sheets for WTI, Brent,
   the 1Y yields, S&P 500, Mexbol and remittances. `BBG` starts 2000-01-03 and
   has spot, DXY, forward points, implied vol and CPI. VIX is in neither.
5. **CPI is year-on-year only.** The roadmap's log CPI ratio needs index levels.
6. **`FFV.R` uses future data.** It fits one regression on the full sample and
   predicts the same sample. The full-sample mean and standard deviation behind
   the headline z-score have the same problem.
7. **The holdout is not untouched.** `FFV.R` has been fitted on data through
   November 2026, so 2023 onward has already been seen. Disclose in the paper.
8. **Real exchange rate formula (workbook only).** `BBG!KQ` uses
   `(1 + US CPI) / (1 + MX CPI)` with CPI in whole numbers, so 2.7% enters as
   270%. Do not use this column or anything built from it.
9. **WTI was negative in April 2020** (minimum -37.63), so its log is undefined.
   Brent stayed positive.

### Decisions

- The repository lives on the internal disk: git reported pack index errors in a
  test repository on the exFAT drive.

## 2026-12-19 — Data loader and free official sources

No new Bloomberg data is available for now, so gaps are filled from official
sources that need no API key. Still no models and no returns.

### What was added

| Series | Source | Coverage used | Check against Bloomberg |
|---|---|---|---|
| Mexico CPI index | BIS | 2000–2026 | yoy within 0.005 pp in all 310 months |
| US CPI index | BIS | 2000–2026 | yoy within 0.05 pp in all 308 months |
| US CPI release dates | ALFRED | one per month since 2004 | none in November 2025 |
| Brent spot, daily | EIA | 1987–2026 | weekly changes correlate 0.91 with the future |
| VIX, daily | CBOE | 1990–2026 | not in the workbook |

### Findings

- **Bloomberg CPI dating.** A month's value is stamped on month-end, or on the
  next business day when month-end is a weekend. Both are before publication.
- **Brent spot is not the Brent future.** The median gap is 0.2%, but spot was
  53% away from the future on 2020-04-21.
- **US CPI for October 2025 was never published.** It stays missing.
- **Holidays.** Since 2004, Brent spot lacks 264 and VIX 179 of 5,969 Bloomberg
  business days.
- **Last workbook row.** The two sheets disagree on spot for 2026-11-18 (18.892
  and 18.910), so it is an intraday snapshot and is dropped.

### Decisions

- Use EIA Brent spot for the whole sample instead of splicing it to the future
  in 2014. Brent future as a robustness check from 2014-11.
- Use forward points for carry and the rate differential: they cover 2000 on.
- Use BIS index levels for the log CPI ratio. US values are the latest version,
  not first release. The series is not seasonally adjusted, so revisions should
  be rare; state this in the paper.
- Until release dates are found, Mexican CPI and remittances count as known at
  the end of the following month.
- The workbook is copied unmodified to `data/raw/` with its date in the name.

### Open

- Mexican CPI release dates. Remittances and Mexbol before November 2014.
- Base transaction cost in `config/settings.yaml`.
- How to fill holiday gaps in Brent and VIX (forward-fill in `pit.py`).

## 2026-12-19 — Point-in-time panel

Built `pit.py` and the daily and weekly (Friday) tables, 2004-01-02 to
2026-11-13, 1,194 weeks. Still no models and no returns.

### Result

- No missing weeks in spot, DXY, forward points, Brent, VIX or either CPI index.
- Every one of the 274 changes in visible US CPI falls on an ALFRED release date.
- Replacing all data not yet public at a cutoff leaves the earlier panel
  unchanged (tested at three cutoffs on synthetic data).

### Decisions

- **Remittances: end of the second following month.** The rule logged earlier
  today (end of the following month) was too early: Banxico publishes in the
  first days of the second month. This replaces it.
- Prices are carried over closed markets for at most five business days.
- After September 2025, visible US CPI does not change until 2025-12-18, when
  November was released. October was never published.

### Limitations

- CFTC figures are assumed public on the Friday after their Tuesday. Holidays
  and US government shutdowns delayed some reports by days or weeks, so add real
  release dates before using positioning in any signal.
- Bloomberg had already filled its own holidays in the workbook, so old prices
  inside its columns cannot be detected here.

### Open

- None. The CPI ratio question is settled in the next entry.

## 2026-12-19 — CPI-only PPP and port of FFV.R

Everything below stops at 2022-12-30. The holdout was not estimated or printed.
Still no strategy returns, so the strategy variant count stays at 0. Three fair
value specifications now exist: `ffv`, `ffv_adj` and `core`.

### PPP

Old: 261-day average of spot times a factor between 0.99997 and 1.00013.
New: `ln(MX CPI / US CPI)` for the same reference month, visible once both
figures are public. For charts it is scaled to MXN with one constant, the average
real level in 2000–2003. That constant cannot change any fitted value.

First regression of `FFV.R`, full-sample daily fit, 2014-11-05 to 2022-12-30:

| PPP used | R2 | Sd of gap to spot |
|---|---|---|
| Workbook (average of spot) | 0.818 | 4.4% |
| CPI only | 0.710 | 5.5% |
| None | 0.666 | 5.9% |

PPP added 0.152 of R2 in the workbook version and adds 0.044 with CPI only, so
about 70% of its contribution came from spot itself.

### Where FFV.R could use future data

| Lines | Problem | Fix here |
|---|---|---|
| 29, 35 and 51, 55 | Fits the full sample and predicts the same dates | Expanding window, re-estimated quarterly, prices later weeks only |
| 29, 51 | PPP is an average that includes today's spot | CPI-only PPP |
| 29, 51 | CPI inside PPP is dated before publication | `pit.py` |
| 47-51 | Remittances are dated before publication | `pit.py` |
| 81-83 | Z-score uses the full-sample mean and sd | Rolling window (signal step) |
| 94-97 | Half-life comes from full-sample residuals | ECM on the expanding fit (statistics step) |
| 104-107 | The z-score is rolling, but its fair value is not | Same expanding fair value |
| 110-114 | The signal has no execution lag | Trade at t+1 (backtest step) |

Not look-ahead, but also wrong: line 75 applies ordinary ADF p-values to
regression residuals, which overstates stationarity. Engle-Granger critical
values are needed.

### Findings

- **Unstable coefficients in `core` (2007-2022).** The DXY coefficient changes
  sign 7 times, the rate differential twice, the CPI ratio once. This is a
  warning for the cointegration gate.
- **WTI and Brent offset each other** in both R models (one positive, one
  negative): they are nearly the same variable.
- **The rate differential has a positive sign** at the last estimate: high
  Mexican rates go with a weak peso. This may be Banxico reacting to the peso.
- **Bad MBONO 1Y data.** The yield is frozen at 3.92% from 2022-06-27 to
  2022-07-13, then jumps to 9.79%. It is also unchanged for the last 74 business
  days of the 2022 data. `ffv` and `ffv_adj` use it.

### Decisions

- `core` uses the rate differential implied by 12-month forwards. Dividing
  points by spot cancels spot out. Correlation with the 1Y yield gap: 0.91.
- `expanding_fair_value` refuses spot, PPP in MXN and raw forward points.
- First fair value after 156 weeks of data.

