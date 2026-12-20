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

### Open

- Source for 2004–2014 daily oil, and whether to extend the other drivers.
- CPI index levels and historical release dates.
- Base transaction cost in `config/settings.yaml`.
- PyYAML is needed to read `config/settings.yaml` and is not in the roadmap's
  dependency list.
