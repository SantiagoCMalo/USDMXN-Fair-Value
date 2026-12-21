# Research log

One entry per thing tried: date, what, result, decision. The number of variants
logged here feeds the deflated Sharpe ratio.

**Strategy variants tried so far: 2 (final run done 2026-12-20; second half opened)**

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

- ~~Mexican CPI release dates~~ (done 2026-12-20). Remittances and Mexbol before November 2014.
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


## 2026-12-20 — Equal split and test protocol (written before any result)

### Split

Two halves of 597 weeks: first 2004-01-02 to 2015-06-05, second 2015-06-12 to
2026-11-13. This replaces 2004-2017 / 2018-2022 / 2023+. The second half is
opened once, after every choice is fixed.

It is not fully unseen: `FFV.R` was fitted through November 2026, and the
2026-12-19 entry fitted the models through 2022 (coefficients and gaps, no
returns). `ffv` and `ffv_adj` have too little history for the first half, so
`core` is the main test and they are a secondary comparison.

### Go/no-go protocol for `core`, weekly, first half

Go requires all three; anything else is a no-go:

1. Engle-Granger: p < 0.05, constant, AIC lags up to 12, MacKinnon critical
   values for residuals.
2. Johansen: trace test finds at least one relationship at 5%, unrestricted
   constant, same AIC rule for lags.
3. Error correction: coefficient on last week's gap negative, two-sided
   Newey-West p < 0.05 (12 lags), with lagged changes of spot and drivers.

Reported but not part of the rule: ADF and KPSS per series, results at fixed
lags of 1, 2, 4, 8 and 12, error correction on the expanding-window gap, and
Bai-Perron break dates.

## 2026-12-20 — Gate result for `core`: NO-GO

`scripts/run_gate.py`, 597 weeks, 2004-01-02 to 2015-06-05. No returns computed;
strategy variant count stays at 0. Cointegration specifications tried: 1.

| Test | Result | Rule |
|---|---|---|
| Engle-Granger | stat -3.95, p 0.147 | fail |
| Johansen trace (11 VAR lags) | 67.0 vs 69.8 critical, rank 0 | fail |
| Error correction (8 lags) | -0.056 per week, t -3.78, half-life 12 weeks | pass |

### Detail

- **Unit roots.** All five series have a unit root in levels around a constant
  and are stationary in changes (ADF and KPSS agree; Brent level ADF p 0.097).
  Around a trend, the CPI ratio is ambiguous: ADF and KPSS both reject.
- **Long-run coefficients.** CPI ratio 1.63, rate differential 1.17, Brent
  -0.094, DXY -0.025. DXY is close to zero with the wrong sign.
- **Fixed lags 1, 2, 4, 8, 12.** Engle-Granger p between 0.075 and 0.261, never
  below 0.05. Johansen finds a relationship only with 1 lag. Error correction is
  negative and significant at every lag, half-life 12 to 22 weeks.
- **Expanding gap from 2007 (what could be traded).** -0.032 per week, p 0.053,
  half-life 21 weeks: weaker than with coefficients that saw the whole half.
- **Breaks.** The BIC picks the maximum of five, an upper bound because the gap
  is persistent. With one break it is 2008-10-10. With three: 2008-10, 2011-09,
  2013-08.
- **Expanding DXY coefficient** changes sign 4 times, rate differential 2, CPI
  ratio 1, Brent 0.

### Reading

- The error-correction p-value assumes cointegration exists. The
  other two tests do not show that, so the usual p-value is too generous. Do not use this pass on
  its own as evidence.
- **The gate has low power** (`scripts/gate_power.py`, 400 simulated samples).
  With a true speed of -0.031, -0.040 and -0.056 a week, Engle-Granger detects
  the link in 28%, 43% and 74% of samples and Johansen in 13%, 17% and 31%. The
  result is "not shown", not "shown to be absent". This was found after the
  result, so the rule is not relaxed.

### Decision

No backtest of `core` as specified. Next model to be agreed before it is tested.

## 2026-12-20 — Gregory-Hansen protocol (written before the result)

Second cointegration attempt, and the last one. Same four `core` variables,
weekly, first half only. One change in the constant and all coefficients (model
C/S) at an unknown date, 15% trimmed at each end, ADF* with AIC lags up to 12.

**Rule: pass only if ADF* is below -6.80.** The published 5% value, -6.41, is for
very long samples. In simulated samples of 597 weeks without any link it gives
false alarms in 9% (no break) to 12% (break) of cases. The simulated 5% values
are -6.64 and -6.80; the stricter one is used.

**Known limits.** With that cutoff, a true link with one break is detected in
15%, 37%, 84% and 100% of samples when the gap closes by 3.1%, 5.6%, 10% and 15%
a week. A fail is again "not shown".

- Pass: build a fair value that adapts to breaks using past data only.
- Fail: make no claim of a long-run fair value. Report it, and only test whether
  the gap predicts returns.

Reported but not part of the rule: fixed lags, coefficients in each regime and
error correction on the gap with the break.

## 2026-12-20 — Gregory-Hansen result for `core`: FAIL

`scripts/run_gregory_hansen.py`, 597 weeks, first half only. Cointegration
specifications tried: 2. Strategy variants: 0, no returns computed.

ADF* is -5.79 against a cutoff of -6.80, with the break at 2008-11-14. The
published 10% value (-6.17) would not be reached either. With at most 1, 2, 4 or
8 lags ADF* is between -5.78 and -6.35, so no lag choice passes at 5%, under the
simulated or the published value.

| Coefficient | Before 2008-11-14 | After |
|---|---|---|
| CPI ratio | 0.53 | -0.06 |
| Rate differential | 0.38 | -1.67 |
| Brent | -0.05 | -0.10 |
| DXY | 0.04 | 0.48 |

### Reading

- The CPI ratio has no link with spot after 2008 in this model, so relative PPP
  does not anchor the fair value in that regime. The rate differential changes
  sign and DXY becomes the main driver. These are descriptions, not tests.
- The gap with the break closes by 6.6% a week (t -3.04, half-life 10 weeks), but
  both the break and the coefficients were chosen with the full half. It is not
  evidence of something tradable.
- Two attempts, two fails, both with low power at these speeds.

### Decision

As fixed beforehand: no claim of a long-run fair value and no further
cointegration attempts. "Fair value" from here means a model-implied level.
Next question: does the point-in-time gap predict 1-3 month returns beyond carry.

## 2026-12-20 — Return prediction protocol (written before the result)

First half only, `core`. Signal: the real-time gap (log spot minus expanding
fair value) at each Friday close from 2007-01-05. Return: sell USDMXN forward at
the next business day's close, hold 1, 2 or 3 calendar months; spot plus carry,
no costs. Only trades that end by 2015-06-05 count.

Regression: return on the gap and on the carry known at the signal, Newey-West
with lags equal to the weeks of overlap (5, 9, 13).

**Rule: pass only if the 3-month gap coefficient is positive with t above 3.95.**
1 and 2 months (cutoffs 3.06 and 3.54) are support only.

### Why not 1.96

`scripts/prediction_power.py` redraws whole weeks of spot and driver changes from
the first half, so nothing predicts spot, and repeats the full procedure,
expanding fit included. The gap contains spot, and returns overlap, so t is
biased upwards: mean 0.92 at 3 months, above 1.96 in 22% of histories. The 97.5th
percentile is 3.95 (3.06 at 1 month, 3.54 at 2 months).

**Known limits.** If spot closes 3.2%, 5.6% or 10% of its gap each week, the
test passes in 13%, 33% and 65% of histories.

Reported, not part of the rule: spot return alone, gap without carry,
non-overlapping 3-month periods, and signals from September 2008 to March 2009
left out.

## 2026-12-20 — Return prediction result for `core`: FAIL

`scripts/run_prediction.py`, signals 2007-01-05 to 2015-02-27, every trade closed
by 2015-06-05. Strategy variants: 0 (a regression, not a strategy).

| Horizon | Signals | Gap coefficient | t | Cutoff |
|---|---|---|---|---|
| 1 month | 435 | +0.066 | 1.07 | 3.06 |
| 2 months | 430 | +0.177 | 1.54 | 3.54 |
| 3 months | 426 | +0.236 | 1.62 | 3.95 |

The sign is the expected one (a 6% gap, one sd, goes with about 1.4% more MXN
return over 3 months) but no horizon passes its cutoff, nor even 1.96. Carry has
a negative, insignificant coefficient (-2.2 to -3.1).

Checks (not part of the rule): spot return alone gives the same t. Without carry,
t is 0.59 to 0.95. Leaving out September 2008 to March 2009 raises the 3-month t
to 2.93, still below 3.95. Non-overlapping 3-month periods (32-33 each): t
between 0.86 and 2.27, using ordinary standard errors.

### Decision

The gap of `core` does not predict MXN returns beyond carry in the first half.

## 2026-12-20 — Combined signal protocol (written before the result)

**Strategy variant 1.** A second hypothesis, value plus the workbook's technical
vote, not a fix for `core`. Daily, first half only: signals from 2004 on, every
trade closed by 2015-06-05. Each vote is +1 (buy MXN), 0 or -1. A signal at a day's
close is traded at the next close.

1. **PPP vote.** z of log(spot / CPI-only PPP) against the mean and sd of all
   earlier days (at least 252). Above +1: MXN cheap, +1. Below -1: -1.
2. **Core vote.** Same z for log spot minus the `core` fair value. Each day uses
   the coefficients from the last quarterly fit before it.
3. **Technical vote.** The workbook's rule, in MXN terms, with two repairs:
   - USDMXN above its 200-day average and (RSI above 70 or a MACD turn): +1.
   - USDMXN below it and (RSI below 30 or a MACD turn): -1.
   - RSI: Wilder, 14 days, as in `BBG!BX:CC`. MACD 12/26/9.
   - MACD turn: yesterday's histogram above the day before and above today, with
     the same sign on all three days. The workbook used tomorrow's value (column
     NA); here the turn is only known a day later.
   This vote is contrarian, not trend-following: it buys MXN when USDMXN is in an
   uptrend but stretched.

Score = sum of votes. Strong: all three agree (±3). Weak: ±1 or ±2.

1 SD was chosen to get more signals, before seeing any. The workbook used the
full-sample mean and sd; here only earlier days count.

**Reported:** days and episodes for each vote and score, then hit rate (share of
signals whose 1, 2 or 3-month return, spot plus carry, has the signal's sign) and
the average return in the signal's direction. Main horizon: 3 months. Compared
with the share of all days on which holding MXN paid off.

**Limits.** Daily signals overlap heavily, so episodes, not days, are the real
sample. No pass or fail cutoff is set: this is a description that decides
whether a backtest of this variant is worth running, not a test.

## 2026-12-20 — Combined signal result (variant 1)

`scripts/run_combined.py`. All three votes exist from 2007-12-18: 1,949 days to
2015-06-05. Over 3 months, holding MXN paid off on 57% of those days (average
-0.26%), so a sell signal is right by chance on 43%.

| 3-month signal | Days | Episodes | Hit rate | Chance | Average, signal direction |
|---|---|---|---|---|---|
| PPP buy MXN | 484 | 7 | 65% | 57% | +2.4% |
| PPP sell MXN | 236 | 4 | 52% | 43% | +4.2% |
| Core buy | 230 | 5 | 62% | 57% | +2.5% |
| Core sell | 382 | 13 | 52% | 43% | +1.9% |
| Technical buy | 194 | 62 | 43% | 57% | -1.4% |
| Technical sell | 176 | 91 | 47% | 43% | +1.5% |
| Strong buy (+3) | 51 | 15 | 67% | 57% | +3.6% |
| Strong sell (-3) | 37 | 16 | 62% | 43% | +7.0% |
| Weak (±1, ±2) | 1,001 | | 42-63% | | +0.4% to +3.2% |

Days and hit rates for 1 and 2 months are in the script output; the pattern is
the same, weaker.

### Reading

- **Few independent bets.** The PPP vote has 7 buy and 4 sell episodes in 7.5
  years. The 31 strong episodes fall in about six clusters: late 2008 to early
  2009, autumn 2011 and May 2012 (buy); first half of 2008, April-May 2011 and
  April 2013 (sell).
- **Strong sell depends on 2008.** Its +7.0% average comes mostly from two days,
  2008-07-18 and 2008-08-18 (+25% and +27%, the Lehman crash). The six earlier
  2008 sell episodes lost 2-7%.
- **Strong buy started badly.** The four episodes from October to December 2008
  lost 6-10% before the 2009 ones gained 5-15%.
- **The technical vote alone is worse than chance on buys** (43% vs 57%, average
  -1.4%). It is the only vote with many episodes, so it is the best measured.
- No significance test was run: with about six clusters, none would be reliable.

### Decision

Not decided yet. Discuss with the user before any backtest of this variant.

## 2026-12-20 — Backtest protocol for variant 1 (written before the result)

First half only. Daily, from 2007-12-18 (all three votes exist) to 2015-06-05.

- **Return of holding MXN:** minus the daily log change in USDMXN, plus the
  1-month forward carry accrued over the calendar days since the last close.
- **Position:** score / 3 (from -1 to +1), times 10% / realised volatility of
  that return over the last 63 days, capped at 3 times. Decided at the close of
  day t, traded at the close of t+1.
- **Costs:** 3 bp one way on every change in position, and on the position held
  at each monthly roll (spread evenly, 1/21 a day). Run at 3, 6 and 9 bp. The
  3 bp is an assumption: the workbook has no bid-ask history.
- **Benchmarks, same days and costs:** always long MXN (no scaling), long MXN
  volatility-targeted to 10%, and 12-week momentum (sign of the last 60 days'
  MXN return, volatility-targeted). Each vote alone is reported as a breakdown.
- **Metrics:** annual return and volatility, Sharpe, Sortino, maximum drawdown,
  share of positive days in the market, annual turnover, time in the market,
  correlation with always-long carry, 2008-2009 and 2010-2015 separately, and
  the probabilistic Sharpe ratio. Strategies tried: 1, so the deflated Sharpe is
  the probabilistic one.
- No VIX filter: it is not part of variant 1 and adding it would be variant 2.

**Rule for the final run on the second half, fixed now:** variant 1 succeeds
only if its Sharpe at 6 bp is above that of volatility-targeted carry, and its
Sharpe at 9 bp is above zero. The same comparison is reported for the first
half, but it does not decide whether the second half is opened.

## 2026-12-20 — Backtest result for variant 1, first half

`scripts/run_backtest.py`, decisions 2007-12-18 to 2015-06-05 (1,949 days).
Strategies tried: still 1 (benchmarks and single votes are not candidates).

| At 6 bp | Return/yr | Vol | Sharpe | Max drawdown | Turnover/yr | Corr. carry |
|---|---|---|---|---|---|---|
| Variant 1 | -3.4% | 5.2% | -0.64 | -23.8% | 31 | 0.40 |
| Long MXN | -1.7% | 13.2% | -0.13 | -33.6% | 0 | 1.00 |
| Long MXN, vol target | -1.4% | 10.9% | -0.13 | -28.9% | 3 | 0.90 |
| Momentum 12 weeks | +4.9% | 10.9% | +0.45 | -22.1% | 29 | -0.16 |
| PPP vote only | -1.5% | 7.0% | -0.22 | -20.9% | 6 | 0.46 |
| Core vote only | -3.4% | 6.8% | -0.49 | -30.8% | 13 | 0.17 |
| Technical vote only | -5.5% | 6.0% | -0.91 | -35.7% | 78 | 0.31 |

Variant 1 Sharpe: -0.45 at 3 bp, -0.84 at 9 bp. 2008-2009: -1.14; 2010-2015:
-0.37. Probabilistic Sharpe above zero: 3% at 6 bp. The first half does not meet
the rule fixed for the second (-0.64 vs -0.13 at 6 bp; -0.84 at 9 bp).

### Why the hit rates looked better

Checked, not a bug: long MXN over the period is -7.3% (spot -37%, carry about
+4% a year), as the engine shows. The hit rates measured a fixed 3-month hold
from each signal day; the backtest holds only while the signal is on. MXN
return per year **while** each signal was on, against the 3-month return
**after** the same days:

| Signal | While on | 3 months after |
|---|---|---|
| Core buy | -25%/yr | +2.5% |
| Score +2 | -29%/yr | +1.8% |
| PPP sell | -5.7%/yr | +4.2% |
| Strong buy (+3) | +56%/yr | +3.6% |

The value votes switch on while the move against them continues, and the
reversal comes after the vote has switched off. A fixed holding period would
be a new variant chosen after seeing this, so its first-half result would be
biased; only the second half could test it.

### Other findings

- 12-week momentum is the only positive strategy (Sharpe 0.45 at 6 bp, 1.18 in
  2008-2009, 0.16 after). The workbook's technical vote bets the other way and is
  the worst.
- Carry lost money in the first half (Sharpe -0.13), so beating it is a low bar
  that variant 1 still missed.

## 2026-12-20 — Variant 2 and the final-run protocol (written before the second half)

**Variant 2.** Same three votes and score as variant 1. Each day's score / 3 is
held for 63 business days (3 months) in equal daily slices, so the position is
the average of the last 63 scores, times the same volatility scale (10%, 63
days, cap 3x). Same costs, lag and roll as variant 1. The idea came from the
first-half backtest (value votes pay after they switch off), so variant 2 is
**never run on the first half**: its first-half result would be biased.

**Final run, second half (2015-06-12 to 2026-11-13), opened once.**
Every model keeps re-estimating quarterly with past data only; no setting
changes. Run:

1. Core return prediction: same regression and cutoffs as on the first half
   (3.95 at 3 months).
2. Variant 1 and variant 2 backtests, with the benchmarks.

Success rule for each variant, as fixed for variant 1: Sharpe at 6 bp above
volatility-targeted carry and Sharpe at 9 bp above zero. Two strategies were
tried, so the deflated Sharpe ratio is reported with N = 2.

**Secondary measure, fixed before the final run: episode hit rate.** For the
score (same for both variants): episodes of buy (score above 0) and sell (below
0), and strong buy and strong sell (±3) separately, merged across gaps of 5 days
or fewer. A hit is a 3-month return (spot plus carry, entered the next day) in
the signal's direction, from the first day of each episode. Buy hits are compared
with the share of all second-half days on which holding MXN for 3 months paid
off; sell hits with the share on which it lost. For information only: it cannot
decide success.

Also reported, not part of any rule: Sharpe in 2015-2019 and 2020-2026.

Mechanics: signals are computed on the whole history, so variant 2's position on
the first day includes scores from the last 63 days of the first half. Only P&L
from 2015-06-12 counts, and the position held on that day pays no entry cost.

## 2026-12-20 — FINAL RUN, second half: the answer is no

`scripts/run_final.py`, run once after commit 2dbd67f fixed every rule.
2015-06-12 to 2026-11-13, 2,981 days. The second half is now spent: nothing
may be tuned on it and any new idea needs new data.

### Core return prediction: fail

| Horizon | Gap coefficient | t | Cutoff | Carry coefficient (t) |
|---|---|---|---|---|
| 1 month | +0.037 | 1.13 | 3.06 | +5.6 (2.60) |
| 2 months | +0.079 | 1.28 | 3.54 | +5.4 (2.81) |
| 3 months | +0.112 | 1.26 | 3.95 | +4.9 (2.75) |

Right sign, half the first-half size, nowhere near significant. In this half
carry, not the gap, predicted MXN returns.

### Backtests: both variants fail the rule

| At 6 bp | Return/yr | Vol | Sharpe | Max drawdown | Turnover/yr |
|---|---|---|---|---|---|
| Variant 1 | -2.1% | 4.9% | -0.42 | -22.4% | 26 |
| Variant 2 | -0.4% | 4.2% | -0.10 | -14.3% | 1.5 |
| Long MXN | +2.8% | 12.3% | +0.22 | -27.5% | 0 |
| Long MXN, vol target | +0.8% | 10.7% | +0.08 | -29.5% | 3 |
| Momentum 12 weeks | +1.4% | 10.7% | +0.13 | -25.1% | 26 |

- Variant 1: -0.42 vs 0.08 for vol-targeted carry; -0.60 at 9 bp. FAIL.
  Deflated Sharpe (N=2) 0.03.
- Variant 2: -0.10 vs 0.08; -0.14 at 9 bp. FAIL. Deflated Sharpe 0.22. Holding
  for 3 months cut the loss and turnover but did not make money.
- Both lose at 3 bp too (-0.24 and -0.06).
- By period at 6 bp: variant 1 -0.33 (2015-2019), -0.50 (2020-2026); variant 2
  -0.15, -0.06; plain long MXN -0.02, +0.39.

### Episode hit rate (secondary)

Holding MXN for 3 months paid off on 65% of second-half days.

| Signal | Episodes | Hit | Chance |
|---|---|---|---|
| Buy MXN | 27 | 59% | 65% |
| Sell MXN | 21 | 43% | 35% |
| Strong buy | 33 | 48% | 65% |
| Strong sell | 0 | | 35% |

Strong-buy episodes outnumber buy episodes because one long buy run can contain
several separate strong runs. Buy signals were right less often than simply
holding MXN; sell signals more often than chance, but on 21 episodes.

### How out of sample this is

None of the code here estimated anything or computed any return on the second
half before this run. But `FFV.R` had been fitted through November 2026, the
2026-12-19 audit fitted the models through 2022 (coefficients only), and
everyone involved lived through 2015-2026. Disclose in the paper.

## 2026-12-20 — Correction: actual Mexican CPI release dates

A data correction, not a new test: no setting, cutoff or rule changed, and no
strategy was added. The second half had already been opened.

**Before:** Mexican CPI counted as public at the end of the following month.
**Now:** INEGI's actual release dates for December 2013 to November 2026 (156
months, `config/mx_cpi_release_dates.csv`, built by
`scripts/fetch_inegi_releases.py` from INEGI's monthly press releases). Earlier
months, which are not online: first business day after the 10th of the following
month, later than every known release (days 5 to 9). The dates match INEGI's
release calendars in all 54 months covered by both (2016-2020). There was never
any look-ahead: the old rule was 19 to 22 days late.

Only `mx_cpi`, `mx_cpi_yoy`, `log_cpi_ratio` and the PPP level changed. PPP moved
on every day because its scaling constant moved; z-scores are unaffected by that.
The prediction cutoffs (3.06, 3.54, 3.95) were kept as fixed, not re-simulated.

| Result | Before | After |
|---|---|---|
| Engle-Granger p | 0.147 | 0.200 |
| Johansen trace (critical 69.8) | 67.0 | 67.2 |
| Error correction, full first-half fit | -0.056, t -3.78, 8 lags | -0.035, t -2.35, 1 lag |
| Error correction, expanding gap | -0.032, p 0.053 | -0.012, p 0.41 |
| Gregory-Hansen ADF* (cutoff -6.80) | -5.79 | -5.72 |
| Prediction, 3M gap t, first half (3.95) | 1.62 | 1.50 |
| Variant 1 Sharpe at 6 bp, first half | -0.64 | -0.56 |
| Prediction, 3M gap t, second half (3.95) | 1.26 | 1.25 |
| Variant 1 Sharpe at 6 bp, second half | -0.42 | -0.40 |
| Variant 2 Sharpe at 6 bp, second half | -0.10 | -0.09 |
| Vol-targeted carry Sharpe at 6 bp, second half | 0.08 | 0.08 |
| Deflated Sharpe, variants 1 / 2 | 0.03 / 0.22 | 0.04 / 0.24 |
| Episode hit, buy / sell (chance 65% / 35%) | 59% / 43% | 54% / 45% |

Every verdict is unchanged: gate no-go, Gregory-Hansen fail, prediction fail on
both halves, both variants fail the success rule. The error correction on the
real-time gap is weaker than before. The AIC now picks 1 lag instead of 8 for the
full-fit error correction; it still passes on its own, still not evidence
without cointegration.

The tables in earlier entries keep the numbers as they were run; this entry
supersedes them where they differ.

## 2026-12-20 — 1-year MBONO replaced by Banxico 364-day Cetes (FFV specs only)

Bloomberg `GTMXN1Y Govt` is unchanged for 5+ business days in 27 runs from 2021
(longest 90, September 2022 to January 2023) and reads 3.92% from 2022-06-27 to
07-13 while the 364-day Cetes auction yield was 9.7%. `ird_1y` now uses Banxico's
364-day Cetes auction yield (table CF107, 313 auctions 2014-2026, weekly to
monthly, `scripts/fetch_banxico_cetes.py`). Against MBONO: median difference
-0.08 pp, level correlation 0.98. Each yield counts as public on the table date
(settlement, after the auction) and is kept until the next auction.

`ird_1y_mbono` keeps the old series so `scripts/compare_ppp.py` still repeats the
R script as it was. Only `ffv` and `ffv_adj` use `ird_1y`, and neither enters any
test or backtest: the final run output is identical. The July 2022 spike in the
FFV figure is gone; the April 2020 one is WTI below zero and stays.

Side effect of the CPI release-date correction, found here: in the PPP audit the
CPI-only R2 is now 0.705 (was 0.710), so about 74% (was 70%) of the old PPP's
contribution came from spot.

## 2026-12-20 — Final check before the paper

- Rebuilt every interim and processed table from the raw files: all identical to
  the stored ones. Every analysis script re-run: outputs identical to the
  corrected runs.
- `scripts/prediction_power.py` re-run after the CPI correction: cutoffs 2.98,
  3.31 and 3.85 at 1, 2 and 3 months (were 3.06, 3.54, 3.95); t above 1.96 in
  20.8% at 3 months (was 22.1%); detection 14%, 36%, 67%. The fixed cutoffs were
  kept; the largest t observed anywhere is 1.50, so no verdict depends on this.
- `scripts/run_combined.py` now prints the "while on vs 3 months after" table,
  which was computed outside the repository before.
- Every decimal number in `paper/main.tex` traced to a script output or this log.

## 2026-12-20 — Paper revision (text and figures only)

No result, rule or variant changed. Added citations and literature context,
merged the two backtest tables, moved test formulas and the power table to an
appendix, shortened the abstract, restyled the figures. Corrected one sentence
in the paper and summary: after 2008 only the rate differential clearly changes
sign (the CPI ratio goes to about zero); Brent and DXY keep their signs and DXY
becomes the main driver. The old text said the other drivers change sign.
