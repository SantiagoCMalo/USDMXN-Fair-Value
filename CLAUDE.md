# USDMXN Fair Value — project rules

## Goal
Test whether USDMXN deviations from macro fair value predict 1–3 month total
returns (spot + carry) out of sample, net of costs, vs. a plain MXN carry
benchmark.

## Non-negotiable research rules
- No look-ahead: every series is shifted by its publication lag (see
  src/usdmxn/pit.py).
- Signals use data up to close t; trades execute at t+1.
- Spot USDMXN is never a regressor in the fair value equation.
- Fair value uses an expanding window anchored at 2004-01-01.
- Use Newey-West (HAC) standard errors for any regression on overlapping
  returns.
- The sample is split into two equal halves. Make every choice on the first
  (2004-01-02 to 2015-06-05). Never estimate, tune or print results on the
  second (2015-06-12 to 2026-11-13) before the single final run.

## Data conventions
- Bloomberg rates arrive as whole numbers (6.50): divide by 100.
- USDMXN quoted as MXN per USD; a positive return = MXN depreciation.
- Store processed data as parquet in data/processed/.

## Code conventions
- Python 3.12, pandas, statsmodels; functions with type hints and docstrings.
- Every new function gets a pytest test; run `uv run pytest` before finishing.
- Charts: centered titles, fair value in steel blue, +SD bands green, -SD
  bands red.
- Ask before adding a new dependency or changing a research rule.
