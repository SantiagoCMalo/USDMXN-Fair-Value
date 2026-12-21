"""Measure how much of FFV.R's fit came from the spot inside its PPP column.

Repeats the first regression of FFV.R on daily data, on the full sample as in R,
changing only the PPP column. The dates are fixed at those of the audit logged on
2026-12-19, which predates the equal split. It is a check of the old workbook and
must not be used to choose a model.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
# The 1-year yield gap as the R script had it, from Bloomberg MBONO.
OTHERS = ["wti_fut", "brent_fut", "ird_1y_mbono", "spx", "mexbol"]
AUDIT_END = pd.Timestamp("2022-12-30")


def workbook_ppp(bloomberg: pd.DataFrame) -> pd.Series:
    """Rebuild the workbook column BBG!LU: a 261-day average of spot."""
    mx, us = bloomberg["mx_cpi_yoy"], bloomberg["us_cpi_yoy"]
    average = bloomberg["usdmxn"].rolling(261).mean()
    return average * (1 + mx / 365) / (1 + us / 365)


def main() -> None:
    """Print fit, PPP coefficient and gap size for each PPP version."""
    bloomberg = pd.read_parquet(ROOT / "data/interim/bloomberg_daily.parquet")
    panel = pd.read_parquet(ROOT / "data/processed/panel_daily.parquet")
    panel["workbook_ppp"] = workbook_ppp(bloomberg)
    panel = panel[panel.index <= AUDIT_END].dropna(subset=[*OTHERS, "ppp"])

    print(f"{len(panel)} days, {panel.index[0].date()} to {panel.index[-1].date()}")
    for label, ppp in {
        "workbook PPP": ["workbook_ppp"],
        "CPI-only PPP": ["ppp"],
        "no PPP": [],
    }.items():
        fit = sm.OLS(panel["log_spot"], sm.add_constant(panel[OTHERS + ppp])).fit()
        beta = fit.params[ppp[0]] if ppp else np.nan
        print(
            f"  {label:13} R2={fit.rsquared:.3f}  PPP coef={beta:+.4f}  "
            f"gap sd={fit.resid.std() * 100:.1f}%"
        )
    print("Workbook PPP / plain 261-day average of spot:")
    ratio = panel["workbook_ppp"] / bloomberg["usdmxn"].rolling(261).mean()
    print(f"  min {ratio.min():.5f}  max {ratio.max():.5f}")


if __name__ == "__main__":
    main()
