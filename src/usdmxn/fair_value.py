"""Relative PPP and the expanding-window fair value regression.

Spot USDMXN, or anything that moves with it by construction, is never a
regressor. The error-correction model will be added here after the cointegration
tests.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

# Spot and everything calculated from it. rate_diff_12m is allowed: dividing
# forward points by spot removes spot and leaves the interest rate differential.
FORBIDDEN = {"usdmxn", "log_spot", "ppp", "fwd_1m", "fwd_3m", "fwd_12m"}


@dataclass(frozen=True)
class FairValue:
    """Result of an expanding-window fit.

    Attributes:
        log_fair: log fair value, predicted with coefficients estimated earlier.
        coefficients: one row per re-estimation date.
    """

    log_fair: pd.Series
    coefficients: pd.DataFrame


def add_drivers(panel: pd.DataFrame) -> pd.DataFrame:
    """Add the transformed series the fair value equations use."""
    out = panel.copy()
    out["log_spot"] = np.log(out["usdmxn"])
    out["log_brent"] = np.log(out["brent_spot"])
    out["log_dxy"] = np.log(out["dxy"])
    # Banxico's 364-day Cetes replace Bloomberg's 1-year MBONO, which is stale
    # for weeks at a time from 2021 and wrong (3.92%) from 27 June to 13 July 2022.
    out["ird_1y"] = out["cetes_364"] - out["ust_1y"]
    out["ird_1y_mbono"] = out["mbono_1y"] - out["ust_1y"]
    out["rate_diff_12m"] = np.log1p(out["fwd_12m"] / out["usdmxn"])
    return out


def relative_ppp(
    log_cpi_ratio: pd.Series, spot: pd.Series, base_start: object, base_end: object
) -> pd.Series:
    """Relative PPP rate in MXN per USD.

    Moves only with Mexican and US prices. Spot sets a single constant, its
    average real level over the base period, so the rate is readable in MXN.
    """
    window = slice(pd.Timestamp(base_start), pd.Timestamp(base_end))
    level = (np.log(spot) - log_cpi_ratio).loc[window].mean()
    if np.isnan(level):
        raise ValueError("No data in the PPP base period")
    ppp = np.exp(level + log_cpi_ratio)
    # The level is only known once the base period is over.
    return ppp.where(ppp.index > window.stop).rename("ppp")


def expanding_fair_value(
    panel: pd.DataFrame, regressors: Sequence[str], min_train: int
) -> FairValue:
    """Estimate log fair value by OLS, using only data available at the time.

    The model is fitted on the last week of each quarter with all weeks up to and
    including it. Those coefficients price the following weeks, so no week is
    priced by a regression that contains it.

    Args:
        panel: weekly point-in-time table with ``log_spot`` and the regressors.
        regressors: column names; a constant is added.
        min_train: weeks required before the first fit.
    """
    leaked = FORBIDDEN.intersection(regressors)
    if leaked:
        raise ValueError(f"Regressors calculated from spot: {sorted(leaked)}")
    names = list(regressors)
    data = panel[["log_spot", *names]].dropna()
    design = sm.add_constant(data[names], has_constant="add")

    quarter = pd.Series(data.index.to_period("Q"), index=data.index)
    # Last Friday of a quarter: known from the calendar, not from later data.
    next_week = pd.Series(
        (data.index + pd.Timedelta(days=7)).to_period("Q"), index=data.index
    )
    refits = [
        i
        for i in np.flatnonzero((quarter != next_week).to_numpy())
        if i + 1 >= min_train
    ]
    fair = pd.Series(np.nan, index=panel.index, name="log_fair")
    coefficients = {}
    for k, last in enumerate(refits):
        fit = sm.OLS(data["log_spot"].iloc[: last + 1], design.iloc[: last + 1]).fit()
        coefficients[data.index[last]] = fit.params
        end = refits[k + 1] + 1 if k + 1 < len(refits) else len(data)
        ahead = design.iloc[last + 1 : end]
        fair.loc[ahead.index] = ahead @ fit.params
    table = pd.DataFrame(coefficients).T.rename_axis("estimated_on")
    return FairValue(fair, table)
