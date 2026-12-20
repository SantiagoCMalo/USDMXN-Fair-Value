"""Backtest engine and returns from holding MXN against USD.

Trades are entered the business day after the signal. The engine itself will be
added in the backtest step.
"""

import numpy as np
import pandas as pd


def forward_carry(daily: pd.DataFrame, months: int) -> pd.Series:
    """Log carry earned by selling USDMXN forward for 1, 2 or 3 months.

    Two months uses the average of the 1 and 3-month forward points.
    """
    points = {
        1: daily["fwd_1m"],
        2: (daily["fwd_1m"] + daily["fwd_3m"]) / 2,
        3: daily["fwd_3m"],
    }[months]
    return np.log1p(points / daily["usdmxn"]).rename("carry")


def forward_mxn_returns(
    daily: pd.DataFrame, signal_dates: pd.DatetimeIndex, months: int
) -> pd.DataFrame:
    """Total log return (spot + carry) from buying MXN after each signal.

    The position is a forward sale of USDMXN at the close of the first business
    day after the signal, held for ``months`` calendar months. A positive return
    is a gain from holding MXN. Costs are not included.

    Args:
        daily: daily table with ``usdmxn``, ``fwd_1m`` and ``fwd_3m``.
        signal_dates: dates whose close the signal uses.
        months: 1, 2 or 3.

    Returns:
        ``entry``, ``exit``, ``spot_return``, ``carry_return`` and
        ``total_return`` by signal date. Signals whose exit is after the last day
        of ``daily`` are left out.
    """
    days = pd.DatetimeIndex(daily.index)
    position = days.searchsorted(signal_dates, side="right")
    dates = signal_dates[position < len(days)]
    entry = days[position[position < len(days)]]
    leave = days.searchsorted(entry + pd.DateOffset(months=months), side="left")
    complete = leave < len(days)
    dates, entry, leave = dates[complete], entry[complete], days[leave[complete]]
    spot = np.log(daily["usdmxn"])
    out = pd.DataFrame({"entry": entry, "exit": leave}, index=dates)
    out["spot_return"] = spot.loc[entry].to_numpy() - spot.loc[leave].to_numpy()
    out["carry_return"] = forward_carry(daily, months).loc[entry].to_numpy()
    out["total_return"] = out["spot_return"] + out["carry_return"]
    return out
