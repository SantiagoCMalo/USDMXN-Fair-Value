"""Backtest engine and returns from holding MXN against USD.

Trades are entered the business day after the signal. A position is a long
MXN, short USD exposure as a share of capital; negative means short MXN.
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


def daily_mxn_returns(daily: pd.DataFrame) -> pd.Series:
    """Daily log return of holding MXN against USD, spot plus carry.

    Carry is the 1-month forward rate at the previous close, accrued over the
    calendar days to this close.
    """
    spot = np.log(daily["usdmxn"])
    carry = forward_carry(daily, 1).shift(1)
    elapsed = daily.index.to_series().diff().dt.days
    return (carry * elapsed / (365 / 12) - spot.diff()).rename("mxn_return")


def volatility_scale(
    returns: pd.Series, target: float, window: int, cap: float
) -> pd.Series:
    """Exposure that gives the target annual volatility, from recent volatility."""
    realised = returns.rolling(window).std() * np.sqrt(252)
    return (target / realised).clip(upper=cap)


def run_backtest(
    signal: pd.Series,
    returns: pd.Series,
    cost_bps: float,
    roll_days: int,
    lag: int = 1,
) -> pd.DataFrame:
    """Daily P&L of a position decided at each close and traded ``lag`` days later.

    Args:
        signal: target position decided at each close.
        returns: daily MXN returns, on the same dates.
        cost_bps: one-way cost per unit of notional traded.
        roll_days: business days between forward rolls; the held position pays
            the cost once per roll, spread evenly.
        lag: business days between decision and trade.

    Returns:
        ``position`` held during each day, ``gross``, ``cost`` and ``net``.
    """
    executed = signal.shift(lag).fillna(0.0)  # position from this close on
    held = executed.shift(1).fillna(0.0)
    traded = executed.diff().fillna(executed).abs()
    cost = cost_bps / 10_000 * (traded + executed.abs() / roll_days)
    gross = held * returns.fillna(0.0)
    out = pd.DataFrame({"position": held, "gross": gross, "cost": cost})
    out["net"] = out["gross"] - out["cost"]
    return out
