"""Turn spot and fair value gaps into votes and positions.

Votes are +1 (buy MXN), 0 or -1. Every value uses data up to that day's close.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


def expanding_z(gap: pd.Series, min_days: int) -> pd.Series:
    """Distance of each day's gap from the mean of all days so far, in sds."""
    clean = gap.dropna()
    mean = clean.expanding(min_days).mean()
    sd = clean.expanding(min_days).std()
    return ((clean - mean) / sd).reindex(gap.index)


def z_vote(z: pd.Series, threshold: float) -> pd.Series:
    """+1 when spot is far above fair value (MXN cheap), -1 when far below."""
    vote = np.select([z > threshold, z < -threshold], [1, -1], 0)
    return pd.Series(vote, index=z.index).where(z.notna())


def daily_fair_value(daily: pd.DataFrame, coefficients: pd.DataFrame) -> pd.Series:
    """Log fair value each day, from the last fit estimated before that day."""
    dates = pd.DatetimeIndex(coefficients.index)
    position = dates.searchsorted(daily.index, side="left") - 1
    known = position >= 0
    params = coefficients.iloc[position[known]]
    names = [c for c in coefficients.columns if c != "const"]
    values = params["const"].to_numpy() + (
        daily.loc[known, names].to_numpy() * params[names].to_numpy()
    ).sum(axis=1)
    return pd.Series(values, index=daily.index[known]).reindex(daily.index)


def wilder_rsi(spot: pd.Series, days: int) -> pd.Series:
    """Relative strength index as in the workbook: simple average to start."""
    change = spot.diff()
    gain, loss = change.clip(lower=0), (-change).clip(lower=0)
    out = pd.Series(np.nan, index=spot.index)
    if len(spot) <= days:
        return out
    up, down = gain.iloc[1 : days + 1].mean(), loss.iloc[1 : days + 1].mean()
    values = np.full(len(spot), np.nan)
    for i in range(days, len(spot)):
        if i > days:
            up = (up * (days - 1) + gain.iloc[i]) / days
            down = (down * (days - 1) + loss.iloc[i]) / days
        values[i] = 100.0 if down == 0 else 100 - 100 / (1 + up / down)
    return pd.Series(values, index=spot.index)


def macd_turn(spot: pd.Series, spans: Sequence[int]) -> pd.Series:
    """True when the MACD histogram peaked yesterday, without changing sign.

    The peak is confirmed by today's lower value, so nothing after today is used.
    """
    fast, slow, signal = spans
    macd = (
        spot.ewm(span=fast, adjust=False).mean()
        - spot.ewm(span=slow, adjust=False).mean()
    )
    hist = macd - macd.ewm(span=signal, adjust=False).mean()
    before, peak = hist.shift(2), hist.shift(1)
    sign = np.sign(hist)
    same = (np.sign(before) == sign) & (np.sign(peak) == sign) & (sign != 0)
    return (peak > before) & (peak > hist) & same


def technical_vote(
    spot: pd.Series,
    ma_days: int,
    rsi_days: int,
    rsi_bounds: Sequence[float],
    macd_spans: Sequence[int],
) -> pd.Series:
    """The workbook's technical signal (BBG!ND), in MXN terms.

    +1 (buy MXN) when USDMXN is above its moving average and either overbought or
    at a MACD turn; -1 when below it and either oversold or at a MACD turn.
    """
    average = spot.rolling(ma_days).mean()
    rsi = wilder_rsi(spot, rsi_days)
    turn = macd_turn(spot, macd_spans)
    low, high = rsi_bounds
    up = (spot > average) & ((rsi > high) | turn)
    down = (spot < average) & ((rsi < low) | turn)
    vote = pd.Series(np.select([up, down], [1, -1], 0), index=spot.index)
    return vote.where(average.notna() & rsi.notna())


def episodes(active: pd.Series, gap_days: int) -> int:
    """Number of separate runs of True, merging runs fewer than ``gap_days`` apart."""
    return len(episode_starts(active, gap_days))


def combined_votes(
    daily: pd.DataFrame, coefficients: pd.DataFrame, config: Mapping[str, Any]
) -> pd.DataFrame:
    """PPP, core and technical votes of variant 1, missing until each exists.

    Args:
        daily: point-in-time daily table with ``log_spot``, ``ppp``, ``usdmxn``
            and the drivers of the fair value.
        coefficients: quarterly fits from ``expanding_fair_value``.
        config: the ``combined`` block of the settings.
    """
    threshold, min_days = config["z_threshold"], config["z_min_days"]
    ppp_gap = daily["log_spot"] - np.log(daily["ppp"])
    core_gap = daily["log_spot"] - daily_fair_value(daily, coefficients)
    return pd.DataFrame(
        {
            "ppp": z_vote(expanding_z(ppp_gap, min_days), threshold),
            "core": z_vote(expanding_z(core_gap, min_days), threshold),
            "technical": technical_vote(
                daily["usdmxn"],
                config["ma_days"],
                config["rsi_days"],
                config["rsi_bounds"],
                config["macd"],
            ),
        }
    )


def held_signal(signal: pd.Series, hold_days: int) -> pd.Series:
    """Hold each day's signal for ``hold_days`` days, in equal daily slices.

    The position is the average of the last ``hold_days`` signals: every day
    opens a new slice of 1 / ``hold_days`` and closes the oldest. Missing until
    a full set of slices exists.
    """
    return signal.rolling(hold_days, min_periods=hold_days).mean()


def episode_starts(active: pd.Series, gap_days: int) -> pd.DatetimeIndex:
    """First day of each run of True, merging runs fewer than ``gap_days`` apart."""
    on = np.flatnonzero(active.fillna(False).to_numpy(bool))
    if len(on) == 0:
        return pd.DatetimeIndex([])
    first = np.concatenate([[True], np.diff(on) > gap_days])
    return pd.DatetimeIndex(active.index[on[first]])
