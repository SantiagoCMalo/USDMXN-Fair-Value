"""Tests for votes, technical indicators and episode counts."""

import numpy as np
import pandas as pd
import pytest

from usdmxn.signals import (
    daily_fair_value,
    episodes,
    expanding_z,
    macd_turn,
    technical_vote,
    wilder_rsi,
    z_vote,
)

DAYS = pd.bdate_range("2010-01-01", periods=600)


def random_spot(seed: int = 0) -> pd.Series:
    steps = np.random.default_rng(seed).normal(0, 0.01, len(DAYS))
    return pd.Series(12 * np.exp(steps.cumsum()), index=DAYS)


def test_expanding_z_uses_only_earlier_days() -> None:
    gap = pd.Series(np.random.default_rng(0).normal(size=len(DAYS)), index=DAYS)
    z = expanding_z(gap, 50)
    assert z.iloc[:49].isna().all()
    day = 300
    window = gap.iloc[: day + 1]
    assert z.iloc[day] == pytest.approx((gap.iloc[day] - window.mean()) / window.std())
    changed = gap.copy()
    changed.iloc[day + 1 :] = 100.0
    pd.testing.assert_series_equal(
        expanding_z(changed, 50).iloc[: day + 1], z.iloc[: day + 1]
    )


def test_z_vote_signs() -> None:
    z = pd.Series([2.0, 0.5, -1.5, np.nan])
    assert z_vote(z, 1.0).tolist()[:3] == [1, 0, -1]
    assert np.isnan(z_vote(z, 1.0).iloc[3])


def test_daily_fair_value_uses_the_previous_fit() -> None:
    daily = pd.DataFrame({"a": 1.0}, index=pd.bdate_range("2010-03-25", "2010-04-02"))
    fits = pd.DataFrame(
        {"const": [0.0, 10.0], "a": [1.0, 2.0]},
        index=pd.DatetimeIndex(["2010-03-26", "2010-03-31"]),
    )
    fair = daily_fair_value(daily, fits)
    assert np.isnan(fair.loc["2010-03-26"])  # fitted at that close, used after
    assert fair.loc["2010-03-29"] == 1.0
    assert fair.loc["2010-03-31"] == 1.0
    assert fair.loc["2010-04-01"] == 12.0


def test_rsi_matches_the_workbook_recursion() -> None:
    spot = random_spot()
    rsi = wilder_rsi(spot, 14)
    change = spot.diff()
    up = change.clip(lower=0).iloc[1:15].mean()
    down = (-change).clip(lower=0).iloc[1:15].mean()
    assert rsi.iloc[14] == pytest.approx(100 - 100 / (1 + up / down))
    up = (up * 13 + max(change.iloc[15], 0)) / 14
    down = (down * 13 + max(-change.iloc[15], 0)) / 14
    assert rsi.iloc[15] == pytest.approx(100 - 100 / (1 + up / down))
    assert rsi.iloc[:14].isna().all()


def test_rsi_extremes() -> None:
    rising = pd.Series(np.arange(1.0, 40.0))
    assert wilder_rsi(rising, 14).iloc[-1] == 100.0
    assert wilder_rsi(rising[::-1].reset_index(drop=True), 14).iloc[-1] == 0.0


def test_macd_turn_never_uses_later_prices() -> None:
    spot = random_spot()
    turn = macd_turn(spot, [12, 26, 9])
    assert turn.sum() > 10
    changed = spot.copy()
    changed.iloc[401:] *= 1.5
    pd.testing.assert_series_equal(
        macd_turn(changed, [12, 26, 9]).iloc[:401], turn.iloc[:401]
    )


def test_technical_vote_directions() -> None:
    days = pd.bdate_range("2010-01-01", periods=260)
    rising = pd.Series(np.linspace(10, 15, 260), index=days)
    assert technical_vote(rising, 200, 14, [30, 70], [12, 26, 9]).iloc[-1] == 1
    assert technical_vote(25 - rising, 200, 14, [30, 70], [12, 26, 9]).iloc[-1] == -1
    assert (
        technical_vote(rising, 200, 14, [30, 70], [12, 26, 9]).iloc[:199].isna().all()
    )


def test_episodes_merge_short_pauses() -> None:
    active = pd.Series([1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1], dtype=bool)
    assert episodes(active, 5) == 2
    assert episodes(active, 1) == 3
    assert episodes(pd.Series([False, False]), 5) == 0
