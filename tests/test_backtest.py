"""Tests for MXN holding returns, on prices checked by hand."""

import numpy as np
import pandas as pd
import pytest

from usdmxn.backtest import (
    daily_mxn_returns,
    forward_carry,
    forward_mxn_returns,
    run_backtest,
    volatility_scale,
)

DAYS = pd.bdate_range("2010-01-01", "2010-06-30")


def make_daily() -> pd.DataFrame:
    spot = pd.Series(np.linspace(12.0, 13.0, len(DAYS)), index=DAYS)
    return pd.DataFrame({"usdmxn": spot, "fwd_1m": 0.04, "fwd_3m": 0.12})


def test_entry_is_the_next_business_day_and_exit_after_the_horizon() -> None:
    friday = pd.DatetimeIndex(["2010-01-08"])
    row = forward_mxn_returns(make_daily(), friday, 1).iloc[0]
    assert row["entry"] == pd.Timestamp("2010-01-11")
    assert row["exit"] == pd.Timestamp("2010-02-11")


def test_total_return_is_the_payoff_of_the_forward() -> None:
    daily = make_daily()
    row = forward_mxn_returns(daily, pd.DatetimeIndex(["2010-01-08"]), 3).iloc[0]
    agreed = daily.loc[row["entry"], "usdmxn"] + 0.12
    assert row["total_return"] == pytest.approx(
        np.log(agreed / daily.loc[row["exit"], "usdmxn"])
    )
    assert row["spot_return"] < 0  # USDMXN rose, so MXN lost value
    assert row["carry_return"] > 0


def test_two_month_carry_lies_between_one_and_three() -> None:
    one, two, three = (forward_carry(make_daily(), m).iloc[0] for m in (1, 2, 3))
    assert one < two < three


def test_signals_without_a_complete_holding_period_are_left_out() -> None:
    fridays = pd.DatetimeIndex(DAYS[DAYS.day_of_week == 4])
    returns = forward_mxn_returns(make_daily(), fridays, 3)
    assert returns["exit"].max() <= DAYS[-1]
    assert returns.index[-1] < pd.Timestamp("2010-03-31")


def test_signal_day_price_is_not_used() -> None:
    daily, changed = make_daily(), make_daily()
    friday = pd.DatetimeIndex(["2010-01-08"])
    changed.loc[:"2010-01-08", "usdmxn"] = 99.0
    pd.testing.assert_frame_equal(
        forward_mxn_returns(daily, friday, 1), forward_mxn_returns(changed, friday, 1)
    )


def test_daily_return_is_spot_plus_accrued_carry() -> None:
    daily = make_daily()
    r = daily_mxn_returns(daily)
    monday = daily.index.get_loc(pd.Timestamp("2010-01-04"))
    carry = np.log1p(0.04 / daily["usdmxn"].iloc[monday - 1]) * 3 / (365 / 12)
    spot = np.log(daily["usdmxn"].iloc[monday] / daily["usdmxn"].iloc[monday - 1])
    assert r.iloc[monday] == pytest.approx(carry - spot)


def test_backtest_trades_a_day_late_and_earns_from_the_next_day() -> None:
    days = pd.bdate_range("2010-01-04", periods=6)
    signal = pd.Series([0, 1, 1, 1, 0, 0], index=days, dtype=float)
    returns = pd.Series(0.01, index=days)
    out = run_backtest(signal, returns, cost_bps=10, roll_days=1_000_000)
    assert out["position"].tolist() == [0, 0, 0, 1, 1, 1]
    assert out["gross"].tolist() == pytest.approx([0, 0, 0, 0.01, 0.01, 0.01])
    assert out["cost"].tolist() == pytest.approx([0, 0, 0.001, 0, 0, 0.001], abs=1e-8)


def test_backtest_ignores_signals_changed_after_the_decision() -> None:
    days = pd.bdate_range("2010-01-04", periods=8)
    signal = pd.Series([1, -1, 1, 1, -1, 1, 1, 1], index=days, dtype=float)
    returns = pd.Series(np.arange(8) / 100, index=days)
    base = run_backtest(signal, returns, 3, 21)
    changed = signal.copy()
    changed.iloc[5:] = 0
    early = run_backtest(changed, returns, 3, 21)
    # Decided at day 5, traded at day 6, earning from day 7.
    pd.testing.assert_frame_equal(base.iloc[:6], early.iloc[:6])
    assert base["position"].iloc[6] == early["position"].iloc[6]


def test_roll_cost_is_charged_on_held_positions() -> None:
    days = pd.bdate_range("2010-01-04", periods=50)
    signal = pd.Series(1.0, index=days)
    out = run_backtest(signal, pd.Series(0.0, index=days), 21, 21)
    assert out["cost"].iloc[10:].tolist() == pytest.approx([0.0001] * 40)


def test_volatility_scale_hits_the_target() -> None:
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, 500))
    scale = volatility_scale(returns, 0.10, 63, 3.0)
    assert scale.iloc[:62].isna().all()
    assert (returns * scale.shift(1)).std() * np.sqrt(252) == pytest.approx(
        0.10, rel=0.15
    )
    assert volatility_scale(returns / 100, 0.10, 63, 3.0).max() == 3.0
