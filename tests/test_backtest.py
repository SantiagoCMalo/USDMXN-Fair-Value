"""Tests for MXN holding returns, on prices checked by hand."""

import numpy as np
import pandas as pd
import pytest

from usdmxn.backtest import forward_carry, forward_mxn_returns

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
