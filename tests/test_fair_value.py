"""Tests for PPP and the expanding-window fair value regression."""

import numpy as np
import pandas as pd
import pytest

from usdmxn.fair_value import add_drivers, expanding_fair_value, relative_ppp

WEEKS = pd.date_range("2010-01-01", periods=260, freq="W-FRI")


def make_panel(seed: int = 0, noise: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(WEEKS), 2)).cumsum(axis=0)
    panel = pd.DataFrame(x, index=WEEKS, columns=["a", "b"])
    error = noise * rng.normal(size=len(WEEKS))
    panel["log_spot"] = 3.0 + 0.5 * panel["a"] - 0.2 * panel["b"] + error
    return panel


def test_recovers_known_coefficients() -> None:
    panel = make_panel()
    result = expanding_fair_value(panel, ["a", "b"], min_train=52)
    last = result.coefficients.iloc[-1]
    assert last[["const", "a", "b"]].tolist() == pytest.approx([3.0, 0.5, -0.2])
    fair = result.log_fair.dropna()
    np.testing.assert_allclose(fair, panel.loc[fair.index, "log_spot"])


def test_no_fair_value_before_the_minimum_history() -> None:
    result = expanding_fair_value(make_panel(), ["a", "b"], min_train=52)
    assert result.log_fair.iloc[:52].isna().all()
    assert result.log_fair.loc[result.coefficients.index[0] :].iloc[1:].notna().all()


@pytest.mark.parametrize("cutoff", [100, 150, 200])
def test_future_data_never_changes_past_fair_values(cutoff: int) -> None:
    panel = make_panel(noise=0.1)
    changed = panel.copy()
    changed.iloc[cutoff:] = make_panel(seed=1, noise=0.1).iloc[cutoff:]
    full = expanding_fair_value(panel, ["a", "b"], 52).log_fair
    other = expanding_fair_value(changed, ["a", "b"], 52).log_fair
    cut = expanding_fair_value(panel.iloc[:cutoff], ["a", "b"], 52).log_fair
    pd.testing.assert_series_equal(full.iloc[:cutoff], other.iloc[:cutoff])
    pd.testing.assert_series_equal(full.iloc[:cutoff], cut, check_freq=False)


@pytest.mark.parametrize("name", ["usdmxn", "log_spot", "ppp", "fwd_12m"])
def test_regressors_made_from_spot_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="spot"):
        expanding_fair_value(make_panel(), ["a", name], 52)


def test_rate_differential_does_not_move_with_spot() -> None:
    def rate_diff(spot: float) -> float:
        columns = ["brent_spot", "dxy", "mbono_1y", "ust_1y", "cetes_364"]
        row = pd.DataFrame({c: [1.0] for c in columns})
        row["usdmxn"], row["fwd_12m"] = spot, spot * (1.08 / 1.03 - 1)
        return add_drivers(row)["rate_diff_12m"].iloc[0]

    assert rate_diff(12.0) == pytest.approx(rate_diff(20.0))
    assert rate_diff(12.0) == pytest.approx(np.log(1.08 / 1.03))


def test_ppp_ignores_spot_after_the_base_period() -> None:
    ratio = pd.Series(np.linspace(0, 0.4, len(WEEKS)), index=WEEKS)
    spot = pd.Series(10 * np.exp(ratio), index=WEEKS)
    shocked = spot.copy()
    shocked.loc["2011":] *= 2
    ppp = relative_ppp(ratio, spot, "2010-01-01", "2010-12-31")
    pd.testing.assert_series_equal(
        ppp, relative_ppp(ratio, shocked, "2010-01-01", "2010-12-31")
    )
    assert ppp.loc[:"2010-12-31"].isna().all()
    np.testing.assert_allclose(ppp.loc["2011":], spot.loc["2011":])
