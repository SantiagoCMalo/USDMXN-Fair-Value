"""Tests for the statistical tests, on data whose properties are known."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

from usdmxn.stats_tests import (
    bai_perron,
    detection_rates,
    engle_granger,
    error_correction,
    gregory_hansen,
    johansen,
    long_run_gap,
    predictive_regression,
    simulate_gregory_hansen,
    simulate_prediction,
    unit_root_table,
    var_lags,
)

N = 600
WEEKS = pd.date_range("2004-01-02", periods=N, freq="W-FRI")


def make_data(gamma: float, seed: int = 0) -> pd.DataFrame:
    """Spot closes a share ``-gamma`` of its gap to 1 + 0.5a - 0.3b each week."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N, 2)).cumsum(axis=0)
    target = 1 + 0.5 * x[:, 0] - 0.3 * x[:, 1]
    spot = np.empty(N)
    spot[0] = target[0]
    for t in range(1, N):
        gap = spot[t - 1] - target[t - 1]
        spot[t] = spot[t - 1] + gamma * gap + 0.5 * rng.normal()
    return pd.DataFrame({"log_spot": spot, "a": x[:, 0], "b": x[:, 1]}, index=WEEKS)


def test_unit_roots_separate_levels_from_changes() -> None:
    walk = pd.DataFrame({"a": make_data(-0.2)["a"]})
    table = unit_root_table(walk)
    assert table.loc[("a", "level"), "adf_p"] > 0.05
    assert table.loc[("a", "level"), "kpss_p"] < 0.05
    assert table.loc[("a", "change"), "adf_p"] < 0.01
    assert table.loc[("a", "change"), "kpss_p"] > 0.05


def test_cointegration_found_when_it_exists() -> None:
    data = make_data(-0.2)
    assert engle_granger(data["log_spot"], data[["a", "b"]], 12)[1] < 0.01
    rank, table = johansen(data, var_lags(data, 12))
    assert rank == 1
    assert len(table) == 3


def test_false_alarms_are_rare_without_cointegration() -> None:
    walks = [
        pd.DataFrame(
            np.random.default_rng(s).normal(size=(N, 3)).cumsum(axis=0), index=WEEKS
        )
        for s in range(60)
    ]
    eg = [engle_granger(w[0], w[[1, 2]], 2, fixed_lag=True)[1] < 0.05 for w in walks]
    jo = [johansen(w, 1)[0] > 0 for w in walks]
    # 5% expected; 15% would be 9 of 60.
    assert sum(eg) <= 8
    assert sum(jo) <= 8


def test_error_correction_recovers_speed_and_half_life() -> None:
    data = make_data(-0.2)
    gap, coefficients = long_run_gap(data["log_spot"], data[["a", "b"]])
    assert coefficients[["a", "b"]].tolist() == pytest.approx([0.5, -0.3], abs=0.05)
    result = error_correction(data["log_spot"], gap, data[["a", "b"]], 4, 12)
    assert result.gamma == pytest.approx(-0.2, abs=0.07)
    assert result.p_value < 0.01
    assert result.half_life == pytest.approx(np.log(0.5) / np.log(1 + result.gamma))


def test_error_correction_uses_last_weeks_gap() -> None:
    data = make_data(-0.2)
    gap, _ = long_run_gap(data["log_spot"], data[["a", "b"]])
    result = error_correction(data["log_spot"], gap, data[["a", "b"]], 0, 0)
    change = data["log_spot"].diff().iloc[1:].to_numpy()
    direct = np.polyfit(gap.iloc[:-1], change, 1)[0]
    assert result.gamma == pytest.approx(direct)


def test_bai_perron_finds_known_breaks() -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=N)}, index=WEEKS)
    slope = np.select([np.arange(N) < 200, np.arange(N) < 420], [1.0, -1.0], 2.0)
    y = pd.Series(slope * x["a"] + 0.3 * rng.normal(size=N), index=WEEKS)
    count, dates, _ = bai_perron(y, x, 5, 0.15)
    assert count == 2
    for found, true in zip(dates[2], (200, 420), strict=True):
        assert abs(WEEKS.get_loc(found) - true) <= 3


def test_bai_perron_single_break_matches_brute_force() -> None:
    data = make_data(-0.2, seed=3)
    y, x = data["log_spot"], data[["a", "b"]]
    full = sm.add_constant(x)

    def ssr(cut: int) -> float:
        left = sm.OLS(y.iloc[:cut], full.iloc[:cut]).fit().ssr
        return left + sm.OLS(y.iloc[cut:], full.iloc[cut:]).fit().ssr

    best = min(range(90, N - 90 + 1), key=ssr)
    assert bai_perron(y, x, 1, 0.15)[1][1] == [WEEKS[best]]


def test_bai_perron_finds_nothing_in_a_stable_regression() -> None:
    rng = np.random.default_rng(1)
    x = pd.DataFrame({"a": rng.normal(size=N)}, index=WEEKS)
    y = x["a"] + pd.Series(rng.normal(size=N), index=WEEKS)
    assert bai_perron(y, x, 5, 0.15)[0] == 0


def test_detection_rates_rise_with_the_speed_of_correction() -> None:
    none, fast = detection_rates(0.0, 400, 30), detection_rates(-0.3, 400, 30)
    assert max(none) <= 0.25
    assert min(fast) >= 0.9


def test_gregory_hansen_matches_brute_force() -> None:
    data = make_data(-0.2, seed=5).iloc[:120]
    y, x = data["log_spot"].to_numpy(), data[["a", "b"]].to_numpy()
    stats = {}
    for cut in range(18, 120 - 18 + 1):
        late = (np.arange(120) >= cut).astype(float)[:, None]
        design = np.column_stack([np.ones(120), x, late, late * x])
        resid = sm.OLS(y, design).fit().resid
        stats[cut] = adfuller(
            resid, regression="n", maxlag=0, autolag=None, result_object=False
        )[0]
    stat, cut, lags = gregory_hansen(y, x, 0, 0.15)
    assert stat == pytest.approx(min(stats.values()))
    assert cut == min(stats, key=stats.get)
    assert lags == 0


def test_gregory_hansen_finds_a_link_that_changes_once() -> None:
    data = make_data(-0.3)
    y, x = data["log_spot"].to_numpy().copy(), data[["a", "b"]].to_numpy()
    y[250:] += 3 + x[250:, 0]
    stat, cut, _ = gregory_hansen(y, x, 4, 0.15)
    assert stat < -6.41  # stricter than the 5% value for two regressors
    assert abs(cut - 250) <= 10


def test_simulated_statistic_separates_link_from_no_link() -> None:
    none = [simulate_gregory_hansen(0.0, 300, 2, 0.15, True, s) for s in range(10)]
    link = [simulate_gregory_hansen(-0.5, 300, 2, 0.15, True, s) for s in range(10)]
    assert max(link) < min(none)


def test_predictive_regression_separates_gap_from_carry() -> None:
    rng = np.random.default_rng(0)
    gap, carry, noise = (pd.Series(v, index=WEEKS) for v in rng.normal(size=(3, N)))
    result = predictive_regression(0.5 * gap + carry + 0.1 * noise, gap, carry, 4)
    assert result.loc[["gap", "carry"], "coef"].tolist() == pytest.approx(
        [0.5, 1.0], abs=0.03
    )
    assert result.loc["gap", "t_stat"] > 10


def test_simulated_prediction_is_stronger_when_the_gap_closes() -> None:
    data = make_data(-0.2).rename(columns={"a": "rate_diff_12m"})
    names = ["rate_diff_12m", "b"]
    stats = {
        g: np.mean(
            [simulate_prediction(data, names, g, 4, 5, 156, s) for s in range(8)]
        )
        for g in (0.0, -0.2)
    }
    assert stats[-0.2] > stats[0.0] + 2
