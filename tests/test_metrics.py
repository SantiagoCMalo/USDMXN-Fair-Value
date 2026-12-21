"""Tests for performance metrics, on series with known answers."""

import numpy as np
import pandas as pd
import pytest

from usdmxn.metrics import (
    deflated_sharpe,
    max_drawdown,
    probabilistic_sharpe,
    sharpe,
    sortino,
    summary,
)


def test_sharpe_and_sortino_scale_with_the_year() -> None:
    returns = pd.Series([0.01, -0.01, 0.02, 0.0])
    assert sharpe(returns) == pytest.approx(0.005 / returns.std() * np.sqrt(252))
    assert sortino(returns) == pytest.approx(0.005 / np.sqrt(0.0001 / 4) * np.sqrt(252))


def test_max_drawdown() -> None:
    returns = pd.Series(np.log([1.10, 0.5, 1.2]))
    assert max_drawdown(returns) == pytest.approx(-0.5)
    assert max_drawdown(pd.Series(np.log([0.8, 1.0]))) == pytest.approx(-0.2)


def test_probabilistic_sharpe() -> None:
    rng = np.random.default_rng(0)
    good = pd.Series(rng.normal(0.002, 0.01, 2000))
    assert probabilistic_sharpe(good) > 0.99
    assert probabilistic_sharpe(-good) < 0.01
    assert probabilistic_sharpe(
        good, benchmark=good.mean() / good.std()
    ) == pytest.approx(0.5, abs=0.01)


def test_summary_counts_only_days_in_the_market() -> None:
    result = pd.DataFrame(
        {"position": [0.0, 1.0, 1.0, 0.0], "net": [0.0, 0.01, -0.02, 0.0]}
    )
    out = summary(result, pd.Series([0.0, 0.01, -0.01, 0.0]))
    assert out["hit"] == 0.5
    assert out["in_market"] == 0.5
    assert out["turnover"] == pytest.approx(2 / 4 * 252)


def test_deflated_sharpe_is_stricter_with_more_dispersed_trials() -> None:
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0.0008, 0.01, 2500))
    own = returns.mean() / returns.std()
    assert deflated_sharpe(returns, [own]) == probabilistic_sharpe(returns)
    close = deflated_sharpe(returns, [own, own * 0.99])
    spread = deflated_sharpe(returns, [own, -own])
    assert spread < close <= probabilistic_sharpe(returns)
