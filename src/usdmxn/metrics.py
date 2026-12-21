"""Performance metrics: Sharpe, Sortino, drawdown, hit rate, turnover and
probabilistic Sharpe ratio. Returns are daily log returns.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

DAYS_PER_YEAR = 252


def sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio; the returns are already in excess of cash."""
    return float(returns.mean() / returns.std() * np.sqrt(DAYS_PER_YEAR))


def sortino(returns: pd.Series) -> float:
    """Annualised mean over the root mean square of negative days."""
    downside = np.sqrt((returns.clip(upper=0) ** 2).mean())
    return float(returns.mean() / downside * np.sqrt(DAYS_PER_YEAR))


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from a peak of cumulative wealth, as a negative share."""
    wealth = np.exp(returns.cumsum())
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth.to_numpy()]))[1:]
    return float((wealth / peak - 1).min())


def probabilistic_sharpe(returns: pd.Series, benchmark: float = 0.0) -> float:
    """Probability that the true Sharpe beats ``benchmark`` (Bailey, Lopez de Prado).

    Allows for skew and fat tails. Both Sharpe ratios are per day.
    """
    n = len(returns)
    ratio = returns.mean() / returns.std()
    skew = stats.skew(returns)
    kurt = stats.kurtosis(returns, fisher=False)
    spread = np.sqrt((1 - skew * ratio + (kurt - 1) / 4 * ratio**2) / (n - 1))
    return float(stats.norm.cdf((ratio - benchmark) / spread))


def summary(result: pd.DataFrame, carry: pd.Series) -> dict[str, float]:
    """Headline figures for one backtest.

    Args:
        result: output of ``run_backtest``.
        carry: daily returns of always-long MXN, for the correlation.
    """
    net, position = result["net"], result["position"]
    active = position != 0
    return {
        "return": float(net.mean() * DAYS_PER_YEAR),
        "vol": float(net.std() * np.sqrt(DAYS_PER_YEAR)),
        "sharpe": sharpe(net),
        "sortino": sortino(net),
        "max_dd": max_drawdown(net),
        "hit": float((net[active] > 0).mean()) if active.any() else np.nan,
        "turnover": float(position.diff().abs().sum() / len(position) * DAYS_PER_YEAR),
        "in_market": float(active.mean()),
        "corr_carry": float(net.corr(carry)),
        "psr": probabilistic_sharpe(net),
    }


def deflated_sharpe(returns: pd.Series, trial_sharpes: Sequence[float]) -> float:
    """Probabilistic Sharpe against the best Sharpe expected from luck alone.

    Bailey and Lopez de Prado (2014). ``trial_sharpes`` are the daily Sharpe
    ratios of every strategy tried, this one included.
    """
    trials = np.asarray(trial_sharpes, dtype=float)
    n = len(trials)
    if n < 2:
        return probabilistic_sharpe(returns)
    euler = 0.5772156649
    expected_max = np.sqrt(trials.var(ddof=1)) * (
        (1 - euler) * stats.norm.ppf(1 - 1 / n)
        + euler * stats.norm.ppf(1 - 1 / (n * np.e))
    )
    return probabilistic_sharpe(returns, benchmark=float(expected_max))
