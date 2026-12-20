"""Statistical tests: ADF, KPSS, Engle-Granger, Johansen, ECM and Bai-Perron.

The cointegration result is the go/no-go gate of the project. Functions take the
data they are given: the caller is responsible for passing the first half only.
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, coint, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from usdmxn.fair_value import expanding_fair_value

LEVEL_COLUMN = {0.10: 0, 0.05: 1, 0.01: 2}


@dataclass(frozen=True)
class ErrorCorrection:
    """Estimated speed at which spot closes last week's gap.

    Attributes:
        gamma: share of the gap closed per week; negative means it closes.
        t_stat: Newey-West t-statistic.
        p_value: two-sided Newey-West p-value.
        half_life: weeks until half the gap is closed; infinite if it is not.
        lags: lagged changes included.
        n_obs: weeks used.
    """

    gamma: float
    t_stat: float
    p_value: float
    half_life: float
    lags: int
    n_obs: int


def unit_root_table(data: pd.DataFrame) -> pd.DataFrame:
    """Run ADF and KPSS on every column, in levels and in weekly changes.

    ADF tests the null of a unit root; KPSS tests the null of stationarity. Levels
    are tested around a constant and around a trend, changes around a constant.
    KPSS p-values are only tabulated between 0.01 and 0.10.
    """
    rows = []
    for name, column in data.items():
        level = column.dropna()
        for form, series, trend in (
            ("level", level, "c"),
            ("level, trend", level, "ct"),
            ("change", level.diff().dropna(), "c"),
        ):
            adf = adfuller(series, regression=trend, autolag="AIC", result_object=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)
                kpss_result = kpss(
                    series, regression=trend, nlags="auto", result_object=False
                )
            rows.append(
                {
                    "series": name,
                    "form": form,
                    "adf_stat": adf[0],
                    "adf_p": adf[1],
                    "kpss_stat": kpss_result[0],
                    "kpss_p": kpss_result[1],
                }
            )
    return pd.DataFrame(rows).set_index(["series", "form"])


def engle_granger(
    y: pd.Series, x: pd.DataFrame, max_lags: int, fixed_lag: bool = False
) -> tuple[float, float]:
    """Test the null that ``y`` and ``x`` are not cointegrated.

    Uses MacKinnon critical values for regression residuals.

    Args:
        y: dependent series, in levels.
        x: regressors, in levels; a constant is added.
        max_lags: highest lag the AIC may pick, or the lag itself if fixed.
        fixed_lag: use ``max_lags`` instead of the AIC.

    Returns:
        Test statistic and p-value.
    """
    method = None if fixed_lag else "aic"
    stat, p_value, _ = coint(y, x, trend="c", maxlag=max_lags, autolag=method)
    return float(stat), float(p_value)


def var_lags(data: pd.DataFrame, max_lags: int) -> int:
    """Lag length of a VAR in levels chosen by the AIC, at least one."""
    return max(1, int(VAR(data.to_numpy()).select_order(max_lags).aic))


def johansen(
    data: pd.DataFrame, lags: int, significance: float = 0.05
) -> tuple[int, pd.DataFrame]:
    """Johansen trace test with an unrestricted constant.

    Args:
        data: all series in levels.
        lags: lags of the VAR in levels.
        significance: 0.10, 0.05 or 0.01.

    Returns:
        The number of cointegrating relationships, and the statistics by rank.
    """
    with warnings.catch_warnings():
        # NumPy returns these real eigenvalues in a complex array.
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        result = coint_johansen(data.to_numpy(), det_order=0, k_ar_diff=lags - 1)
    if np.abs(np.imag(result.eig)).max() > 1e-8:
        raise ValueError("Johansen eigenvalues are not real")
    column = LEVEL_COLUMN[significance]
    table = pd.DataFrame(
        {
            "trace": result.trace_stat,
            "trace_critical": result.trace_stat_crit_vals[:, column],
            "max_eig": result.max_eig_stat,
            "max_eig_critical": result.max_eig_stat_crit_vals[:, column],
        }
    ).rename_axis("rank_at_most")
    accepted = np.flatnonzero((table["trace"] <= table["trace_critical"]).to_numpy())
    # Stop at the first rank that is not rejected.
    return (int(accepted[0]) if len(accepted) else len(table)), table


def long_run_gap(y: pd.Series, x: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Residual and coefficients of the static regression of ``y`` on ``x``."""
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    return fit.resid.rename("gap"), fit.params


def error_correction(
    log_spot: pd.Series,
    gap: pd.Series,
    drivers: pd.DataFrame,
    max_lags: int,
    hac_lags: int,
    fixed_lag: bool = False,
) -> ErrorCorrection:
    """Regress the weekly change in spot on last week's gap.

    Lagged changes of spot and of every driver are included. The AIC picks how
    many, comparing all lengths on the same weeks.
    """
    changes = pd.concat([log_spot.rename("log_spot"), drivers], axis=1).diff()
    columns = {"gap": gap.shift(1)}
    for lag in range(1, max_lags + 1):
        for name in changes:
            columns[f"{name}_{lag}"] = changes[name].shift(lag)
    table = pd.DataFrame(columns)
    table["target"] = changes["log_spot"]
    table = table.dropna()
    width = changes.shape[1]

    def design(lags: int) -> pd.DataFrame:
        return sm.add_constant(table.iloc[:, : 1 + lags * width])

    if fixed_lag:
        chosen = max_lags
    else:
        scores = [
            sm.OLS(table["target"], design(k)).fit().aic for k in range(max_lags + 1)
        ]
        chosen = int(np.argmin(scores))
    fit = sm.OLS(table["target"], design(chosen)).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags, "use_correction": True}
    )
    gamma = float(fit.params["gap"])
    half_life = np.log(0.5) / np.log1p(gamma) if -1 < gamma < 0 else np.inf
    return ErrorCorrection(
        gamma,
        float(fit.tvalues["gap"]),
        float(fit.pvalues["gap"]),
        float(half_life),
        chosen,
        len(table),
    )


def _segment_ssr(y: np.ndarray, x: np.ndarray, minimum: int) -> np.ndarray:
    """Sum of squared residuals of OLS on every segment ``[i, j)``."""
    n, k = x.shape
    zero = np.zeros((1, k, k))
    xx = np.concatenate([zero, np.cumsum(x[:, :, None] * x[:, None, :], axis=0)])
    xy = np.concatenate([zero[:, :, 0], np.cumsum(x * y[:, None], axis=0)])
    yy = np.concatenate([[0.0], np.cumsum(y**2)])
    ssr = np.full((n + 1, n + 1), np.inf)
    for i in range(n - minimum + 1):
        ends = np.arange(i + minimum, n + 1)
        cross = xy[ends] - xy[i]
        beta = np.linalg.solve(xx[ends] - xx[i], cross[:, :, None])[:, :, 0]
        ssr[i, ends] = yy[ends] - yy[i] - (beta * cross).sum(axis=1)
    return ssr


def bai_perron(
    y: pd.Series, x: pd.DataFrame, max_breaks: int, trim: float
) -> tuple[int, dict[int, Sequence[pd.Timestamp]], pd.Series]:
    """Find the dates at which all coefficients of a regression change.

    Global minimum of the squared residuals by dynamic programming (Bai and
    Perron, 2003). The BIC picks the number of breaks. It tends to pick too many
    when residuals are persistent, so read the count as an upper bound.

    Args:
        y: dependent series.
        x: regressors; a constant is added.
        max_breaks: largest number of breaks considered.
        trim: shortest segment, as a share of the sample.

    Returns:
        Chosen number of breaks, first date of each new regime for every number
        of breaks, and the BIC by number of breaks.
    """
    n, k = len(y), x.shape[1] + 1
    minimum = max(int(np.ceil(trim * n)), k + 1)
    # Same fit, better conditioned.
    scaled = ((x - x.mean()) / x.std()).to_numpy()
    ssr = _segment_ssr(
        (y - y.mean()).to_numpy(), np.column_stack([np.ones(n), scaled]), minimum
    )
    best, back = [ssr[0]], []
    for _ in range(min(max_breaks, n // minimum - 1)):
        total = best[-1][:, None] + ssr
        back.append(total.argmin(axis=0))
        best.append(total.min(axis=0))
    dates: dict[int, Sequence[pd.Timestamp]] = {0: []}
    bic = {0: n * np.log(best[0][n] / n) + k * np.log(n)}
    for m in range(1, len(best)):
        end, found = n, []
        for step in range(m - 1, -1, -1):
            end = int(back[step][end])
            found.append(y.index[end])
        dates[m] = found[::-1]
        bic[m] = n * np.log(best[m][n] / n) + ((m + 1) * k + m) * np.log(n)
    scores = pd.Series(bic, name="bic")
    return int(scores.idxmin()), dates, scores


def _adf_aic(resid: np.ndarray, max_lags: int) -> tuple[float, int]:
    """ADF t-statistic of residuals, no constant, lags chosen by the AIC.

    All lag lengths are compared, and the statistic computed, on the same weeks.
    """
    change = np.diff(resid)
    target = change[max_lags:]
    columns = [resid[max_lags:-1]]
    columns += [change[max_lags - k : len(change) - k] for k in range(1, max_lags + 1)]
    design = np.column_stack(columns)
    xx, xy, yy = design.T @ design, design.T @ target, target @ target
    n, best = len(target), (np.inf, np.nan, 0)
    for lags in range(max_lags + 1):
        size = lags + 1
        inverse = np.linalg.inv(xx[:size, :size])
        beta = inverse @ xy[:size]
        ssr = yy - beta @ xy[:size]
        aic = n * np.log(ssr / n) + 2 * size
        if aic < best[0]:
            t_stat = beta[0] / np.sqrt(inverse[0, 0] * ssr / (n - size))
            best = (aic, t_stat, lags)
    return float(best[1]), best[2]


def gregory_hansen(
    y: np.ndarray, x: np.ndarray, max_lags: int, trim: float
) -> tuple[float, int, int]:
    """Test for cointegration that allows one change in every coefficient.

    Gregory and Hansen (1996), regime shift model (C/S), ADF* statistic: the
    lowest residual ADF statistic over all break dates. The null is no
    cointegration. Ordinary ADF or Engle-Granger critical values do not apply.

    Args:
        y: dependent series, in levels.
        x: regressors, in levels, one per column; a constant is added.
        max_lags: highest lag the AIC may pick.
        trim: share of the sample excluded as a break date at each end.

    Returns:
        ADF*, position of the first week of the second regime, and lags used.
    """
    n = len(y)
    scaled = (x - x.mean(axis=0)) / x.std(axis=0)
    design = np.column_stack([np.ones(n), scaled])
    centered = y - y.mean()
    first = int(np.ceil(trim * n))
    best = (np.inf, 0, 0)
    for cut in range(first, n - first + 1):
        resid = np.empty(n)
        for part in (slice(None, cut), slice(cut, None)):
            z, target = design[part], centered[part]
            resid[part] = target - z @ np.linalg.solve(z.T @ z, z.T @ target)
        stat, lags = _adf_aic(resid, max_lags)
        if stat < best[0]:
            best = (stat, cut, lags)
    return best


def simulate_gregory_hansen(
    gamma: float,
    weeks: int,
    max_lags: int,
    trim: float,
    with_break: bool,
    seed: int,
) -> float:
    """ADF* on one simulated sample with four random walks as regressors.

    The gap closes by ``-gamma`` per week. With a break, every coefficient changes
    at a random date. Zero gamma means no cointegration, which gives critical values.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(weeks, 4)).cumsum(axis=0)
    noise = rng.normal(size=weeks)
    gap = np.zeros(weeks)
    for t in range(1, weeks):
        gap[t] = (1 + gamma) * gap[t - 1] + noise[t]
    cut = int(rng.uniform(trim, 1 - trim) * weeks)
    y = x.sum(axis=1) + gap
    if with_break:
        y[cut:] += 2.0 + 0.5 * x[cut:].sum(axis=1)
    return gregory_hansen(y, x, max_lags, trim)[0]


def detection_rates(
    gamma: float, weeks: int, runs: int, seed: int = 0
) -> tuple[float, float]:
    """Share of simulated samples where each cointegration test finds a link.

    Four random walks and a gap that closes by ``-gamma`` per week, tested at 5%
    with the true lag length. Zero gamma gives the false alarm rate.

    Returns:
        Rates for Engle-Granger and Johansen.
    """
    rng = np.random.default_rng(seed)
    hits = np.zeros(2)
    for _ in range(runs):
        x = rng.normal(size=(weeks, 4)).cumsum(axis=0)
        noise = rng.normal(size=weeks)
        gap = np.zeros(weeks)
        for t in range(1, weeks):
            gap[t] = (1 + gamma) * gap[t - 1] + noise[t]
        data = pd.DataFrame(x).assign(y=x.sum(axis=1) + gap)
        p_value = engle_granger(data["y"], data[[0, 1, 2, 3]], 1, fixed_lag=True)[1]
        hits += [p_value < 0.05, johansen(data, 2)[0] > 0]
    return float(hits[0] / runs), float(hits[1] / runs)


def predictive_regression(
    returns: pd.Series, gap: pd.Series, carry: pd.Series, hac_lags: int
) -> pd.DataFrame:
    """Regress later MXN returns on the gap and on carry known at the signal.

    Returns:
        Coefficient and Newey-West t-statistic by regressor. Overlapping returns
        and a gap that contains spot make ordinary cutoffs for t too lenient.
    """
    table = pd.DataFrame({"returns": returns, "gap": gap, "carry": carry}).dropna()
    fit = sm.OLS(table["returns"], sm.add_constant(table[["gap", "carry"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags, "use_correction": True}
    )
    return pd.DataFrame({"coef": fit.params, "t_stat": fit.tvalues})


def simulate_prediction(
    data: pd.DataFrame,
    names: Sequence[str],
    gamma: float,
    horizon: int,
    hac_lags: int,
    min_train: int,
    seed: int,
) -> float:
    """t-statistic of the gap on one simulated history, with the full procedure.

    Whole weeks of changes in spot and drivers are drawn at random, so their
    links within a week survive but nothing predicts spot. The expanding fair
    value is estimated again on each history.

    Args:
        data: weekly ``log_spot`` and drivers, including ``rate_diff_12m``.
        names: drivers in the fair value equation.
        gamma: weekly share of the true gap closed, as a negative number. Zero
            means spot cannot be predicted, which gives critical values.
        horizon: weeks over which returns are measured.
        hac_lags: Newey-West lags.
        min_train: weeks before the first fair value.
        seed: random seed.
    """
    rng = np.random.default_rng(seed)
    names = list(names)
    changes = data[["log_spot", *names]].diff().dropna()
    changes["log_spot"] -= changes["log_spot"].mean()
    draws = changes.to_numpy()[rng.integers(len(changes), size=len(changes))]
    levels = data[["log_spot", *names]].iloc[0].to_numpy() + np.vstack(
        [np.zeros(draws.shape[1]), np.cumsum(draws, axis=0)]
    )
    if gamma:
        _, params = long_run_gap(data["log_spot"], data[names])
        target = params["const"] + levels[:, 1:] @ params[names].to_numpy()
        for t in range(1, len(levels)):
            previous = levels[t - 1, 0]
            pull = gamma * (previous - target[t - 1])
            levels[t, 0] = previous + draws[t - 1, 0] + pull
    panel = pd.DataFrame(levels, index=data.index, columns=["log_spot", *names])
    gap = panel["log_spot"] - expanding_fair_value(panel, names, min_train).log_fair
    carry = panel["rate_diff_12m"] * horizon / 52
    returns = carry + panel["log_spot"] - panel["log_spot"].shift(-horizon)
    result = predictive_regression(returns, gap, carry, hac_lags)
    return float(result.loc["gap", "t_stat"])
