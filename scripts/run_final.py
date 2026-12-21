"""The single final run on the second half. Every setting was fixed beforehand.

Models are estimated on all data up to each date, as they would have been in
real time. Only signals, trades and P&L from the second half are evaluated.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from usdmxn.backtest import (
    daily_mxn_returns,
    forward_carry,
    forward_mxn_returns,
    run_backtest,
    volatility_scale,
)
from usdmxn.data_loader import load_settings
from usdmxn.fair_value import expanding_fair_value
from usdmxn.metrics import deflated_sharpe, sharpe, summary
from usdmxn.signals import combined_votes, episode_starts, held_signal
from usdmxn.stats_tests import predictive_regression

ROOT = Path(__file__).resolve().parents[1]
PERIODS = {"2015-2019": ("2015", "2019"), "2020-2026": ("2020", "2026")}
WEEKS_PER_HORIZON = {1: 4, 2: 9, 3: 13}


def prediction(
    daily: pd.DataFrame, gap: pd.Series, settings: dict, start: pd.Timestamp
) -> None:
    """Core return prediction on second-half signals."""
    config = settings["prediction"]
    print("== Core return prediction (rule: 3M t above 3.95)")
    for months in config["horizons_months"]:
        signals = pd.DatetimeIndex(gap.index[gap.index >= start])
        trades = forward_mxn_returns(daily, signals, months)
        carry = forward_carry(daily, months).reindex(trades.index)
        result = predictive_regression(
            trades["total_return"],
            gap.reindex(trades.index),
            carry,
            config["hac_lags_weeks"][months],
        )
        b, t = result.loc["gap", "coef"], result.loc["gap", "t_stat"]
        cutoff = config["critical_t"][months]
        verdict = "PASS" if b > 0 and t > cutoff else "fail"
        print(
            f"  {months}M: {len(trades)} signals, gap {b:+.3f} (t {t:.2f}, cutoff "
            f"{cutoff}) {verdict}; carry {result.loc['carry', 'coef']:+.2f} "
            f"(t {result.loc['carry', 't_stat']:.2f})"
        )


def main() -> None:
    """Print the prediction test, both backtests, the rule and hit rates."""
    settings = load_settings(ROOT / "config/settings.yaml")
    sample, config, test = (
        settings["sample"],
        settings["combined"],
        settings["backtest"],
    )
    start, end = pd.Timestamp(sample["oos_start"]), pd.Timestamp(sample["oos_end"])
    names = settings["fair_value"]["specs"][config["spec"]]
    folder = ROOT / "data/processed"
    weekly = pd.read_parquet(folder / "panel_weekly.parquet").loc[:end]
    daily = pd.read_parquet(folder / "panel_daily.parquet").loc[:end]
    daily = daily.dropna(subset=["usdmxn"])
    fit = expanding_fair_value(weekly, names, settings["fair_value"]["min_train_weeks"])
    gap = (weekly["log_spot"] - fit.log_fair).dropna()
    print(f"Second half {start.date()} to {end.date()}")
    prediction(daily, gap, settings, start)

    votes = combined_votes(daily, fit.coefficients, config)
    score = votes.sum(axis=1, skipna=False)
    returns = daily_mxn_returns(daily)
    scale = volatility_scale(
        returns,
        settings["signal"]["vol_target_annual"],
        test["vol_window_days"],
        test["max_leverage"],
    )
    momentum = np.sign(returns.rolling(test["momentum_benchmark_weeks"] * 5).sum())
    signals = {
        "variant 1": score / 3 * scale,
        "variant 2": held_signal(score / 3, settings["variant_2"]["hold_days"]) * scale,
        "long MXN": pd.Series(1.0, index=daily.index),
        "long MXN, vol target": scale,
        "momentum 12w": momentum * scale,
    }
    results = {}
    for multiple in test["cost_multiples"]:
        bps = test["base_cost_bps"] * multiple
        rows = {}
        for name, signal in signals.items():
            result = run_backtest(
                signal.fillna(0.0),
                returns,
                bps,
                test["roll_days"],
                test["execution_lag_days"],
            ).loc[start:]
            results[(name, bps)] = result
            rows[name] = summary(result, returns.loc[result.index])
        print(f"\n== Backtest, costs {bps} bp, {len(result)} days")
        print(
            pd.DataFrame(rows)
            .T.drop(columns="psr")
            .to_string(
                float_format=lambda x: f"{x:.2f}",
                formatters={
                    c: "{:.1%}".format
                    for c in ("return", "vol", "max_dd", "hit", "in_market")
                },
            )
        )

    mid, top = test["base_cost_bps"] * 2, test["base_cost_bps"] * 3
    print(f"\n== Sharpe by period at {mid} bp")
    rows = {
        name: {
            k: sharpe(results[(name, mid)]["net"].loc[a:b])
            for k, (a, b) in PERIODS.items()
        }
        for name in signals
    }
    print(pd.DataFrame(rows).T.round(2).to_string())

    print(
        "\n== Success rule (Sharpe at 6 bp above vol-targeted carry, at 9 bp above 0)"
    )
    carry_mid = sharpe(results[("long MXN, vol target", mid)]["net"])
    variants = ["variant 1", "variant 2"]
    trials = [sharpe(results[(v, mid)]["net"]) / np.sqrt(252) for v in variants]
    for name in variants:
        s_mid = sharpe(results[(name, mid)]["net"])
        s_top = sharpe(results[(name, top)]["net"])
        ok = s_mid > carry_mid and s_top > 0
        dsr = deflated_sharpe(results[(name, mid)]["net"], trials)
        print(
            f"  {name}: {s_mid:.2f} vs {carry_mid:.2f}, at {top} bp {s_top:.2f} -> "
            f"{'SUCCESS' if ok else 'FAIL'}; deflated Sharpe (N=2) {dsr:.2f}"
        )

    print("\n== Episode hit rate, 3 months (secondary, information only)")
    trades = forward_mxn_returns(daily, pd.DatetimeIndex(score.loc[start:].index), 3)
    paid = (trades["total_return"] > 0).mean()
    print(f"  holding MXN paid off on {paid:.0%} of days; lost on {1 - paid:.0%}")
    groups = {
        "buy": (score > 0, 1, paid),
        "sell": (score < 0, -1, 1 - paid),
        "strong buy": (score == 3, 1, paid),
        "strong sell": (score == -3, -1, 1 - paid),
    }
    for label, (active, sign, chance) in groups.items():
        firsts = episode_starts(active.loc[start:], config["episode_gap_days"])
        outcome = sign * trades["total_return"].reindex(firsts).dropna()
        hit = (outcome > 0).mean() if len(outcome) else np.nan
        print(
            f"  {label:11} {len(outcome):3} episodes, hit {hit:.0%} vs chance "
            f"{chance:.0%}, average {outcome.mean() * 100:+.2f}%"
        )


if __name__ == "__main__":
    main()
