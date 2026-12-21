"""Backtest variant 1 and the benchmarks on the first half only."""

from pathlib import Path

import numpy as np
import pandas as pd

from usdmxn.backtest import daily_mxn_returns, run_backtest, volatility_scale
from usdmxn.data_loader import in_sample, load_settings
from usdmxn.fair_value import expanding_fair_value
from usdmxn.metrics import sharpe, summary
from usdmxn.signals import combined_votes

ROOT = Path(__file__).resolve().parents[1]
PERIODS = {"2008-2009": ("2008", "2009"), "2010-2015": ("2010", "2015")}


def main() -> None:
    """Print metrics by strategy and cost, subperiods and the success rule."""
    settings = load_settings(ROOT / "config/settings.yaml")
    config, test = settings["combined"], settings["backtest"]
    names = settings["fair_value"]["specs"][config["spec"]]
    folder = ROOT / "data/processed"
    weekly = in_sample(pd.read_parquet(folder / "panel_weekly.parquet"), settings)
    daily = in_sample(pd.read_parquet(folder / "panel_daily.parquet"), settings)
    daily = daily.dropna(subset=["usdmxn"])
    fit = expanding_fair_value(weekly, names, settings["fair_value"]["min_train_weeks"])
    votes = combined_votes(daily, fit.coefficients, config)

    returns = daily_mxn_returns(daily)
    scale = volatility_scale(
        returns,
        settings["signal"]["vol_target_annual"],
        test["vol_window_days"],
        test["max_leverage"],
    )
    momentum_days = test["momentum_benchmark_weeks"] * 5
    momentum = np.sign(returns.rolling(momentum_days).sum())
    signals = {
        "variant 1": votes.sum(axis=1, skipna=False) / 3 * scale,
        "long MXN": pd.Series(1.0, index=daily.index),
        "long MXN, vol target": scale,
        "momentum 12w": momentum * scale,
        "PPP vote only": votes["ppp"] * scale,
        "core vote only": votes["core"] * scale,
        "technical vote only": votes["technical"] * scale,
    }
    start = signals["variant 1"].first_valid_index()
    signals = {k: v.loc[start:].fillna(0.0) for k, v in signals.items()}
    returns = returns.loc[start:]
    print(
        f"decisions {start.date()} to {returns.index[-1].date()}, {len(returns)} days"
    )

    results = {}
    for multiple in test["cost_multiples"]:
        bps = test["base_cost_bps"] * multiple
        rows = {}
        for name, signal in signals.items():
            result = run_backtest(
                signal, returns, bps, test["roll_days"], test["execution_lag_days"]
            ).iloc[test["execution_lag_days"] + 1 :]
            results[(name, bps)] = result
            rows[name] = summary(result, returns.loc[result.index])
        table = pd.DataFrame(rows).T
        print(f"\nCosts {bps} bp")
        print(
            table.to_string(
                float_format=lambda x: f"{x:.2f}",
                formatters={
                    c: "{:.1%}".format
                    for c in ("return", "vol", "max_dd", "hit", "in_market")
                },
            )
        )

    base = test["base_cost_bps"] * 2
    print(f"\nSharpe by period at {base} bp")
    rows = {
        name: {
            label: sharpe(results[(name, base)]["net"].loc[a:b])
            for label, (a, b) in PERIODS.items()
        }
        for name in signals
    }
    print(pd.DataFrame(rows).T.round(2).to_string())

    top = test["base_cost_bps"] * 3
    mid_v1 = sharpe(results[("variant 1", base)]["net"])
    mid_carry = sharpe(results[("long MXN, vol target", base)]["net"])
    top_v1 = sharpe(results[("variant 1", top)]["net"])
    print(
        f"\nRule (decides only the second half): Sharpe at {base} bp "
        f"{mid_v1:.2f} vs vol-targeted carry {mid_carry:.2f}; at {top} bp {top_v1:.2f}"
    )
    met = mid_v1 > mid_carry and top_v1 > 0
    print("First half would", "MEET" if met else "NOT MEET", "the rule")


if __name__ == "__main__":
    main()
