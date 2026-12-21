"""Count the combined signal and its hit rate, first half only (variant 1)."""

from pathlib import Path

import numpy as np
import pandas as pd

from usdmxn.backtest import daily_mxn_returns, forward_mxn_returns
from usdmxn.data_loader import in_sample, load_settings
from usdmxn.fair_value import expanding_fair_value
from usdmxn.signals import combined_votes, episodes

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Print counts, then hit rates and average returns by vote and score."""
    settings = load_settings(ROOT / "config/settings.yaml")
    config = settings["combined"]
    names = settings["fair_value"]["specs"][config["spec"]]
    folder = ROOT / "data/processed"
    weekly = in_sample(pd.read_parquet(folder / "panel_weekly.parquet"), settings)
    daily = in_sample(pd.read_parquet(folder / "panel_daily.parquet"), settings)
    daily = daily.dropna(subset=["usdmxn"])
    fit = expanding_fair_value(weekly, names, settings["fair_value"]["min_train_weeks"])

    votes = combined_votes(daily, fit.coefficients, config)
    for name, vote in votes.items():
        print(f"{name:9} votes from {vote.first_valid_index().date()}")
    votes = votes.dropna()
    votes["score"] = votes.sum(axis=1)
    print(f"all three from {votes.index[0].date()}: {len(votes)} days")

    gap_days = config["episode_gap_days"]
    print("\nDays and episodes (+ buy MXN, - sell MXN)")
    groups = {
        f"{n} {s:+d}": votes[n] == s
        for n in ("ppp", "core", "technical")
        for s in (1, -1)
    }
    groups |= {f"score {s:+d}": votes["score"] == s for s in (3, 2, 1, -1, -2, -3)}
    for label, active in groups.items():
        print(
            f"  {label:13} {active.sum():5} days {episodes(active, gap_days):4} episodes"
        )

    for months in config["horizons_months"]:
        trades = forward_mxn_returns(daily, pd.DatetimeIndex(votes.index), months)
        ret = trades["total_return"]
        print(
            f"\n{months}M: {len(ret)} days with a complete trade, MXN paid off on "
            f"{(ret > 0).mean():.0%}, average {ret.mean() * 100:+.2f}%"
        )
        print("  signal         days  hit rate  average in signal direction")
        for label, active in groups.items():
            name, value = label.split()
            direction = int(value)
            if name != "score":
                direction = int(np.sign(direction))
            chosen = ret[active.reindex(ret.index, fill_value=False)]
            if chosen.empty:
                print(f"  {label:13} {0:5}")
                continue
            sign = np.sign(direction)
            hit = (sign * chosen > 0).mean()
            print(
                f"  {label:13} {len(chosen):5}  {hit:7.0%}  "
                f"{sign * chosen.mean() * 100:+.2f}%"
            )
        print(
            f"  last signal used {trades.index[-1].date()}, last exit {trades['exit'].max().date()}"
        )

    # Why hit rates and backtest differ: return while each signal is on (traded
    # the next day) against the 3-month return after the same days.
    daily_ret = daily_mxn_returns(daily).shift(-2).reindex(votes.index)
    after = forward_mxn_returns(daily, pd.DatetimeIndex(votes.index), 3)
    after = after["total_return"].reindex(votes.index)
    print("\nWhile on (annualised) vs 3 months after, in the signal's direction")
    for label, active in groups.items():
        sign = np.sign(int(label.split()[1]))
        on = sign * daily_ret[active].mean() * 252 * 100
        later = sign * after[active].mean() * 100
        print(f"  {label:13} {on:+7.1f}%/yr  {later:+6.2f}%")


if __name__ == "__main__":
    main()
