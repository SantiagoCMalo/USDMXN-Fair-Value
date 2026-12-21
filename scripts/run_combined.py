"""Count the combined signal and its hit rate, first half only (variant 1)."""

from pathlib import Path

import numpy as np
import pandas as pd

from usdmxn.backtest import forward_mxn_returns
from usdmxn.data_loader import in_sample, load_settings
from usdmxn.fair_value import expanding_fair_value
from usdmxn.signals import (
    daily_fair_value,
    episodes,
    expanding_z,
    technical_vote,
    z_vote,
)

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

    threshold, min_days = config["z_threshold"], config["z_min_days"]
    votes = pd.DataFrame(
        {
            "ppp": z_vote(
                expanding_z(daily["log_spot"] - np.log(daily["ppp"]), min_days),
                threshold,
            ),
            "core": z_vote(
                expanding_z(
                    daily["log_spot"] - daily_fair_value(daily, fit.coefficients),
                    min_days,
                ),
                threshold,
            ),
            "technical": technical_vote(
                daily["usdmxn"],
                config["ma_days"],
                config["rsi_days"],
                config["rsi_bounds"],
                config["macd"],
            ),
        }
    )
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


if __name__ == "__main__":
    main()
