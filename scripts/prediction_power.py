"""Cutoff and power of the return prediction test, before running it.

Uses simulated returns only. Changes in spot and drivers are drawn at random from
the first half, so the real order of events, and any predictability, is lost.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from usdmxn.data_loader import in_sample, load_settings
from usdmxn.stats_tests import simulate_prediction

ROOT = Path(__file__).resolve().parents[1]
NULL_RUNS, POWER_RUNS = 3000, 500
WEEKS_PER_HORIZON = {1: 4, 2: 9, 3: 13}


def main() -> None:
    """Print the distribution of t without predictability, then detection rates."""
    settings = load_settings(ROOT / "config/settings.yaml")
    config = settings["prediction"]
    names = settings["fair_value"]["specs"][config["spec"]]
    panel = pd.read_parquet(ROOT / "data/processed/panel_weekly.parquet")
    data = in_sample(panel, settings)[["log_spot", *names]]
    min_train = settings["fair_value"]["min_train_weeks"]
    with ProcessPoolExecutor() as pool:

        def run(gamma: float, months: int, seeds: range) -> np.ndarray:
            one = partial(
                simulate_prediction,
                data,
                names,
                gamma,
                WEEKS_PER_HORIZON[months],
                config["hac_lags_weeks"][months],
                min_train,
            )
            return np.array(list(pool.map(one, seeds, chunksize=20)))

        main_horizon = config["main_horizon_months"]
        for months in config["horizons_months"]:
            runs = NULL_RUNS if months == main_horizon else NULL_RUNS // 3
            null = run(0.0, months, range(runs))
            cutoff = np.quantile(null, 0.975)
            print(
                f"{months}M, nothing predictable: mean t {null.mean():.2f}, "
                f"95th {np.quantile(null, 0.95):.2f}, 97.5th {cutoff:.2f}, "
                f"above 1.96 in {(null > 1.96).mean():.1%}"
            )
        # cutoff is now the one for the main horizon, which comes last
        for gamma in (-0.032, -0.056, -0.10):
            found = run(gamma, main_horizon, range(10_000, 10_000 + POWER_RUNS))
            print(f"gamma {gamma:+.3f}: detected in {(found > cutoff).mean():.0%}")


if __name__ == "__main__":
    main()
