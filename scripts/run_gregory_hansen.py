"""Cointegration with one unknown break, on the first half only."""

from pathlib import Path

import pandas as pd

from usdmxn.data_loader import in_sample, load_settings
from usdmxn.stats_tests import error_correction, gregory_hansen, long_run_gap

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Print the statistic, the break date, both regimes and the verdict."""
    settings = load_settings(ROOT / "config/settings.yaml")
    config = settings["gregory_hansen"]
    names = settings["fair_value"]["specs"][config["spec"]]
    max_lags, trim = config["max_lags_weeks"], config["trim"]
    panel = pd.read_parquet(ROOT / "data/processed/panel_weekly.parquet")
    data = in_sample(panel, settings)[["log_spot", *names]]
    if data.isna().any().any():
        raise ValueError("Missing weeks in the sample")
    spot, x = data["log_spot"], data[names]
    print(f"{len(data)} weeks, {data.index[0].date()} to {data.index[-1].date()}")

    y_values, x_values = spot.to_numpy(), x.to_numpy()
    stat, cut, lags = gregory_hansen(y_values, x_values, max_lags, trim)
    print(f"ADF* {stat:.2f}, new regime from {data.index[cut].date()}, {lags} lags")
    for k in settings["gate"]["robustness_lags"]:
        other, when, used = gregory_hansen(y_values, x_values, k, trim)
        print(f"  max lags {k:2}: {other:.2f}, {data.index[when].date()}, {used} lags")

    parts = [
        long_run_gap(spot.iloc[s], x.iloc[s]) for s in (slice(cut), slice(cut, None))
    ]
    table = pd.DataFrame({"before": parts[0][1], "after": parts[1][1]})
    print("\nCoefficients\n" + table.round(3).to_string())
    gap = pd.concat([parts[0][0], parts[1][0]])
    print(f"gap sd {gap.std():.3f}")
    hac = settings["gate"]["hac_lags_weeks"]
    print(error_correction(spot, gap, x, max_lags, hac))

    passed = stat < config["critical_value"]
    print(f"\nCutoff {config['critical_value']}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
