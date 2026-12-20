"""Go/no-go gate: is spot tied to its fundamentals in the first half?

The locked second half is cut from the data before anything is calculated.
"""

from pathlib import Path

import pandas as pd

from usdmxn.data_loader import in_sample, load_settings
from usdmxn.fair_value import expanding_fair_value
from usdmxn.stats_tests import (
    bai_perron,
    engle_granger,
    error_correction,
    johansen,
    long_run_gap,
    unit_root_table,
    var_lags,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Print every test and the verdict."""
    settings = load_settings(ROOT / "config/settings.yaml")
    gate, config = settings["gate"], settings["fair_value"]
    names = config["specs"][gate["spec"]]
    alpha, max_lags, hac = (
        gate["significance"],
        gate["max_lags_weeks"],
        gate["hac_lags_weeks"],
    )
    panel = pd.read_parquet(ROOT / "data/processed/panel_weekly.parquet")
    panel = in_sample(panel, settings)
    data = panel[["log_spot", *names]]
    if data.isna().any().any():
        raise ValueError("Missing weeks in the gate sample")
    spot, x = data["log_spot"], data[names]
    start, end = data.index[0].date(), data.index[-1].date()
    print(f"{gate['spec']}: {len(data)} weeks, {start} to {end}")

    print("\nUnit roots (ADF null: unit root; KPSS null: stationary)")
    print(unit_root_table(data).round(3).to_string())

    gap, coefficients = long_run_gap(spot, x)
    print("\nLong-run regression\n" + coefficients.round(3).to_string())
    print(f"gap sd {gap.std():.3f}")

    eg_stat, eg_p = engle_granger(spot, x, max_lags)
    print(f"\nEngle-Granger: stat {eg_stat:.2f}, p {eg_p:.3f}")

    lags = var_lags(data, max_lags)
    rank, table = johansen(data, lags, alpha)
    print(f"\nJohansen: rank {rank}, {lags} VAR lags\n{table.round(1).to_string()}")

    ecm = error_correction(spot, gap, x, max_lags, hac)
    print(f"\nError correction: {ecm}")

    print("\nFixed lags")
    for k in gate["robustness_lags"]:
        stat, p = engle_granger(spot, x, k, fixed_lag=True)
        r, _ = johansen(data, k, alpha)
        e = error_correction(spot, gap, x, k, hac, fixed_lag=True)
        print(
            f"  {k:2}: EG {stat:.2f} (p {p:.3f})  Johansen rank {r}  "
            f"ECM {e.gamma:.4f} (t {e.t_stat:.2f}), half-life {e.half_life:.1f}"
        )

    fair = expanding_fair_value(panel, names, config["min_train_weeks"])
    live = (spot - fair.log_fair).dropna()
    print(f"\nError correction on the expanding gap, from {live.index[0].date()}")
    print(f"  {error_correction(spot, live, x, max_lags, hac)}")

    breaks = gate["breaks"]
    count, dates, bic = bai_perron(spot, x, breaks["max_breaks"], breaks["trim"])
    print(f"\nBai-Perron: BIC picks {count}")
    for m, found in dates.items():
        print(f"  {m}: BIC {bic[m]:.0f}  {[str(d.date()) for d in found]}")

    passed = {
        "Engle-Granger": eg_p < alpha,
        "Johansen": rank >= 1,
        "Error correction": ecm.gamma < 0 and ecm.p_value < alpha,
    }
    print(
        "\n" + "\n".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in passed.items())
    )
    print("VERDICT:", "GO" if all(passed.values()) else "NO-GO")


if __name__ == "__main__":
    main()
