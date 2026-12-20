"""Estimate every fair value model in the settings, on the first half.

The locked second half is cut from the data before anything is estimated or printed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from usdmxn.data_loader import in_sample, load_settings
from usdmxn.fair_value import expanding_fair_value

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Save the fair values and print coefficient stability."""
    settings = load_settings(ROOT / "config/settings.yaml")
    config = settings["fair_value"]
    folder = ROOT / "data/processed"
    panel = pd.read_parquet(folder / "panel_weekly.parquet")
    panel = in_sample(panel, settings)

    fair = pd.DataFrame({"usdmxn": panel["usdmxn"], "ppp": panel["ppp"]})
    for name, regressors in config["specs"].items():
        result = expanding_fair_value(panel, regressors, config["min_train_weeks"])
        if result.coefficients.empty:
            print(f"\n{name}: too little history in the first half, skipped")
            (folder / f"coefficients_{name}.parquet").unlink(missing_ok=True)
            continue
        fair[name] = np.exp(result.log_fair)
        result.coefficients.to_parquet(folder / f"coefficients_{name}.parquet")
        gap = (panel["log_spot"] - result.log_fair).dropna()
        print(f"\n{name}: {len(gap)} weeks from {gap.index[0].date()}")
        print(f"  gap to spot: mean {gap.mean():+.3f}  sd {gap.std():.3f} (log)")
        c = result.coefficients.drop(columns="const")
        table = pd.DataFrame(
            {"min": c.min(), "max": c.max(), "last": c.iloc[-1]}
        ).assign(sign_flips=(np.sign(c).diff().abs() > 0).sum())
        print(table.to_string(float_format=lambda x: f"{x:.4g}"))
    fair.to_parquet(folder / "fair_value_weekly.parquet")


if __name__ == "__main__":
    main()
