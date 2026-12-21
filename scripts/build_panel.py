"""Build the point-in-time daily and weekly tables in data/processed/."""

from pathlib import Path

import pandas as pd

from usdmxn.data_loader import load_settings
from usdmxn.fair_value import add_drivers, relative_ppp
from usdmxn.pit import build_daily_panel, to_weekly

ROOT = Path(__file__).resolve().parents[1]


def mx_cpi_release_dates(path: Path) -> pd.Series:
    """INEGI release date by reference month-end, from the saved table."""
    table = pd.read_csv(path, parse_dates=["reference_month", "release"])
    return table.set_index("reference_month")["release"]


def main() -> None:
    """Apply the publication lags and print what is missing."""
    settings = load_settings(ROOT / "config/settings.yaml")
    interim = ROOT / "data/interim"
    daily = build_daily_panel(
        pd.read_parquet(interim / "bloomberg_daily.parquet"),
        pd.read_parquet(interim / "web_daily.parquet").join(
            pd.read_parquet(interim / "cetes_364.parquet"), how="outer"
        ),
        pd.read_parquet(interim / "cpi_monthly.parquet"),
        pd.DatetimeIndex(pd.read_parquet(interim / "us_cpi_vintages.parquet").vintage),
        settings,
        mx_cpi_release_dates(ROOT / "config/mx_cpi_release_dates.csv"),
    )
    daily = add_drivers(daily)
    base = settings["fair_value"]["ppp_base"]
    daily["ppp"] = relative_ppp(
        daily["log_cpi_ratio"], daily["usdmxn"], base["start"], base["end"]
    )
    daily = daily.loc[pd.Timestamp(settings["sample"]["start"]) :]
    weekly = to_weekly(daily)
    folder = ROOT / "data/processed"
    folder.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(folder / "panel_daily.parquet")
    weekly.to_parquet(folder / "panel_weekly.parquet")
    print(f"daily {daily.shape}, weekly {weekly.shape}")
    print(f"weekly range {weekly.index[0].date()} to {weekly.index[-1].date()}")
    first = weekly.apply(pd.Series.first_valid_index)
    for name, start in first.items():
        gaps = int(weekly.loc[start:, name].isna().sum())
        print(f"  {name:13} from {start.date()}  missing weeks after start: {gaps}")


if __name__ == "__main__":
    main()
