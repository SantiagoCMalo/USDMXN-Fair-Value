"""Turn the raw files into clean parquet tables in data/interim/.

The tables are NOT point-in-time: CPI is dated by reference month.
"""

from pathlib import Path

import pandas as pd

from usdmxn.data_loader import load_bloomberg, load_settings
from usdmxn.web_data import (
    parse_alfred_vintages,
    parse_bis_cpi,
    parse_cboe_vix,
    parse_eia_daily,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Build every interim table from the configured workbook and latest download."""
    settings = load_settings(ROOT / "config/settings.yaml")
    # Dated snapshot folders only (YYYY-MM-DD); other folders hold single sources.
    snapshots = [p for p in (ROOT / "data/raw/web").iterdir() if p.name[:2] == "20"]
    web = max(snapshots)
    text = {p.name: p.read_text("utf-8", errors="replace") for p in web.iterdir()}

    tables = {
        "bloomberg_daily": load_bloomberg(
            ROOT / settings["source"]["workbook"],
            settings["series"],
            settings["source"]["last_complete_date"],
        ),
        "web_daily": pd.concat(
            [
                parse_eia_daily(text["eia_brent.html"]),
                parse_cboe_vix(text["cboe_vix.csv"]),
            ],
            axis=1,
            sort=True,
        ),
        "cpi_monthly": pd.concat(
            [
                parse_bis_cpi(text["bis_cpi_mx.csv"], "mx_cpi"),
                parse_bis_cpi(text["bis_cpi_us.csv"], "us_cpi"),
            ],
            axis=1,
        ),
        "us_cpi_vintages": parse_alfred_vintages(text["alfred_us_cpi.html"]).to_frame(
            index=False
        ),
    }
    folder = ROOT / "data/interim"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Web snapshot: {web.name}")
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet")
        print(f"{name}: {table.shape[0]:,} rows x {table.shape[1]} columns")


if __name__ == "__main__":
    main()
