"""Download 364-day Cetes auction yields from Banxico (table CF107).

One Excel export per year from 2014 into data/raw/banxico_cf107/ (past years
already there are kept; the current year is always refreshed), then the yields
into data/interim/cetes_364.parquet.
"""

import datetime as dt
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import openpyxl
import pandas as pd

from usdmxn.web_data import banxico_cf107_url, parse_banxico_cetes_364

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/raw/banxico_cf107"
FIRST_YEAR = 2014


def download(year: int) -> Path:
    """Save one year's export unless a finished year is already on disk."""
    path = FOLDER / f"cf107_{year}.xlsx"
    if path.exists() and year < dt.date.today().year:
        return path
    request = urllib.request.Request(
        banxico_cf107_url(year), headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    if content[:2] != b"PK":  # an error comes back as text
        raise ValueError(f"Banxico did not return a workbook for {year}")
    path.write_bytes(content)
    return path


def main() -> None:
    """Download every year, parse and save one series."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    years = range(FIRST_YEAR, dt.date.today().year + 1)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(download, years))
    parts = []
    for path in paths:
        sheet = openpyxl.load_workbook(path).active
        parts.append(parse_banxico_cetes_364(list(sheet.iter_rows(values_only=True))))
    series = pd.concat(parts).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    series.to_frame().to_parquet(ROOT / "data/interim/cetes_364.parquet")
    gaps = series.index.to_series().diff().dt.days
    print(
        f"{len(series)} auctions, {series.index[0].date()} to "
        f"{series.index[-1].date()}, up to {int(gaps.max())} days apart"
    )


if __name__ == "__main__":
    main()
