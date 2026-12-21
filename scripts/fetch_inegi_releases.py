"""Find the publication date of every Mexican CPI figure from INEGI's releases.

Downloads INEGI's monthly CPI press releases from December 2013 on into
data/raw/web/inegi_inpc/ (files already there are kept), reads the date on each
first page and writes config/mx_cpi_release_dates.csv. Older releases are not
online as PDFs.
"""

import datetime as dt
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pypdf

from usdmxn.web_data import inegi_release_url, parse_inegi_release

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/raw/web/inegi_inpc"
FIRST = (2014, 1)


def download(month: tuple[int, int]) -> Path | None:
    """Save one release unless it is already on disk; None if not online."""
    year, number = month
    path = FOLDER / f"{year}_{number:02d}.pdf"
    if path.exists():
        return path
    for url in inegi_release_url(year, number):
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                content = response.read()
        except OSError:
            continue
        if content[:4] == b"%PDF":  # missing files come back as a web page
            path.write_bytes(content)
            return path
    return None


def main() -> None:
    """Download, parse and save the release dates."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    months = [
        (y, m)
        for y in range(FIRST[0], today.year + 1)
        for m in range(1, 13)
        if (y, m) <= (today.year, today.month)
    ]
    with ThreadPoolExecutor(6) as pool:
        paths = list(pool.map(download, months))
    rows = []
    for (year, month), path in zip(months, paths, strict=True):
        if path is None:
            print(f"  not online: {year}-{month:02d}")
            continue
        text = pypdf.PdfReader(path).pages[0].extract_text() or ""
        reference, release = parse_inegi_release(text, year, month)
        rows.append({"reference_month": reference.date(), "release": release.date()})
    table = pd.DataFrame(rows).sort_values("reference_month")
    table.to_csv(ROOT / "config/mx_cpi_release_dates.csv", index=False)
    days = pd.to_datetime(table["release"]).dt.day
    print(
        f"{len(table)} releases, {table['reference_month'].iloc[0]} to "
        f"{table['reference_month'].iloc[-1]}, day of month {days.min()}-{days.max()}"
    )


if __name__ == "__main__":
    main()
