"""Parse free official data that fills gaps in the Bloomberg workbook.

Sources: EIA (Brent spot), CBOE (VIX), BIS (Mexico and US CPI index levels) and
ALFRED (US CPI release dates). Applies no publication lags: that is the job of
``pit``.
"""

import io
import re

import pandas as pd

URLS = {
    "eia_brent.html": (
        "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=RBRTE&f=D"
    ),
    "cboe_vix.csv": (
        "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    ),
    "bis_cpi_mx.csv": (
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_LONG_CPI/1.0/M.MX.628"
        "?startPeriod=2000-01&format=csv"
    ),
    "bis_cpi_us.csv": (
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_LONG_CPI/1.0/M.US.628"
        "?startPeriod=2000-01&format=csv"
    ),
    "alfred_us_cpi.html": (
        "https://alfred.stlouisfed.org/series/downloaddata?seid=CPIAUCNS"
    ),
}

_EIA_WEEK = re.compile(
    r"<td class='B6'>(?:&nbsp;)*(\d{4}) (\w{3})-\s*(\d+) to [^<]*</td>"
    r"((?:\s*<td class='B3'>[^<]*</td>){5})"
)


def parse_eia_daily(html: str) -> pd.Series:
    """Parse EIA's daily price table: one row per week, Monday to Friday."""
    values: dict[pd.Timestamp, float] = {}
    for year, month, day, cells in _EIA_WEEK.findall(html):
        monday = pd.to_datetime(f"{year} {month} {day}", format="%Y %b %d")
        if monday.weekday() != 0:
            raise ValueError(f"EIA week does not start on a Monday: {monday.date()}")
        for offset, cell in enumerate(re.findall(r"'B3'>([^<]*)<", cells)):
            text = cell.replace("&nbsp;", "").replace(",", "").strip()
            if text and text not in {"-", "--", "NA", "W"}:
                values[monday + pd.Timedelta(days=offset)] = float(text)
    if not values:
        raise ValueError("No prices found: the EIA page layout may have changed")
    return pd.Series(values, name="brent_spot").rename_axis("date").sort_index()


def parse_cboe_vix(text: str) -> pd.Series:
    """Parse CBOE's VIX history and return the daily close."""
    table = pd.read_csv(io.StringIO(text))
    index = pd.to_datetime(table["DATE"], format="%m/%d/%Y")
    close = pd.Series(table["CLOSE"].to_numpy(float), index=index, name="vix")
    return close.rename_axis("date").sort_index()


def parse_bis_cpi(text: str, name: str) -> pd.Series:
    """Parse a BIS CPI index, dated by the last day of the reference month.

    Months that were never published stay missing.
    """
    table = pd.read_csv(io.StringIO(text))
    index = pd.PeriodIndex(table["TIME_PERIOD"], freq="M").to_timestamp(how="end")
    values = table["OBS_VALUE"].to_numpy(float)
    series = pd.Series(values, index=index.normalize(), name=name)
    return series.rename_axis("reference_month").sort_index()


def parse_alfred_vintages(html: str) -> pd.DatetimeIndex:
    """Return every date on which ALFRED recorded a new version of a series."""
    dates = re.findall(r'<option value="(\d{4}-\d{2}-\d{2})"', html)
    if not dates:
        raise ValueError("No vintage dates found: the ALFRED page may have changed")
    return pd.DatetimeIndex(sorted(set(dates)), name="vintage")
