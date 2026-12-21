"""Parse free official data that fills gaps in the Bloomberg workbook.

Sources: EIA (Brent spot), CBOE (VIX), BIS (Mexico and US CPI index levels),
ALFRED (US CPI release dates), INEGI (Mexican CPI release dates) and Banxico
(364-day Cetes auction yields). Applies no publication lags: that is the job of
``pit``.
"""

import datetime as dt
import io
import re
from collections.abc import Sequence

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


SPANISH_MONTHS = [
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
]
_MONTH_NAMES = "|".join(SPANISH_MONTHS)
_SPANISH_DATE = re.compile(rf"(\d{{1,2}}) de ({_MONTH_NAMES}) de (\d{{4}})")


def inegi_release_url(year: int, month: int) -> list[str]:
    """Possible addresses of INEGI's monthly CPI press release in a given month.

    The folder was renamed in 2025; both are tried.
    """
    base = "https://www.inegi.org.mx/contenidos/saladeprensa/boletines"
    name = f"inpc_2q{year}_{month:02d}.pdf"
    return [f"{base}/{year}/{folder}/{name}" for folder in ("inpc_2q", "inpc")]


def parse_inegi_release(
    text: str, year: int, month: int
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Reference month and publication date of an INEGI monthly CPI release.

    Args:
        text: text of the first page of the press release.
        year, month: the month in which the release is filed.

    Returns:
        Last day of the reference month (the month before) and the release date.
    """
    low = " ".join(text.split()).lower()
    found = _SPANISH_DATE.search(low)
    if found is None:
        raise ValueError(f"No release date in the {year}-{month:02d} press release")
    day, name, release_year = found.groups()
    release = pd.Timestamp(int(release_year), SPANISH_MONTHS.index(name) + 1, int(day))
    if (release.year, release.month) != (year, month):
        raise ValueError(
            f"Release filed in {year}-{month:02d} is dated {release.date()}"
        )
    reference = (pd.Period(release, "M") - 1).to_timestamp(how="end").normalize()
    if SPANISH_MONTHS[reference.month - 1] not in low:
        raise ValueError(f"Reference month not named in the {release.date()} release")
    return reference, release


BANXICO_CF107 = (
    "https://www.banxico.org.mx/SieInternet/consultarDirectorioInternetAction.do"
    "?sector=22&accion=consultarCuadro&idCuadro=CF107&locale=es&formatoXLS.x=1"
)


def banxico_cf107_url(year: int) -> str:
    """Excel export of Banxico table CF107 (government securities auctions) for a year.

    The dates are sent as milliseconds since 1970, as the site's own export does.
    """

    def millis(day: dt.date) -> int:
        start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC)
        return int(start.timestamp() * 1000)

    first, last = millis(dt.date(year, 1, 1)), millis(dt.date(year, 12, 31))
    return f"{BANXICO_CF107}&fechaInicio={first}&fechaFin={last}"


def parse_banxico_cetes_364(rows: Sequence[Sequence[object]]) -> pd.Series:
    """364-day Cetes auction yield from the rows of a CF107 export, as decimals.

    Dates are those of the table's columns. Auctions with no 364-day issue
    ("N/E") are left out.
    """
    header = next(r for r in rows if any(_is_dmy(c) for c in r[2:4]))
    start = next(i for i, r in enumerate(rows) if "Cetes a 364" in str(r[1]))
    rate = next(
        r for r in rows[start : start + 4] if "Tasa de rendimiento" in str(r[1])
    )
    values = {
        pd.to_datetime(day, format="%d/%m/%Y"): float(value) / 100
        for day, value in zip(header[2:], rate[2:], strict=False)
        if _is_dmy(day) and value not in (None, "", "N/E")
    }
    if not values:
        raise ValueError("No 364-day Cetes yields found in the CF107 export")
    return pd.Series(values, name="cetes_364").rename_axis("date").sort_index()


def _is_dmy(value: object) -> bool:
    """True for a date written as DD/MM/YYYY."""
    return (
        isinstance(value, str) and re.fullmatch(r"\d{2}/\d{2}/\d{4}", value) is not None
    )
