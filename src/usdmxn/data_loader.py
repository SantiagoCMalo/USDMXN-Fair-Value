"""Read raw Bloomberg exports and standardize names, dates and units.

Finds columns by ticker, turns Bloomberg error strings into missing values and
converts rates from whole numbers to decimals. Applies no publication lags: that
is the job of ``pit``.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import yaml

TICKER_ROW = 3  # zero-based positions in the workbook's header block
FIELD_ROW = 5
FIRST_DATA_ROW = 6
RAW_FIELD = "PX_LAST"

UNIT_SCALE = {"level": 1.0, "percent": 1 / 100, "fwd_points": 1 / 10_000}


def load_settings(path: Path) -> dict[str, Any]:
    """Read the project settings file."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def in_sample(panel: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Return the first half of the sample; the second half stays locked."""
    return panel[panel.index <= pd.Timestamp(settings["sample"]["in_sample_end"])]


def to_number(value: object) -> float:
    """Convert one cell to float; blanks and Bloomberg ``#N/A`` become NaN.

    Any other text raises, so an unexpected Bloomberg message is never silently
    treated as missing data.
    """
    if value is None:
        return float("nan")
    if isinstance(value, str):
        if not value.strip() or value.startswith("#N/A"):
            return float("nan")
        raise ValueError(f"Unexpected text in a data cell: {value!r}")
    return float(value)  # type: ignore[arg-type]


def parse_sheet(
    rows: Sequence[Sequence[object]], specs: Mapping[str, Mapping[str, str]]
) -> pd.DataFrame:
    """Extract the requested series from one sheet's rows.

    Args:
        rows: every row of the sheet, including the header block.
        specs: output name -> ``{"ticker": ..., "unit": ...}``.

    Returns:
        Daily data indexed by date, in decimals and MXN, one column per spec.
    """
    columns: dict[str, int] = {}
    for position, ticker in enumerate(rows[TICKER_ROW]):
        # A ticker can appear twice (same series shown in two blocks): keep the first.
        if (
            isinstance(ticker, str)
            and position < len(rows[FIELD_ROW])
            and rows[FIELD_ROW][position] == RAW_FIELD
        ):
            columns.setdefault(ticker, position)

    missing = [s["ticker"] for s in specs.values() if s["ticker"] not in columns]
    if missing:
        raise KeyError(f"Tickers not found as raw {RAW_FIELD} columns: {missing}")

    data = [r for r in rows[FIRST_DATA_ROW:] if r and isinstance(r[0], datetime)]
    index = pd.DatetimeIndex([r[0] for r in data], name="date")
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError("Dates must be unique and increasing")

    out = {}
    for name, spec in specs.items():
        position = columns[spec["ticker"]]
        values = [to_number(r[position]) if position < len(r) else None for r in data]
        out[name] = pd.Series(values, index=index, dtype=float)
        out[name] *= UNIT_SCALE[spec["unit"]]
    return pd.DataFrame(out, index=index)


def load_bloomberg(
    workbook: Path, specs: Mapping[str, Mapping[str, str]], last_date: object = None
) -> pd.DataFrame:
    """Load every configured Bloomberg series into one daily table.

    Args:
        workbook: path to the exported workbook.
        specs: output name -> sheet, ticker and unit.
        last_date: drop later rows, which may be intraday prices.
    """
    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    try:
        frames = []
        for sheet in dict.fromkeys(s["sheet"] for s in specs.values()):
            wanted = {k: v for k, v in specs.items() if v["sheet"] == sheet}
            rows = list(book[sheet].iter_rows(values_only=True))
            frames.append(parse_sheet(rows, wanted))
    finally:
        book.close()
    table = pd.concat(frames, axis=1).sort_index()
    if last_date is not None:
        table = table.loc[: pd.Timestamp(last_date)]
    return table[list(specs)]
