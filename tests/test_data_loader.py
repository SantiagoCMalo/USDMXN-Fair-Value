"""Tests for the Bloomberg loader, on a tiny synthetic sheet."""

from datetime import datetime
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from usdmxn.data_loader import (
    in_sample,
    load_bloomberg,
    load_settings,
    parse_sheet,
    to_number,
)

ROOT = Path(__file__).resolve().parents[1]

SPECS = {
    "spot": {"sheet": "BBG", "ticker": "MXN Curncy", "unit": "level"},
    "fwd": {"sheet": "BBG", "ticker": "MXN1M Curncy", "unit": "fwd_points"},
    "cpi": {"sheet": "BBG", "ticker": "MXCPYOY Index", "unit": "percent"},
}


def make_rows() -> list[list[object]]:
    """Copy the workbook layout: six header rows, then dates and values."""
    return [
        ["Start Date", datetime(2020, 1, 1), None, None, None, None],
        ["End Date", None, None, None, None, None],
        [None, "MXN", "CPI", "Calculated", "1M", "MXN again"],
        [None, "MXN Curncy", "MXCPYOY Index", "FV", "MXN1M Curncy", "MXN Curncy"],
        [None] + ["Last Price"] * 5,
        ["Dates", "PX_LAST", "PX_LAST", None, "PX_LAST", "PX_LAST"],
        [datetime(2020, 1, 2), 18.9, 6.5, 1.0, 390, 99.0],
        [datetime(2020, 1, 3), 19.0, "#N/A N/A", 1.0, 400, 99.0],
        [None, None, None, None, None, None],
    ]


def test_finds_columns_by_ticker_and_converts_units() -> None:
    table = parse_sheet(make_rows(), SPECS)
    assert list(table.columns) == ["spot", "fwd", "cpi"]
    assert table.loc["2020-01-02"].tolist() == pytest.approx([18.9, 0.0390, 0.065])
    assert pd.isna(table.loc["2020-01-03", "cpi"])
    assert len(table) == 2


def test_calculated_columns_cannot_be_loaded() -> None:
    specs = {"ppp": {"sheet": "BBG", "ticker": "FV", "unit": "level"}}
    with pytest.raises(KeyError, match="FV"):
        parse_sheet(make_rows(), specs)


def test_unsorted_dates_raise() -> None:
    rows = make_rows()
    rows[6], rows[7] = rows[7], rows[6]
    with pytest.raises(ValueError, match="increasing"):
        parse_sheet(rows, SPECS)


def test_unexpected_text_raises() -> None:
    assert pd.isna(to_number("#N/A N/A"))
    assert pd.isna(to_number(None))
    with pytest.raises(ValueError, match="Requesting"):
        to_number("#N/A Requesting Data..."[5:])


def test_load_bloomberg_drops_rows_after_last_date(tmp_path) -> None:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "BBG"
    for row in make_rows():
        sheet.append(row)
    path = tmp_path / "book.xlsx"
    book.save(path)
    table = load_bloomberg(path, SPECS, last_date="2020-01-02")
    assert table.index.tolist() == [pd.Timestamp("2020-01-02")]


def test_every_configured_series_has_a_valid_lag_rule(pytestconfig) -> None:
    settings = load_settings(pytestconfig.rootpath / "config/settings.yaml")
    rules = settings["availability"]
    for spec in [*settings["series"].values(), *settings["web_series"].values()]:
        assert spec["availability"] in rules


def test_in_sample_never_returns_the_locked_half() -> None:
    settings = load_settings(ROOT / "config/settings.yaml")
    sample = settings["sample"]
    weeks = pd.date_range(sample["start"], sample["oos_end"], freq="W-FRI")
    first = in_sample(pd.DataFrame(index=weeks), settings)
    assert first.index[-1] == pd.Timestamp(sample["in_sample_end"])
    assert first.index[-1] + pd.Timedelta(days=7) == pd.Timestamp(sample["oos_start"])
    assert len(first) == len(weeks) - len(first)
