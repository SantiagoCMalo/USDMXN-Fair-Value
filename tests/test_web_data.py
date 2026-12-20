"""Tests for the web parsers, on small samples of each source's format."""

import pandas as pd
import pytest

from usdmxn.web_data import (
    parse_alfred_vintages,
    parse_bis_cpi,
    parse_cboe_vix,
    parse_eia_daily,
)


def eia_week(label: str, prices: list[str]) -> str:
    cells = "".join(f"\n <td class='B3'>{p}</td>" for p in prices)
    return f"<tr>\n <td class='B6'>&nbsp;&nbsp;{label}</td>{cells}\n </tr>"


def test_eia_week_across_new_year_and_holiday() -> None:
    html = eia_week("2012 Dec-31 to Jan- 4", ["110.80", "", "112.98", "113.03", "NA"])
    prices = parse_eia_daily(html)
    assert prices.to_dict() == {
        pd.Timestamp("2012-12-31"): 110.80,
        pd.Timestamp("2013-01-02"): 112.98,
        pd.Timestamp("2013-01-03"): 113.03,
    }


def test_eia_rejects_changed_layouts() -> None:
    with pytest.raises(ValueError, match="layout"):
        parse_eia_daily("<html></html>")
    with pytest.raises(ValueError, match="Monday"):
        parse_eia_daily(eia_week("2013 Jan- 1 to Jan- 5", ["1", "2", "3", "4", "5"]))


def test_vix_uses_the_close() -> None:
    vix = parse_cboe_vix("DATE,OPEN,HIGH,LOW,CLOSE\n01/02/1990,17,18,16,17.24\n")
    assert vix.loc["1990-01-02"] == 17.24


def test_bis_cpi_is_dated_at_month_end_and_keeps_gaps() -> None:
    cpi = parse_bis_cpi(
        "TIME_PERIOD,OBS_VALUE\n2025-09,148.95\n2025-10,NaN\n", "us_cpi"
    )
    assert cpi.index.tolist() == [
        pd.Timestamp("2025-09-30"),
        pd.Timestamp("2025-10-31"),
    ]
    assert pd.isna(cpi.iloc[1])


def test_alfred_vintages_ignore_other_dates_on_the_page() -> None:
    html = (
        '<input value="1913-01-01"><option value="2004-02-20">2004-02-20</option>'
        '<option value="2004-01-15">2004-01-15</option>'
    )
    dates = parse_alfred_vintages(html)
    assert dates.tolist() == [pd.Timestamp("2004-01-15"), pd.Timestamp("2004-02-20")]
