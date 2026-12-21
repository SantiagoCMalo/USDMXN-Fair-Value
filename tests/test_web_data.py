"""Tests for the web parsers, on small samples of each source's format."""

import pandas as pd
import pytest

from usdmxn.web_data import (
    banxico_cf107_url,
    inegi_release_url,
    parse_alfred_vintages,
    parse_banxico_cetes_364,
    parse_bis_cpi,
    parse_cboe_vix,
    parse_eia_daily,
    parse_inegi_release,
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


INEGI_2021 = (
    "COMUNICACIÓN SOCIAL COMUNICADO DE PRENSA NÚM. 204/21 8 DE ABRIL DE 2021 "
    "PÁGINA 1/3 ÍNDICE NACIONAL DE PRECIOS AL CONSUMIDOR MARZO DE 2021"
)
INEGI_2026 = (
    "BOLETÍN DE INDICADOR 684/26 ÍNDICE NACIONAL DE PRECIOS AL CONSUMIDOR (INPC) "
    "9 de noviembre de 2026 Página 1/7 Próxima publicación mensual: 9 de diciembre "
    "de 2026 Inflación general octubre"
)


def test_parse_inegi_release_both_layouts() -> None:
    assert parse_inegi_release(INEGI_2021, 2021, 4) == (
        pd.Timestamp("2021-03-31"),
        pd.Timestamp("2021-04-08"),
    )
    # The next publication date further down must not be taken.
    assert parse_inegi_release(INEGI_2026, 2026, 11)[1] == pd.Timestamp("2026-11-09")


def test_parse_inegi_release_rejects_a_wrong_file() -> None:
    with pytest.raises(ValueError, match="dated"):
        parse_inegi_release(INEGI_2021, 2021, 5)
    with pytest.raises(ValueError, match="Reference month"):
        parse_inegi_release(INEGI_2021.replace("MARZO", "ENERO"), 2021, 4)
    with pytest.raises(ValueError, match="No release date"):
        parse_inegi_release("no date here", 2021, 4)


def test_inegi_release_url_tries_both_folders() -> None:
    urls = inegi_release_url(2025, 3)
    assert [u.split("/")[-2] for u in urls] == ["inpc_2q", "inpc"]
    assert urls[0].endswith("/2025/inpc_2q/inpc_2q2025_03.pdf")


CF107_ROWS = [
    (None, "Fecha de consulta: 20/12/2026", None, None),
    (None, "", "06/01/2022", "13/01/2022"),
    (None, "Cetes a 28 días", None, None),
    (None, "Tasa de rendimiento 3/", "5.51", "5.52"),
    (None, "Cetes a 364 días", None, None),
    (None, "Plazo en días", "343.0", "N/E"),
    (None, "Monto asignado 2/", "12000.0", "N/E"),
    (None, "Tasa de rendimiento 3/", "7.03", "N/E"),
]


def test_parse_banxico_cetes_364_takes_the_364_day_yield() -> None:
    series = parse_banxico_cetes_364(CF107_ROWS)
    assert series.to_dict() == {pd.Timestamp("2022-01-06"): pytest.approx(0.0703)}


def test_parse_banxico_cetes_364_fails_loudly_without_data() -> None:
    empty = [*CF107_ROWS[:-1], (None, "Tasa de rendimiento 3/", "N/E", "N/E")]
    with pytest.raises(ValueError, match="No 364-day"):
        parse_banxico_cetes_364(empty)


def test_banxico_url_uses_milliseconds_for_the_whole_year() -> None:
    url = banxico_cf107_url(2022)
    assert "fechaInicio=1640995200000" in url  # 2022-01-01 00:00 UTC
    assert "fechaFin=1672444800000" in url  # 2022-12-31 00:00 UTC
