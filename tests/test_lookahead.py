"""Look-ahead test on the real data: known figures on known dates.

Each test checks that a figure is hidden just before it counts as public and
visible on the day it does. Skipped when the licensed data is not available.
"""

from pathlib import Path

import pandas as pd
import pytest

PANEL = Path(__file__).resolve().parents[1] / "data/processed/panel_daily.parquet"


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Daily table of what was known at each close."""
    if not PANEL.exists():
        pytest.skip("Run scripts/build_panel.py first (needs the licensed data)")
    return pd.read_parquet(PANEL)


def known(panel: pd.DataFrame, series: str, date: str) -> float:
    """Value of a series that the model could see at the close of a date."""
    return panel.loc[date, series]


def test_remittances_march_2020(panel: pd.DataFrame) -> None:
    """USD 4,147.1 million, published in early May 2020."""
    figure = 4147.1
    assert known(panel, "remittances", "2020-04-30") != pytest.approx(figure)
    assert known(panel, "remittances", "2020-06-01") == pytest.approx(figure)


def test_mexican_cpi_march_2021(panel: pd.DataFrame) -> None:
    """Column ``mx_cpi_yoy``. The figure was 4.67%, released by INEGI on 8 April."""
    figure = 0.0467
    # Bloomberg dates it 31 March.
    assert known(panel, "mx_cpi_yoy", "2021-03-31") != pytest.approx(figure)
    assert known(panel, "mx_cpi_yoy", "2021-04-07") != pytest.approx(figure)
    assert known(panel, "mx_cpi_yoy", "2021-04-08") == pytest.approx(figure)


def test_mexican_cpi_before_known_release_dates(panel: pd.DataFrame) -> None:
    """Column ``mx_cpi_yoy``. March 2010 was 4.97%; no release date on file."""
    figure = 0.0497
    assert known(panel, "mx_cpi_yoy", "2010-04-09") != pytest.approx(figure)
    assert known(panel, "mx_cpi_yoy", "2010-04-12") == pytest.approx(figure)


def test_us_cpi_april_2021(panel: pd.DataFrame) -> None:
    """Column ``us_cpi_yoy``. The figure was 4.2%, released on 12 May 2021."""
    figure = 0.042
    assert known(panel, "us_cpi_yoy", "2021-04-30") != pytest.approx(figure)
    assert known(panel, "us_cpi_yoy", "2021-05-11") != pytest.approx(figure)
    assert known(panel, "us_cpi_yoy", "2021-05-12") == pytest.approx(figure)
