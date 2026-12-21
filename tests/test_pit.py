"""Tests for the publication-lag rules, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from usdmxn.pit import (
    as_known,
    build_daily_panel,
    monthly_from_daily,
    same_month_log_ratio,
    to_weekly,
    visible_dates,
)

DAYS = pd.bdate_range("2020-01-01", "2020-12-31")
RELEASES = pd.DatetimeIndex(
    [pd.Timestamp(2020, m, 12) for m in range(1, 13)] + [pd.Timestamp(2021, 1, 13)]
)
SETTINGS = {
    "availability": {
        "market": "same_day_close",
        "mx_cpi": "end_of_following_month",
        "us_cpi": "release_date",
        "remittances": "end_of_second_following_month",
        "cftc": "friday_release",
    },
    "point_in_time": {"max_carry_business_days": 5},
    "series": {
        "spot": {"availability": "market"},
        "remit": {"availability": "remittances"},
        "cftc_net": {"availability": "cftc"},
    },
    "web_series": {
        "oil": {"availability": "market"},
        "mx_cpi": {"availability": "mx_cpi"},
        "us_cpi": {"availability": "us_cpi"},
    },
}


def make_inputs(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = len(DAYS)
    bbg = pd.DataFrame(
        rng.normal(size=(n, 3)), index=DAYS, columns=["spot", "remit", "cftc_net"]
    )
    web = pd.DataFrame({"oil": rng.normal(size=n)}, index=DAYS)
    months = pd.date_range("2020-01-31", "2020-12-31", freq="ME")
    cpi = pd.DataFrame(
        np.exp(rng.normal(size=(12, 2))), index=months, columns=["mx_cpi", "us_cpi"]
    )
    return bbg, web, cpi


@pytest.mark.parametrize(
    ("rule", "reference", "expected"),
    [
        ("same_day_close", "2020-03-31", "2020-03-31"),
        ("end_of_following_month", "2020-01-31", "2020-02-29"),
        ("end_of_second_following_month", "2020-01-31", "2020-03-31"),
        ("release_date", "2020-03-31", "2020-04-12"),
        ("friday_release", "2020-03-31", "2020-04-03"),
    ],
)
def test_each_rule(rule: str, reference: str, expected: str) -> None:
    result = visible_dates(pd.DatetimeIndex([reference]), rule, RELEASES)
    assert result[0] == pd.Timestamp(expected)


def test_unreleased_month_is_never_visible() -> None:
    reference = pd.DatetimeIndex(["2020-12-31", "2021-01-31"])
    visible = visible_dates(reference, "release_date", RELEASES)
    assert pd.isna(visible[1])
    known = as_known(
        pd.Series([1.0, 2.0]), visible, pd.bdate_range("2021-01-13", "2022")
    )
    assert (known == 1.0).all()


def test_bad_inputs_raise() -> None:
    monday, mid_month = (
        pd.DatetimeIndex(["2020-03-30"]),
        pd.DatetimeIndex(["2020-03-15"]),
    )
    with pytest.raises(ValueError, match="Tuesday"):
        visible_dates(monday, "friday_release")
    with pytest.raises(ValueError, match="month-end"):
        visible_dates(mid_month, "end_of_following_month")
    with pytest.raises(ValueError, match="release dates"):
        visible_dates(pd.DatetimeIndex(["2020-03-31"]), "release_date")
    with pytest.raises(ValueError, match="Unknown"):
        visible_dates(monday, "tomorrow")


def test_weekend_month_end_is_read_from_the_next_business_day() -> None:
    # 31 May 2020 is a Sunday, so Bloomberg shows May's value from 1 June.
    daily = pd.Series(1.0, index=pd.bdate_range("2020-05-01", "2020-06-29"))
    daily.loc["2020-06-01":] = 2.0
    monthly = monthly_from_daily(daily)
    assert monthly.to_dict() == {pd.Timestamp("2020-05-31"): 2.0}


def test_prices_are_carried_for_five_business_days_only() -> None:
    price = pd.Series([50.0], index=pd.DatetimeIndex(["2020-03-06"]))
    known = as_known(price, price.index, DAYS, max_carry=5)
    assert known.loc["2020-03-13"] == 50.0
    assert pd.isna(known.loc["2020-03-16"])
    assert pd.isna(known.loc["2020-03-05"])


def test_two_months_released_together_show_the_newer() -> None:
    day = pd.Timestamp("2020-06-10")
    known = as_known(pd.Series([1.0, 2.0]), pd.DatetimeIndex([day, day]), DAYS)
    assert known.loc[day] == 2.0


def test_weekly_keeps_only_completed_fridays() -> None:
    daily = pd.DataFrame({"x": 1.0}, index=pd.bdate_range("2020-03-02", "2020-03-17"))
    daily.loc["2020-03-13", "x"] = np.nan
    weekly = to_weekly(daily)
    assert [str(d.date()) for d in weekly.index] == ["2020-03-06", "2020-03-13"]
    assert pd.isna(weekly["x"].iloc[-1])  # not replaced by an older value


@pytest.mark.parametrize("cutoff", ["2020-04-10", "2020-06-30", "2020-09-15"])
def test_changing_unpublished_data_never_changes_the_past(cutoff: str) -> None:
    """Replace everything not yet public at the cutoff: the past must not move."""
    today = pd.Timestamp(cutoff)
    bbg, web, cpi = make_inputs()
    base = build_daily_panel(bbg, web, cpi, RELEASES, SETTINGS)
    bbg2, web2, cpi2 = make_inputs(seed=1)

    bbg.loc[bbg.index > today, "spot"] = bbg2["spot"]
    web.loc[web.index > today] = web2
    bbg.loc[bbg.index + pd.Timedelta(days=3) > today, "cftc_net"] = bbg2["cftc_net"]
    # Remittances shown from month-end m are public only two month-ends later.
    month = bbg.index - pd.offsets.MonthEnd(1)
    bbg.loc[month + pd.offsets.MonthEnd(1) > today, "remit"] = bbg2["remit"]
    for name, public in {
        "mx_cpi": cpi.index + pd.offsets.MonthEnd(1),
        "us_cpi": cpi.index + pd.Timedelta(days=12),
    }.items():
        cpi.loc[public > today, name] = cpi2[name]

    changed = build_daily_panel(bbg, web, cpi, RELEASES, SETTINGS)
    pd.testing.assert_frame_equal(base.loc[:today], changed.loc[:today])
    assert not base.loc[today:].iloc[1:].equals(changed.loc[today:].iloc[1:])


def test_cpi_ratio_uses_one_month_and_waits_for_the_later_release() -> None:
    months = pd.DatetimeIndex(["2020-02-29", "2020-03-31"])
    mx, us = pd.Series([2.0, 4.0], index=months), pd.Series([1.0, 1.0], index=months)
    ratio, visible = same_month_log_ratio(
        mx,
        us,
        visible_dates(months, "end_of_following_month"),
        visible_dates(months, "release_date", RELEASES),
    )
    known = np.exp(as_known(ratio, visible, DAYS))
    # US March is public on 12 April, but Mexican March only on 30 April.
    assert known.loc["2020-04-29"] == pytest.approx(2.0)
    assert known.loc["2020-04-30"] == pytest.approx(4.0)


def test_cpi_ratio_is_not_visible_if_one_country_is_unreleased() -> None:
    months = pd.DatetimeIndex(["2021-01-31"])
    one = pd.Series([1.0], index=months)
    _, visible = same_month_log_ratio(
        one,
        one,
        visible_dates(months, "end_of_following_month"),
        visible_dates(months, "release_date", RELEASES),
    )
    assert pd.isna(visible[0])


def test_inegi_rule_uses_known_dates_and_waits_past_the_10th_otherwise() -> None:
    months = pd.DatetimeIndex(["2010-01-31", "2010-04-30", "2021-03-31"])
    known = pd.Series([pd.Timestamp("2021-04-08")], index=[pd.Timestamp("2021-03-31")])
    visible = visible_dates(months, "release_or_after_10th", release_map=known)
    # 11 February and 11 May 2010 are business days.
    assert list(visible) == [
        pd.Timestamp("2010-02-11"),
        pd.Timestamp("2010-05-11"),
        pd.Timestamp("2021-04-08"),
    ]


def test_inegi_fallback_skips_weekends() -> None:
    # 11 September 2010 is a Saturday.
    visible = visible_dates(pd.DatetimeIndex(["2010-08-31"]), "release_or_after_10th")
    assert visible[0] == pd.Timestamp("2010-09-13")


def test_auction_yields_are_visible_on_their_date_and_kept_until_the_next() -> None:
    dates = pd.DatetimeIndex(["2022-01-06", "2022-02-03"])
    assert visible_dates(dates, "auction_date").equals(dates)
    days = pd.bdate_range("2022-01-03", "2022-02-10")
    known = as_known(pd.Series([0.07, 0.08], index=dates), dates, days)
    assert np.isnan(known.loc["2022-01-05"])
    assert known.loc["2022-02-02"] == 0.07  # four weeks later, still the last auction
    assert known.loc["2022-02-03"] == 0.08
