"""Point-in-time handling: make each value visible only once it was published.

Applies the availability rule set for each series in ``config/settings.yaml``.
Every series must pass through here before any model sees it.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

MONTHLY_RULES = {
    "release_date",
    "release_or_after_10th",
    "end_of_following_month",
    "end_of_second_following_month",
}


def monthly_from_daily(daily: pd.Series) -> pd.Series:
    """Recover one value per reference month from a Bloomberg daily column.

    Bloomberg repeats a monthly figure every day, starting on the reference
    month-end or, when that is a weekend, on the next business day.
    """
    month_ends = pd.date_range(daily.index[0], daily.index[-1], freq="ME")
    return daily.reindex(month_ends, method="bfill").rename_axis("reference_month")


def visible_dates(
    reference: pd.DatetimeIndex,
    rule: str,
    releases: pd.DatetimeIndex | None = None,
    release_map: pd.Series | None = None,
) -> pd.DatetimeIndex:
    """Return the first date on which each observation could be used.

    Args:
        reference: the date each observation describes (month-ends if monthly,
            Tuesdays for CFTC).
        rule: an availability rule from the settings file.
        releases: actual release dates; required by ``release_date``.
        release_map: release date by reference month-end, used by
            ``release_or_after_10th``. Months not in it count as public on the
            first business day after the 10th of the following month.

    Returns:
        One date per observation; NaT if it had not been released yet.
    """
    if rule in {"same_day_close", "auction_date"}:
        return reference
    if rule == "friday_release":
        if not (reference.day_of_week == 1).all():
            raise ValueError("CFTC observations must be dated on a Tuesday")
        return reference + pd.Timedelta(days=3)
    if rule in MONTHLY_RULES and not reference.is_month_end.all():
        raise ValueError("Monthly observations must be dated at month-end")
    if rule == "end_of_following_month":
        return reference + pd.offsets.MonthEnd(1)
    if rule == "end_of_second_following_month":
        return reference + pd.offsets.MonthEnd(2)
    if rule == "release_or_after_10th":
        fallback = pd.DatetimeIndex(
            [
                pd.offsets.BDay(0).rollforward(d + pd.Timedelta(days=11))
                for d in reference
            ]
        )
        if release_map is None:
            return fallback
        known = pd.DatetimeIndex(release_map.reindex(reference).to_numpy())
        return pd.DatetimeIndex(np.where(known.isna(), fallback, known))
    if rule == "release_date":
        if releases is None:
            raise ValueError("The release_date rule needs actual release dates")
        # The first release strictly after the month has ended.
        position = releases.searchsorted(reference, side="right")
        return pd.DatetimeIndex(
            [releases[i] if i < len(releases) else pd.NaT for i in position]
        )
    raise ValueError(f"Unknown availability rule: {rule!r}")


def as_known(
    values: pd.Series,
    visible: pd.DatetimeIndex,
    calendar: pd.DatetimeIndex,
    max_carry: int | None = None,
) -> pd.Series:
    """Show, for each calendar date, the latest value already visible.

    Args:
        values: observations in order of reference date.
        visible: first usable date of each observation.
        calendar: business days of the output.
        max_carry: longest time, in business days, a value is reused. None
            reuses it until the next release.
    """
    known = pd.Series(values.to_numpy(float), index=visible)
    known = known[known.index.notna()].dropna()
    if not known.index.is_monotonic_increasing:
        raise ValueError("A later observation became visible before an earlier one")
    # Two months released on the same day: the newer one is what the market knew.
    known = known[~known.index.duplicated(keep="last")]
    days = calendar.union(known.index)
    filled = known.reindex(days).ffill()
    if max_carry is not None:
        seen = pd.Series(known.index, index=known.index).reindex(days).ffill()
        oldest = days - pd.offsets.BusinessDay(max_carry)
        filled = filled.where(seen.to_numpy() >= oldest.to_numpy())
    return filled.reindex(calendar).rename(values.name)


def same_month_log_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    numerator_visible: pd.DatetimeIndex,
    denominator_visible: pd.DatetimeIndex,
) -> tuple[pd.Series, pd.DatetimeIndex]:
    """Log ratio of two monthly series for the same reference month.

    Returns:
        The ratio and its visible dates: a month counts only once both figures
        are public.
    """
    if not numerator.index.equals(denominator.index):
        raise ValueError("Both series must cover the same reference months")
    both = pd.DataFrame({"a": numerator_visible, "b": denominator_visible})
    visible = pd.DatetimeIndex(both.max(axis=1, skipna=False))
    return np.log(numerator / denominator), visible


def build_daily_panel(
    bloomberg: pd.DataFrame,
    web_daily: pd.DataFrame,
    cpi_monthly: pd.DataFrame,
    us_cpi_releases: pd.DatetimeIndex,
    settings: Mapping[str, Any],
    mx_cpi_releases: pd.Series | None = None,
) -> pd.DataFrame:
    """Combine every series into one daily table of what was known at each close.

    ``mx_cpi_releases`` gives INEGI's release date by reference month-end.
    """
    rules = settings["availability"]
    max_carry = settings["point_in_time"]["max_carry_business_days"]
    specs = {**settings["series"], **settings["web_series"]}
    panel = {}
    for name, spec in specs.items():
        rule = rules[spec["availability"]]
        if name in cpi_monthly:
            values = cpi_monthly[name]
        elif name in web_daily:
            values = web_daily[name]
        elif rule in MONTHLY_RULES:
            values = monthly_from_daily(bloomberg[name])
        elif rule == "friday_release":
            values = bloomberg[name][bloomberg.index.day_of_week == 1]
        else:
            values = bloomberg[name]
        panel[name] = as_known(
            values,
            visible_dates(
                pd.DatetimeIndex(values.index), rule, us_cpi_releases, mx_cpi_releases
            ),
            pd.DatetimeIndex(bloomberg.index),
            max_carry if rule == "same_day_close" else None,
        )
    visible = {
        name: visible_dates(
            pd.DatetimeIndex(cpi_monthly.index),
            rules[specs[name]["availability"]],
            us_cpi_releases,
            mx_cpi_releases,
        )
        for name in ("mx_cpi", "us_cpi")
    }
    ratio, ratio_visible = same_month_log_ratio(
        cpi_monthly["mx_cpi"],
        cpi_monthly["us_cpi"],
        visible["mx_cpi"],
        visible["us_cpi"],
    )
    panel["log_cpi_ratio"] = as_known(
        ratio, ratio_visible, pd.DatetimeIndex(bloomberg.index)
    )
    return pd.DataFrame(panel)


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Keep Friday closes only; an unfinished last week is left out."""
    return daily[daily.index.day_of_week == 4]
