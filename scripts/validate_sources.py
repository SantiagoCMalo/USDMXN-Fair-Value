"""Compare the free web series with Bloomberg where the two overlap."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data/interim"


def main() -> None:
    """Print coverage and agreement statistics."""
    bbg = pd.read_parquet(ROOT / "bloomberg_daily.parquet")
    web = pd.read_parquet(ROOT / "web_daily.parquet")
    cpi = pd.read_parquet(ROOT / "cpi_monthly.parquet")
    vintages = pd.read_parquet(ROOT / "us_cpi_vintages.parquet")["vintage"]

    print("Coverage")
    for table in (bbg, web, cpi):
        for name, column in table.items():
            valid = column.dropna()
            first, last = valid.index[0].date(), valid.index[-1].date()
            print(f"  {name:13} {first} to {last}  n={len(valid):,}")

    print("\nCPI: yoy from BIS index levels minus Bloomberg yoy (percentage points)")
    yoy = cpi / cpi.shift(12) - 1
    for country in ("mx", "us"):
        # Bloomberg stamps a month's value on month-end or, if that is a weekend,
        # on the next business day.
        daily = bbg[f"{country}_cpi_yoy"]
        month_ends = yoy.index[yoy.index <= daily.index[-1]]
        monthly = daily.reindex(month_ends, method="bfill")
        gap = ((yoy[f"{country}_cpi"] - monthly) * 100).dropna()
        big = gap[gap.abs() > 0.1]
        print(
            f"  {country}: n={len(gap)} max|gap|={gap.abs().max():.3f} n>0.1={len(big)}"
        )
        print("   ", {str(k.date()): round(v, 2) for k, v in big.items()})

    print("\nBrent: EIA spot vs. Bloomberg front future")
    both = pd.concat(
        [web["brent_spot"], bbg["brent_fut"]], axis=1, join="inner"
    ).dropna()
    weekly = np.log(both).resample("W-FRI").last()
    ratio = (both["brent_spot"] / both["brent_fut"] - 1) * 100
    print(f"  n={len(both)} level corr={both.corr().iloc[0, 1]:.4f}")
    print(f"  weekly change corr={weekly.diff().corr().iloc[0, 1]:.4f}")
    calm = weekly.diff().drop(weekly.loc["2020-03":"2020-05"].index)
    print(f"  same, without Mar-May 2020={calm.corr().iloc[0, 1]:.4f}")
    print(f"  median gap={ratio.median():.2f}%  worst={ratio.abs().max():.1f}%", end="")
    print(f" on {ratio.abs().idxmax().date()}")

    print("\nMissing Bloomberg business days since 2004")
    for name in ("brent_spot", "vix"):
        aligned = web[name].reindex(bbg.loc["2004":].index)
        print(f"  {name}: {aligned.isna().sum()} of {len(aligned)}")

    print("\nUS CPI vintages since 2004: dates")
    recent = pd.Series(vintages[vintages >= "2004-01-01"].to_list())
    lag = recent.dt.day
    print(f"  n={len(recent)} day of month min={lag.min()} max={lag.max()}")
    per_month = recent.dt.to_period("M").value_counts()
    span = pd.period_range("2004-01", recent.max(), freq="M")
    print("  months with 2+:", sorted(str(p) for p in per_month[per_month > 1].index))
    print("  months with none:", [str(p) for p in span if p not in per_month.index])


if __name__ == "__main__":
    main()
