"""Does the real-time gap predict MXN returns beyond carry? First half only."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from usdmxn.backtest import forward_carry, forward_mxn_returns
from usdmxn.data_loader import in_sample, load_settings
from usdmxn.fair_value import expanding_fair_value
from usdmxn.stats_tests import predictive_regression

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Print the regression at each horizon, the checks and the verdict."""
    settings = load_settings(ROOT / "config/settings.yaml")
    config = settings["prediction"]
    names = settings["fair_value"]["specs"][config["spec"]]
    folder = ROOT / "data/processed"
    weekly = in_sample(pd.read_parquet(folder / "panel_weekly.parquet"), settings)
    daily = in_sample(pd.read_parquet(folder / "panel_daily.parquet"), settings)
    fair = expanding_fair_value(
        weekly, names, settings["fair_value"]["min_train_weeks"]
    )
    gap = (weekly["log_spot"] - fair.log_fair).dropna().rename("gap")
    print(f"gap from {gap.index[0].date()}, sd {gap.std():.3f}")

    verdict = None
    for months in config["horizons_months"]:
        lags, cutoff = config["hac_lags_weeks"][months], config["critical_t"][months]
        trades = forward_mxn_returns(daily, pd.DatetimeIndex(gap.index), months)
        carry = forward_carry(daily, months).reindex(trades.index)
        signal = gap.reindex(trades.index)
        main = predictive_regression(trades["total_return"], signal, carry, lags)
        b, t = main.loc["gap", "coef"], main.loc["gap", "t_stat"]
        print(
            f"\n{months}M: {len(trades)} signals to {trades.index[-1].date()}, "
            f"last exit {trades['exit'].max().date()}"
        )
        print(
            f"  gap {b:+.3f} (t {t:.2f}, cutoff {cutoff})  "
            f"carry {main.loc['carry', 'coef']:+.2f} (t {main.loc['carry', 't_stat']:.2f})"
        )
        spot_only = predictive_regression(trades["spot_return"], signal, carry, lags)
        print(f"  spot return only: gap t {spot_only.loc['gap', 't_stat']:.2f}")
        alone = sm.OLS(trades["total_return"], sm.add_constant(signal)).fit(
            cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
        )
        print(
            f"  gap without carry: {alone.params['gap']:+.3f} (t {alone.tvalues['gap']:.2f})"
        )
        crisis = config["crisis"]
        keep = (trades.index < pd.Timestamp(crisis["start"])) | (
            trades.index > pd.Timestamp(crisis["end"])
        )
        calm = predictive_regression(
            trades["total_return"][keep], signal[keep], carry[keep], lags
        )
        print(
            f"  without Sep 2008-Mar 2009: gap {calm.loc['gap', 'coef']:+.3f} "
            f"(t {calm.loc['gap', 't_stat']:.2f})"
        )
        if months == config["main_horizon_months"]:
            step = {1: 4, 2: 9, 3: 13}[months]
            for start in range(0, step, 4):
                rows = np.arange(start, len(trades), step)
                part = predictive_regression(
                    trades["total_return"].iloc[rows],
                    signal.iloc[rows],
                    carry.iloc[rows],
                    0,
                )
                print(
                    f"  non-overlapping from week {start}: {len(rows)} periods, "
                    f"gap t {part.loc['gap', 't_stat']:.2f}"
                )
            verdict = b > 0 and t > cutoff
    print("\nVERDICT:", "PASS" if verdict else "FAIL")


if __name__ == "__main__":
    main()
