"""Draw every figure in the paper into paper/figures/ as PDF.

Uses the whole sample: the second half was opened in the final run. Every line is
what was known at each date (expanding fits, past-only z-scores).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from usdmxn.backtest import daily_mxn_returns, run_backtest, volatility_scale
from usdmxn.data_loader import load_settings
from usdmxn.fair_value import expanding_fair_value
from usdmxn.signals import (
    combined_votes,
    daily_fair_value,
    expanding_z,
    held_signal,
    macd_turn,
    wilder_rsi,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
# User conventions: fair value steel blue, +SD green, -SD red.
FAIR, PLUS, MINUS = "steelblue", "#008a17", "#ec4647"
# Spot and titles in black; no gridlines.
SPOT, MUTED, FFV_GRAY = "black", "#666666", "#9a9a9a"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated slots 1-4
TECH_WINDOW = ("2019-07-01", "2021-06-30")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titlelocation": "center",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": SPOT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": False,
        "axes.titlecolor": "black",
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    }
)


def split_line(ax: plt.Axes, date: pd.Timestamp, label: bool = True) -> None:
    """Mark where the locked second half starts."""
    ax.axvline(date, color=MUTED, linestyle=":", linewidth=1)
    if label:
        ax.annotate(
            "second half →",
            (date, 0),
            xycoords=("data", "axes fraction"),
            xytext=(3, 4),
            textcoords="offset points",
            color=MUTED,
            fontsize=8,
        )


def save(fig: plt.Figure, name: str) -> None:
    """Write one figure."""
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"  {name}.pdf")


def main() -> None:
    """Build the data once, then draw each figure."""
    settings = load_settings(ROOT / "config/settings.yaml")
    sample, config, test = (
        settings["sample"],
        settings["combined"],
        settings["backtest"],
    )
    end, split = pd.Timestamp(sample["oos_end"]), pd.Timestamp(sample["oos_start"])
    folder = ROOT / "data/processed"
    weekly = pd.read_parquet(folder / "panel_weekly.parquet").loc[:end]
    daily = pd.read_parquet(folder / "panel_daily.parquet").loc[:end]
    daily = daily.dropna(subset=["usdmxn"])
    min_train = settings["fair_value"]["min_train_weeks"]
    specs = settings["fair_value"]["specs"]
    fit = expanding_fair_value(weekly, specs["core"], min_train)
    log_fair = daily_fair_value(daily, fit.coefficients)
    gap = daily["log_spot"] - log_fair
    ppp_gap = daily["log_spot"] - np.log(daily["ppp"])
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Spot, PPP and core fair value with +-1 sd bands
    sd = gap.dropna().expanding(config["z_min_days"]).std().reindex(gap.index)
    mean = gap.dropna().expanding(config["z_min_days"]).mean().reindex(gap.index)
    fair = np.exp(log_fair)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(daily["usdmxn"], color=SPOT, linewidth=0.9, label="USDMXN spot")
    ax.plot(daily["ppp"], color=SERIES[1], label="Relative PPP (CPI only)")
    ax.plot(fair, color=FAIR, label="Core fair value (real time)")
    ax.plot(
        fair * np.exp(mean + sd),
        color=PLUS,
        linestyle="--",
        linewidth=0.8,
        label="+1 SD",
    )
    ax.plot(
        fair * np.exp(mean - sd),
        color=MINUS,
        linestyle="--",
        linewidth=0.8,
        label="−1 SD",
    )
    split_line(ax, split)
    ax.set_title("USDMXN, relative PPP and the core fair value")
    ax.set_ylabel("MXN per USD")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
    save(fig, "spot_ppp_fair_value")

    # 2. The original FFV specifications, from 2014
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    recent = daily.loc["2014-11-01":]
    ax.plot(recent["usdmxn"], color=SPOT, linewidth=0.9, label="USDMXN spot")
    styles = {
        "ffv": ("-", "FFV (real time)"),
        "ffv_adj": ("--", "FFV adjusted (real time)"),
    }
    for name, (style, label) in styles.items():
        result = expanding_fair_value(weekly, specs[name], min_train)
        line = np.exp(daily_fair_value(daily, result.coefficients)).loc["2014-11-01":]
        ax.plot(line, color=FFV_GRAY, linestyle=style, linewidth=0.9, label=label)
    ax.plot(fair.loc["2014-11-01":], color=FAIR, linewidth=0.9, label="Core fair value")
    split_line(ax, split)
    ax.set_title("The original FFV models, estimated with past data only")
    ax.set_ylabel("MXN per USD")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8)
    save(fig, "ffv_models")

    # 3. Value z-scores
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.0), sharex=True)
    pairs = [
        (expanding_z(ppp_gap, config["z_min_days"]), "PPP gap z-score"),
        (expanding_z(gap, config["z_min_days"]), "Core gap z-score"),
    ]
    for ax, (z, title) in zip(axes, pairs, strict=True):
        ax.plot(z, color=FAIR, linewidth=0.9)
        ax.axhline(1, color=PLUS, linestyle="--", linewidth=0.8)
        ax.axhline(-1, color=MINUS, linestyle="--", linewidth=0.8)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_title(title)
        ax.set_ylabel("SD from past mean")
        split_line(ax, split, label=ax is axes[0])
    axes[0].annotate(
        "above +1: buy MXN",
        (0.01, 0.9),
        xycoords="axes fraction",
        color=PLUS,
        fontsize=8,
    )
    axes[0].annotate(
        "below −1: sell MXN",
        (0.01, 0.04),
        xycoords="axes fraction",
        color=MINUS,
        fontsize=8,
    )
    save(fig, "value_zscores")

    # 4. Technicals, on a two-year window
    lo, hi = TECH_WINDOW
    spot = daily["usdmxn"]
    average = spot.rolling(config["ma_days"]).mean()
    rsi = wilder_rsi(spot, config["rsi_days"])
    fast, slow, signal = config["macd"]
    macd = (
        spot.ewm(span=fast, adjust=False).mean()
        - spot.ewm(span=slow, adjust=False).mean()
    )
    hist = macd - macd.ewm(span=signal, adjust=False).mean()
    turn = macd_turn(spot, config["macd"])
    votes = combined_votes(daily, fit.coefficients, config)
    tech = votes["technical"]
    fig, axes = plt.subplots(
        3, 1, figsize=(6.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]}
    )
    w = slice(lo, hi)
    axes[0].plot(spot.loc[w], color=SPOT, linewidth=0.9, label="USDMXN spot")
    axes[0].plot(average.loc[w], color=FAIR, label="200-day average")
    buy, sell = tech.loc[w] == 1, tech.loc[w] == -1
    axes[0].scatter(
        spot.loc[w][buy].index,
        spot.loc[w][buy],
        marker="v",
        s=18,
        color=PLUS,
        zorder=3,
        label="Technical vote: buy MXN",
    )
    axes[0].scatter(
        spot.loc[w][sell].index,
        spot.loc[w][sell],
        marker="^",
        s=18,
        color=MINUS,
        zorder=3,
        label="Technical vote: sell MXN",
    )
    axes[0].set_title("Technical signals")
    axes[0].set_ylabel("MXN per USD")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].plot(rsi.loc[w], color=FAIR, linewidth=0.9)
    axes[1].axhline(70, color=PLUS, linestyle="--", linewidth=0.8)
    axes[1].axhline(30, color=MINUS, linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("RSI (14)")
    axes[1].set_ylim(0, 100)
    h = hist.loc[w]
    axes[2].bar(h.index, h.where(h > 0, 0), width=1.0, color=PLUS, linewidth=0)
    axes[2].bar(h.index, h.where(h < 0, 0), width=1.0, color=MINUS, linewidth=0)
    turns = turn.loc[w]
    axes[2].scatter(
        h[turns].index, h[turns], s=8, color=SPOT, zorder=3, label="Turn confirmed"
    )
    axes[2].set_ylabel("MACD histogram")
    axes[2].legend(loc="lower right", fontsize=8)
    save(fig, "technicals")

    # 5. Combined score
    score = votes.sum(axis=1, skipna=False).dropna()
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.fill_between(
        score.index, score.where(score > 0, 0), step="post", color=PLUS, linewidth=0
    )
    ax.fill_between(
        score.index, score.where(score < 0, 0), step="post", color=MINUS, linewidth=0
    )
    ax.axhline(0, color=MUTED, linewidth=0.6)
    split_line(ax, split)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_title("Combined score: PPP + core + technical votes")
    ax.set_ylabel("Score (+ buy MXN)")
    save(fig, "combined_score")

    # 6. Expanding coefficients of the core model
    labels = {
        "log_cpi_ratio": "CPI ratio",
        "rate_diff_12m": "Rate differential",
        "log_brent": "Brent",
        "log_dxy": "DXY",
    }
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.0), sharex=True)
    for ax, (name, title) in zip(axes.flat, labels.items(), strict=True):
        ax.plot(fit.coefficients[name], color=FAIR, drawstyle="steps-post")
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_title(title)
        split_line(ax, split, label=False)
    fig.suptitle(
        "Core model coefficients, re-estimated each quarter", fontsize=10, color="black"
    )
    save(fig, "coefficients")

    # 7. Cumulative net returns at 6 bp
    returns = daily_mxn_returns(daily)
    scale = volatility_scale(
        returns,
        settings["signal"]["vol_target_annual"],
        test["vol_window_days"],
        test["max_leverage"],
    )
    raw = votes.sum(axis=1, skipna=False) / 3
    momentum = np.sign(returns.rolling(test["momentum_benchmark_weeks"] * 5).sum())
    strategies = {
        "Variant 1": raw * scale,
        "Variant 2": held_signal(raw, settings["variant_2"]["hold_days"]) * scale,
        "Long MXN, vol target": scale,
        "Momentum 12w": momentum * scale,
    }
    start = raw.first_valid_index()
    bps = test["base_cost_bps"] * 2
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ends = {}
    for color, (name, sig) in zip(SERIES, strategies.items(), strict=True):
        net = run_backtest(
            sig.loc[start:].fillna(0.0), returns.loc[start:], bps, test["roll_days"]
        )["net"]
        wealth = net.cumsum() * 100
        ax.plot(wealth, color=color)
        ends[name] = (wealth.index[-1], wealth.iloc[-1])
    # End labels pushed apart so none overlap.
    placed: list[float] = []
    for name, (day, value) in sorted(ends.items(), key=lambda item: item[1][1]):
        y = max([value, *[p + 7 for p in placed]])
        placed.append(y)
        ax.annotate(
            name,
            (day, value),
            xytext=(day + pd.Timedelta(days=60), y),
            textcoords="data",
            fontsize=8,
            color=SPOT,
            va="center",
        )
    ax.axhline(0, color=MUTED, linewidth=0.6)
    split_line(ax, split)
    ax.set_title(f"Cumulative net return, costs {bps} bp")
    ax.set_ylabel("Cumulative log return (%)")
    save(fig, "performance")


if __name__ == "__main__":
    main()
