"""Robustness test for the momentum rule on 18 large-cap US stocks and the S&P 500.

Rule: hold next month if the asset's return over the last L months was positive,
otherwise sit in cash. Compared with buy-and-hold.

Tests, all in one run:
    - Lookbacks L = 1, 3, 6 and 12 months
    - Three windows: 2020 to present, 2007 to 2012 (includes the 2008 crash),
      and 2000 to present (dot-com crash, 2008, 2020, 2022)
    - 18 individual stocks, plus the S&P 500 index and SPY (not picked with hindsight)
    - With and without a trading cost each time the position switches
    - Return per unit of risk, as well as raw return

Setup:
    pip install yfinance pandas matplotlib

Usage:
    python Rule_Robustness.py

Outputs (saved next to this script):
    robustness_all_results.csv    one row per asset, window and lookback
    robustness_summary.csv        averages per window, group (stocks / index) and lookback
    robustness_comparison.png     one combined chart

Maths (t = month, L = lookback):
    r_t      = P_t / P_(t-1) - 1                monthly return
    m_t      = P_t / P_(t-L) - 1                momentum over the last L months
    w_t      = 1 if m_t > 0 else 0              1 = in the asset, 0 = in cash
    s_t      = w_(t-1) * r_t - c * |w_(t-1) - w_(t-2)|   rule return after switching cost c
    Growth   = prod(1 + x_t) - 1
    Return per unit of risk = annualised return / (monthly std * sqrt(12))

Assumptions: cash earns 0%, buy-and-hold has no costs. Stock and SPY prices are adjusted
for splits and dividends. ^GSPC is a price index and excludes dividends, so SPY is the
cleaner comparison; ^GSPC is included because it has a longer history.
SPCX and ANT are excluded (too little history).
"""

from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

# ---- Settings you can change -------------------------------------------------
DATA_START = "1990-01-01"
LOOKBACKS = [1, 3, 6, 12]
COST_PER_SWITCH = 0.001   # 0.1% each time the position changes (set to 0 to ignore costs)

WINDOWS = {
    "2020 to present": ("2020-01-01", None),
    "2007 to 2012": ("2007-01-01", "2012-12-31"),
    "2000 to present": ("2000-01-01", None),
}
# ------------------------------------------------------------------------------

TICKERS = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "GOOG": "Alphabet (Class C)",
    "AMZN": "Amazon",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "AVGO": "Broadcom",
    "LLY": "Eli Lilly",
    "BRK-B": "Berkshire Hathaway (Class B)",
    "WMT": "Walmart",
    "JPM": "JPMorgan Chase",
    "V": "Visa",
    "MU": "Micron Technology",
    "AMD": "AMD",
    "JNJ": "Johnson & Johnson",
    "XOM": "Exxon Mobil",
    "MA": "Mastercard",
    "^GSPC": "S&P 500 index (price only)",
    "SPY": "SPDR S&P 500 ETF",
}
INDEX_TICKERS = {"^GSPC", "SPY"}

GROUP_LABELS = {"Stock": "Individual stocks", "Index": "S&P 500 (index and SPY)"}

BASE_DIR = Path(__file__).resolve().parent


def get_month_end_prices(ticker: str) -> pd.Series:
    df = yf.download(
        ticker,
        start=DATA_START,
        end=date.today().isoformat(),
        interval="1mo",
        auto_adjust=True,
        progress=False,
    )
    if df.empty:
        raise RuntimeError("no data returned")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    prices = df["Close"].dropna()

    # Drop the current, unfinished month.
    today = pd.Timestamp(date.today())
    if prices.index[-1].year == today.year and prices.index[-1].month == today.month:
        prices = prices.iloc[:-1]
    return prices


def run_backtest(prices: pd.Series, lookback: int, start: str, end):
    """Return the monthly table for the window, or None if there isn't enough history."""
    df = pd.DataFrame({"Price": prices})
    df["r"] = df["Price"].pct_change()
    mom = df["Price"] / df["Price"].shift(lookback) - 1
    w = (mom > 0).astype(float).where(mom.notna())          # NaN until L months of history exist
    df["Position"] = w.shift(1)                              # position held during month t is w_(t-1)
    df["Trade"] = df["Position"].diff().abs()                # 1 when the position switches
    df["s_gross"] = df["Position"] * df["r"]
    df["s_net"] = df["s_gross"] - COST_PER_SWITCH * df["Trade"]

    wdf = df.loc[start:end].copy()
    if wdf.empty or wdf[["r", "Position", "Trade"]].isna().any().any():
        return None

    # Sanity check: buy-and-hold must equal last price / price before the window - 1.
    start_price = prices.shift(1).loc[start:end].iloc[0]
    end_price = prices.loc[start:end].iloc[-1]
    bh_total = (1 + wdf["r"]).prod() - 1
    assert np.isclose(bh_total, end_price / start_price - 1), "buy-and-hold check failed"
    return wdf


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def stats(returns: pd.Series, years: float) -> dict:
    total = float((1 + returns).prod() - 1)
    annualised = (1 + total) ** (1 / years) - 1
    ann_vol = float(returns.std() * np.sqrt(12))
    return {
        "total": total,
        "annualised": annualised,
        "risk_adj": annualised / ann_vol if ann_vol > 0 else np.nan,
        "drawdown": max_drawdown(returns),
    }


def main() -> None:
    # Download once per asset
    all_prices, failed = {}, []
    for ticker in TICKERS:
        try:
            all_prices[ticker] = get_month_end_prices(ticker)
            print(f"{ticker}: downloaded")
        except Exception as exc:
            print(f"{ticker}: skipped - {exc}")
            failed.append(ticker)

    if not all_prices:
        raise RuntimeError("No data downloaded. Check your internet connection.")

    rows = []
    not_tested = {name: [] for name in WINDOWS}

    for window_name, (start, end) in WINDOWS.items():
        for ticker, prices in all_prices.items():
            tested = False
            for lookback in LOOKBACKS:
                try:
                    wdf = run_backtest(prices, lookback, start, end)
                except AssertionError as exc:
                    print(f"{ticker} ({window_name}, L={lookback}): {exc}")
                    wdf = None
                if wdf is None:
                    continue
                tested = True

                years = len(wdf) / 12
                bh = stats(wdf["r"], years)
                gross = stats(wdf["s_gross"], years)
                net = stats(wdf["s_net"], years)

                rows.append({
                    "Window": window_name,
                    "Group": "Index" if ticker in INDEX_TICKERS else "Stock",
                    "Lookback (months)": lookback,
                    "Ticker": ticker,
                    "Name": TICKERS[ticker],
                    "Months": len(wdf),
                    "Months invested": int(wdf["Position"].sum()),
                    "Switches": int(wdf["Trade"].sum()),
                    "Buy&Hold total growth": bh["total"],
                    "Rule total growth (no cost)": gross["total"],
                    "Rule total growth (after cost)": net["total"],
                    "Buy&Hold annualised": bh["annualised"],
                    "Rule annualised (no cost)": gross["annualised"],
                    "Rule annualised (after cost)": net["annualised"],
                    "Buy&Hold return per risk": bh["risk_adj"],
                    "Rule return per risk (after cost)": net["risk_adj"],
                    "Buy&Hold max drawdown": bh["drawdown"],
                    "Rule max drawdown (after cost)": net["drawdown"],
                })
            if not tested:
                not_tested[window_name].append(ticker)

    results = pd.DataFrame(rows)
    results.round(4).to_csv(BASE_DIR / "robustness_all_results.csv", index=False)

    # Summary across assets, per window, group and lookback
    g = results.groupby(["Window", "Group", "Lookback (months)"], sort=False)
    summary = g.apply(lambda d: pd.Series({
        "Assets tested": len(d),
        "Rule beats B&H (no cost)": int((d["Rule total growth (no cost)"] > d["Buy&Hold total growth"]).sum()),
        "Rule beats B&H (after cost)": int((d["Rule total growth (after cost)"] > d["Buy&Hold total growth"]).sum()),
        "Avg annualised gap (no cost)": (d["Rule annualised (no cost)"] - d["Buy&Hold annualised"]).mean(),
        "Avg annualised gap (after cost)": (d["Rule annualised (after cost)"] - d["Buy&Hold annualised"]).mean(),
        "B&H avg return per risk": d["Buy&Hold return per risk"].mean(),
        "Rule avg return per risk": d["Rule return per risk (after cost)"].mean(),
        "Rule smaller drawdown": int((d["Rule max drawdown (after cost)"] > d["Buy&Hold max drawdown"]).sum()),
        "Avg switches": d["Switches"].mean(),
    }), include_groups=False).reset_index()
    summary.round(4).to_csv(BASE_DIR / "robustness_summary.csv", index=False)

    # Printed overview
    print(f"\nCost per switch: {COST_PER_SWITCH:.2%}. Cash earns 0%.")
    for window_name in WINDOWS:
        for group, label in GROUP_LABELS.items():
            sub = summary[(summary["Window"] == window_name) & (summary["Group"] == group)]
            if sub.empty:
                continue
            print(f"\n=== {window_name}: {label} ({int(sub['Assets tested'].iloc[0])} tested) ===")
            show = pd.DataFrame({
                "Lookback": sub["Lookback (months)"].astype(int),
                "Beats B&H (no cost)": sub["Rule beats B&H (no cost)"].astype(int),
                "Beats B&H (after cost)": sub["Rule beats B&H (after cost)"].astype(int),
                "Avg gap p.a. (after cost)": sub["Avg annualised gap (after cost)"].map("{:+.1%}".format),
                "B&H return/risk": sub["B&H avg return per risk"].map("{:.2f}".format),
                "Rule return/risk": sub["Rule avg return per risk"].map("{:.2f}".format),
                "Smaller drawdown": sub["Rule smaller drawdown"].astype(int),
                "Avg switches": sub["Avg switches"].map("{:.0f}".format),
            })
            print(show.to_string(index=False))
        skipped = [t for t in not_tested[window_name] if t not in INDEX_TICKERS]
        if skipped:
            print(f"Not tested in {window_name} (not enough history): {', '.join(skipped)}")
    if failed:
        print(f"\nFailed to download: {', '.join(failed)}")
    print("Excluded (too little history): SPCX, ANT")

    # One combined chart: average annualised gap (rule minus buy-and-hold) by lookback
    windows_present = [w for w in WINDOWS if not summary[summary["Window"] == w].empty]
    fig, axes = plt.subplots(1, len(windows_present), figsize=(5.5 * len(windows_present), 5), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(LOOKBACKS))
    for ax, window_name in zip(axes, windows_present):
        for offset, (group, label) in zip([-0.2, 0.2], GROUP_LABELS.items()):
            sub = summary[(summary["Window"] == window_name) & (summary["Group"] == group)]
            if sub.empty:
                continue
            sub = sub.set_index("Lookback (months)").reindex(LOOKBACKS)
            ax.bar(x + offset, sub["Avg annualised gap (after cost)"] * 100, width=0.4, label=label)
        n_stocks = results[(results["Window"] == window_name) & (results["Group"] == "Stock")]["Ticker"].nunique()
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{L} month" + ("s" if L > 1 else "") for L in LOOKBACKS])
        ax.set_title(f"{window_name} ({n_stocks} stocks)")
        ax.set_xlabel("Rule lookback")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Rule minus buy-and-hold, after costs,\naverage annualised return (% points)")
    axes[0].legend()
    fig.suptitle("Momentum rule vs buy-and-hold: below zero means the rule did worse")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "robustness_comparison.png", dpi=150)
    print("\nSaved robustness_all_results.csv, robustness_summary.csv and robustness_comparison.png")
    plt.show()


if __name__ == "__main__":
    main()