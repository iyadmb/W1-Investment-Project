"""Test the rule "hold the stock this month if it rose last month, otherwise sit in cash"
against buy-and-hold on 18 large-cap US stocks, monthly, from 2020 to present.

SpaceX (SPCX) and Anthropic (ANT) are excluded: they listed in June and November 2026,
so there isn't enough history to test.

Setup:
    pip install yfinance pandas matplotlib

Usage:
    python Stock_Rule.py

Outputs (saved next to this script):
    stock_results/<TICKER>_rule_backtest.csv   monthly detail for each stock
    summary_all_stocks.csv                     one row per stock, for comparing them
    all_stocks_comparison.png                  one combined chart

Maths (t = month):
    r_t     = P_t / P_(t-1) - 1               monthly return
    w_t     = 1 if r_t > 0 else 0             1 = in the stock, 0 = in cash
    s_(t+1) = w_t * r_(t+1)                   rule return (last month's result sets this month's position)
    Growth  = prod(1 + x_t) - 1               x_t = r_t (buy-and-hold) or s_t (rule)

Assumptions: no transaction costs, cash earns 0%, prices adjusted for splits and dividends.
"""

from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

DATA_START = "2019-11-01"      # two extra months so the first signal exists for Jan 2020
ANALYSIS_START = "2020-01-01"  # first month whose return is counted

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
}

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "stock_results"
RESULTS_DIR.mkdir(exist_ok=True)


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


def run_backtest(prices: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"Price": prices})
    df["r"] = df["Price"].pct_change()                  # r_t
    df["w"] = (df["r"] > 0).astype(int)                 # w_t
    df["Position"] = df["w"].shift(1)                   # position held during month t is w_(t-1)
    df["s"] = df["Position"] * df["r"]                  # s_t = w_(t-1) * r_t

    df = df.loc[ANALYSIS_START:].copy()
    df["Buy&Hold growth"] = (1 + df["r"]).cumprod() - 1
    df["Rule growth"] = (1 + df["s"]).cumprod() - 1
    return df


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def stats(returns: pd.Series, years: float) -> dict:
    total = float((1 + returns).prod() - 1)
    return {
        "total": total,
        "annualised": (1 + total) ** (1 / years) - 1,
        "volatility": float(returns.std()),
        "drawdown": max_drawdown(returns),
    }


def main() -> None:
    summary_rows, failed = [], []

    for ticker, name in TICKERS.items():
        try:
            prices = get_month_end_prices(ticker)
            df = run_backtest(prices)

            # Sanity check: buy-and-hold must equal last price / starting price - 1.
            start_price = prices.shift(1).loc[ANALYSIS_START:].iloc[0]
            check = prices.iloc[-1] / start_price - 1
            assert np.isclose(df["Buy&Hold growth"].iloc[-1], check), "buy-and-hold check failed"
        except Exception as exc:  # keep going if one stock fails
            print(f"{ticker}: skipped - {exc}")
            failed.append(ticker)
            continue

        years = len(df) / 12
        bh = stats(df["r"], years)
        rule = stats(df["s"], years)
        in_stock = int(df["Position"].sum())

        out = df[["Price", "r", "Position", "s", "Buy&Hold growth", "Rule growth"]].copy()
        out.columns = ["Price", "Return", "Position (1=stock, 0=cash)", "Rule return",
                       "Buy&Hold growth", "Rule growth"]
        out.index.name = "Date"
        out.to_csv(RESULTS_DIR / f"{ticker}_rule_backtest.csv")

        summary_rows.append({
            "Ticker": ticker,
            "Company": name,
            "Months": len(df),
            "Months in stock": in_stock,
            "Months in cash": len(df) - in_stock,
            "Buy&Hold total growth": bh["total"],
            "Rule total growth": rule["total"],
            "Buy&Hold annualised": bh["annualised"],
            "Rule annualised": rule["annualised"],
            "Buy&Hold volatility": bh["volatility"],
            "Rule volatility": rule["volatility"],
            "Buy&Hold max drawdown": bh["drawdown"],
            "Rule max drawdown": rule["drawdown"],
            "Rule beats buy-and-hold": rule["total"] > bh["total"],
        })
        print(f"{ticker}: done ({len(df)} months)")

    if not summary_rows:
        raise RuntimeError("No data downloaded. Check your internet connection.")

    summary = pd.DataFrame(summary_rows)
    summary.round(4).to_csv(BASE_DIR / "summary_all_stocks.csv", index=False)

    # Printed overview
    n = len(summary)
    wins = int(summary["Rule beats buy-and-hold"].sum())
    lower_dd = int((summary["Rule max drawdown"] > summary["Buy&Hold max drawdown"]).sum())
    lower_vol = int((summary["Rule volatility"] < summary["Buy&Hold volatility"]).sum())
    avg_diff = (summary["Rule annualised"] - summary["Buy&Hold annualised"]).mean()

    print(f"\n{ticker_range()}")
    print(f"Rule beat buy-and-hold on total growth in {wins} of {n} stocks")
    print(f"Rule had a smaller max drawdown in {lower_dd} of {n} stocks")
    print(f"Rule had lower volatility in {lower_vol} of {n} stocks")
    print(f"Average annualised return, rule minus buy-and-hold: {avg_diff:+.1%}")
    if failed:
        print(f"Skipped: {', '.join(failed)}")
    print("Excluded (too little history): SPCX, ANT")

    # One combined chart: annualised return for each stock, both strategies
    plot_df = summary.sort_values("Buy&Hold annualised")
    y = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(y + 0.2, plot_df["Buy&Hold annualised"] * 100, height=0.4, label="Buy-and-hold")
    ax.barh(y - 0.2, plot_df["Rule annualised"] * 100, height=0.4, label="Rule")
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["Ticker"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Annualised return (%)")
    ax.set_title(f"Momentum rule vs buy-and-hold ({ANALYSIS_START[:4]} to present, monthly)")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "all_stocks_comparison.png", dpi=150)
    print("\nSaved summary_all_stocks.csv, all_stocks_comparison.png and stock_results/")
    plt.show()


def ticker_range() -> str:
    return f"Results for {len(TICKERS)} stocks, {ANALYSIS_START[:7]} to last completed month"


if __name__ == "__main__":
    main()