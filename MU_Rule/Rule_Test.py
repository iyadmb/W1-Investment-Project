"""Test the rule "hold the stock this month if it rose last month, otherwise sit in cash"
against buy-and-hold on one stock, monthly, from 2020 to present.

Setup:
    pip install yfinance pandas matplotlib

Usage:
    python rule_backtest.py

Maths (t = month):
    r_t     = P_t / P_(t-1) - 1               monthly return
    w_t     = 1 if r_t > 0 else 0             1 = in the stock, 0 = in cash
    s_(t+1) = w_t * r_(t+1)                   rule return (last month's result sets this month's position)
    Growth  = prod(1 + x_t) - 1               x_t = r_t (buy-and-hold) or s_t (rule)

Assumptions: no transaction costs, cash earns 0%, prices adjusted for splits and dividends.
"""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

TICKER = "MU"
DATA_START = "2019-11-01"      # two extra months so the first signal exists for Jan 2020
ANALYSIS_START = "2020-01-01"  # first month whose return is counted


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
        raise RuntimeError(f"No data returned for {ticker}.")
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


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    years = len(df) / 12
    rows = {}
    for name, col in [("Buy-and-hold", "r"), ("Rule", "s")]:
        x = df[col]
        total = float((1 + x).prod() - 1)
        rows[name] = {
            "Total growth": f"{total:+.1%}",
            "Annualised": f"{(1 + total) ** (1 / years) - 1:+.1%}",
            "Monthly volatility": f"{x.std():.1%}",
            "Max drawdown": f"{max_drawdown(x):.1%}",
            "Best month": f"{x.max():+.1%}",
            "Worst month": f"{x.min():+.1%}",
        }
    return pd.DataFrame(rows).T


def main() -> None:
    prices = get_month_end_prices(TICKER)
    df = run_backtest(prices)

    in_stock = int(df["Position"].sum())
    in_cash = len(df) - in_stock

    # Sanity check: buy-and-hold must equal last price / starting price - 1 (telescoping).
    start_price = prices.shift(1).loc[ANALYSIS_START:].iloc[0]
    check = prices.iloc[-1] / start_price - 1
    assert np.isclose(df["Buy&Hold growth"].iloc[-1], check), "Buy-and-hold check failed"

    print(f"\n{TICKER}: {df.index[0]:%b %Y} to {df.index[-1]:%b %Y} ({len(df)} months)")
    print(f"Rule: in the stock {in_stock} months, in cash {in_cash} months\n")
    print(summarise(df).to_string())

    out = df[["Price", "r", "Position", "s", "Buy&Hold growth", "Rule growth"]].copy()
    out.columns = ["Price", "Return", "Position (1=stock, 0=cash)", "Rule return",
                   "Buy&Hold growth", "Rule growth"]
    out.index.name = "Date"
    out.to_csv(f"{TICKER}_rule_backtest.csv")
    print(f"\nSaved {TICKER}_rule_backtest.csv")

    ax = (df[["Buy&Hold growth", "Rule growth"]] * 100).plot(figsize=(10, 5))
    ax.set_title(f"{TICKER}: momentum rule vs buy-and-hold")
    ax.set_ylabel("Cumulative growth (%)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{TICKER}_rule_backtest.png", dpi=150)
    print(f"Saved {TICKER}_rule_backtest.png")
    plt.show()


if __name__ == "__main__":
    main()