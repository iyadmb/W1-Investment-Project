"""Download daily price data for Alphabet Class C (GOOG) from 2019 to today.

Setup:
    pip install yfinance pandas

Usage:
    python goog_prices.py
"""

from datetime import date

import pandas as pd
import yfinance as yf]

TICKER = "GOOG"
START = "2019-01-01"
OUTPUT = "goog_daily_2019_present.csv"


def fetch_prices(ticker: str = TICKER, start: str = START) -> pd.DataFrame:
    end = date.today().isoformat()
    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,  # prices adjusted for splits (incl. the 2022 20-for-1) and dividends
        progress=False,
    )

    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}. Check your connection or the ticker.")

    # Newer yfinance versions return MultiIndex columns even for one ticker; flatten them.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index.name = "Date"
    return df[["Open", "High", "Low", "Close", "Volume"]]


def main() -> None:
    df = fetch_prices()
    df.to_csv(OUTPUT)
    print(f"Saved {len(df)} rows ({df.index.min().date()} to {df.index.max().date()}) to {OUTPUT}")
    print(df.tail())


if __name__ == "__main__":
    main()