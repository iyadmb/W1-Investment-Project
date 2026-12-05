"""Download monthly price data (2020 to present) for 20 large-cap US stocks.

Setup:
    pip install yfinance pandas

Usage:
    python monthly_prices.py

Outputs:
    monthly_prices_2020_present.csv   one row per ticker per month
                                      (Ticker, Date, Open, High, Low, Close, Volume)
    monthly_close_wide.csv            month-end closes, one column per ticker
                                      (handy for charting in Google Sheets)

Note: SPCX (SpaceX) only began trading in June 2026 and ANT (Anthropic) in
November 2026, so those tickers only have rows from then on.
"""

from datetime import date

import pandas as pd
import yfinance as yf

START = "2020-01-01"

TICKERS = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "GOOG": "Alphabet (Class C)",
    "AMZN": "Amazon",
    "SPCX": "SpaceX",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "AVGO": "Broadcom",
    "LLY": "Eli Lilly",
    "BRK-B": "Berkshire Hathaway (Class B)",
    "ANT": "Anthropic",
    "WMT": "Walmart",
    "JPM": "JPMorgan Chase",
    "V": "Visa",
    "MU": "Micron Technology",
    "AMD": "AMD",
    "JNJ": "Johnson & Johnson",
    "XOM": "Exxon Mobil",
    "MA": "Mastercard",
}


def fetch_monthly(ticker: str, start: str = START) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=start,
        end=date.today().isoformat(),
        interval="1mo",
        auto_adjust=True,  # adjusted for splits and dividends
        progress=False,
    )
    if df.empty:
        return df

    # Newer yfinance versions return MultiIndex columns even for one ticker.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"
    df.insert(0, "Ticker", ticker)
    return df.reset_index()


def main() -> None:
    frames, failed = [], []

    for ticker in TICKERS:
        try:
            df = fetch_monthly(ticker)
        except Exception as exc:  # keep going if one ticker fails
            print(f"{ticker}: error - {exc}")
            failed.append(ticker)
            continue

        if df.empty:
            print(f"{ticker}: no data returned")
            failed.append(ticker)
            continue

        print(f"{ticker}: {len(df)} months")
        frames.append(df)

    if not frames:
        raise RuntimeError("No data downloaded. Check your internet connection.")

    long_df = pd.concat(frames, ignore_index=True)
    long_df.to_csv("monthly_prices_2020_present.csv", index=False)

    wide_df = long_df.pivot(index="Date", columns="Ticker", values="Close")
    wide_df = wide_df[[t for t in TICKERS if t in wide_df.columns]]
    wide_df.to_csv("monthly_close_wide.csv")

    print(f"\nSaved {len(long_df)} rows to monthly_prices_2020_present.csv")
    print("Saved month-end closes to monthly_close_wide.csv")
    if failed:
        print(f"No data for: {', '.join(failed)}")


if __name__ == "__main__":
    main()