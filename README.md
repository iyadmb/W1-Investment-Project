# W1 Investment Project: does a simple momentum rule beat buy-and-hold?

A student research project testing one simple trading rule against buy-and-hold on large US stocks and the S&P 500, using monthly data in Python.

**The rule.** Hold the asset next month if its return over the last *L* months was positive, otherwise sit in cash. L = 1 is the original idea ("if it rose last month, hold it this month").

$$r_t = \frac{P_t}{P_{t-1}} - 1, \qquad m_t = \frac{P_t}{P_{t-L}} - 1, \qquad w_t = \begin{cases} 1 & m_t > 0 \\ 0 & \text{otherwise} \end{cases}, \qquad s_{t+1} = w_t \cdot r_{t+1}$$

The decision at the end of month *t* sets the position for month *t+1*, so the rule never uses information it couldn't have had at the time (no look-ahead bias).

## Headline findings

1. **On individual stocks, the rule usually lost to buy-and-hold.** On the 18 stocks over 2020 to present, the original 1-month rule beat buy-and-hold on only 1 stock (Meta), trailing by about 13 percentage points a year on average.
2. **On the S&P 500, a longer lookback gave about the same return with much smaller losses.** Over 2000 to present, a 12-month rule on SPY returned about 8.2% a year after costs, against 8.0% for buy-and-hold, while the worst peak-to-trough fall went from about -51% to about -20%.
3. **Most of the benefit was in crashes.** In 2007 to 2012 (which includes 2008) the rule beat buy-and-hold on the index at every lookback. In the 2020 to 2026 bull market it lost at every lookback.
4. **The 1-month rule was the worst version in the long windows.** In 2020 to present and 2000 to present it was the weakest lookback for both stocks and the index. It switches constantly, which costs money and gets whipsawed. The exception is 2007 to 2012 on individual stocks, where the short lookbacks did best and the 12-month one did worst.

## Results

Average annualised return of the rule minus buy-and-hold, in percentage points, after a 0.1% cost per switch. Negative means the rule did worse.

| Window | Assets | 1 month | 3 months | 6 months | 12 months |
|---|---|---|---|---|---|
| 2020 to present | 18 stocks | -13.2 | -9.3 | -7.8 | -7.3 |
| 2020 to present | S&P 500 (2 series) | -7.8 | -4.3 | -6.3 | -2.6 |
| 2007 to 2012 | 14 stocks (13 at 12 months) | +2.5 | +2.9 | -0.6 | -2.5 |
| 2007 to 2012 | S&P 500 (2 series) | +1.7 | +4.9 | +3.6 | +2.5 |
| 2000 to present | 12 stocks (11 at 12 months) | -6.0 | -3.9 | -3.4 | -3.6 |
| 2000 to present | S&P 500 (2 series) | -3.7 | -1.8 | -0.4 | +0.1 |

Return per unit of risk (annualised return divided by annualised volatility) and maximum drawdown are in `Rule_Robustness/robustness_summary.csv` and `robustness_all_results.csv`. The chart is `Rule_Robustness/robustness_comparison.png`.

**Why the rule looks calmer than it is.** Depending on the lookback, it sits in cash roughly 10 to 50% of the time, and cash has zero volatility, so volatility falls almost automatically. Return per unit of risk and drawdown are the fairer comparisons.

## Limitations

- **Survivorship bias.** The 18 stocks are today's largest US companies, so they are all past winners. This flatters buy-and-hold and makes any rule that sits out of the market look worse than it would on a neutral sample. The S&P 500 results are not affected by this.
- **The index results are really one test.** `^GSPC` and `SPY` track the same market, so "2 of 2" is one data point, not two. `^GSPC` is a price index without dividends, so `SPY` is the cleaner comparison.
- **The windows overlap.** 2007 to 2012 sits inside 2000 to present, and 2020 to present is part of it too, so these are not three independent tests.
- **Results depend on the window.** Buy-and-hold on the S&P 500 returned almost nothing over 2007 to 2012 because the window starts just before the crash, which makes the rule look good there.
- **Many settings were tried.** Four lookbacks and three windows were tested, and the best-looking combination is partly luck. The 12-month index result needs testing on data the rule has not seen, such as other markets or other periods, before relying on it.
- **Simplified costs.** A flat 0.1% per switch, no slippage, no tax, and cash earns 0%. Cash earned real interest in 2000 to 2001, 2007 and 2023 to 2025, so ignoring it slightly understates the rule.
- **Short history for some stocks.** Stocks without enough history for a window are skipped for that window, so the number of stocks differs by window. SpaceX (SPCX) and Anthropic (ANT) listed in 2026 and are excluded.

## Repository layout

| Folder | What it contains |
|---|---|
| `GOOG_Testrun` | First script: downloads daily GOOG prices from 2019 |
| `Monthly_Prices` | Downloads monthly prices from 2020 for 20 tickers into CSVs |
| `MU_Rule` | The 1-month rule tested on Micron alone, with a chart |
| `18_Stock_Rule` | The 1-month rule on 18 stocks, one CSV per stock plus a summary and chart |
| `Rule_Robustness` | Lookbacks of 1, 3, 6 and 12 months, three time windows, the S&P 500, costs and risk-adjusted returns |

## How to run

```
pip install -r requirements.txt
python Rule_Robustness/Rule_Robustness.py
```

Each script saves its outputs next to itself. Prices come from Yahoo Finance via `yfinance` and are adjusted for splits and dividends, so a re-run will give slightly different numbers as data updates. Python 3.10 or later is recommended.

## Disclaimer

This is a student research exercise on historical data. It is not investment advice, and past results do not predict future returns.
