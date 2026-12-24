# Data dictionary and replication

The historical study used adjusted daily OHLC prices obtained through yfinance with auto adjustment enabled, from January 2012 through December 2025. Test dates span 3 January 2017 through 31 December 2025. Only aggregate outputs are published. The synthetic offline demo has different dates and returns.

## Input contract

Supply AAPL.csv, MSFT.csv, GOOGL.csv, AMZN.csv, TSLA.csv and QQQ.csv. Use a single header row. Date is YYYY-MM-DD. All stock files require consistently adjusted High, Low and Close. QQQ needs Close. Prices must be positive and dates unique. The loader intersects coverage and rejects calendar gaps across instruments. Use at least seven years to allow for indicator warm-up, training and evaluation. Price files remain local.

## Models

Features include 5- and 20-session returns, their spreads over QQQ, 14-session RSI, ATR divided by price, 20-session stock volatility, and QQQ return, volatility and 50-day moving-average indicator. Each calendar year uses the preceding five calendar years, subject to warm-up. Labels ending on or after the first test date are removed. The target equals one when the stock beats QQQ over the horizon. A tie in training class frequency defaults to zero.

LR uses standardized logistic regression, RF uses 300 trees with minimum leaf size five, and GB uses gradient boosting. The pooled model uses LR and a five-session target. Scores descend from rank one. Ties use alphabetical order. See [models.py](../src/models.py).

## Output fields

| File | Interpretation |
|---|---|
| 06_summary, 06_yearly | Accuracy, precision, recall and F1. Delta is accuracy minus training-majority baseline. Annual means have equal weight |
| 07_summary, rank_stats | Five-session forward return minus QQQ from the signal close, before costs |
| scenarios | Offset 0–4 and one-way cost 0, 5, 10 or 20 basis points. Primary setting uses offset zero and 10 bps |
| metrics, annual | CAGR using elapsed days over 365.25, daily Sharpe with zero risk-free rate and 252 sessions per year, peak-to-trough drawdown and calendar returns |
| rank_frequency, attribution | Rank occupancy at allocation dates and cumulative log gap by prior holding |
| loo | Omitted ticker, fixed original ranks or refitted model and gap against four-stock equal weight |
| random_summary | 5th, 50th and 95th percentiles of random CAGR and fraction of paths beaten |
| bootstrap | Mean daily paired log gap multiplied by 252. 5,000 circular resamples per block length. Holm correction within each set of four comparisons |
| regimes | Prior QQQ close at or above its 200-session average, or prior 20-session annualized volatility of at least 25%, evaluated separately |

Returns are decimals. NAV begins at one. Positions drift with prices. Each trade incurs a fee on gross notional, including entry and final liquidation. Rebalancing occurs every five sessions at the close following the signal. Final holdings may last fewer than five sessions. Fractional shares are allowed. There is no leverage, tax, separate spread or slippage model.

Daily NAV, forecasts, holdings, path-level simulations, rolling returns and rank correlations stay under outputs. The rolling windows use prior calendar anniversaries. Rank IC compares negative rank with ranked forward returns from signal or next close. The last execution window lacks a full five sessions and is excluded. Random selection and resampling use seed 1208.
