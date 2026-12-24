# Research note | When a strong backtest depends on one stock

## 1. Does the classifier add predictive value?

For AAPL, all nine combinations of model and horizon trailed a training-majority benchmark in mean annual accuracy. Five-day logistic regression came closest at 51.00% versus 53.06%. The annual gap was positive in two of nine test years. [Yearly diagnostics](../evidence/06_yearly.csv)

The pooled ranking task asks a different question. A stock can beat QQQ infrequently yet deliver large gains on a few days. A probability classifier has no direct objective for payoff size. The lowest-ranked stock had a 52.37% five-day win rate and a 0.695% mean excess return at the signal close. These overlapping observations cannot be compounded as trades. [Rank statistics](../evidence/rank_stats.csv)

## 2. What drove the reversal?

The lowest-ranked portfolio held TSLA at 237 out of 452 allocation signals. Its cumulative log return relative to equal weight was +0.450. Days entering with TSLA contributed +0.926, while the remaining days contributed −0.477. Grouping by the prior holding is a descriptive decomposition. [Attribution](../evidence/attribution.csv)

| Bottom 1 experiment | CAGR | Matched equal-weight CAGR | Gap in percentage points |
|---|---:|---:|---:|
| All five stocks | 41.64% | 34.73% | +6.91 |
| Exclude TSLA from existing ranks | 17.13% | 27.54% | −10.41 |
| Exclude TSLA and refit | 23.84% | 27.54% | −3.70 |

Refitting without MSFT instead raised CAGR to 71.99%. That range demonstrates universe sensitivity. Selecting the most favorable exclusion after inspecting results would introduce further selection bias. [All exclusions](../evidence/loo.csv)

## 3. Why do the statistical checks differ?

Bottom 1 exceeded 96.4% of 2,000 uniformly sampled single-stock paths on this fixed price history. Random paths share execution and fee rules, but their realized turnover, volatility and TSLA exposure can differ. [Random comparison](../evidence/random_summary.csv)

A paired circular block bootstrap asks whether the average log return difference against equal weight is distinguishable from zero. With 20-session blocks, the annualized difference was +5.01 percentage points. The 95% percentile interval was −18.13 to +28.34 points, with a two-sided p-value of 0.682. This log-return measure differs from the arithmetic gap between CAGRs. Results remained inconclusive using 5- and 60-session blocks. [Bootstrap table](../evidence/bootstrap.csv)

## 4. What should be tested next?

Across the 20 offset and fee combinations, Bottom 1 led on CAGR but never beat equal weight on Sharpe. Top 1 had a positive mean daily gap below the QQQ 200-day moving average and a negative gap above it. These subgroups were examined after seeing performance. [Sensitivity](../evidence/scenarios.csv) · [Market conditions](../evidence/regimes.csv)

Before testing a switching rule, freeze the thresholds, specify an exposure-matched comparison, use a point-in-time stock universe and reserve an untouched evaluation period. No claim of a repeatable trading edge follows from these data.
