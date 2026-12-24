# Does machine learning improve equity selection?

**A five-stock case study in model validation, portfolio risk and performance attribution.**

Python · pandas · scikit-learn · NumPy · Matplotlib | v1.0

The lowest-ranked stock earned **41.64% CAGR** in a 2017–2025 historical simulation. That headline hides a 65.46% drawdown. After removing Tesla and retraining, the same rule earned **23.84%**, below the four remaining stocks held at equal weights (**27.54%**).

![Historical strategy drawdowns and returns alongside the effects of removing each stock](docs/comparison.png)

## What would I recommend?

Keep equal weighting as the research benchmark. In this sample it delivered a higher Sharpe ratio than all four rank-based portfolios. The evidence does not justify deploying the ranking rule. A follow-up study should predefine its universe and test on fresh observations.

| Portfolio | CAGR | Maximum drawdown | Sharpe |
|---|---:|---:|---:|
| QQQ | 20.69% | −35.12% | 0.94 |
| Five-stock equal weight | 34.73% | −46.38% | 1.19 |
| Top 1 | 22.41% | −39.48% | 0.74 |
| Top 2 | 27.83% | −37.90% | 0.97 |
| Bottom 3 | 30.94% | −55.68% | 1.00 |
| Bottom 1 | 41.64% | −65.46% | 0.94 |
| TSLA buy and hold | 45.79% | −73.63% | 0.92 |

[Research findings](docs/research.md) · [Data dictionary and assumptions](docs/data.md) · [Historical summary tables](evidence/)

## Run locally

Use Python 3.12. From the repository root on macOS or Linux, run the synthetic study first. It generates the test fixtures with a fixed seed. The analysis runs offline after installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

The demo writes to `outputs/results/demo/`. To rerun on your own aligned daily prices, supply a directory containing the [six input files](docs/data.md). Historical runs write to `outputs/results/raw/`. Repeating a run replaces the same output files.

```bash
python src/run.py --prices /path/to/prices
```

To rebuild the README chart directly from the committed aggregate tables, run `python src/charts.py`. Historical prices are excluded from the repository. A fresh provider snapshot may change the reported numbers.

## How the study works

1. **Forecast.** Compare three classifiers over three horizons for AAPL relative to QQQ. Fit the scaler within the training window and remove labels reaching the test year.
2. **Rank.** Pool AAPL, MSFT, GOOGL, AMZN and TSLA to estimate the probability of beating QQQ over five sessions.
3. **Simulate.** Execute at the next close. Compare six portfolios over five starting offsets and four fee levels. Reconcile the primary daily NAV against a separate replay.
4. **Challenge the result.** Add a TSLA benchmark, remove each stock with and without refitting, simulate 6,000 random paths, and bootstrap paired differences.

The historical run used a fixed, retrospectively selected universe. The reverse-ranking hypothesis emerged after reviewing the data. Treat the findings as exploratory. All performance figures are simulated.
