# Equity residual reversal

A stock closes down 4% while its peers are flat. How much of that decline should a reversal trade buy? This study compares two ways to rank the move. The first subtracts the sector return. The second estimates the stock's market and sector exposures, then scales the unexplained move by its usual volatility.

Across 30 stocks, the simple sector ranking earned **8.01% before costs**, against **3.48%** for the regression. At 5 basis points per dollar traded, both lost money. The regression had the smaller gross return and turned over more capital.

## The trade

The universe contains ten health care stocks, ten industrials and ten utilities. At each close, the model fits a regression using the previous 60 sessions. Each stock's sector return excludes the stock itself. A separate 12-stock basket supplies the market factor.

Within each sector, the portfolio buys the biggest loser by score and shorts the biggest winner. Orders are sized at the signal close, filled at the next open and unwound three opens later. Closing prices determine the share counts, so a gap overnight can change the dollars invested. Three staggered portfolios can be open at once. Orders in the same stock are netted before costs.

## Results

Cumulative returns from January 5, 2016 through September 1, 2017, including liquidation:

| Metric | Regression residual | Sector-relative return |
|---|---:|---:|
| Before costs | +3.48% | +8.01% |
| At 2 bp per dollar traded | −0.66% | +3.89% |
| At 5 bp per dollar traded | −6.57% | −1.99% |
| Maximum drawdown at 5 bp | −8.98% | −5.98% |
| Average daily turnover at 5 bp | 48.67% | 46.31% |

![Net portfolio value and drawdown at five basis points per dollar traded](results/performance.png)

**Turnover explains why the gross return was hard to capture.** The residual portfolio traded about 49 cents per dollar of equity each session. At 5 bp per dollar traded, that costs roughly 2.43 bp of equity per session. The simpler rule also finished ahead in both parts of the sample, returning +1.03% against −1.10% in 2016 and −2.99% against −5.53% through September 1, 2017. The average daily gap was 1.14 bp in the benchmark's favor. A paired block bootstrap put the 95% interval for residual minus benchmark at −2.58 to +0.24 bp.

[Cost scenarios](results/cost_sensitivity.csv) · [Calendar-period returns](results/periods.csv) · [Risk and exposure](results/summary.csv)

## What happened after earnings?

Johnson & Johnson offers a way to look behind the ranks. After its October 2016 release, the stock's residual was 8.80 standard deviations below its fitted return. Buying at the next open would have lost another 1.42% over three sessions. After the January 2017 release, a smaller negative surprise (−2.71 standard deviations) was followed by a 1.31% gain. Across seven releases, three moves reversed direction and four continued.

Those seven dates cover one issuer. The other 29 stocks enter the portfolio comparison with their earnings status marked unknown. The case study gives context for individual trades. Testing whether earnings systematically weaken reversal would require verified event histories across the universe.

[All seven observations](results/earnings_cases.csv) · [Release sources](examples/earnings.csv)

## Reproduce

From the repository root with Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m reversal.stocknet
python -m reversal.research --events examples/earnings.csv
python -m unittest discover -s tests -v
```

The first run downloads 42 price histories from a pinned StockNet revision. The notebook and saved results can be viewed directly on GitHub. The backtest assumes fills at the opening print, short availability and zero financing. The fixed historical universe and short evaluation window limit how far the results generalize.

[Research notebook](notebooks/reversal_study.ipynb) · [Methods and data fields](METHODS.md) · [StockNet archive](https://github.com/yumoxu/stocknet-dataset/tree/330708b5ddc359961078bef469f43f48992fd6e4/price/raw) · [Xu and Cohen, 2018](https://aclanthology.org/P18-1183/)
