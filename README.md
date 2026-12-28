# Order flow imbalance in CME crypto futures

Regressing same-bar mid-price changes on current and lagged order flow
imbalance (OFI) gave R² values of 53.4% in BTC, 53.1% in ETH, 28.1% in SOL
and 25.5% in XRP. None of the four next-bar forecasts reliably beat the
training mean.

![Same-bar fit and next-bar forecasts with 95% confidence intervals](results/fit.svg)

The left panel shows regressions fitted on the evaluation period. The right
shows next-bar R² using only prior OFI and coefficients fixed in training.
The 95% intervals come from 500 bootstrap samples of evaluation dates.

## Price impact by spread

XRP price impact was 2.69 times as large after wide spreads as after narrow
spreads. Slopes are in basis points per net contract of OFI. Bars are grouped
by the prior closing spread using terciles from the training period.

| Market | Bar pairs | Narrow | Middle | Wide | Interaction t |
|:-------|----------:|-------:|-------:|-----:|--------------:|
| BTC | 769 | 0.48 | 0.51 | 0.63 | 3.99 |
| ETH | 673 | 0.46 | 0.55 | 0.56 | 3.71 |
| SOL | 828 | 0.67 | 0.97 | 0.98 | 1.24 |
| XRP | 607 | 0.94 | 1.18 | 2.53 | 3.89 |

The t-statistic tests the OFI × spread interaction in a separate regression
with five-lag Newey-West standard errors.

## Data

Across the full histories, contract selection and quote filters retained
19.9M of 25.4M CME Globex TBBO records. The study uses the previous
active UTC day’s volume leader
and computes [Cont, Kukanov and Stoikov (2014)](https://doi.org/10.1093/jjfinec/nbt003)
OFI from best quotes sampled at trades.

Each bar closes at the first minute reaching 10% of the market’s median
daily dollar volume in training. Rolls and gaps over 30 minutes reset the bars.

Training covers 183 shared dates from 19 May to 18 Dec 2025. Evaluation
covers 123 shared dates from 19 Dec 2025 to 18 May 2026, with 2,877
adjacent bar pairs in total.

The [original run](results/run.json) used the single-file version of the code.

[Estimates](results/summary.csv) · [Bar sizes](results/scales.csv) ·
[Quarters](results/quarters.csv) · [Spreads](results/spreads.csv) ·
[Coverage](results/coverage.csv) · [Methods](results/methods.txt)

## Run

Python 3.10 or later. Tests and the figure run without market data.

```sh
python -m pip install -e ".[dev]"
python -m unittest discover -s tests
python -m flake8 crypto_ofi tests tools
python -m tools.figure
```

For a full run, put Databento GLBX.MDP3 files named
`glbx-mdp3-YYYYMMDD.tbbo.dbn.zst` in `data/btc_tbbo/`, `data/eth_tbbo/`,
`data/sol_tbbo/` and `data/xrp_tbbo/`. A ZIP of those folders also works.

```sh
python -m crypto_ofi data --scan
python -m crypto_ofi data --out runs
```

The output ZIP contains an HTML report, five CSVs, methods and a run manifest.
