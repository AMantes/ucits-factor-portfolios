# UCITS factor portfolios

[![tests](https://github.com/AMantes/ucits-factor-portfolios/actions/workflows/tests.yml/badge.svg)](https://github.com/AMantes/ucits-factor-portfolios/actions/workflows/tests.yml)

A small Python package for European investors who want to combine UCITS factor ETFs (small-cap value, momentum, quality, minimum volatility, emerging markets and so on). It estimates what each fund is exposed to, turns those exposures into expected returns under premia you can change, and then finds the best mix for the objective you pick. The objectives are the highest long-run growth rate (Kelly), the highest Sharpe ratio, the lowest volatility, or equal risk across value, profitability and momentum. Finally it simulates final wealth against MSCI World, with a lognormal Monte Carlo and with a block bootstrap of 35 years of factor history.


## Quick start

```bash
git clone https://github.com/AMantes/ucits-factor-portfolios.git
cd ucits-factor-portfolios
python -m pip install -e ".[update,test]"     # numpy, pandas, scipy, matplotlib; yfinance and openpyxl for updates

python -m factorgrowth funds                                  # what is in the universe
python -m factorgrowth optimize                               # growth-optimal mix of the investable funds
python -m factorgrowth optimize --objective all               # growth, sharpe, min-variance and factor-parity side by side
python -m factorgrowth optimize --objective factor-parity --funds AVWS IWMO IS3Q JPGL WORLD
python -m factorgrowth optimize --max-weight 0.4 --cash --vol-cap 0.14
python -m factorgrowth evaluate AVWS=60 IWMO=40               # any mix: growth, loss against the optimum, odds of trailing
python -m factorgrowth simulate AVWS=60 IWMO=40 --years 10 20 30
python -m factorgrowth report --out outputs                   # everything: tables, figures, summary (about 10 seconds)
```

Python 3.10 or later. The package runs in place too (`python -m factorgrowth ...` from the repository root) if you prefer not to install it.

## The funds

The model covers 29 return series. Eighteen of them form the default `investable` universe, meaning UCITS ETFs that a European retail investor can buy on an exchange today. `python -m factorgrowth funds` prints the full list with tickers, costs and history.

| Code | Fund | Yahoo ticker | Series | History from |
|---|---|---|---|---|
| WORLD | iShares Core MSCI World | IWDA.L | MSCI World net index | 1990 |
| IWMO | iShares MSCI World Momentum | IWMO.L | index, live since Dec 2013 | 1994 |
| JPGL | JPMorgan Global Equity Multi-Factor | JPGL.L | index, ETF since Jul 2019 | 2001 |
| AVWS | Avantis Global Small Cap Value | AVWS.DE | fund, US proxy before Sep 2024 | 2019 |
| AVWC | Avantis Global Equity | AVWC.DE | fund, US proxy before Sep 2024 | 2019 |
| IUSN, IS3S, WVAL, IS3Q, IQQ0, QDVW, IFSW, ZPRXV | MSCI World small cap, value, quality, min vol, quality dividend, multifactor, small cap value | see `funds` | index | 1990 to 2010 |
| IS3N | iShares Core MSCI EM IMI | EIMI.L | index | 2001 |
| AVEM | Avantis Emerging Markets Equity | AVEM.L | fund, US proxy before Dec 2024 | 2019 |
| EMMV, 5MVL, FLXE | EM minimum volatility, EM value, EM multifactor | see `funds` | index | 2001 to 2002 |

Developed-market funds are regressed on five Fama-French developed factors, with AQR's HML Devil in place of HML: market (MKT), size (SMB), value (HMLD), profitability (RMW) and momentum (WML). Emerging-market funds are regressed on the five matching Fama-French emerging factors. The investment factor (CMA) is left out by default and can be switched on in the configuration.

## How it works

### 1. Factor loadings

For each fund $i$, the monthly return over one-month bills is regressed on the factors,

```math
r_{it} - r_{ft} = a_i + b_i' F_t + \varepsilon_{it}.
```

Standard errors are Newey-West with the lag rule $\lfloor 4(T/100)^{2/9} \rfloor$. For the short histories they are also checked with a stationary bootstrap (Politis and Romano, mean block of four months).

### 2. Expected returns

The expected annual return of fund $i$ over cash is

```math
\mu_i = b_i'\lambda - c_i + s_i ,
```

where $\lambda$ are the factor premia, $c_i$ is the all-in cost of the fund (ongoing charge, trading costs and withholding-tax leakage against the net index) and $s_i$ is a structural alpha (the intercept).

The premia are long-run arithmetic estimates with an assumed haircut for post-publication decay, 30% for size, value and profitability and 50% for momentum (McLean and Pontiff, 2016). These assumptions can be changed in `assumptions.toml`.

The regression intercept $a_i$ is not used as an estimate of future alpha. Instead $s_i$ gets a prior $N(0, \tau^2)$ with $\tau = 0.5\%$ a year, and is updated with an estimate $\hat s_i$ from live returns. For a fund's own NAV $\hat s_i = \hat a_i + c_i$. For an index series it is the intercept of the regression applied to the return difference against the benchmark of its block (MSCI World or MSCI EM IMI). With $\hat\sigma_i$ the standard error of $\hat s_i$,

```math
\mathrm{E}[s_i \mid \text{data}] = \frac{\tau^2}{\tau^2 + \hat\sigma_i^2}\,\hat s_i, \qquad
\mathrm{Var}[s_i \mid \text{data}] = \frac{\tau^2 \hat\sigma_i^2}{\tau^2 + \hat\sigma_i^2}.
```

This is the Bayesian approach of a fund's alpha from Baks, Metrick and Wachter (2001) and Pástor and Stambaugh (2002) in its simplest form. Setting $\tau = 0$ replaces the Bayesian alpha with a total costs only intercept.

### 3. Covariance

```math
\Sigma = B\,\Sigma_F\,B' + D, \qquad D = \mathrm{diag}(\sigma_\varepsilon)\,R\,\mathrm{diag}(\sigma_\varepsilon),
```

with $\Sigma_F$ the covariance of all ten factors, developed and emerging, estimated jointly from July 1991 onwards. $R$ is the correlation of the regression residuals, estimated pairwise over the months two funds share and repaired to be positive semi-definite. Residuals are allowed to correlate because funds from the same manager share stock selection.

### 4. Objectives

All portfolios are long-only and, unless cash is allowed, fully invested. Each objective accepts a universe, a cap per fund, and for the growth objective also cash, a volatility cap and a beta cap.

| Name | Objective |
|---|---|
| `growth` | maximises $g(w) = w'\mu - \tfrac12 w'\Sigma w$, the expected long-run growth rate of a rebalanced portfolio over cash (Kelly, 1956) |
| `sharpe` | maximises $w'\mu / \sqrt{w'\Sigma w}$, solved as the convex problem $\min y'\Sigma y$ subject to $\mu'y = 1,\ y \ge 0$, then $w = y/\mathbf 1'y$ |
| `min-variance` | minimises $w'\Sigma w$ |
| `factor-parity` | equal (or budgeted) risk across chosen factors, by default value, profitability and momentum. Among the portfolios that reach the target, it takes the one with the highest expected growth |

For factor parity, let $e = B_S'w$ be the portfolio's exposures to the chosen factors and $C$ their covariance. Factor $k$ contributes $e_k (C e)_k$ to the risk taken through those factors, and its share is

```math
\rho_k(w) = \frac{e_k\,(C e)_k}{\sum_{j \in S} e_j\,(C e)_j}, \qquad \rho_k(w) = \tfrac{1}{|S|} \ \text{for all } k \in S .
```

At the growth optimum every fund that is held has the same marginal growth $\mu_i - (\Sigma w^\ast)_i$. The package reports, for every fund that is left out, the extra expected return it would need in order to allocate a weight >0%.

### 5. Parameter uncertainty

Premia, loadings and alphas are redrawn 2,000 times:

* premia $\lambda \sim N(\bar\lambda, \Sigma_F / T_\lambda)$ with $T_\lambda = 35.9$ years, the sampling error of a long-sample mean;
* loadings $b_i \sim N(\hat b_i, m_i^2 V_i)$ with $V_i$ the Newey-West covariance, widened by $m_i = 1.5$ for the three Avantis funds;
* structural alphas from the posterior above.

Because $g$ is linear in $\lambda$ and $s$, the plug-in optimum also maximises mean growth across the draws, apart from a small term from loading uncertainty. Parameter uncertainty therefore matters only for an investor who also dislikes not knowing the parameters (Kan and Zhou, 2007). Each draw gives its own $(\mu, \Sigma)$. The draws are used to put bands around expected growth, to resample the optimum (as in Michaud, 1989), to find mixes that maximise a low quantile of growth, and to compute the chance of trailing the benchmark over a horizon $H$. Within a draw, realised growth over $H$ years is roughly $N(g, \sigma^2/H)$, so the probability of trailing is $\Phi(-\Delta\sqrt H/\omega)$, with $\Delta$ the gap in expected growth and $\omega$ the tracking error, averaged over draws.

### 6. Final wealth: Monte Carlo and block bootstrap

Terminal wealth is measured over cash (which earn the bills rate)

**Monte Carlo.** Given the inputs, log wealth after $T$ years is normal,

```math
\ln W_T \sim N\!\left(g\,T,\; w'\Sigma w\; T\right), \qquad \ln\frac{W_T^{P}}{W_T^{B}} \sim N\!\left((g_P - g_B)\,T,\; (w_P - w_B)'\Sigma(w_P - w_B)\; T\right).
```


**Block bootstrap.** Months of factor history (July 1991 onwards) are resampled with the stationary bootstrap, with a mean block length of 24 months. They are re-centred so that each factor earns the assumed premium with the haircut. Then fund returns are computed using the model's loadings, alphas and residual covariance, and compounded with monthly rebalancing.

## Results

These results come from `python -m factorgrowth report` on data through October 2026 for factors and November 2026 for ETFs, with the default assumptions and the investable universe.

| Objective | Portfolio | Expected growth over cash | Volatility | Sharpe |
|---|---|---|---|---|
| growth | AVWS 71%, IWMO 29% | 5.96% | 16.9% | 0.44 |
| sharpe | IWMO 54%, AVWS 33%, IQQ0 12% | 5.63% | 14.9% | 0.45 |
| min-variance | IQQ0 100% | 3.58% | 10.9% | 0.38 |
| factor-parity | IS3Q 43%, AVWS 40%, IWMO 17% | 5.06% | 15.0% | 0.41 |
| MSCI World | WORLD 100% | 3.60% | 14.7% | 0.32 |


![Entry gaps](docs/img/entry_gaps.png)

**Note that the curvuture is quite flat.** Any AVWS share between 50% and 90%, with the rest in IWMO, is within 0.05 points a year of the maximum. Averaging the optimum over the draws gives AVWS 41%, IWMO 33% and EM value 12%.

![Flat optimum](docs/img/flat_optimum.png)

Without a size premium the optimum moves to 78% IWMO. With the 1990 to 2026 sample means and no haircut it moves to 70% IWMO. Momentum stays in the max-growth portfolio as long as its premium is at least 2.3% a year (4.2% is assumed), and value as long as it is at least 0.3%.

The growth optimum is expected to beat MSCI World by 2.4 points a year (standard deviation across draws 1.1) with a tracking error of 7%. Even so, the chance of trailing it is 23% over five years, 16% over ten and 8% over thirty.

| Wealth relative to MSCI World | 5th pct | median | 95th pct | P(ahead) |
|---|---|---|---|---|
| Monte Carlo, 10 years | 0.84 | 1.27 | 1.91 | 83% |
| Bootstrap, 10 years | 0.78 | 1.25 | 2.17 | 77% |
| Monte Carlo, 30 years | 0.88 | 2.04 | 4.75 | 92% |
| Bootstrap, 30 years | 0.77 | 1.99 | 5.59 | 88% |


![Relative wealth](docs/img/relative_wealth.png)

## Updating

Two scripts append new months to the CSV files in `factorgrowth/data/`. Both need the `update` extra (`pip install -e ".[update]"`).

```bash
python scripts/update_factors.py --dry-run      # Fama-French developed and emerging factors, AQR HML Devil
python scripts/update_factors.py
python scripts/update_etf_returns.py --dry-run  # every fund with a `yahoo` ticker in assumptions.toml
python scripts/update_etf_returns.py --funds AVWS IWMO
```

`update_factors.py` downloads the developed and emerging five-factor files and the momentum files from Kenneth French's data library, plus AQR's monthly HML Devil (the global series). Only months after each series' last stored month are added, and the script prints the largest revision it sees on the months it already has. `--refresh` replaces the whole history with the providers' current version. Both providers revise their history from time to time, so the data checksum tests will then point at the revised months.

`update_etf_returns.py` downloads daily adjusted closes from Yahoo Finance, takes the last close of each complete month, converts EUR and GBP listings to US dollars, and appends the months after the last stored one. Several stored series are net indices without fund costs. For those, the fund's all-in cost is added back (cost/12 a month) so that the joined series stays consistent with how the model treats costs. Use `--no-gross-up` to switch that off. Before appending, the script compares the download with the stored series over the last 36 common months. A correlation well below 0.95 usually means a wrong ticker or currency. Every appended stretch is recorded in `factorgrowth/data/sources.csv`.

To add a fund, add a column of monthly total returns in USD (decimals) to `funds.csv`, a row to `sources.csv`, and a `[funds.CODE]` block with `block`, `series`, `cost` and optionally `yahoo`, `start` and `live_start` to your copy of the assumptions. Funds without a long history can be spliced to an index or a proxy, as the Avantis series are.

## Changing the assumptions

Everything the model assumes is in one file. `python -m factorgrowth init my_assumptions.toml` copies it, and every command accepts `--config my_assumptions.toml`.

| Section | What it sets |
|---|---|
| `[spec]` | regressors (`HMLD` or `HML` for value, add `CMA` if you want it), covariance window, benchmark |
| `[premia]`, `[haircut]` | factor premia and the multiplier applied to each |
| `[alpha]` | `tau`, the prior standard deviation of a fund's alpha beyond its costs |
| `[uncertainty]` | number of draws, seed, sampling error of the premia |
| `[universe]` | the `base` and `investable` lists, and which one is the default |
| `[objectives]` | default objective, parity factors and their minimum loading |
| `[simulation]` | horizons, bootstrap paths, mean block length |
| `[funds.CODE]` | type of series, cost, sample, live start, ticker |
| `[portfolios."name"]` | fixed mixes evaluated next to the optima |
| `[scenarios."name"]` | alternative assumptions, each listing only what differs from the base case |

## Python

```python
import factorgrowth as fg

data, cfg = fg.load_data(), fg.load_config()
model = fg.build_model(data, cfg)                       # loadings, premia, shrunk alphas, covariance

sol = fg.solve(model, "growth", "investable")           # or "sharpe", "min-variance", "factor-parity"
print(sol.describe(), sol.stats)
print(sol.info["entry_gaps"].sort_values().head())

mine = model.weights({"AVWS": 0.6, "IWMO": 0.4})
sim = fg.simulate(model, data, mine, horizons=(10, 30))  # Monte Carlo and bootstrap against MSCI World
print(sim.table)
```

`examples/quickstart.py` goes a bit further, with a custom regression window, a changed premium, a cap per fund and a ten-year outlook for a 50/50 mix.

## Repository layout

```
factorgrowth/
  data.py           loading the CSV files
  regress.py        OLS, Newey-West, stationary bootstrap, rolling and split-sample tools
  model.py          loadings, shrunk alphas and covariance, assembled into a Model
  optimize.py       the four objectives, caps, cash, entry gaps
  uncertainty.py    parameter draws, growth across draws, horizon outcomes, resampling
  simulation.py     lognormal Monte Carlo and block bootstrap of final wealth
  diagnostics.py    what the samples identify
  analysis.py       tables: portfolios, scenarios, break-even premia, flat-optimum ridge
  report.py         the full run, figures and summary
  updates.py        download, parsing and merge rules used by the update scripts
  assumptions.toml  every assumption
  data/             factors.csv, funds.csv, sources.csv
scripts/            update_factors.py, update_etf_returns.py
examples/           quickstart.py
tests/              97 tests
docs/img/           figures used in this README
```

## Tests

```bash
python -m pytest -q
```

The tests check the downloaded data. They also check the optimisers against closed-form solutions (two-asset Kelly, tangency and minimum-variance portfolios), confirm that factor parity reaches its target risk shares, and check that the Monte Carlo matches the lognormal formulas and the bootstrap matches the model's moments. The parsers of the update scripts are tested on small inline samples, so no network connection is needed.

## Data sources

* Fama-French developed and emerging market factors and momentum: Kenneth R. French, Data Library.
* HML Devil: AQR Capital Management, *The Devil in HML's Details: Factors, Monthly*.
* Fund and index returns up to October 2026, historical data stored in the uploaded spreadsheet (MSCI, J.P. Morgan, FTSE, STOXX and WisdomTree index series, Avantis and Dimensional fund NAVs, and Avantis UCITS proxies built from the US-listed funds). Later months come from Yahoo Finance. `factorgrowth/data/sources.csv` lists the source.


## References

* Asness, C. and A. Frazzini (2013). The devil in HML's details. *Journal of Portfolio Management* 39(4), 49–68.
* Baks, K., A. Metrick and J. Wachter (2001). Should investors avoid all actively managed mutual funds? *Journal of Finance* 56(1), 45–85.
* Daniel, K. and T. Moskowitz (2016). Momentum crashes. *Journal of Financial Economics* 122(2), 221–247.
* Fama, E. and K. French (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1–22.
* Fama, E. and K. French (2017). International tests of a five-factor asset pricing model. *Journal of Financial Economics* 123(3), 441–463.
* Kan, R. and G. Zhou (2007). Optimal portfolio choice with parameter uncertainty. *Journal of Financial and Quantitative Analysis* 42(3), 621–656.
* Kelly, J. (1956). A new interpretation of information rate. *Bell System Technical Journal* 35(4), 917–926.
* McLean, R. D. and J. Pontiff (2016). Does academic research destroy stock return predictability? *Journal of Finance* 71(1), 5–32.
* Michaud, R. (1989). The Markowitz optimization enigma: is "optimized" optimal? *Financial Analysts Journal* 45(1), 31–42.
* Newey, W. and K. West (1987, 1994). *Econometrica* 55(3), 703–708, and *Review of Economic Studies* 61(4), 631–653.
* Pástor, Ľ. and R. Stambaugh (2002). Mutual fund performance and seemingly unrelated assets. *Journal of Financial Economics* 63(3), 315–349.
* Politis, D. and J. Romano (1994). The stationary bootstrap. *Journal of the American Statistical Association* 89(428), 1303–1313.

## Licence

MIT for the code. See `LICENSE`.
