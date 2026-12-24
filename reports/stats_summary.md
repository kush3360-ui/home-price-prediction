# Statistical analysis: Forsyth, Fulton and Gwinnett counties

Training period sales only (n = 3,779, October 2021 to March 2022).

## 1. Do the three counties price homes differently?

| County | Sales | Median price | Median $/sqft |
|---|---|---|---|
| Forsyth | 330 | $459,450 | $185 |
| Fulton | 2,572 | $365,000 | $226 |
| Gwinnett | 877 | $386,000 | $167 |

Kruskal-Wallis test on price per sqft: H = 530.2, p = 7.4e-116. Pairwise Mann-Whitney tests, Bonferroni-corrected for 3 comparisons:

- Forsyth vs. Fulton: median $/sqft difference $-41 (95% bootstrap CI $-49 to $-32), adjusted p = 2.3e-23
- Forsyth vs. Gwinnett: median $/sqft difference $18 (95% bootstrap CI $10 to $25), adjusted p = 1.6e-09
- Fulton vs. Gwinnett: median $/sqft difference $59 (95% bootstrap CI $52 to $64), adjusted p = 1.4e-106

**Living area vs. price** (all counties): Spearman rho = 0.754, p < 1e-300

## 2. Multiple regression: log(price) with zip code fixed effects

OLS with heteroskedasticity-robust (HC3) standard errors, n = 3,779, R-squared = 0.809, adjusted = 0.806. 53 zip code dummies are included but not shown.

| Term | Coef. | 95% CI | p-value | Effect on price |
|---|---|---|---|---|
| `np.log(house_size)` | 0.6448 | [0.5977, 0.6919] | 2.7e-158 | +1% living area -> +0.64% price |
| `bed` | -0.0147 | [-0.0287, -0.0008] | 0.038 | -1.5% per extra bed, same total size |
| `bath` | 0.1027 | [0.0879, 0.1176] | 6.7e-42 | +10.8% per extra bath, same total size |
| `log_lot` | 0.0817 | [0.0708, 0.0926] | 4.1e-49 | +1% lot size -> +0.08% price |
| `lot_missing` | -0.0503 | [-0.0875, -0.0130] | 0.0082 | -4.9% when no lot size is listed |
| `sale_month_index` | 0.0197 | [0.0146, 0.0248] | 4.6e-14 | +1.99% per month (market trend) |

- Breusch-Pagan test: LM = 365, p = 9.6e-46. Residual variance is not constant, so HC3 robust standard errors are used.
- Largest VIF among numeric predictors: house_size = 4.1.

**Reading it:** within the same zip code, a home with 10% more living area sells for about 6.3% more. Holding size and location fixed, prices rose about 2.0% per month (95% CI 1.5% to 2.5%) between October 2021 and March 2022, which matches the 2022 housing boom.

## Figures

![](figures/01_price_distribution.png)
![](figures/02_price_per_sqft_by_county.png)
![](figures/03_price_map.png)
![](figures/04_ols_diagnostics.png)
