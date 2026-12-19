# Statistical analysis

Training period sales only (n = 16,840, before 2015-03-01).

## 1. Group comparisons (raw, no controls)

**Waterfront vs. not** (n = 128 vs. 16,712)
- Median price $1,338,875 vs. $445,834; difference $893,041 (95% bootstrap CI $703,774 to $1,171,006)
- Welch t-test on log price: t = 16.88, p = 2.3e-34
- Mann-Whitney U: p = 1.1e-49

**Condition rating (1-5)**: Kruskal-Wallis H = 213.7, p = 4.3e-45

**Living area vs. price**: Spearman rho = 0.653, p < 1e-300

## 2. Multiple regression: log(price) with zip code fixed effects

OLS with heteroskedasticity-robust (HC3) standard errors, n = 16,840, R-squared = 0.887, adjusted = 0.886. 69 zip code dummies are included but not shown.

| Term | Coef. | 95% CI | p-value | Effect on price |
|---|---|---|---|---|
| `np.log(sqft_living)` | 0.4789 | [0.4622, 0.4957] | < 1e-300 | +1% size -> +0.48% price |
| `np.log(sqft_lot)` | 0.0655 | [0.0602, 0.0708] | 1.3e-129 | +1% size -> +0.07% price |
| `bedrooms` | -0.0168 | [-0.0214, -0.0123] | 4.7e-13 | -1.7% per unit |
| `bathrooms` | 0.0387 | [0.0313, 0.0461] | 1.5e-24 | +3.9% per unit |
| `grade` | 0.1071 | [0.1024, 0.1118] | < 1e-300 | +11.3% per unit |
| `condition` | 0.0535 | [0.0480, 0.0590] | 6.4e-81 | +5.5% per unit |
| `view` | 0.0704 | [0.0654, 0.0754] | 3.3e-166 | +7.3% per unit |
| `waterfront` | 0.4562 | [0.4052, 0.5072] | 8e-69 | +57.8% per unit |
| `house_age` | 0.0004 | [0.0002, 0.0005] | 0.00028 | +0.4% per 10 years |
| `was_renovated` | 0.0764 | [0.0592, 0.0937] | 3.8e-18 | +7.9% per unit |
| `sqft_basement` | -0.0001 | [-0.0001, -0.0001] | 2.9e-58 | -0.67% per 100 sqft (basement vs. above-ground) |
| `sale_month_index` | 0.0017 | [0.0007, 0.0027] | 0.0012 | +0.17% per month (market trend) |

- Breusch-Pagan test: LM = 1236, p = 5e-206. Residual variance is not constant, which is why HC3 robust errors are used.
- Largest VIF among numeric predictors: sqft_living = 4.8 (below 10, so multicollinearity is moderate).

**Reading it:** holding location and the other features fixed, waterfront homes sell for about 58% more, and each grade step adds about 11%. Once grade, size, age and zip code are controlled for, a renovation adds about 8%.

## Figures

![](figures/01_price_distribution.png)
![](figures/02_price_by_grade.png)
![](figures/03_price_map.png)
![](figures/04_ols_diagnostics.png)
