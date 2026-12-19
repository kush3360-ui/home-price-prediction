# King County home price prediction

An end-to-end machine learning project that predicts home sale prices in King County, Washington (Seattle and its suburbs). It covers a reproducible data pipeline, statistical inference on what drives price, a tuned gradient boosting model with calibrated prediction ranges, and a web app deployed to the cloud.

**Live app:** _add your Streamlit Community Cloud link here after deploying (see below)_

![Model comparison](reports/figures/05_model_comparison.png)

## Results at a glance

| | |
|---|---|
| Data | 21,613 home sales, May 2014 to May 2015 (21,590 after validation) |
| Evaluation | Trained on sales before March 2015, graded on 4,750 **later** sales |
| Best model | LightGBM, tuned with grouped cross-validation |
| Accuracy | Mean absolute error **$68K**, 57% lower than a zip code median baseline. Half of predictions within **9.1%** of the sale price. R² 0.89 (log price) |
| Uncertainty | Conformalized quantile regression gives an 80% price range per home |
| Statistics | OLS with zip code fixed effects explains 89% of the variation in log price. Waterfront adds about 58%, each grade step about 11% |

Full write-ups: [statistical analysis](reports/stats_summary.md) · [model report](reports/model_report.md)

## What's in the project

**1. Data pipeline** (`make data`)
- `ingest.py` downloads the raw CSV and verifies its SHA-256 checksum, so every run starts from identical data.
- `validate.py` enforces a typed schema and data quality rules (valid ranges, sqft consistency, renovation year logic), logs how many rows each rule removed to `reports/data_quality.json`, and writes clean **Parquet**.
- `sql/features.sql` builds features in **DuckDB**, reading and writing Parquet directly: house age, years since last update, haversine distance to downtown Seattle, size relative to the 15 nearest neighbors, a sale month index, and the time-based train/holdout split.

**2. Statistical analysis** (`make stats`, training period only)
- Welch t-test, Mann-Whitney U, and a bootstrap confidence interval for the waterfront premium
- Kruskal-Wallis test across condition ratings, Spearman correlation for living area
- Multiple regression of log price with zip code fixed effects and heteroskedasticity-robust (HC3) standard errors, read as percentage effects
- Diagnostics: Breusch-Pagan test, variance inflation factors, residual and Q-Q plots

**3. Machine learning** (`make train`)
- Models: zip code median baseline, ridge regression (one-hot zip codes, log-scaled sizes), random forest, and LightGBM tuned with randomized search.
- **No leakage:** cross-validation uses `GroupKFold` by house id, because 177 sales are repeat sales of a home already in the data. The final grade is on a time-based holdout, the way the model would actually be used.
- **Explainability:** SHAP values show location (zip code, latitude, distance to downtown), living area, and construction grade drive most of the price.
- **Calibrated uncertainty:** quantile LightGBM models are conformalized on the latest training months to produce 80% price ranges.
- **Drift analysis:** the model under-predicts spring 2015 sales by 3% to 8% because prices rose after the training window ended, so the 80% range covered 74% of later sales. The model report explains why and how to fix it in production.

**4. Cloud app** (`make app`)
- A Streamlit app that prices any home from its zip code and features, shows the 80% range, and charts which features pushed the estimate up or down for that specific home.
- Models are saved as native LightGBM text files rather than pickles, so the deployed app does not depend on matching scikit-learn or Python versions.

**5. Engineering**
- Unit tests for the validation rules, the DuckDB feature SQL, the metrics, and a smoke test of the saved model (`make test`)
- GitHub Actions CI runs the pipeline, the statistics, and the tests on every push

## Figures

| | |
|---|---|
| ![](reports/figures/03_price_map.png) | ![](reports/figures/07_shap_importance.png) |
| ![](reports/figures/06_predicted_vs_actual.png) | ![](reports/figures/09_prediction_intervals.png) |

## Run it yourself

Requires Python 3.10 or later.

```bash
git clone https://github.com/kush3360-ui/home-price-prediction.git
cd home-price-prediction
make setup        # virtual environment + dependencies
make all          # pipeline -> statistics -> training (about 6 minutes) -> tests
make app          # opens the estimator at http://localhost:8501
```

Set `HPP_SEARCH_ITER=5` for a faster, less thorough tuning run.

## Deploy the app (Streamlit Community Cloud, free)

1. Make this repository public (or grant Streamlit access to private repos).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose **Create app**.
3. Repository `kush3360-ui/home-price-prediction`, branch `main`, main file `app/streamlit_app.py`. Under advanced settings pick Python 3.12.
4. Deploy, then paste the app URL at the top of this README.

## Project layout

```
data/raw/            source CSV (checksum-verified)
sql/features.sql     DuckDB feature engineering
src/hpp/             ingest, validate, features, stats_analysis, train, predict
app/                 Streamlit app
models/              trained LightGBM models + metadata
reports/             data quality log, statistical analysis, model report, figures
tests/               pytest suite
```

## Data

King County house sales, May 2014 to May 2015, originally published by King County and widely shared on Kaggle ("House Sales in King County, USA"). Prices are in 2014-2015 dollars, so estimates reflect that market rather than today's.
