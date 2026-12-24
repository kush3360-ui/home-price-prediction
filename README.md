# North Atlanta home price prediction: Forsyth, Fulton & Gwinnett counties

An end-to-end machine learning project that predicts home sale prices in three metro Atlanta counties, then uses the model to screen active listings for homes priced below their estimated value. It covers a data pipeline that filters a 2.2-million-row national dataset, statistical inference on what drives price, a tuned gradient boosting model with calibrated price ranges, and a web app deployed to the cloud.

**Live app:** [home-price-prediction.streamlit.app](https://home-price-prediction-njgsquv4szpygwahbcvvhw.streamlit.app/)

![Model comparison](reports/figures/05_model_comparison.png)

## Results at a glance

| | |
|---|---|
| Data | 5,305 sold homes (Oct 2021 to Apr 2022) and 6,025 active listings, filtered from 2.2M national realtor.com records |
| Evaluation | Trained on sales through March 2022, graded on 1,526 **April 2022** sales it never saw |
| Final model | LightGBM with a market trend adjustment, tuned with grouped cross-validation |
| Accuracy | Mean absolute error **$90K**, 55% lower than a zip code median baseline. Half of estimates within **11.4%** of the sale price. R² 0.85 (log price) |
| Uncertainty | Conformalized quantile regression gives an 80% range per home. It held the true price 78% of the time on April sales |
| Statistics | Prices rose **2.0% per month** (95% CI 1.5% to 2.5%) holding size and location fixed. Fulton sells for $59/sqft more than Gwinnett at the median |
| Listing screen | 509 active listings ask less than the bottom of their 80% range |

Full write-ups: [statistical analysis](reports/stats_summary.md) · [model report](reports/model_report.md) · [listing screen CSV](reports/listing_screen.csv)

## What's in the project

**1. Data pipeline** (`make data`)
- `ingest.py` downloads the national USA Real Estate Dataset (2.2M realtor.com records, 179 MB) and a US zip code database, and verifies their SHA-256 checksums. **DuckDB** scans the national CSV and keeps only the zip codes in the three counties, writing a small **Parquet** extract. That extract is committed, so the rest of the pipeline and CI run without the large download.
- `validate.py` applies data quality rules (required fields, valid ranges for price, beds, baths, size and price per sqft, lots over 50 acres, duplicates). It logs how many rows each rule removed to `reports/data_quality.json`.
- `sql/features.sql` builds features in DuckDB: zip code location, population density, distance to downtown Atlanta, size per bedroom, a missing lot flag, the sale month, and the time-based train/holdout split.

**2. Statistical analysis** (`make stats`, training period only)
- Kruskal-Wallis and Bonferroni-corrected pairwise Mann-Whitney tests on price per sqft across the counties, with bootstrap confidence intervals
- Multiple regression of log price with zip code fixed effects and heteroskedasticity-robust (HC3) standard errors. It measures the size elasticity (+0.64% price per 1% more living area), the value of an extra bathroom, and the monthly market trend
- Diagnostics: Breusch-Pagan test, variance inflation factors, residual and Q-Q plots

**3. Machine learning** (`make train`)
- Models: zip code median baseline, ridge regression, random forest, and LightGBM tuned with randomized search.
- **No leakage:** cross-validation uses `GroupKFold` by property, and the final grade is on a later month, the way the model would actually be used.
- **Trend adjustment:** prices climbed about 2% a month during the 2022 boom. Tree models can't extend a trend into an unseen month, so plain LightGBM priced April homes 2.5% too low. The final model learns prices net of the market trend (estimated by OLS on training data) and adds it back when predicting, which removed the bias.
- **Explainability:** SHAP values show which features (living area, location, bathrooms) drive each estimate.
- **Calibrated uncertainty:** quantile LightGBM models, conformalized on the latest training months, give 80% price ranges.

**4. Listing screen** (`make screen`)
- Scores every active listing and ranks it by asking price divided by the model's estimate, within its county. Low ratios flag homes to research: some are bargains, others are fixer-upper, auction or data-entry cases.

**5. Cloud app** (`make app`)
- A Streamlit app with two tabs: estimate any home from its zip code, size, beds, baths and lot, with the 80% range and the features that pushed the estimate up or down; and a filterable listing screen.
- Models are saved as native LightGBM text files rather than pickles, so the deployed app doesn't depend on matching Python or scikit-learn versions.

**6. Engineering**
- Unit tests for the validation rules, the DuckDB feature SQL, the metrics, and a smoke test of the saved model (`make test`)
- GitHub Actions CI runs the pipeline, the statistics and the tests on every push

## Figures

| | |
|---|---|
| ![](reports/figures/03_price_map.png) | ![](reports/figures/02_price_per_sqft_by_county.png) |
| ![](reports/figures/06_predicted_vs_actual.png) | ![](reports/figures/10_listing_screen.png) |

## Run it yourself

Requires Python 3.10 or later.

```bash
git clone https://github.com/kush3360-ui/home-price-prediction.git
cd home-price-prediction
make setup        # virtual environment + dependencies
make all          # pipeline -> statistics -> training (about 2 minutes) -> listing screen -> tests
make app          # opens the app at http://localhost:8501
```

To rebuild the three-county extract from the national file: `PYTHONPATH=src .venv/bin/python -m hpp.ingest --force`.

## Deploy the app (Streamlit Community Cloud, free)

1. Make this repository public (or grant Streamlit access to private repos).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose **Create app**.
3. Repository `kush3360-ui/home-price-prediction`, branch `main`, main file `app/streamlit_app.py`. Under advanced settings pick Python 3.12.
4. Deploy, then paste the app URL at the top of this README.

## Project layout

```
data/raw/            three-county extracts (Parquet listings, zip code table)
sql/features.sql     DuckDB feature engineering
src/hpp/             ingest, validate, features, stats_analysis, train, score_listings, predict
app/                 Streamlit app
models/              trained LightGBM models + metadata
reports/             data quality log, statistical analysis, model report, listing screen, figures
tests/               pytest suite
```

## Data and limitations

- **Sales and listings:** [USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset) by Ahmed Shahriar Sakib (realtor.com data), via a public GitHub mirror. Sold homes cover October 2021 to April 2022.
- **Zip codes:** [simplemaps US Zip Codes Database](https://simplemaps.com/data/us-zips) (free tier, CC BY 4.0). Each zip code is assigned to its primary county.
- The dataset has no year built, property type or exact address, so the model uses beds, baths, living area, lot size and zip code location. Fulton is the hardest county to predict (13.6% median error) because it has the widest spread of prices per square foot. Gwinnett is the easiest (8.7%).
- Estimates are in April 2022 dollars. The listing snapshot was collected later, so the screen compares listings with each other rather than claiming exact dollar discounts.
