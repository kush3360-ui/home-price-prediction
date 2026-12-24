# Model results

Trained on 3,779 sales from October 2021 to March 2022; graded on 1,526 sales from April 2022.
Cross-validation: 5-fold GroupKFold by property inside the training period.

| Model | CV RMSE (log) | Holdout MAE | Holdout median error | Holdout R² (log) |
|---|---|---|---|---|
| Zip code median (baseline) | n/a | $200,164 | 25.0% | 0.193 |
| Ridge regression | 0.2474 | $100,828 | 14.1% | 0.808 |
| Random forest | 0.2306 | $90,209 | 12.1% | 0.840 |
| LightGBM (tuned) | 0.2193 | $91,470 | 11.8% | 0.850 |
| **LightGBM + trend adjustment** | 0.2193 | $89,793 | 11.4% | 0.853 |

The final model cuts mean absolute error by 55% versus the zip code baseline. Half of its April 2022 predictions land within 11.4% of the actual sale price.

## Why the trend adjustment matters

Prices in these counties rose about 2.1% a month during the training period. A tree model can't extend that trend into a month it has never seen, so plain LightGBM predicted April 2022 prices 2.5% too low on average. Removing the market trend from the target before training, and adding it back when predicting, cut that average bias to +0.0%.

## Accuracy by county

| County | Holdout sales | MAE | Median error |
|---|---|---|---|
| Forsyth | 126 | $79,149 | 11.7% |
| Fulton | 899 | $114,092 | 13.6% |
| Gwinnett | 501 | $48,867 | 8.7% |

## Prediction intervals

Conformalized quantile regression gives an 80% interval. On April 2022 sales it contained the actual price 78.4% of the time, with a median width of $178,845.

## Tuned LightGBM settings

```json
{
  "cat_smooth": 1.9703407805697306,
  "colsample_bytree": 0.6955303037866204,
  "learning_rate": 0.015213743426653705,
  "min_child_samples": 13,
  "min_data_per_group": 11,
  "n_estimators": 1321,
  "num_leaves": 13,
  "reg_lambda": 0.00678838791242122,
  "subsample": 0.8270801311279966,
  "subsample_freq": 1
}
```

## Figures

![](figures/05_model_comparison.png)
![](figures/06_predicted_vs_actual.png)
![](figures/07_shap_importance.png)
![](figures/08_shap_beeswarm.png)
![](figures/09_prediction_intervals.png)
