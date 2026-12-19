# Model results

Trained on 16,840 sales before 2015-03-01; graded on 4,750 later sales.
Cross-validation: 5-fold GroupKFold by house id inside the training period.

| Model | CV RMSE (log) | Holdout MAE | Holdout median error | Holdout R² (log) |
|---|---|---|---|---|
| Zip code median (baseline) | n/a | $157,899 | 20.0% | 0.509 |
| Ridge regression | 0.1729 | $79,332 | 10.8% | 0.866 |
| Random forest | 0.1692 | $78,529 | 10.2% | 0.868 |
| LightGBM (tuned) | 0.1524 | $68,071 | 9.1% | 0.892 |

The tuned LightGBM model cuts mean absolute error by 57% versus the zip code baseline. Half of its holdout predictions land within 9.1% of the actual sale price.

## Prediction intervals

Conformalized quantile regression gives an 80% interval. On the holdout set it contained the actual price 74.0% of the time, with a median width of $153,916.

## Drift: the market moved after training

Average holdout error by month (positive means homes sold for more than predicted):

| Month | Bias |
|---|---|
| 2015-03 | +3.4% |
| 2015-04 | +5.7% |
| 2015-05 | +7.6% |

Tree models cannot extrapolate a time trend, and the training period ends in winter, so they under-predict the spring 2015 market by a growing margin. That bias is why the interval covers fewer homes than its 80% target. In production the fix is to retrain monthly or add an external market index (for example the Case-Shiller Seattle index) as a feature.

## Tuned LightGBM settings

```json
{
  "colsample_bytree": 0.5599326836668415,
  "learning_rate": 0.021757809571287718,
  "min_child_samples": 24,
  "n_estimators": 1797,
  "num_leaves": 46,
  "reg_lambda": 0.1188946976953047,
  "subsample": 0.881207583558071,
  "subsample_freq": 1
}
```

## Figures

![](figures/05_model_comparison.png)
![](figures/06_predicted_vs_actual.png)
![](figures/07_shap_importance.png)
![](figures/08_shap_beeswarm.png)
![](figures/09_prediction_intervals.png)
