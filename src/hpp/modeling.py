"""Shared helpers for preparing model inputs, trend adjustment, and scoring."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from hpp import config

FEATURES = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES


def prepare(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Select model features and give categorical columns a fixed encoding."""
    X = df[FEATURES].copy()
    for col, cats in categories.items():
        X[col] = pd.Categorical(X[col].astype(str), categories=cats)
    return X


def monthly_trend(df: pd.DataFrame) -> float:
    """Market-wide monthly log-price trend, from OLS with size and zip code controls.

    Tree models cannot extrapolate a time trend. Removing this trend from the target
    before training, then adding it back at prediction time, lets the model carry the
    trend forward to months it has not seen.
    """
    m = smf.ols("log_price ~ np.log(house_size) + bath + sale_month_index + C(zip_code)",
                data=df).fit()
    return float(m.params["sale_month_index"])


def dollar_metrics(y_log_true, y_log_pred) -> dict:
    """Score log-price predictions back on the dollar scale."""
    y, p = np.exp(y_log_true), np.exp(y_log_pred)
    return {
        "MAE_$": float(mean_absolute_error(y, p)),
        "RMSE_$": float(np.sqrt(mean_squared_error(y, p))),
        "MAPE_%": float(np.mean(np.abs(p - y) / y) * 100),
        "median_APE_%": float(np.median(np.abs(p - y) / y) * 100),
        "R2_log": float(r2_score(y_log_true, y_log_pred)),
        "R2_$": float(r2_score(y, p)),
    }
