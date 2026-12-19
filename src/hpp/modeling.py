"""Shared helpers for preparing model inputs and scoring predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from hpp import config

FEATURES = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES


def prepare(df: pd.DataFrame, zip_categories: list[str]) -> pd.DataFrame:
    """Select model features and give zipcode a fixed categorical encoding."""
    X = df[FEATURES].copy()
    X["zipcode"] = pd.Categorical(X["zipcode"].astype(str), categories=zip_categories)
    return X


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
