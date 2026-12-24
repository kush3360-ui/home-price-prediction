"""Load the saved models and price a single home. Used by the Streamlit app."""
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from hpp import config


@dataclass
class Home:
    zip_code: str
    house_size: int
    bed: int
    bath: float
    acre_lot: float | None = None


@lru_cache(maxsize=1)
def load(models_dir: Path = config.MODELS):
    meta = json.loads((models_dir / "metadata.json").read_text())
    zip_info = (pd.read_csv(models_dir / "zip_info.csv", dtype={"zip_code": str})
                .set_index("zip_code"))
    boosters = {k: lgb.Booster(model_file=str(models_dir / f"price_{k}.txt"))
                for k in ("model", "lower", "upper")}
    return meta, zip_info, boosters


def features_for(home: Home, meta: dict, zip_info: pd.DataFrame) -> pd.DataFrame:
    z = zip_info.loc[home.zip_code]
    row = {
        "house_size": home.house_size, "bed": home.bed, "bath": home.bath,
        "acre_lot": np.nan if home.acre_lot is None else home.acre_lot,
        "lot_missing": int(home.acre_lot is None),
        "sqft_per_bed": home.house_size / home.bed, "bath_per_bed": home.bath / home.bed,
        "zip_lat": z["zip_lat"], "zip_lng": z["zip_lng"], "zip_density": z["zip_density"],
        "zip_population": z["zip_population"], "dist_downtown_km": z["dist_downtown_km"],
        "sale_month_index": meta["last_month_index"],
        "zip_code": home.zip_code, "county": z["county"],
    }
    X = pd.DataFrame([row])[meta["features"]]
    for col, cats in meta["categories"].items():
        X[col] = pd.Categorical(X[col].astype(str), categories=cats)
    return X


def estimate(home: Home, models_dir: Path = config.MODELS) -> dict:
    meta, zip_info, b = load(models_dir)
    X = features_for(home, meta, zip_info)
    shift = meta["monthly_trend_log"] * meta["last_month_index"]
    point = float(b["model"].predict(X)[0]) + shift
    lo = float(b["lower"].predict(X)[0]) + shift - meta["qhat"]
    hi = float(b["upper"].predict(X)[0]) + shift + meta["qhat"]
    lo, hi = min(lo, point), max(hi, point)
    contrib = b["model"].predict(X, pred_contrib=True)[0]
    drivers = (pd.Series(contrib[:-1], index=meta["features"])
               .pipe(lambda s: (np.exp(s) - 1) * 100)
               .sort_values(key=abs, ascending=False))
    return {
        "price": math.exp(point), "low": math.exp(lo), "high": math.exp(hi),
        "drivers_pct": drivers, "zip_median": float(zip_info.loc[home.zip_code, "median_price"]),
    }
