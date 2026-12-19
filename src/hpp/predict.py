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
    zipcode: str
    sqft_living: int
    sqft_lot: int
    bedrooms: int
    bathrooms: float
    floors: float
    grade: int
    condition: int
    view: int
    waterfront: int
    yr_built: int
    yr_renovated: int = 0
    sqft_basement: int = 0


@lru_cache(maxsize=1)
def load(models_dir: Path = config.MODELS):
    meta = json.loads((models_dir / "metadata.json").read_text())
    zip_info = pd.read_csv(models_dir / "zip_info.csv", dtype={"zipcode": str}).set_index("zipcode")
    boosters = {k: lgb.Booster(model_file=str(models_dir / f"price_{k}.txt"))
                for k in ("model", "lower", "upper")}
    return meta, zip_info, boosters


def features_for(home: Home, meta: dict, zip_info: pd.DataFrame) -> pd.DataFrame:
    """Build the model's feature row. Location fields come from the zip code's median home."""
    z = zip_info.loc[home.zipcode]
    sale_year = 2015
    row = {
        "sqft_living": home.sqft_living, "sqft_lot": home.sqft_lot,
        "bedrooms": home.bedrooms, "bathrooms": home.bathrooms, "floors": home.floors,
        "view": home.view, "condition": home.condition, "grade": home.grade,
        "sqft_basement": home.sqft_basement,
        "house_age": sale_year - home.yr_built,
        "years_since_update": sale_year - max(home.yr_built, home.yr_renovated),
        "was_renovated": int(home.yr_renovated > 0), "waterfront": home.waterfront,
        "lat": z["lat"], "long": z["long"], "dist_downtown_km": z["dist_downtown_km"],
        "sqft_living15": z["sqft_living15"], "sqft_lot15": z["sqft_lot15"],
        "living_vs_neighbors": home.sqft_living / z["sqft_living15"],
        "sale_month_index": meta["last_month_index"], "zipcode": home.zipcode,
    }
    X = pd.DataFrame([row])[meta["features"]]
    X["zipcode"] = pd.Categorical(X["zipcode"], categories=meta["zip_categories"])
    return X


def estimate(home: Home, models_dir: Path = config.MODELS) -> dict:
    meta, zip_info, b = load(models_dir)
    X = features_for(home, meta, zip_info)
    point = float(b["model"].predict(X)[0])
    lo = float(b["lower"].predict(X)[0]) - meta["qhat"]
    hi = float(b["upper"].predict(X)[0]) + meta["qhat"]
    lo, hi = min(lo, point), max(hi, point)
    contrib = b["model"].predict(X, pred_contrib=True)[0]
    drivers = (pd.Series(contrib[:-1], index=meta["features"])
               .pipe(lambda s: (np.exp(s) - 1) * 100)
               .sort_values(key=abs, ascending=False))
    return {
        "price": math.exp(point), "low": math.exp(lo), "high": math.exp(hi),
        "drivers_pct": drivers, "zip_median": float(zip_info.loc[home.zipcode, "median_price"]),
    }
