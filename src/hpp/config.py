"""Project paths and constants, shared by every pipeline step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_CSV = DATA / "raw" / "kc_house_data.csv"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
CLEAN_PARQUET = INTERIM / "sales_clean.parquet"
FEATURES_PARQUET = PROCESSED / "features.parquet"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

# Public mirror of the King County house sales dataset (May 2014 - May 2015).
SOURCE_URL = (
    "https://raw.githubusercontent.com/dhrim/deep_learning_data/master/kc_house_data.csv"
)
SOURCE_SHA256 = "d0875baa0251b21d4bdc9d2ae940a4fe0bb6009824f23dd0e2a5b2bf04557b7e"

# Downtown Seattle (Pike Place area), used for a distance feature.
SEATTLE_LAT, SEATTLE_LON = 47.6097, -122.3422

# Sales on or after this date form the time-based holdout set (about the last 20%).
HOLDOUT_START = "2015-03-01"

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "sqft_living", "sqft_lot", "bedrooms", "bathrooms", "floors", "view",
    "condition", "grade", "sqft_basement", "house_age", "years_since_update",
    "was_renovated", "waterfront", "lat", "long", "dist_downtown_km",
    "sqft_living15", "sqft_lot15", "living_vs_neighbors", "sale_month_index",
]
CATEGORICAL_FEATURES = ["zipcode"]
TARGET = "log_price"
