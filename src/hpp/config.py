"""Project paths and constants, shared by every pipeline step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SOURCE = DATA / "source"        # large national downloads (not committed)
RAW = DATA / "raw"              # small metro-Atlanta extracts (committed)
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

# USA Real Estate Dataset (realtor.com listings and sales, about 2.2M rows),
# published on Kaggle by Ahmed Shahriar Sakib; this is a public GitHub mirror.
LISTINGS_URL = ("https://media.githubusercontent.com/media/ivannguyen2005/"
                "House-Prediction/HEAD/realtor-data.zip.csv")
LISTINGS_SHA256 = "2678a7d0a1054861464d0dbdf938c133ffd3e5c5f22c8065255bab87e9af0de4"
LISTINGS_CSV = SOURCE / "realtor-data.csv"

# US zip code database (free tier) by simplemaps.com, CC BY 4.0: centroid,
# population, density, and primary county for every zip code.
ZIPS_URL = ("https://media.githubusercontent.com/media/yzjake/"
            "usa_home_value_overview/HEAD/data/uszips.csv")
ZIPS_SHA256 = "b7e0bc361e41672bc23d558e6eb8c86f4dbc773ef9d5dcf78b6e3df0e9a0091e"
ZIPS_CSV = SOURCE / "uszips.csv"

# The three counties, by FIPS code
COUNTIES = {"13117": "Forsyth", "13121": "Fulton", "13135": "Gwinnett"}

RAW_LISTINGS = RAW / "ga_listings.parquet"     # all statuses, the 3 counties
RAW_ZIPS = RAW / "ga_zips.csv"
CLEAN_SALES = INTERIM / "sales_clean.parquet"
CLEAN_LISTINGS = INTERIM / "listings_clean.parquet"
FEATURES_PARQUET = PROCESSED / "features.parquet"
LISTING_FEATURES_PARQUET = PROCESSED / "listing_features.parquet"

# Downtown Atlanta (Five Points), used for a distance feature
ATL_LAT, ATL_LON = 33.7537, -84.3915

FIRST_MONTH = "2021-10-01"   # earliest sale month in the data
HOLDOUT_START = "2022-04-01"  # April 2022 sales form the time-based holdout

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "house_size", "bed", "bath", "acre_lot", "lot_missing", "sqft_per_bed",
    "bath_per_bed", "zip_lat", "zip_lng", "zip_density", "zip_population",
    "dist_downtown_km", "sale_month_index",
]
CATEGORICAL_FEATURES = ["zip_code", "county"]
TARGET = "log_price"
