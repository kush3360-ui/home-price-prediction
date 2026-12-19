"""Step 2: enforce a schema, apply data quality rules, and write clean Parquet.

Every rule is logged with how many rows it touched, so the cleaning is auditable.
"""
import json

import pandas as pd

from hpp import config

SCHEMA = {
    "id": "string", "price": "float64", "bedrooms": "int64", "bathrooms": "float64",
    "sqft_living": "int64", "sqft_lot": "int64", "floors": "float64",
    "waterfront": "int64", "view": "int64", "condition": "int64", "grade": "int64",
    "sqft_above": "int64", "sqft_basement": "int64", "yr_built": "int64",
    "yr_renovated": "int64", "zipcode": "string", "lat": "float64", "long": "float64",
    "sqft_living15": "int64", "sqft_lot15": "int64",
}

RANGES = {
    "price": (10_000, 20_000_000),
    "bedrooms": (1, 12),
    "bathrooms": (0.5, 10),
    "sqft_living": (250, 15_000),
    "condition": (1, 5),
    "grade": (1, 13),
    "lat": (47.0, 48.0),
    "long": (-123.0, -121.0),
}


def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": "string", "zipcode": "string"})
    df["date"] = pd.to_datetime(df["date"].str[:8], format="%Y%m%d")
    missing = set(SCHEMA) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df.astype(SCHEMA)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"rows_in": len(df)}
    before = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_dropped"] = before - len(df)

    for col, (lo, hi) in RANGES.items():
        bad = ~df[col].between(lo, hi)
        log[f"out_of_range_{col}"] = int(bad.sum())
        df = df[~bad]

    # sqft_above + sqft_basement should equal sqft_living
    bad = (df["sqft_above"] + df["sqft_basement"]) != df["sqft_living"]
    log["inconsistent_sqft"] = int(bad.sum())
    df = df[~bad]

    # a renovation year cannot precede the build year or follow the sale
    bad = (df["yr_renovated"] > 0) & (
        (df["yr_renovated"] < df["yr_built"]) | (df["yr_renovated"] > df["date"].dt.year)
    )
    log["bad_renovation_year"] = int(bad.sum())
    df = df[~bad]

    log["rows_out"] = len(df)
    log["repeat_sales_ids"] = int(df["id"].duplicated().sum())
    return df.reset_index(drop=True), log


def main() -> None:
    df, log = clean(load_raw())
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.CLEAN_PARQUET, index=False)
    config.REPORTS.mkdir(exist_ok=True)
    (config.REPORTS / "data_quality.json").write_text(json.dumps(log, indent=2))
    for k, v in log.items():
        print(f"  {k}: {v}")
    print(f"Wrote {config.CLEAN_PARQUET}")


if __name__ == "__main__":
    main()
