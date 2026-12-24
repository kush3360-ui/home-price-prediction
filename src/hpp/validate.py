"""Step 2: enforce a schema, apply data quality rules, and write clean Parquet.

Sold homes become the modeling table. Active listings are cleaned with the same
rules so the model can score them later. Every rule logs how many rows it removed.
"""
import json

import pandas as pd

from hpp import config

RANGES = {
    "price": (50_000, 10_000_000),
    "bed": (1, 10),
    "bath": (1, 10),
    "house_size": (400, 15_000),
    "price_per_sqft": (25, 1_500),
}
MAX_LOT_ACRES = 50


def load_raw(path=config.RAW_LISTINGS) -> pd.DataFrame:
    df = pd.read_parquet(path)
    out = pd.DataFrame({
        "status": df["status"].astype("string"),
        "street": df["street"].astype("string"),          # anonymized street id
        "city": df["city"].astype("string"),
        "zip_code": df["zip_code"].str.zfill(5).astype("string"),
        "price": pd.to_numeric(df["price"], errors="coerce"),
        "bed": pd.to_numeric(df["bed"], errors="coerce"),
        "bath": pd.to_numeric(df["bath"], errors="coerce"),
        "acre_lot": pd.to_numeric(df["acre_lot"], errors="coerce"),
        "house_size": pd.to_numeric(df["house_size"], errors="coerce"),
        "prev_sold_date": pd.to_datetime(df["prev_sold_date"], errors="coerce"),
    })
    return out


def clean(df: pd.DataFrame, sold: bool = True) -> tuple[pd.DataFrame, dict]:
    log = {"rows_in": len(df)}
    for col in ("price", "bed", "bath", "house_size"):
        bad = df[col].isna()
        log[f"missing_{col}"] = int(bad.sum())
        df = df[~bad]
    if sold:
        bad = df["prev_sold_date"].isna()
        log["missing_sale_date"] = int(bad.sum())
        df = df[~bad]

    df = df.assign(price_per_sqft=df["price"] / df["house_size"])
    for col, (lo, hi) in RANGES.items():
        bad = ~df[col].between(lo, hi)
        log[f"out_of_range_{col}"] = int(bad.sum())
        df = df[~bad]

    bad = df["acre_lot"] > MAX_LOT_ACRES      # farms and land deals, not homes
    log["lot_over_50_acres"] = int(bad.sum())
    df = df[~bad]

    key = ["street", "zip_code", "price"] + (["prev_sold_date"] if sold else [])
    before = len(df)
    df = df.drop_duplicates(subset=key)
    log["duplicates_dropped"] = before - len(df)
    log["rows_out"] = len(df)
    return df.drop(columns="price_per_sqft").reset_index(drop=True), log


def main() -> None:
    raw = load_raw()
    sales, sales_log = clean(raw[raw.status == "sold"], sold=True)
    listings, list_log = clean(raw[raw.status == "for_sale"], sold=False)
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    sales.to_parquet(config.CLEAN_SALES, index=False)
    listings.to_parquet(config.CLEAN_LISTINGS, index=False)
    log = {"sold_homes": sales_log, "active_listings": list_log}
    config.REPORTS.mkdir(exist_ok=True)
    (config.REPORTS / "data_quality.json").write_text(json.dumps(log, indent=2))
    for name, l in log.items():
        print(f"  {name}: {l['rows_in']:,} in -> {l['rows_out']:,} out")
    print(f"Wrote {config.CLEAN_SALES} and {config.CLEAN_LISTINGS}")


if __name__ == "__main__":
    main()
