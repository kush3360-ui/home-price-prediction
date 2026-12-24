"""Step 3: build model-ready features with DuckDB SQL (Parquet in, Parquet out)."""
import duckdb

from hpp import config

SOLD_MONTH = "date_diff('month', DATE '{first}', s.prev_sold_date)"


def build(src, out, zips=config.RAW_ZIPS, month_index: int | None = None) -> int:
    """Build features for sold homes, or for listings when month_index is given."""
    out.parent.mkdir(parents=True, exist_ok=True)
    month_expr = (str(month_index) if month_index is not None
                  else SOLD_MONTH.format(first=config.FIRST_MONTH))
    sql = (config.SQL_DIR / "features.sql").read_text().format(
        src=src, zips=zips, out=out, lat0=config.ATL_LAT, lon0=config.ATL_LON,
        first_month=config.FIRST_MONTH, holdout=config.HOLDOUT_START, month_expr=month_expr,
    )
    con = duckdb.connect()
    con.execute(sql)
    return con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]


def main() -> None:
    n = build(config.CLEAN_SALES, config.FEATURES_PARQUET)
    con = duckdb.connect()
    for split, county, k in con.execute(
            f"SELECT split, county, count(*) FROM read_parquet('{config.FEATURES_PARQUET}') "
            "GROUP BY ALL ORDER BY ALL").fetchall():
        print(f"  {split:8s} {county:9s} {k:,}")
    last = con.execute(f"SELECT max(sale_month_index) FROM "
                       f"read_parquet('{config.FEATURES_PARQUET}')").fetchone()[0]
    m = build(config.CLEAN_LISTINGS, config.LISTING_FEATURES_PARQUET, month_index=last)
    print(f"Wrote {config.FEATURES_PARQUET} ({n:,} sales) and "
          f"{config.LISTING_FEATURES_PARQUET} ({m:,} active listings)")


if __name__ == "__main__":
    main()
