"""Step 3: build model-ready features with DuckDB SQL (Parquet in, Parquet out)."""
import duckdb

from hpp import config


def build(clean_path=config.CLEAN_PARQUET, out_path=config.FEATURES_PARQUET) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sql = (config.SQL_DIR / "features.sql").read_text().format(
        clean=clean_path, out=out_path, lat0=config.SEATTLE_LAT,
        lon0=config.SEATTLE_LON, holdout=config.HOLDOUT_START,
    )
    con = duckdb.connect()
    con.execute(sql)
    counts = con.execute(
        f"SELECT split, count(*) FROM read_parquet('{out_path}') GROUP BY split ORDER BY split"
    ).fetchall()
    for split, n in counts:
        print(f"  {split}: {n:,} sales")
    return sum(n for _, n in counts)


def main() -> None:
    n = build()
    print(f"Wrote {config.FEATURES_PARQUET} ({n:,} rows)")


if __name__ == "__main__":
    main()
