"""Step 1: download the national files, verify checksums, and extract the three counties.

The national listings file has about 2.2 million rows. DuckDB scans it directly
from CSV and writes only the Forsyth, Fulton and Gwinnett rows to a small Parquet
file, which is committed so the rest of the pipeline (and CI) runs without the
large download.
"""
import hashlib
import sys
import urllib.request

import duckdb

from hpp import config


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, path, expected: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"Checksum mismatch for {path}: {digest}")
    print(f"  verified {path.name}")


def extract() -> None:
    fips = ", ".join(f"'{f}'" for f in config.COUNTIES)
    con = duckdb.connect()
    con.execute(f"""
        CREATE TABLE zips AS
        SELECT lpad(CAST(zip AS VARCHAR), 5, '0') AS zip_code, lat AS zip_lat, lng AS zip_lng,
               population AS zip_population, density AS zip_density,
               CAST(county_fips AS VARCHAR) AS county_fips, county_name AS county
        FROM read_csv('{config.ZIPS_CSV}', all_varchar=false,
                      types={{'zip': 'VARCHAR', 'county_fips': 'VARCHAR'}})
        WHERE CAST(county_fips AS VARCHAR) IN ({fips}) AND zcta = TRUE
    """)
    config.RAW.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (SELECT * FROM zips ORDER BY zip_code) TO '{config.RAW_ZIPS}' (HEADER)")
    con.execute(f"""
        COPY (
            SELECT l.*
            FROM read_csv('{config.LISTINGS_CSV}', all_varchar=true, quote='"') AS l
            JOIN zips z ON lpad(l.zip_code, 5, '0') = z.zip_code
            WHERE l.state = 'Georgia'
        ) TO '{config.RAW_LISTINGS}' (FORMAT PARQUET)
    """)
    n = con.execute(f"""
        SELECT status, count(*) FROM read_parquet('{config.RAW_LISTINGS}')
        GROUP BY 1 ORDER BY 1""").fetchall()
    total = con.execute(f"SELECT count(*) FROM read_csv('{config.LISTINGS_CSV}', "
                        "all_varchar=true, quote='\"')").fetchone()[0]
    print(f"  scanned {total:,} national rows; kept " +
          ", ".join(f"{s}: {c:,}" for s, c in n))


def main() -> None:
    if config.RAW_LISTINGS.exists() and config.RAW_ZIPS.exists() and "--force" not in sys.argv:
        print(f"Using committed extracts in {config.RAW} (run with --force to rebuild)")
        return
    fetch(config.LISTINGS_URL, config.LISTINGS_CSV, config.LISTINGS_SHA256)
    fetch(config.ZIPS_URL, config.ZIPS_CSV, config.ZIPS_SHA256)
    extract()


if __name__ == "__main__":
    main()
