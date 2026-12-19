-- Feature engineering in DuckDB, reading and writing Parquet directly.
-- Parameters are substituted by hpp/features.py: {clean}, {out}, {lat0}, {lon0}, {holdout}
COPY (
    WITH base AS (
        SELECT
            *,
            date_diff('month', DATE '2014-05-01', date)              AS sale_month_index,
            year(date) - yr_built                                     AS house_age,
            year(date) - greatest(yr_built, yr_renovated)             AS years_since_update,
            CAST(yr_renovated > 0 AS INTEGER)                         AS was_renovated,
            -- haversine distance to downtown Seattle, in km
            2 * 6371 * asin(sqrt(
                pow(sin(radians(lat - {lat0}) / 2), 2) +
                cos(radians({lat0})) * cos(radians(lat)) *
                pow(sin(radians(long - ({lon0})) / 2), 2)
            ))                                                         AS dist_downtown_km,
            sqft_living / nullif(sqft_living15, 0)                   AS living_vs_neighbors,
            ln(price)                                                 AS log_price,
            CASE WHEN date >= DATE '{holdout}' THEN 'holdout' ELSE 'train' END AS split
        FROM read_parquet('{clean}')
    )
    SELECT * FROM base
    ORDER BY date, id
) TO '{out}' (FORMAT PARQUET);
