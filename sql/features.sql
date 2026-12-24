-- Feature engineering in DuckDB, reading and writing Parquet directly.
-- Parameters filled in by hpp/features.py: {src}, {zips}, {out}, {lat0}, {lon0},
-- {first_month}, {holdout}, {month_expr}
COPY (
    SELECT
        s.*,
        z.county,
        z.zip_lat, z.zip_lng, z.zip_population, z.zip_density,
        CAST(s.acre_lot IS NULL AS INTEGER)                         AS lot_missing,
        s.house_size / s.bed                                        AS sqft_per_bed,
        s.bath / s.bed                                              AS bath_per_bed,
        -- haversine distance from the zip centroid to downtown Atlanta, in km
        2 * 6371 * asin(sqrt(
            pow(sin(radians(z.zip_lat - {lat0}) / 2), 2) +
            cos(radians({lat0})) * cos(radians(z.zip_lat)) *
            pow(sin(radians(z.zip_lng - ({lon0})) / 2), 2)
        ))                                                           AS dist_downtown_km,
        {month_expr}                                                 AS sale_month_index,
        ln(s.price)                                                  AS log_price,
        CASE WHEN s.prev_sold_date >= DATE '{holdout}' THEN 'holdout' ELSE 'train' END AS split
    FROM read_parquet('{src}') s
    JOIN read_csv('{zips}', types={{'zip_code': 'VARCHAR'}}) z USING (zip_code)
    ORDER BY s.prev_sold_date NULLS LAST, s.street
) TO '{out}' (FORMAT PARQUET);
