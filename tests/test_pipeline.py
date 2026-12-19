import numpy as np
import pandas as pd
import pytest

from hpp import config, features, validate
from hpp.modeling import dollar_metrics


def make_sales(n=5):
    df = pd.DataFrame({
        "id": [str(i) for i in range(n)], "date": pd.to_datetime(["2014-06-01"] * n),
        "price": [400_000.0] * n, "bedrooms": [3] * n, "bathrooms": [2.0] * n,
        "sqft_living": [2000] * n, "sqft_lot": [5000] * n, "floors": [1.0] * n,
        "waterfront": [0] * n, "view": [0] * n, "condition": [3] * n, "grade": [7] * n,
        "sqft_above": [1500] * n, "sqft_basement": [500] * n, "yr_built": [1980] * n,
        "yr_renovated": [0] * n, "zipcode": ["98103"] * n, "lat": [47.65] * n,
        "long": [-122.34] * n, "sqft_living15": [1800] * n, "sqft_lot15": [5000] * n,
    })
    return df.astype(validate.SCHEMA)


def test_clean_keeps_valid_rows():
    df, log = validate.clean(make_sales())
    assert len(df) == 5 and log["rows_out"] == 5


def test_clean_drops_bad_rows():
    df = make_sales()
    df.loc[0, "bedrooms"] = 33               # out of range
    df.loc[1, "sqft_above"] = 100            # above + basement != living
    df.loc[2, "yr_renovated"] = 1950         # renovated before built
    df.loc[3] = df.loc[4]                    # exact duplicate
    out, log = validate.clean(df)
    assert len(out) == 1
    assert log["out_of_range_bedrooms"] == 1
    assert log["inconsistent_sqft"] == 1
    assert log["bad_renovation_year"] == 1
    assert log["exact_duplicates_dropped"] == 1


def test_feature_sql(tmp_path):
    clean = tmp_path / "clean.parquet"
    out = tmp_path / "features.parquet"
    df = make_sales(2)
    df.loc[1, "date"] = pd.Timestamp("2015-04-01")
    df.loc[1, "yr_renovated"] = 2010
    df.to_parquet(clean, index=False)
    assert features.build(clean, out) == 2
    f = pd.read_parquet(out).sort_values("date").reset_index(drop=True)
    assert list(f["split"]) == ["train", "holdout"]
    assert f.loc[0, "house_age"] == 34 and f.loc[1, "years_since_update"] == 5
    assert f.loc[1, "was_renovated"] == 1
    assert f.loc[0, "sale_month_index"] == 1
    assert f.loc[0, "dist_downtown_km"] == pytest.approx(4.5, abs=0.5)
    assert np.allclose(f["log_price"], np.log(400_000))


def test_dollar_metrics_perfect():
    y = np.log([100_000, 200_000, 300_000])
    m = dollar_metrics(y, y)
    assert m["MAE_$"] == 0 and m["R2_log"] == 1


@pytest.mark.skipif(not (config.MODELS / "metadata.json").exists(), reason="models not trained")
def test_estimate_is_sensible():
    from hpp.predict import Home, estimate
    small = estimate(Home("98103", 1200, 4000, 2, 1.0, 1.0, 7, 3, 0, 0, 1950))
    big = estimate(Home("98103", 3500, 4000, 4, 3.0, 2.0, 9, 3, 0, 0, 2005))
    assert 150_000 < small["price"] < big["price"] < 3_000_000
    assert small["low"] <= small["price"] <= small["high"]
