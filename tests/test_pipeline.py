import numpy as np
import pandas as pd
import pytest

from hpp import config, features, validate
from hpp.modeling import dollar_metrics


def make_rows(n=5, status="sold"):
    return pd.DataFrame({
        "status": [status] * n, "street": [str(1000 + i) for i in range(n)],
        "city": ["Cumming"] * n, "zip_code": ["30040"] * n,
        "price": [450_000.0] * n, "bed": [4.0] * n, "bath": [3.0] * n,
        "acre_lot": [0.3] * n, "house_size": [2500.0] * n,
        "prev_sold_date": pd.to_datetime(["2021-12-15"] * n),
    })


def test_clean_keeps_valid_rows():
    df, log = validate.clean(make_rows())
    assert len(df) == 5 and log["rows_out"] == 5


def test_clean_drops_bad_rows():
    df = make_rows(6)
    df.loc[0, "house_size"] = np.nan          # missing size
    df.loc[1, "bed"] = 25                     # out of range
    df.loc[2, "price"] = 30_000               # below price floor
    df.loc[3, "acre_lot"] = 120               # land deal, not a home
    df.loc[4] = df.loc[5]                     # duplicate sale
    out, log = validate.clean(df)
    assert len(out) == 1
    assert log["missing_house_size"] == 1
    assert log["out_of_range_bed"] == 1
    assert log["out_of_range_price"] == 1
    assert log["lot_over_50_acres"] == 1
    assert log["duplicates_dropped"] == 1


def test_feature_sql(tmp_path):
    src, out = tmp_path / "clean.parquet", tmp_path / "features.parquet"
    df = make_rows(2)
    df.loc[1, "prev_sold_date"] = pd.Timestamp("2022-04-10")
    df.loc[1, "acre_lot"] = np.nan
    df.to_parquet(src, index=False)
    assert features.build(src, out) == 2
    f = pd.read_parquet(out).sort_values("prev_sold_date").reset_index(drop=True)
    assert list(f["split"]) == ["train", "holdout"]
    assert list(f["sale_month_index"]) == [2, 6]
    assert list(f["lot_missing"]) == [0, 1]
    assert f.loc[0, "county"] == "Forsyth"
    assert f.loc[0, "sqft_per_bed"] == 625
    assert f.loc[0, "dist_downtown_km"] == pytest.approx(57, abs=6)
    assert np.allclose(f["log_price"], np.log(450_000))


def test_dollar_metrics_perfect():
    y = np.log([100_000, 200_000, 300_000])
    m = dollar_metrics(y, y)
    assert m["MAE_$"] == 0 and m["R2_log"] == 1


@pytest.mark.skipif(not (config.MODELS / "metadata.json").exists(), reason="models not trained")
def test_estimate_is_sensible():
    from hpp.predict import Home, estimate
    small = estimate(Home("30043", 1300, 2, 2.0, 0.1))
    big = estimate(Home("30043", 4200, 5, 4.5, 0.6))
    assert 100_000 < small["price"] < big["price"] < 3_000_000
    assert small["low"] <= small["price"] <= small["high"]
    no_lot = estimate(Home("30005", 2000, 3, 2.5, None))
    assert no_lot["price"] > 0
