"""Streamlit app: estimate a King County home's price with a calibrated range."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hpp.predict import Home, estimate, load  # noqa: E402

st.set_page_config(page_title="King County Home Price Estimator", page_icon="🏠", layout="wide")
meta, zip_info, _ = load()

st.title("King County home price estimator")
st.caption(
    f"LightGBM model trained on {meta['trained_on_sales']:,} sales (May 2014 to May 2015). "
    f"On sales it had never seen, half of its estimates were within "
    f"{meta['holdout_metrics']['median_APE_%']:.1f}% of the actual price."
)

left, right = st.columns([1, 1.3], gap="large")
with left:
    st.subheader("The home")
    zips = zip_info.sort_values("median_price").index.tolist()
    zipcode = st.selectbox(
        "Zip code", zips, index=zips.index("98103") if "98103" in zips else 0,
        format_func=lambda z: f"{z}  (median ${zip_info.loc[z, 'median_price']/1e3:,.0f}K)")
    c1, c2 = st.columns(2)
    sqft_living = c1.number_input("Living area (sq ft)", 400, 10000, 1900, step=50)
    sqft_lot = c2.number_input("Lot size (sq ft)", 500, 200000, 6000, step=250)
    bedrooms = c1.slider("Bedrooms", 1, 8, 3)
    bathrooms = c2.slider("Bathrooms", 0.5, 6.0, 2.0, step=0.25)
    floors = c1.select_slider("Floors", [1.0, 1.5, 2.0, 2.5, 3.0], 1.0)
    sqft_basement = c2.number_input("Basement (sq ft, part of living area)", 0, 4000, 0, step=50)
    grade = c1.slider("Construction grade (KC scale, 7 = average)", 3, 13, 7)
    condition = c2.slider("Condition (1 poor to 5 very good)", 1, 5, 3)
    yr_built = c1.number_input("Year built", 1900, 2015, 1975)
    yr_renovated = c2.number_input("Year renovated (0 if never)", 0, 2015, 0)
    view = c1.slider("View quality (0 none to 4 excellent)", 0, 4, 0)
    waterfront = int(c2.checkbox("Waterfront"))

home = Home(zipcode, int(sqft_living), int(sqft_lot), bedrooms, bathrooms, floors, grade,
            condition, view, waterfront, int(yr_built), int(yr_renovated),
            int(min(sqft_basement, sqft_living - 300)))
r = estimate(home)

with right:
    st.subheader("Estimate")
    st.metric("Estimated sale price (spring 2015 market)", f"${r['price']:,.0f}",
              f"{(r['price'] / r['zip_median'] - 1) * 100:+.0f}% vs. zip median", delta_color="off")
    st.write(f"**80% range:** ${r['low']:,.0f} to ${r['high']:,.0f}")
    st.caption(
        f"Calibrated with conformal prediction. On later sales the range held the true price "
        f"{meta['interval']['holdout_coverage']:.0%} of the time, short of 80% because prices "
        "rose in spring 2015 (see the model report)."
    )
    st.subheader("What drives this estimate")
    d = r["drivers_pct"].head(8).rename(lambda s: s.replace("_", " "))
    st.bar_chart(d.rename("Effect on price (%)"), horizontal=True, color="#257de0")
    st.caption("LightGBM feature contributions for this home, relative to the average home.")
