"""Streamlit app: estimate a metro Atlanta home's price, and browse the listing screen."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hpp.predict import Home, estimate, load  # noqa: E402

st.set_page_config(page_title="North Atlanta Home Price Estimator", page_icon="🏠",
                   layout="wide")
meta, zip_info, _ = load()

st.title("Forsyth, Fulton & Gwinnett home price estimator")
st.caption(
    f"LightGBM model trained on {meta['trained_on_sales']:,} sales from October 2021 to "
    f"April 2022. On April 2022 sales it had never seen, half of its estimates were within "
    f"{meta['holdout_metrics']['median_APE_%']:.1f}% of the actual price."
)
tab_est, tab_screen = st.tabs(["Estimate a home", "Listing screen"])

with tab_est:
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        county = st.radio("County", sorted(zip_info["county"].unique()), horizontal=True)
        zips = zip_info[zip_info.county == county].sort_values("median_price").index.tolist()
        zip_code = st.selectbox(
            "Zip code", zips,
            format_func=lambda z: f"{z} {zip_info.loc[z, 'city']}  "
                                  f"(median ${zip_info.loc[z, 'median_price']/1e3:,.0f}K)")
        c1, c2 = st.columns(2)
        house_size = c1.number_input("Living area (sq ft)", 500, 10000, 2200, step=50)
        bed = c2.slider("Bedrooms", 1, 8, 4)
        bath = c1.slider("Bathrooms", 1.0, 8.0, 2.5, step=0.5)
        has_lot = c2.checkbox("Lot size known", value=True)
        acre_lot = c2.number_input("Lot (acres)", 0.01, 50.0, 0.25, step=0.05) if has_lot else None

    r = estimate(Home(zip_code, int(house_size), bed, bath, acre_lot))
    with right:
        st.metric("Estimated sale price (April 2022 market)", f"${r['price']:,.0f}",
                  f"{(r['price'] / r['zip_median'] - 1) * 100:+.0f}% vs. zip median",
                  delta_color="off")
        st.write(f"**80% range:** ${r['low']:,.0f} to ${r['high']:,.0f}")
        st.caption(
            "Calibrated with conformal prediction. On April 2022 sales the range held the "
            f"true price {meta['interval']['holdout_coverage']:.0%} of the time.")
        st.subheader("What drives this estimate")
        d = r["drivers_pct"].head(8).rename(lambda s: s.replace("_", " "))
        st.bar_chart(d.rename("Effect on price (%)"), horizontal=True, color="#257de0")
        st.caption("LightGBM feature contributions for this home, relative to the average home.")

with tab_screen:
    screen = pd.read_csv(ROOT / "reports" / "listing_screen.csv", dtype={"zip_code": str})
    st.write(
        "Active listings ranked by asking price relative to the model's estimate. A low "
        "ratio can mean a bargain, but also a fixer-upper, an auction, or a data error, "
        "so treat this as a list to research, not a buy list.")
    pick = st.multiselect("Counties", sorted(screen.county.unique()),
                          default=sorted(screen.county.unique()))
    max_ratio = st.slider("Show asking price up to this share of the estimate", 0.3, 1.2, 0.85)
    view = screen[screen.county.isin(pick) & (screen.ask_to_estimate <= max_ratio)]
    st.dataframe(
        view[["county", "city", "zip_code", "price", "estimate", "est_low", "est_high",
              "ask_to_estimate", "bed", "bath", "house_size", "acre_lot"]],
        hide_index=True, width="stretch",
        column_config={
            "price": st.column_config.NumberColumn("Asking", format="$%d"),
            "estimate": st.column_config.NumberColumn("Estimate", format="$%d"),
            "est_low": st.column_config.NumberColumn("80% low", format="$%d"),
            "est_high": st.column_config.NumberColumn("80% high", format="$%d"),
            "ask_to_estimate": st.column_config.NumberColumn("Ask / estimate", format="%.2f"),
        })
    st.caption(f"{len(view):,} of {len(screen):,} listings shown.")
