"""Step 6: score active listings and flag the ones priced below the model's estimate.

Listings are valued as of April 2022, the last month of sales data. The listing
snapshot was collected later, so asking prices include any market change since
then. Rankings within a county are still meaningful because every listing shares
that same market shift; the absolute gaps are not.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from hpp import config, plotstyle
from hpp.modeling import prepare
from hpp.plotstyle import BLUE, MUTED, ORANGE, plt


def score(listings: pd.DataFrame, models_dir=config.MODELS) -> pd.DataFrame:
    meta = json.loads((models_dir / "metadata.json").read_text())
    known = listings["zip_code"].isin(meta["categories"]["zip_code"])
    listings = listings[known].reset_index(drop=True)
    X = prepare(listings, meta["categories"])
    shift = meta["monthly_trend_log"] * meta["last_month_index"]
    out = {}
    for k in ("model", "lower", "upper"):
        b = lgb.Booster(model_file=str(models_dir / f"price_{k}.txt"))
        out[k] = b.predict(X) + shift
    s = listings.assign(
        estimate=np.exp(out["model"]),
        est_low=np.exp(out["lower"] - meta["qhat"]),
        est_high=np.exp(out["upper"] + meta["qhat"]),
    )
    s["ask_to_estimate"] = s["price"] / s["estimate"]
    # rank within county: 0 = cheapest relative to the model, 100 = most expensive
    s["value_percentile"] = s.groupby("county")["ask_to_estimate"].rank(pct=True) * 100
    s["below_range"] = s["price"] < s["est_low"]
    return s.sort_values("ask_to_estimate")


def figure(s: pd.DataFrame) -> None:
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(7, 6.5))
    flag = s["value_percentile"] <= 10
    ax.scatter(s.loc[~flag, "estimate"], s.loc[~flag, "price"], s=6, alpha=0.3, color=BLUE,
               label="Other listings")
    ax.scatter(s.loc[flag, "estimate"], s.loc[flag, "price"], s=10, alpha=0.8, color=ORANGE,
               label="Lowest 10% ask-to-estimate in county")
    lims = [5e4, 6e6]
    ax.plot(lims, lims, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims)
    plotstyle.dollars(ax, "x"); plotstyle.dollars(ax, "y")
    ax.set_title("Asking price vs. model estimate, active listings")
    ax.set_xlabel("Model estimate (April 2022 market)"); ax.set_ylabel("Asking price")
    ax.legend(loc="upper left")
    fig.savefig(config.FIGURES / "10_listing_screen.png"); plt.close(fig)


def main() -> None:
    s = score(pd.read_parquet(config.LISTING_FEATURES_PARQUET))
    cols = ["county", "city", "zip_code", "price", "estimate", "est_low", "est_high",
            "ask_to_estimate", "value_percentile", "below_range", "bed", "bath",
            "house_size", "acre_lot", "street"]
    s[cols].round({"estimate": -3, "est_low": -3, "est_high": -3, "ask_to_estimate": 3,
                   "value_percentile": 1}).to_csv(config.REPORTS / "listing_screen.csv",
                                                  index=False)
    figure(s)
    summary = s.groupby("county").agg(
        listings=("price", "size"), median_ask_to_estimate=("ask_to_estimate", "median"),
        below_80pct_range=("below_range", "mean"))
    print(summary.round(3))
    print(f"Wrote reports/listing_screen.csv ({len(s):,} listings)")


if __name__ == "__main__":
    main()
