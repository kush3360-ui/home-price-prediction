"""Step 5: train, tune, compare, and explain price models.

Evaluation design
- Time-based holdout: models train on sales from October 2021 to March 2022 and are
  graded on April 2022 sales, the same way a model would be used in practice.
- Cross-validation inside the training period uses GroupKFold by property, so a
  home that sold twice never appears in both the fit and validation folds.
- The target is log(price); metrics are reported in dollars.
- Prices rose about 2% a month in this period. The final model removes that market
  trend from the target before training and adds it back when predicting, because
  tree models cannot extrapolate a trend into months they have not seen.
"""
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hpp import config, plotstyle
from hpp.modeling import FEATURES, dollar_metrics, monthly_trend, prepare
from hpp.plotstyle import BLUE, MUTED, ORANGE, plt

SEED = config.RANDOM_STATE
LOG_COLS = ["house_size", "acre_lot", "zip_population", "zip_density"]
INTERVAL = 0.80  # nominal coverage of the prediction interval
BEST = "LightGBM + trend adjustment"


def ridge_model():
    num = [c for c in config.NUMERIC_FEATURES if c not in LOG_COLS]
    log_pipe = make_pipeline(SimpleImputer(strategy="median"),
                             FunctionTransformer(np.log1p), StandardScaler())
    pre = ColumnTransformer([
        ("log", log_pipe, LOG_COLS),
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), config.CATEGORICAL_FEATURES),
    ])
    return make_pipeline(pre, RidgeCV(alphas=np.logspace(-3, 3, 25)))


def rf_model():
    pre = ColumnTransformer([("num", "passthrough", config.NUMERIC_FEATURES)])
    return make_pipeline(pre, RandomForestRegressor(
        n_estimators=500, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED))


def tune_lgbm(X, y, groups, cv):
    search = RandomizedSearchCV(
        lgb.LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=-1),
        {
            "n_estimators": randint(300, 1500),
            "learning_rate": loguniform(0.01, 0.1),
            "num_leaves": randint(8, 48),
            "min_child_samples": randint(10, 60),
            "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_lambda": loguniform(1e-3, 10),
            "min_data_per_group": randint(10, 60),
            "cat_smooth": loguniform(1, 50),
        },
        n_iter=int(os.environ.get("HPP_SEARCH_ITER", 30)), cv=cv,
        scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1,
    )
    search.fit(X, y, groups=groups)
    return search


def conformal_intervals(params, X_tr, y_tr, X_new):
    """Conformalized quantile regression (CQR) for calibrated prediction intervals.

    Quantile models are fit on the earlier 80% of the (trend-adjusted) training data
    and calibrated on the latest 20%, so interval width is checked on unseen sales.
    """
    a = (1 - INTERVAL) / 2
    cut = int(len(X_tr) * 0.8)  # rows are sorted by sale date
    fit_X, cal_X, fit_y, cal_y = X_tr.iloc[:cut], X_tr.iloc[cut:], y_tr[:cut], y_tr[cut:]
    q = {}
    for name, alpha in (("lower", a), ("upper", 1 - a)):
        q[name] = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **params).fit(fit_X, fit_y)
    scores = np.maximum(q["lower"].predict(cal_X) - cal_y, cal_y - q["upper"].predict(cal_X))
    n = len(cal_y)
    qhat = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * INTERVAL) / n)))
    return q, qhat, q["lower"].predict(X_new) - qhat, q["upper"].predict(X_new) + qhat


def figures(results, y_ho, p_ho, model, X_ho, lo, hi):
    plotstyle.apply()
    order = sorted(results, key=lambda k: results[k]["holdout"]["MAE_$"], reverse=True)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    vals = [results[k]["holdout"]["MAE_$"] for k in order]
    colors = [ORANGE if k == BEST else BLUE for k in order]
    ax.barh(order, vals, color=colors, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v, i, f"  ${v/1e3:,.0f}K", va="center", color=MUTED)
    ax.set_title("Mean absolute error on April 2022 sales (lower is better)")
    ax.set_xlabel("Holdout MAE"); ax.grid(axis="y", visible=False)
    plotstyle.dollars(ax, "x"); ax.set_xlim(0, max(vals) * 1.2)
    fig.savefig(config.FIGURES / "05_model_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    y, p = np.exp(y_ho), np.exp(p_ho)
    ax.scatter(y, p, s=6, alpha=0.35, color=BLUE)
    lims = [6e4, 5e6]
    ax.plot(lims, lims, color=ORANGE, linewidth=1.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims)
    plotstyle.dollars(ax, "x"); plotstyle.dollars(ax, "y")
    ax.set_title("Predicted vs. actual price (April 2022)")
    ax.set_xlabel("Actual sale price"); ax.set_ylabel("Predicted price")
    fig.savefig(config.FIGURES / "06_predicted_vs_actual.png"); plt.close(fig)

    sample = X_ho.sample(min(1500, len(X_ho)), random_state=SEED)
    sv = shap.TreeExplainer(model).shap_values(sample)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=sample.columns).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(imp.index, (np.exp(imp.values) - 1) * 100, color=BLUE, height=0.6)
    ax.set_title("What moves the predicted price (mean |SHAP|)")
    ax.set_xlabel("Average effect on predicted price (%)"); ax.grid(axis="y", visible=False)
    fig.savefig(config.FIGURES / "07_shap_importance.png"); plt.close(fig)

    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, sample, max_display=12, show=False, plot_size=None)
    plt.title("SHAP values per home: direction and size of each feature's effect", loc="left")
    plt.savefig(config.FIGURES / "08_shap_beeswarm.png"); plt.close("all")

    df = pd.DataFrame({"y": y, "lo": np.exp(lo), "hi": np.exp(hi)}).sort_values("y")
    df = df.iloc[::5]
    inside = (df.y >= df.lo) & (df.y <= df.hi)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(df))
    ax.vlines(x, df.lo, df.hi, color=BLUE, alpha=0.35, linewidth=1.5, label="80% interval")
    ax.scatter(x[inside], df.y[inside], s=8, color=BLUE, label="Actual price, inside")
    ax.scatter(x[~inside], df.y[~inside], s=10, color=ORANGE, label="Actual price, outside")
    ax.set_yscale("log"); plotstyle.dollars(ax)
    ax.set_title("Calibrated 80% prediction intervals on April 2022 sales")
    ax.set_xlabel("Holdout homes, sorted by actual price (every 5th home)")
    ax.set_ylabel("Price"); ax.legend(loc="upper left")
    fig.savefig(config.FIGURES / "09_prediction_intervals.png"); plt.close(fig)


def main() -> None:
    df = pd.read_parquet(config.FEATURES_PARQUET)
    cats = {c: sorted(df[c].astype(str).unique()) for c in config.CATEGORICAL_FEATURES}
    tr = df[df.split == "train"].reset_index(drop=True)
    ho = df[df.split == "holdout"].reset_index(drop=True)
    X_tr, X_ho = prepare(tr, cats), prepare(ho, cats)
    y_tr, y_ho = tr[config.TARGET].values, ho[config.TARGET].values
    # one group per property; rows with no street id get their own group
    street = tr["street"].astype(object).where(tr["street"].notna(), "row" + tr.index.astype(str))
    groups = (street.astype(str) + "|" + tr["zip_code"].astype(str)).to_numpy(dtype=str)
    cv = GroupKFold(n_splits=5)
    results = {}

    # Baseline: median log price of the zip code in the training period
    zip_med = tr.groupby("zip_code")[config.TARGET].median()
    base = ho["zip_code"].map(zip_med).fillna(np.median(y_tr)).values
    results["Zip code median (baseline)"] = {"holdout": dollar_metrics(y_ho, base)}

    for name, model in {"Ridge regression": ridge_model(), "Random forest": rf_model()}.items():
        cv_rmse = -cross_val_score(model, X_tr, y_tr, groups=groups, cv=cv,
                                   scoring="neg_root_mean_squared_error").mean()
        model.fit(X_tr, y_tr)
        results[name] = {"cv_rmse_log": float(cv_rmse),
                         "holdout": dollar_metrics(y_ho, model.predict(X_ho))}
        print(f"{name}: CV RMSE(log) {cv_rmse:.4f}, holdout MAE "
              f"${results[name]['holdout']['MAE_$']:,.0f}")

    search = tune_lgbm(X_tr, y_tr, groups, cv)
    raw_lgb = search.best_estimator_
    results["LightGBM (tuned)"] = {"cv_rmse_log": float(-search.best_score_),
                                   "holdout": dollar_metrics(y_ho, raw_lgb.predict(X_ho))}
    params = {k: v for k, v in raw_lgb.get_params().items()
              if k in search.best_params_ or k in ("random_state", "verbose", "n_jobs")}

    # Trend-adjusted LightGBM: learn prices net of the market trend, add it back later
    trend = monthly_trend(tr)
    adj_tr = y_tr - trend * tr["sale_month_index"].values
    best = lgb.LGBMRegressor(**params).fit(X_tr, adj_tr)
    p_ho = best.predict(X_ho) + trend * ho["sale_month_index"].values
    results[BEST] = {
        "cv_rmse_log": float(-search.best_score_),
        "monthly_trend_%": float((np.exp(trend) - 1) * 100),
        "best_params": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                        for k, v in search.best_params_.items()},
        "holdout": dollar_metrics(y_ho, p_ho),
    }
    for name in ("LightGBM (tuned)", BEST):
        print(f"{name}: holdout MAE ${results[name]['holdout']['MAE_$']:,.0f}")

    _, qhat, lo, hi = conformal_intervals(params, X_tr, adj_tr, X_ho)
    shift = trend * ho["sale_month_index"].values
    lo, hi = lo + shift, hi + shift
    coverage = float(np.mean((y_ho >= lo) & (y_ho <= hi)))
    width = float(np.median(np.exp(hi) - np.exp(lo)))
    results[BEST]["interval"] = {"nominal": INTERVAL, "holdout_coverage": coverage,
                                 "median_width_$": width, "conformal_adjustment_log": qhat}
    print(f"80% interval coverage on holdout: {coverage:.3f}, median width ${width:,.0f}")

    for name, pred in (("LightGBM (tuned)", raw_lgb.predict(X_ho)), (BEST, p_ho)):
        results[name]["holdout_bias_%"] = float((np.exp(np.mean(y_ho - pred)) - 1) * 100)
    results["by_county"] = {
        c: {**dollar_metrics(y_ho[m], p_ho[m]), "n": int(m.sum())}
        for c in sorted(ho.county.unique())
        for m in [(ho.county == c).values]}

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    figures({k: v for k, v in results.items() if k != "by_county"}, y_ho, p_ho, best, X_ho, lo, hi)

    # Refit on all sales for the app and the listing screen, with the tuned settings
    all_trend = monthly_trend(df)
    X_all = prepare(df, cats)
    y_all = df[config.TARGET].values - all_trend * df["sale_month_index"].values
    final = lgb.LGBMRegressor(**params).fit(X_all, y_all)
    final_q, final_qhat, _, _ = conformal_intervals(params, X_all, y_all, X_all.iloc[:1])

    # Save as native LightGBM text files plus JSON metadata: portable across Python
    # and scikit-learn versions, which matters for the cloud-hosted app.
    config.MODELS.mkdir(exist_ok=True)
    for old in config.MODELS.glob("*"):
        old.unlink()
    final.booster_.save_model(config.MODELS / "price_model.txt")
    final_q["lower"].booster_.save_model(config.MODELS / "price_lower.txt")
    final_q["upper"].booster_.save_model(config.MODELS / "price_upper.txt")
    df.groupby("zip_code").agg(
        county=("county", "first"), city=("city", lambda c: c.mode().iat[0]),
        zip_lat=("zip_lat", "first"), zip_lng=("zip_lng", "first"),
        zip_population=("zip_population", "first"), zip_density=("zip_density", "first"),
        dist_downtown_km=("dist_downtown_km", "first"),
        median_price=("price", "median"), sales=("price", "size"),
    ).to_csv(config.MODELS / "zip_info.csv")
    (config.MODELS / "metadata.json").write_text(json.dumps({
        "features": FEATURES, "categories": cats, "qhat": final_qhat,
        "monthly_trend_log": all_trend,
        "last_month_index": int(df["sale_month_index"].max()),
        "holdout_metrics": results[BEST]["holdout"], "interval": results[BEST]["interval"],
        "trained_on_sales": len(df),
    }, indent=2))

    (config.REPORTS / "model_metrics.json").write_text(json.dumps(results, indent=2))
    write_report(results, len(tr), len(ho))
    print("Saved models/ and reports/model_report.md")


def write_report(results, n_tr, n_ho) -> None:
    models = {k: v for k, v in results.items() if k != "by_county"}
    rows = ["| Model | CV RMSE (log) | Holdout MAE | Holdout median error | Holdout R² (log) |",
            "|---|---|---|---|---|"]
    for name, r in models.items():
        h = r["holdout"]
        cv = f"{r['cv_rmse_log']:.4f}" if "cv_rmse_log" in r else "n/a"
        bold = "**" if name == BEST else ""
        rows.append(f"| {bold}{name}{bold} | {cv} | ${h['MAE_$']:,.0f} | "
                    f"{h['median_APE_%']:.1f}% | {h['R2_log']:.3f} |")
    b = results[BEST]
    raw = results["LightGBM (tuned)"]
    iv = b["interval"]
    base = results["Zip code median (baseline)"]["holdout"]["MAE_$"]
    county_rows = ["| County | Holdout sales | MAE | Median error |", "|---|---|---|---|"]
    for c, m in results["by_county"].items():
        county_rows.append(f"| {c} | {m['n']:,} | ${m['MAE_$']:,.0f} | {m['median_APE_%']:.1f}% |")
    text = [
        "# Model results", "",
        f"Trained on {n_tr:,} sales from October 2021 to March 2022; graded on {n_ho:,} "
        "sales from April 2022.",
        "Cross-validation: 5-fold GroupKFold by property inside the training period.", "",
        *rows, "",
        f"The final model cuts mean absolute error by {(1 - b['holdout']['MAE_$'] / base) * 100:.0f}% "
        f"versus the zip code baseline. Half of its April 2022 predictions land within "
        f"{b['holdout']['median_APE_%']:.1f}% of the actual sale price.", "",
        "## Why the trend adjustment matters", "",
        f"Prices in these counties rose about {b['monthly_trend_%']:.1f}% a month during "
        "the training period. A tree model can't extend that trend into a month it has never "
        f"seen, so plain LightGBM predicted April 2022 prices {abs(raw['holdout_bias_%']):.1f}% "
        f"{'too low' if raw['holdout_bias_%'] > 0 else 'too high'} on average. Removing the "
        "market trend from the target before training, and adding it back when predicting, "
        f"cut that average bias to {b['holdout_bias_%']:+.1f}%.", "",
        "## Accuracy by county", "", *county_rows, "",
        "## Prediction intervals", "",
        f"Conformalized quantile regression gives an {iv['nominal']:.0%} interval. On April "
        f"2022 sales it contained the actual price {iv['holdout_coverage']:.1%} of the time, "
        f"with a median width of ${iv['median_width_$']:,.0f}.", "",
        "## Tuned LightGBM settings", "", "```json", json.dumps(b["best_params"], indent=2),
        "```", "",
        "## Figures", "",
        "![](figures/05_model_comparison.png)", "![](figures/06_predicted_vs_actual.png)",
        "![](figures/07_shap_importance.png)", "![](figures/08_shap_beeswarm.png)",
        "![](figures/09_prediction_intervals.png)", "",
    ]
    (config.REPORTS / "model_report.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
