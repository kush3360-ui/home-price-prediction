"""Step 5: train, tune, compare, and explain price models.

Evaluation design
- Time-based holdout: models train on sales before HOLDOUT_START and are graded on
  later sales, the same way a model would be used in practice.
- Cross-validation inside the training period uses GroupKFold by house id, so a
  home that sold twice never appears in both the fit and validation folds.
- The target is log(price); metrics are reported in dollars.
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
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hpp import config, plotstyle
from hpp.modeling import FEATURES, dollar_metrics, prepare
from hpp.plotstyle import BLUE, MUTED, ORANGE, plt

SEED = config.RANDOM_STATE
LOG_COLS = ["sqft_living", "sqft_lot", "sqft_living15", "sqft_lot15"]
INTERVAL = 0.80  # nominal coverage of the prediction interval


def ridge_model():
    num = [c for c in config.NUMERIC_FEATURES if c not in LOG_COLS]
    pre = ColumnTransformer([
        ("log", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), LOG_COLS),
        ("num", StandardScaler(), num),
        ("zip", OneHotEncoder(handle_unknown="ignore"), ["zipcode"]),
    ])
    return make_pipeline(pre, RidgeCV(alphas=np.logspace(-3, 3, 25)))


def rf_model():
    pre = ColumnTransformer([("num", "passthrough", config.NUMERIC_FEATURES)])
    return make_pipeline(pre, RandomForestRegressor(
        n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED))


def tune_lgbm(X, y, groups, cv):
    search = RandomizedSearchCV(
        lgb.LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=-1),
        {
            "n_estimators": randint(400, 2000),
            "learning_rate": loguniform(0.01, 0.1),
            "num_leaves": randint(15, 80),
            "min_child_samples": randint(10, 60),
            "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_lambda": loguniform(1e-3, 10),
        },
        n_iter=int(os.environ.get("HPP_SEARCH_ITER", 25)), cv=cv, scoring="neg_root_mean_squared_error",
        random_state=SEED, n_jobs=1,
    )
    search.fit(X, y, groups=groups)
    return search


def conformal_intervals(params, X_tr, y_tr, X_ho):
    """Conformalized quantile regression (CQR) for calibrated prediction intervals.

    Quantile models are fit on the earlier 80% of the training period and calibrated
    on the latest 20%, so the interval width is checked against unseen sales.
    """
    a = (1 - INTERVAL) / 2
    cut = int(len(X_tr) * 0.8)  # training data is sorted by sale date
    fit_X, cal_X, fit_y, cal_y = X_tr.iloc[:cut], X_tr.iloc[cut:], y_tr[:cut], y_tr[cut:]
    q = {}
    for name, alpha in (("lower", a), ("upper", 1 - a)):
        m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **params)
        q[name] = m.fit(fit_X, fit_y)
    scores = np.maximum(q["lower"].predict(cal_X) - cal_y, cal_y - q["upper"].predict(cal_X))
    n = len(cal_y)
    qhat = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * INTERVAL) / n)))
    lo, hi = q["lower"].predict(X_ho) - qhat, q["upper"].predict(X_ho) + qhat
    return q, qhat, lo, hi


def figures(results, y_ho, p_ho, model, X_ho, lo, hi):
    plotstyle.apply()
    order = sorted(results, key=lambda k: results[k]["holdout"]["MAE_$"], reverse=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    vals = [results[k]["holdout"]["MAE_$"] for k in order]
    colors = [ORANGE if k == "LightGBM (tuned)" else BLUE for k in order]
    ax.barh(order, vals, color=colors, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v, i, f"  ${v/1e3:,.0f}K", va="center", color=MUTED)
    ax.set_title("Mean absolute error on future sales (lower is better)")
    ax.set_xlabel("Holdout MAE"); ax.grid(axis="y", visible=False)
    plotstyle.dollars(ax, "x"); ax.set_xlim(0, max(vals) * 1.18)
    fig.savefig(config.FIGURES / "05_model_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    y, p = np.exp(y_ho), np.exp(p_ho)
    ax.scatter(y, p, s=4, alpha=0.3, color=BLUE)
    lims = [1e5, 5e6]
    ax.plot(lims, lims, color=ORANGE, linewidth=1.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims)
    plotstyle.dollars(ax, "x"); plotstyle.dollars(ax, "y")
    ax.set_title("Predicted vs. actual price (holdout)")
    ax.set_xlabel("Actual sale price"); ax.set_ylabel("Predicted price")
    fig.savefig(config.FIGURES / "06_predicted_vs_actual.png"); plt.close(fig)

    sample = X_ho.sample(min(2000, len(X_ho)), random_state=SEED)
    sv = shap.TreeExplainer(model).shap_values(sample)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=sample.columns).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(imp.index, (np.exp(imp.values) - 1) * 100, color=BLUE, height=0.6)
    ax.set_title("What moves the predicted price (mean |SHAP|)")
    ax.set_xlabel("Average effect on predicted price (%)"); ax.grid(axis="y", visible=False)
    fig.savefig(config.FIGURES / "07_shap_importance.png"); plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, sample, max_display=12, show=False, plot_size=None)
    plt.title("SHAP values per home: direction and size of each feature's effect", loc="left")
    plt.savefig(config.FIGURES / "08_shap_beeswarm.png"); plt.close("all")

    df = pd.DataFrame({"y": y, "lo": np.exp(lo), "hi": np.exp(hi)}).sort_values("y")
    df = df.iloc[::15]
    inside = (df.y >= df.lo) & (df.y <= df.hi)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(df))
    ax.vlines(x, df.lo, df.hi, color=BLUE, alpha=0.35, linewidth=1.5, label="80% interval")
    ax.scatter(x[inside], df.y[inside], s=8, color=BLUE, label="Actual price, inside")
    ax.scatter(x[~inside], df.y[~inside], s=10, color=ORANGE, label="Actual price, outside")
    ax.set_yscale("log"); plotstyle.dollars(ax)
    ax.set_title("Calibrated 80% prediction intervals on holdout homes")
    ax.set_xlabel("Holdout homes, sorted by actual price (every 15th home)")
    ax.set_ylabel("Price"); ax.legend(loc="upper left")
    fig.savefig(config.FIGURES / "09_prediction_intervals.png"); plt.close(fig)


def main() -> None:
    df = pd.read_parquet(config.FEATURES_PARQUET)
    zips = sorted(df["zipcode"].astype(str).unique())
    tr, ho = df[df.split == "train"].reset_index(drop=True), df[df.split == "holdout"]
    X_tr, X_ho = prepare(tr, zips), prepare(ho, zips)
    y_tr, y_ho = tr[config.TARGET].values, ho[config.TARGET].values
    groups = tr["id"].values
    cv = GroupKFold(n_splits=5)

    results = {}

    # Baseline: median log price of the zip code in the training period
    zip_med = tr.groupby("zipcode")[config.TARGET].median()
    base = ho["zipcode"].map(zip_med).fillna(np.median(y_tr)).values
    results["Zip code median (baseline)"] = {"holdout": dollar_metrics(y_ho, base)}

    candidates = {"Ridge regression": ridge_model(), "Random forest": rf_model()}
    for name, model in candidates.items():
        cv_rmse = -cross_val_score(model, X_tr, y_tr, groups=groups, cv=cv,
                                   scoring="neg_root_mean_squared_error").mean()
        model.fit(X_tr, y_tr)
        results[name] = {"cv_rmse_log": float(cv_rmse),
                         "holdout": dollar_metrics(y_ho, model.predict(X_ho))}
        print(f"{name}: CV RMSE(log) {cv_rmse:.4f}, holdout {results[name]['holdout']}")

    search = tune_lgbm(X_tr, y_tr, groups, cv)
    best = search.best_estimator_
    p_ho = best.predict(X_ho)
    results["LightGBM (tuned)"] = {
        "cv_rmse_log": float(-search.best_score_),
        "best_params": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                        for k, v in search.best_params_.items()},
        "holdout": dollar_metrics(y_ho, p_ho),
    }
    print(f"LightGBM: {results['LightGBM (tuned)']}")
    resid = pd.Series(y_ho - p_ho, index=ho.index)
    by_month = resid.groupby(ho["date"].dt.strftime("%Y-%m")).mean()
    results["LightGBM (tuned)"]["holdout_bias_by_month_%"] = {
        k: float((np.exp(v) - 1) * 100) for k, v in by_month.items()}

    params = {k: v for k, v in best.get_params().items()
              if k in search.best_params_ or k in ("random_state", "verbose", "n_jobs")}
    q_models, qhat, lo, hi = conformal_intervals(params, X_tr, y_tr, X_ho)
    coverage = float(np.mean((y_ho >= lo) & (y_ho <= hi)))
    width = float(np.median(np.exp(hi) - np.exp(lo)))
    results["LightGBM (tuned)"]["interval"] = {
        "nominal": INTERVAL, "holdout_coverage": coverage,
        "median_width_$": width, "conformal_adjustment_log": qhat,
    }
    print(f"80% interval coverage on holdout: {coverage:.3f}, median width ${width:,.0f}")

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    figures(results, y_ho, p_ho, best, X_ho, lo, hi)

    # Refit on all data (train + holdout) for the app, with the tuned settings
    X_all, y_all = prepare(df, zips), df[config.TARGET].values
    final = lgb.LGBMRegressor(**params).fit(X_all, y_all)
    final_q, final_qhat, _, _ = conformal_intervals(params, X_all, y_all, X_all.iloc[:1])
    zip_info = df.groupby("zipcode").agg(
        lat=("lat", "median"), long=("long", "median"),
        dist_downtown_km=("dist_downtown_km", "median"),
        sqft_living15=("sqft_living15", "median"), sqft_lot15=("sqft_lot15", "median"),
        median_price=("price", "median"), sales=("price", "size"),
    )
    # Save as native LightGBM text files plus JSON/CSV metadata: portable across
    # Python and scikit-learn versions, which matters for the cloud-hosted app.
    config.MODELS.mkdir(exist_ok=True)
    final.booster_.save_model(config.MODELS / "price_model.txt")
    final_q["lower"].booster_.save_model(config.MODELS / "price_lower.txt")
    final_q["upper"].booster_.save_model(config.MODELS / "price_upper.txt")
    zip_info.to_csv(config.MODELS / "zip_info.csv")
    (config.MODELS / "metadata.json").write_text(json.dumps({
        "features": FEATURES, "zip_categories": zips, "qhat": final_qhat,
        "last_month_index": int(df["sale_month_index"].max()),
        "holdout_metrics": results["LightGBM (tuned)"]["holdout"],
        "interval": results["LightGBM (tuned)"]["interval"],
        "trained_on_sales": len(df),
    }, indent=2))
    (config.REPORTS / "model_metrics.json").write_text(json.dumps(results, indent=2))
    write_report(results, len(tr), len(ho))
    print("Saved models/ and reports/model_report.md")


def write_report(results, n_tr, n_ho) -> None:
    rows = ["| Model | CV RMSE (log) | Holdout MAE | Holdout median error | Holdout R² (log) |",
            "|---|---|---|---|---|"]
    for name, r in results.items():
        h = r["holdout"]
        cv = f"{r['cv_rmse_log']:.4f}" if "cv_rmse_log" in r else "n/a"
        rows.append(f"| {name} | {cv} | ${h['MAE_$']:,.0f} | {h['median_APE_%']:.1f}% "
                    f"| {h['R2_log']:.3f} |")
    lg = results["LightGBM (tuned)"]
    iv = lg["interval"]
    base = results["Zip code median (baseline)"]["holdout"]["MAE_$"]
    text = [
        "# Model results", "",
        f"Trained on {n_tr:,} sales before {config.HOLDOUT_START}; graded on {n_ho:,} later sales.",
        "Cross-validation: 5-fold GroupKFold by house id inside the training period.", "",
        *rows, "",
        f"The tuned LightGBM model cuts mean absolute error by "
        f"{(1 - lg['holdout']['MAE_$'] / base) * 100:.0f}% versus the zip code baseline. "
        f"Half of its holdout predictions land within {lg['holdout']['median_APE_%']:.1f}% "
        "of the actual sale price.", "",
        "## Prediction intervals", "",
        f"Conformalized quantile regression gives an {iv['nominal']:.0%} interval. On the holdout "
        f"set it contained the actual price {iv['holdout_coverage']:.1%} of the time, with a "
        f"median width of ${iv['median_width_$']:,.0f}.", "",
        "## Drift: the market moved after training", "",
        "Average holdout error by month (positive means homes sold for more than predicted):", "",
        "| Month | Bias |", "|---|---|",
        *[f"| {m} | {b:+.1f}% |" for m, b in lg["holdout_bias_by_month_%"].items()], "",
        "Tree models cannot extrapolate a time trend, and the training period ends in winter, "
        "so they under-predict the spring 2015 market by a growing margin. That bias is why "
        "the interval covers fewer homes than its 80% target. In production the fix is to "
        "retrain monthly or add an external market index (for example the Case-Shiller "
        "Seattle index) as a feature.", "",
        "## Tuned LightGBM settings", "", "```json", json.dumps(lg["best_params"], indent=2),
        "```", "",
        "## Figures", "",
        "![](figures/05_model_comparison.png)", "![](figures/06_predicted_vs_actual.png)",
        "![](figures/07_shap_importance.png)", "![](figures/08_shap_beeswarm.png)",
        "![](figures/09_prediction_intervals.png)", "",
    ]
    (config.REPORTS / "model_report.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
