"""Step 4: statistical analysis of what drives price, on the training period only.

Writes reports/stats_summary.md plus figures. Uses only training-period sales so
nothing here peeks at the holdout set used to grade the ML models.
"""
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from hpp import config, plotstyle
from hpp.plotstyle import AQUA, BLUE, MUTED, ORANGE, plt

RNG = np.random.default_rng(config.RANDOM_STATE)
COUNTY_COLORS = {"Forsyth": BLUE, "Fulton": ORANGE, "Gwinnett": AQUA}


def pct(log_coef: float) -> float:
    """Convert a log-price coefficient into a percent price effect."""
    return (np.exp(log_coef) - 1) * 100


def fmt_p(p: float) -> str:
    return "< 1e-300" if p == 0 else f"{p:.2g}"


def p_eq(p: float) -> str:
    """'= 0.003' or '< 1e-300', for use after 'p'."""
    s = fmt_p(p)
    return s if s.startswith("<") else f"= {s}"


def bootstrap_median_diff(a, b, n=5000):
    a, b = np.asarray(a), np.asarray(b)
    diffs = np.empty(n)
    for i in range(n):
        diffs[i] = np.median(RNG.choice(a, a.size)) - np.median(RNG.choice(b, b.size))
    return np.median(a) - np.median(b), np.percentile(diffs, [2.5, 97.5])


def group_tests(df: pd.DataFrame) -> list[str]:
    out = ["## 1. Do the three counties price homes differently?", ""]
    ppsf = df.assign(ppsf=df.price / df.house_size)
    rows = ["| County | Sales | Median price | Median $/sqft |", "|---|---|---|---|"]
    for c, g in ppsf.groupby("county"):
        rows.append(f"| {c} | {len(g):,} | ${g.price.median():,.0f} | ${g.ppsf.median():,.0f} |")
    groups = {c: g.ppsf.values for c, g in ppsf.groupby("county")}
    kw = stats.kruskal(*groups.values())
    out += rows + ["", f"Kruskal-Wallis test on price per sqft: H = {kw.statistic:.1f}, "
                   f"p {p_eq(kw.pvalue)}. Pairwise Mann-Whitney tests, Bonferroni-corrected "
                   "for 3 comparisons:", ""]
    for a, b in combinations(sorted(groups), 2):
        u = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
        d, (lo, hi) = bootstrap_median_diff(groups[a], groups[b])
        out.append(f"- {a} vs. {b}: median $/sqft difference ${d:,.0f} "
                   f"(95% bootstrap CI ${lo:,.0f} to ${hi:,.0f}), "
                   f"adjusted p {p_eq(min(1.0, u.pvalue * 3))}")
    r, p = stats.spearmanr(df["house_size"], df["price"])
    out += ["", f"**Living area vs. price** (all counties): Spearman rho = {r:.3f}, p {p_eq(p)}", ""]
    return out


def ols_model(df: pd.DataFrame) -> tuple[list[str], object]:
    d = df.assign(log_lot=np.log(df["acre_lot"].fillna(df["acre_lot"].median()) + 0.01))
    formula = ("log_price ~ np.log(house_size) + bed + bath + log_lot + lot_missing"
               " + sale_month_index + C(zip_code)")
    model = smf.ols(formula, data=d).fit(cov_type="HC3")
    keep = [c for c in model.params.index if not c.startswith("C(") and c != "Intercept"]
    ci = model.conf_int().loc[keep]
    labels = {
        "np.log(house_size)": "+1% living area -> {:+.2f}% price",
        "log_lot": "+1% lot size -> {:+.2f}% price",
    }
    rows = ["| Term | Coef. | 95% CI | p-value | Effect on price |", "|---|---|---|---|---|"]
    for term in keep:
        coef = model.params[term]
        if term in labels:
            effect = labels[term].format(coef)
        elif term == "sale_month_index":
            effect = f"{pct(coef):+.2f}% per month (market trend)"
        elif term == "lot_missing":
            effect = f"{pct(coef):+.1f}% when no lot size is listed"
        else:
            effect = f"{pct(coef):+.1f}% per extra {term}, same total size"
        rows.append(f"| `{term}` | {coef:.4f} | [{ci.loc[term, 0]:.4f}, {ci.loc[term, 1]:.4f}]"
                    f" | {fmt_p(model.pvalues[term])} | {effect} |")
    bp = het_breuschpagan(model.resid, model.model.exog)
    num = d[["house_size", "bed", "bath", "log_lot"]].assign(const=1.0)
    vif = {c: variance_inflation_factor(num.values, i) for i, c in enumerate(num.columns)
           if c != "const"}
    m = model.params["sale_month_index"]
    m_lo, m_hi = model.conf_int().loc["sale_month_index"]
    out = [
        "## 2. Multiple regression: log(price) with zip code fixed effects", "",
        f"OLS with heteroskedasticity-robust (HC3) standard errors, n = {int(model.nobs):,}, "
        f"R-squared = {model.rsquared:.3f}, adjusted = {model.rsquared_adj:.3f}. "
        f"{d['zip_code'].nunique() - 1} zip code dummies are included but not shown.", "",
        *rows, "",
        f"- Breusch-Pagan test: LM = {bp[0]:.0f}, p {p_eq(bp[1])}. Residual variance is not "
        "constant, so HC3 robust standard errors are used.",
        f"- Largest VIF among numeric predictors: {max(vif, key=vif.get)} = "
        f"{max(vif.values()):.1f}.", "",
        "**Reading it:** within the same zip code, a home with 10% more living area sells for "
        f"about {pct(model.params['np.log(house_size)'] * np.log(1.1)):.1f}% more. Holding size "
        "and location fixed, prices rose about "
        f"{pct(m):.1f}% per month (95% CI {pct(m_lo):.1f}% to {pct(m_hi):.1f}%) between "
        "October 2021 and March 2022, which matches the 2022 housing boom.", "",
    ]
    return out, model


def figures(df: pd.DataFrame, model) -> None:
    plotstyle.apply()
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df["price"], bins=70, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[0].set_title("Sale prices are right-skewed")
    axes[0].set_xlabel("Sale price"); axes[0].set_ylabel("Homes")
    plotstyle.dollars(axes[0], "x")
    axes[1].hist(df["log_price"], bins=70, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[1].set_title("Log price is close to normal")
    axes[1].set_xlabel("ln(sale price)"); axes[1].set_ylabel("Homes")
    fig.savefig(config.FIGURES / "01_price_distribution.png"); plt.close(fig)

    ppsf = df.assign(ppsf=df.price / df.house_size)
    fig, ax = plt.subplots(figsize=(8, 4))
    counties = sorted(ppsf.county.unique())
    data = [ppsf.loc[ppsf.county == c, "ppsf"] for c in counties]
    kw = dict(widths=0.5, showfliers=False, patch_artist=True,
              medianprops={"color": "white", "linewidth": 2})
    try:
        bp = ax.boxplot(data, orientation="horizontal", **kw)   # matplotlib >= 3.10
    except TypeError:
        bp = ax.boxplot(data, vert=False, **kw)
    for patch, c in zip(bp["boxes"], counties):
        patch.set_facecolor(COUNTY_COLORS[c]); patch.set_edgecolor(COUNTY_COLORS[c])
    ax.set_yticks(range(1, len(counties) + 1), counties)
    for i, d in enumerate(data, 1):
        ax.text(d.median(), i + 0.33, f"median ${d.median():,.0f}", ha="center", color=MUTED,
                fontsize=9)
    ax.set_title("Price per square foot by county")
    ax.set_xlabel("Sale price per sqft (whiskers: 1.5x IQR)"); ax.grid(axis="y", visible=False)
    plotstyle.dollars(ax, "x")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    fig.savefig(config.FIGURES / "02_price_per_sqft_by_county.png"); plt.close(fig)

    z = df.groupby(["zip_code", "county"]).agg(
        lat=("zip_lat", "first"), lng=("zip_lng", "first"),
        med=("price", "median"), n=("price", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(7, 7.5))
    sc = ax.scatter(z["lng"], z["lat"], c=np.log(z["med"]), s=20 + z["n"] / 1.5,
                    cmap=plotstyle.SEQ, edgecolor="white", linewidth=1)
    ax.scatter([config.ATL_LON], [config.ATL_LAT], marker="*", s=180, color=ORANGE,
               edgecolor="white", zorder=3)
    ax.annotate("Downtown Atlanta", (config.ATL_LON, config.ATL_LAT), xytext=(8, -4),
                textcoords="offset points", color=MUTED, fontsize=9)
    ax.set_aspect(1 / np.cos(np.radians(34)))
    ax.set_title("Median sale price by zip code (size = sales)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.grid(False)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6)
    ticks = [t for t in (2e5, 3e5, 5e5, 8e5, 1.2e6) if t <= z["med"].max()]
    cb.set_ticks(np.log(ticks))
    cb.set_ticklabels([f"${t/1e6:g}M" if t >= 1e6 else f"${t/1e3:g}K" for t in ticks])
    cb.outline.set_visible(False)
    fig.savefig(config.FIGURES / "03_price_map.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(model.fittedvalues, model.resid, s=4, color=BLUE, alpha=0.35)
    axes[0].axhline(0, color=ORANGE, linewidth=1.5)
    axes[0].set_title("OLS residuals vs. fitted")
    axes[0].set_xlabel("Fitted ln(price)"); axes[0].set_ylabel("Residual")
    (osm, osr), (slope, intercept, _) = stats.probplot(model.resid, dist="norm")
    axes[1].scatter(osm, osr, s=4, color=BLUE, alpha=0.4)
    axes[1].plot(osm, slope * osm + intercept, color=ORANGE, linewidth=1.5)
    axes[1].set_title("Residual Q-Q plot: heavy tails")
    axes[1].set_xlabel("Theoretical quantile"); axes[1].set_ylabel("Residual quantile")
    fig.savefig(config.FIGURES / "04_ols_diagnostics.png"); plt.close(fig)


def main() -> None:
    df = pd.read_parquet(config.FEATURES_PARQUET).query("split == 'train'")
    lines = ["# Statistical analysis: Forsyth, Fulton and Gwinnett counties", "",
             f"Training period sales only (n = {len(df):,}, October 2021 to March 2022).", ""]
    lines += group_tests(df)
    ols_lines, model = ols_model(df)
    lines += ols_lines
    figures(df, model)
    lines += ["## Figures", "", "![](figures/01_price_distribution.png)",
              "![](figures/02_price_per_sqft_by_county.png)", "![](figures/03_price_map.png)",
              "![](figures/04_ols_diagnostics.png)", ""]
    (config.REPORTS / "stats_summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:45]))


if __name__ == "__main__":
    main()
