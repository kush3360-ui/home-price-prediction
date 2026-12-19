"""Step 4: statistical analysis of what drives price, on the training period only.

Writes reports/stats_summary.md plus figures. Uses only training-period sales so
nothing here peeks at the holdout set used to grade the ML models.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from hpp import config, plotstyle
from hpp.plotstyle import BLUE, MUTED, ORANGE, plt

RNG = np.random.default_rng(config.RANDOM_STATE)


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
    out = ["## 1. Group comparisons (raw, no controls)", ""]
    wf, nwf = df.loc[df.waterfront == 1, "price"], df.loc[df.waterfront == 0, "price"]
    t = stats.ttest_ind(np.log(wf), np.log(nwf), equal_var=False)
    u = stats.mannwhitneyu(wf, nwf, alternative="two-sided")
    d, (lo, hi) = bootstrap_median_diff(wf, nwf)
    out += [
        f"**Waterfront vs. not** (n = {len(wf):,} vs. {len(nwf):,})",
        f"- Median price ${wf.median():,.0f} vs. ${nwf.median():,.0f}; "
        f"difference ${d:,.0f} (95% bootstrap CI ${lo:,.0f} to ${hi:,.0f})",
        f"- Welch t-test on log price: t = {t.statistic:.2f}, p = {t.pvalue:.2g}",
        f"- Mann-Whitney U: p = {u.pvalue:.2g}", "",
    ]
    groups = [g["price"].values for _, g in df.groupby("condition") if len(g) > 20]
    kw = stats.kruskal(*groups)
    out += [
        f"**Condition rating (1-5)**: Kruskal-Wallis H = {kw.statistic:.1f}, p = {kw.pvalue:.2g}",
        "",
    ]
    r, p = stats.spearmanr(df["sqft_living"], df["price"])
    out += [f"**Living area vs. price**: Spearman rho = {r:.3f}, p {p_eq(p)}", ""]
    return out


def ols_model(df: pd.DataFrame) -> tuple[list[str], object]:
    formula = (
        "log_price ~ np.log(sqft_living) + np.log(sqft_lot) + bedrooms + bathrooms"
        " + grade + condition + view + waterfront + house_age + was_renovated"
        " + sqft_basement + sale_month_index + C(zipcode)"
    )
    model = smf.ols(formula, data=df).fit(cov_type="HC3")
    keep = [c for c in model.params.index if not c.startswith("C(zipcode)") and c != "Intercept"]
    ci = model.conf_int().loc[keep]
    rows = ["| Term | Coef. | 95% CI | p-value | Effect on price |", "|---|---|---|---|---|"]
    for term in keep:
        coef = model.params[term]
        if term.startswith("np.log"):
            effect = f"+1% size -> {coef:+.2f}% price"
        elif term == "sqft_basement":
            effect = f"{pct(coef * 100):+.2f}% per 100 sqft (basement vs. above-ground)"
        elif term == "house_age":
            effect = f"{pct(coef * 10):+.1f}% per 10 years"
        elif term == "sale_month_index":
            effect = f"{pct(coef):+.2f}% per month (market trend)"
        else:
            effect = f"{pct(coef):+.1f}% per unit"
        rows.append(
            f"| `{term}` | {coef:.4f} | [{ci.loc[term, 0]:.4f}, {ci.loc[term, 1]:.4f}]"
            f" | {fmt_p(model.pvalues[term])} | {effect} |"
        )
    bp = het_breuschpagan(model.resid, model.model.exog)
    num = df[["sqft_living", "sqft_lot", "bedrooms", "bathrooms", "grade", "condition",
              "view", "house_age", "sqft_basement"]].assign(const=1.0)
    vif = {c: variance_inflation_factor(num.values, i) for i, c in enumerate(num.columns)
           if c != "const"}
    out = [
        "## 2. Multiple regression: log(price) with zip code fixed effects", "",
        f"OLS with heteroskedasticity-robust (HC3) standard errors, n = {int(model.nobs):,}, "
        f"R-squared = {model.rsquared:.3f}, adjusted = {model.rsquared_adj:.3f}. "
        f"{df['zipcode'].nunique() - 1} zip code dummies are included but not shown.", "",
        *rows, "",
        f"- Breusch-Pagan test: LM = {bp[0]:.0f}, p = {bp[1]:.2g}. Residual variance is not "
        "constant, which is why HC3 robust errors are used.",
        f"- Largest VIF among numeric predictors: {max(vif, key=vif.get)} = {max(vif.values()):.1f} "
        "(below 10, so multicollinearity is moderate).", "",
        "**Reading it:** holding location and the other features fixed, waterfront homes sell "
        f"for about {pct(model.params['waterfront']):.0f}% more, and each grade step adds about "
        f"{pct(model.params['grade']):.0f}%. Once grade, size, age and zip code are controlled "
        f"for, a renovation adds about {pct(model.params['was_renovated']):.0f}%.", "",
    ]
    return out, model


def figures(df: pd.DataFrame, model) -> None:
    plotstyle.apply()
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df["price"], bins=80, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[0].set_title("Sale prices are right-skewed")
    axes[0].set_xlabel("Sale price"); axes[0].set_ylabel("Homes")
    plotstyle.dollars(axes[0], "x")
    axes[1].hist(df["log_price"], bins=80, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[1].set_title("Log price is close to normal")
    axes[1].set_xlabel("ln(sale price)"); axes[1].set_ylabel("Homes")
    fig.savefig(config.FIGURES / "01_price_distribution.png"); plt.close(fig)

    g = df.groupby("grade")["price"].agg(["median", "size"]).query("size >= 20")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(g.index, g["median"], color=BLUE, width=0.7)
    ax.set_title("Median price climbs steeply with construction grade")
    ax.set_xlabel("King County construction grade"); ax.set_ylabel("Median sale price")
    plotstyle.dollars(ax)
    fig.savefig(config.FIGURES / "02_price_by_grade.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(df["long"], df["lat"], c=df["log_price"], s=3, cmap=plotstyle.SEQ, alpha=0.8)
    ax.set_title("Where the expensive homes are")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.grid(False)
    ax.set_aspect(1 / np.cos(np.radians(47.5)))
    cb = fig.colorbar(sc, ax=ax, shrink=0.7)
    ticks = [2e5, 5e5, 1e6, 2e6, 4e6]
    cb.set_ticks(np.log(ticks)); cb.set_ticklabels([f"${t/1e6:g}M" if t >= 1e6 else f"${t/1e3:g}K" for t in ticks])
    cb.outline.set_visible(False)
    fig.savefig(config.FIGURES / "03_price_map.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(model.fittedvalues, model.resid, s=3, color=BLUE, alpha=0.3)
    axes[0].axhline(0, color=ORANGE, linewidth=1.5)
    axes[0].set_title("OLS residuals vs. fitted")
    axes[0].set_xlabel("Fitted ln(price)"); axes[0].set_ylabel("Residual")
    (osm, osr), (slope, intercept, _) = stats.probplot(model.resid, dist="norm")
    axes[1].scatter(osm, osr, s=3, color=BLUE, alpha=0.4)
    axes[1].plot(osm, slope * osm + intercept, color=ORANGE, linewidth=1.5)
    axes[1].set_title("Residual Q-Q plot: slightly heavy tails")
    axes[1].set_xlabel("Theoretical quantile"); axes[1].set_ylabel("Residual quantile")
    fig.savefig(config.FIGURES / "04_ols_diagnostics.png"); plt.close(fig)


def main() -> None:
    df = pd.read_parquet(config.FEATURES_PARQUET).query("split == 'train'")
    lines = ["# Statistical analysis", "",
             f"Training period sales only (n = {len(df):,}, before {config.HOLDOUT_START}).", ""]
    lines += group_tests(df)
    ols_lines, model = ols_model(df)
    lines += ols_lines
    figures(df, model)
    lines += ["## Figures", "", "![](figures/01_price_distribution.png)",
              "![](figures/02_price_by_grade.png)", "![](figures/03_price_map.png)",
              "![](figures/04_ols_diagnostics.png)", ""]
    (config.REPORTS / "stats_summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
