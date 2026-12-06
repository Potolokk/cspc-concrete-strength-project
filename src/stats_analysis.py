"""Part 3 - Statistical analysis of concrete compressive strength.

Research question: which factors have the strongest relationship with strength,
and how accurately can strength be predicted from mixture composition and age?

Five groups of methods:
    1. Correlations: Pearson and Spearman, cluster-bootstrap 95% confidence
       intervals, cluster permutation test (p-values), correlation heatmap
    2. Relationships between the features: strongly correlated pairs, total mass
       of the mixture, variance inflation factors (VIF)
    3. Statistical tests: Wilcoxon signed-rank test on the SAME mixtures at two ages,
       Mann-Whitney U test for mixtures with / without slag or fly ash
    4. Curve fitting of two empirical laws: Abrams' law (water/binder ratio) and the
       ACI 209 strength-development curve (age)
    5. Multiple linear regression: cluster-robust coefficients, unique contribution
       of each predictor (delta R^2), grouped cross-validation, residual checks
       (Shapiro-Wilk, Q-Q plot, Breusch-Pagan)

Important property of the data: the 1005 rows contain only 427 different mixtures,
because the same mixture was tested at several ages. Rows of one mixture are not
independent, so the bootstrap, the permutation test, the cross-validation folds
and the regression standard errors always keep all rows of a mixture together.

Only numpy, pandas, scipy and matplotlib are used (see environment.yml).
Run from the project root:   python src/stats_analysis.py
or through the pipeline:     snakemake --cores 1
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no window needed, the figures are only saved
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import scipy.stats as stats
from scipy.optimize import curve_fit

CLEAN_PATH = Path("data/Clean_Data.csv")
OUT_DIR = Path("results")
SUMMARY_PATH = OUT_DIR / "Statistical_Analysis_Summary.txt"

TARGET = "Strength"
# The original column names are very long, so they get short names
SHORT_NAMES = {
    "Cement (component 1)(kg in a m^3 mixture)": "Cement",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)": "Slag",
    "Fly Ash (component 3)(kg in a m^3 mixture)": "FlyAsh",
    "Water  (component 4)(kg in a m^3 mixture)": "Water",
    "Superplasticizer (component 5)(kg in a m^3 mixture)": "Superplasticizer",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)": "CoarseAgg",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)": "FineAgg",
    "Age (day)": "Age",
    "Concrete compressive strength(MPa, megapascals)": TARGET,
}
INGREDIENTS = ["Cement", "Slag", "FlyAsh", "Water", "Superplasticizer",
               "CoarseAgg", "FineAgg"]
FEATURES = INGREDIENTS + ["Age"]
LABELS = {"Cement": "Cement", "Slag": "Slag", "FlyAsh": "Fly ash", "Water": "Water",
          "Superplasticizer": "Superplast.", "CoarseAgg": "Coarse agg.",
          "FineAgg": "Fine agg.", "Age": "Age", "Strength": "Strength",
          "WB": "Water/binder", "lnAge": "Age (log)"}

ALPHA = 0.05      # significance level of every test
SEED = 42         # fixed seed -> bootstrap and folds are reproducible
N_BOOT = 10000    # bootstrap resamples for the confidence intervals of correlations
N_PERM = 10000    # permutations for the p-values of correlations (smallest p = 1e-4)
N_BOOT_FIT = 2000 # bootstrap resamples for curve fits (every resample is a new fit)
N_FOLDS = 10      # cross-validation folds
AGE_STEPS = [(3, 7), (7, 28), (28, 90), (90, 180), (180, 365)]  # paired age tests
ACI_BETA = 0.85   # ACI 209 default for moist-cured ordinary (Type I) cement
INTERACTIONS = ["Cement", "Slag", "FlyAsh", "Water"]   # multiplied by ln(Age) in model D
MODELS = {
    "A": ("8 raw variables", FEATURES),
    "B": ("7 ingredients + ln(Age)", INGREDIENTS + ["lnAge"]),
    "C": ("water/binder + ln(Age)", ["WB", "lnAge"]),
    "D": ("B + ln(Age)^2 + ln(Age) x binder/water",
          INGREDIENTS + ["lnAge", "lnAge2"] + [f"lnAge_x_{c}" for c in INTERACTIONS]),
}
MAIN_MODEL = "B"

# chart colours: validated categorical pair (blue, orange) + neutral inks
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
INK, GRID, AXIS = "#191919", "#e7e7e7", "#c2c2c2"


# ------------------------------------------------------------------ data
def load_clean(path=CLEAN_PATH):
    '''Loads the cleaned dataset made by src/data.py and gives the columns short names'''
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"file not found {path} (run src/data.py first)")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={k.strip(): v for k, v in SHORT_NAMES.items()})
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"columns not found in {path}: {sorted(missing)}")
    return df


def add_derived(df):
    '''Adds derived variables: mixture id (same recipe -> same id), binder content,
    water/binder ratio, ln(age), its square and its products with the binder
    components and water (for model D), and the total mass of the mixture'''
    out = df.copy()
    out["Mix"] = out.groupby(INGREDIENTS).ngroup()
    out["Binder"] = out["Cement"] + out["Slag"] + out["FlyAsh"]
    out["WB"] = out["Water"] / out["Binder"]
    out["lnAge"] = np.log(out["Age"])
    out["lnAge2"] = out["lnAge"] ** 2               # saturation of strength with age
    for col in INTERACTIONS:                        # age effect depends on composition
        out[f"lnAge_x_{col}"] = out["lnAge"] * out[col]
    out["TotalMass"] = out[INGREDIENTS].sum(axis=1)
    return out


def r2_score(y, pred):
    '''Coefficient of determination R^2 = 1 - SSE / SST'''
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


# ------------------------------------------------------------ 1. correlations
def correlation_matrix(df, cols, method="pearson"):
    '''Correlation matrix of the given columns ("pearson" or "spearman")'''
    return df[cols].corr(method=method)


def resample_clusters(groups, n_boot, seed):
    '''Generator of bootstrap row indices: whole groups (mixtures) are drawn with
    replacement, because the rows of one mixture are not independent.'''
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    rows_of = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for _ in range(n_boot):
        pick = rng.integers(0, len(rows_of), len(rows_of))
        yield np.concatenate([rows_of[i] for i in pick])


def cluster_bootstrap_corr(df, cols, target=TARGET, groups="Mix",
                           n_boot=N_BOOT, seed=SEED):
    '''95% confidence interval of the Pearson r between each column and the target,
    by cluster bootstrap (Monte Carlo): whole mixtures are drawn with replacement,
    so repeated tests of one mixture are not treated as independent.'''
    data = df[cols + [target]].to_numpy(float)
    boot = np.array([np.corrcoef(data[idx].T)[-1, :-1]
                     for idx in resample_clusters(df[groups], n_boot, seed)])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"ci_low": low, "ci_high": high}, index=cols)


def cluster_permutation_corr(df, cols, target=TARGET, groups="Mix",
                             n_perm=N_PERM, seed=SEED):
    '''Cluster permutation test (Monte Carlo) of H0: no correlation between each
    column and the target. The null distribution is built by shuffling:
      - a recipe variable (the same for all rows of a mixture) is shuffled between
        mixtures, so every mixture keeps all its rows;
      - a variable that changes inside a mixture (age) is shuffled between the rows
        of the same mixture.
    Two-sided p = (1 + number of shuffles with |r*| >= |r|) / (n_perm + 1).'''
    rng = np.random.default_rng(seed)
    y = df[target].to_numpy(float)
    yc = (y - y.mean()) / np.linalg.norm(y - y.mean())
    _, g = np.unique(df[groups].to_numpy(), return_inverse=True)
    n = len(y)

    def corr_with_y(X):
        '''Pearson r of every row of X with y'''
        Xc = X - X.mean(axis=1, keepdims=True)
        return Xc @ yc / np.linalg.norm(Xc, axis=1)

    p = {}
    for col in cols:
        x = df[col].to_numpy(float)
        r_obs = corr_with_y(x[None, :])[0]
        null = np.empty(n_perm)
        if pd.Series(x).groupby(g).nunique().max() == 1:   # shuffle between mixtures
            x_mix = pd.Series(x).groupby(g).first().to_numpy()
            for start in range(0, n_perm, 1000):
                m = min(1000, n_perm - start)
                perms = np.argsort(rng.random((m, len(x_mix))), axis=1)
                null[start:start + m] = corr_with_y(x_mix[perms][:, g])
        else:                                                 # shuffle inside mixtures
            rows_by_mix = np.lexsort((np.arange(n), g))
            for b in range(n_perm):
                shuffled = np.lexsort((rng.random(n), g))
                x_perm = np.empty(n)
                x_perm[rows_by_mix] = x[shuffled]
                null[b] = corr_with_y(x_perm[None, :])[0]
        p[col] = (1 + np.sum(np.abs(null) >= abs(r_obs) - 1e-12)) / (n_perm + 1)
    return pd.Series(p, name="p_perm")


def strength_correlations(df, cols):
    '''Pearson r and Spearman rho of every column with strength, with the cluster-
    bootstrap 95% CI and the cluster-permutation p-value of r. Bonferroni: significant
    only if p_perm < ALPHA / number of variables. p_naive (scipy.stats.pearsonr,
    assumes independent rows) is kept only for comparison.'''
    rows = []
    for col in cols:
        r, p = stats.pearsonr(df[col], df[TARGET])
        rho, _ = stats.spearmanr(df[col], df[TARGET])
        rows.append({"variable": col, "pearson_r": r, "spearman_rho": rho, "p_naive": p})
    res = pd.DataFrame(rows).set_index("variable")
    res = res.join(cluster_bootstrap_corr(df, cols))
    res = res.join(cluster_permutation_corr(df, cols))
    res["significant_bonferroni"] = res["p_perm"] < ALPHA / len(cols)
    return res


# --------------------------------------------- 2. relationships between features
def strong_pairs(corr, threshold=0.35):
    '''Feature pairs whose |correlation| is at least the threshold, strongest first'''
    cols = corr.columns
    pairs = [(cols[i], cols[j], corr.iloc[i, j])
             for i in range(len(cols)) for j in range(i + 1, len(cols))
             if abs(corr.iloc[i, j]) >= threshold]
    pairs.sort(key=lambda t: -abs(t[2]))
    return pd.DataFrame(pairs, columns=["feature_1", "feature_2", "r"])


def vif(df, cols):
    '''Variance inflation factor VIF = 1 / (1 - R^2), where R^2 comes from regressing
    the feature on all the other features. VIF > 5 means strong multicollinearity.'''
    out = {}
    for col in cols:
        others = [c for c in cols if c != col]
        X = np.column_stack([np.ones(len(df)), df[others].to_numpy(float)])
        y = df[col].to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[col] = 1 / (1 - r2_score(y, X @ beta))
    return pd.Series(out, name="VIF")


# --------------------------------------------------------- 3. statistical tests
def paired_age_tests(df, steps=AGE_STEPS):
    '''Wilcoxon signed-rank test on the SAME mixture tested at two ages
    (H0: no change of strength). Returns the number of pairs, median gain,
    share of mixtures that became stronger and the p-value of every step.'''
    mean = df.groupby(["Mix", "Age"])[TARGET].mean().unstack()
    rows = []
    for a, b in steps:
        pair = mean[[a, b]].dropna()
        gain = pair[b] - pair[a]
        w, p = stats.wilcoxon(pair[b], pair[a])
        rows.append({"from_day": a, "to_day": b, "n_pairs": len(pair),
                     "median_gain_MPa": gain.median(),
                     "share_increased": (gain > 0).mean(), "W": w, "p_value": p})
    res = pd.DataFrame(rows)
    res["significant_bonferroni"] = res["p_value"] < ALPHA / len(res)
    return res


def age_ratio_table(df):
    '''Mean strength of every mixture at every age divided by the strength of the same
    mixture at 28 days (only mixtures that were tested at 28 days)'''
    mean = df.groupby(["Mix", "Age"], as_index=False)[TARGET].mean()
    f28 = mean[mean["Age"] == 28].set_index("Mix")[TARGET]
    out = mean[mean["Mix"].isin(f28.index)].copy()
    out["ratio"] = out[TARGET] / out["Mix"].map(f28)
    has_scm = df.groupby("Mix")[["Slag", "FlyAsh"]].first().sum(axis=1) > 0
    out["has_scm"] = out["Mix"].map(has_scm).astype(bool)
    return out


def scm_tests(ratios):
    '''Mann-Whitney U test: do mixtures with slag or fly ash (supplementary
    cementitious materials, SCM) gain strength differently from plain cement
    mixtures? Compares f(t)/f(28) at 7 days and at 56-100 days, one value per mixture.'''
    rows = []
    for name, sel in [("7 days", ratios["Age"] == 7),
                      ("56-100 days", ratios["Age"].between(56, 100))]:
        per_mix = ratios[sel].groupby("Mix").agg(ratio=("ratio", "mean"),
                                                 has_scm=("has_scm", "first"))
        scm = per_mix.loc[per_mix["has_scm"].astype(bool), "ratio"]
        plain = per_mix.loc[~per_mix["has_scm"].astype(bool), "ratio"]
        u, p = stats.mannwhitneyu(scm, plain, alternative="two-sided")
        rows.append({"age": name, "n_with_scm": len(scm), "n_plain": len(plain),
                     "median_with_scm": scm.median(), "median_plain": plain.median(),
                     "U": u, "p_value": p})
    return pd.DataFrame(rows)


# ----------------------------------------------------------- 4. curve fitting
def abrams(wb, A, B):
    '''Abrams' law: strength = A / B ** (water/binder)'''
    return A / B ** np.asarray(wb, float)


def aci_ratio(t, beta):
    '''ACI 209 strength development f(t)/f(28) = t / (a + beta*t) with a = 28(1 - beta),
    so that the ratio is exactly 1 at 28 days'''
    t = np.asarray(t, float)
    return t / (28 * (1 - beta) + beta * t)


def fit_curve(func, x, y, p0, bounds=(-np.inf, np.inf)):
    '''Least-squares fit with scipy.optimize.curve_fit.
    Returns the parameters, their standard errors (these assume independent points)
    and R^2.'''
    x, y = np.asarray(x, float), np.asarray(y, float)
    params, cov = curve_fit(func, x, y, p0=p0, bounds=bounds)
    return params, np.sqrt(np.diag(cov)), r2_score(y, func(x, *params))


def cluster_bootstrap_fit(func, x, y, groups, p0, bounds=(-np.inf, np.inf),
                          n_boot=N_BOOT_FIT, seed=SEED):
    '''Uncertainty of curve-fit parameters by cluster bootstrap: whole mixtures are
    drawn with replacement and the curve is fitted again every time.
    Returns the bootstrap standard error and the 95% interval of every parameter.'''
    x, y = np.asarray(x, float), np.asarray(y, float)
    estimates = []
    for idx in resample_clusters(groups, n_boot, seed):
        try:
            params, _ = curve_fit(func, x[idx], y[idx], p0=p0, bounds=bounds)
        except RuntimeError:      # a resample where the fit does not converge
            continue
        estimates.append(params)
    estimates = np.array(estimates)
    return estimates.std(axis=0, ddof=1), np.percentile(estimates, [2.5, 97.5], axis=0)


# ---------------------------------------------------------------- 5. regression
def design(X):
    '''Adds the intercept column of ones to the predictor matrix'''
    X = np.asarray(X, float)
    return np.column_stack([np.ones(len(X)), X])


def ols(X, y, names, groups=None):
    '''Multiple linear regression y = b0 + b1*x1 + ... solved by least squares.
    groups=None  -> classical standard errors;
    groups=array -> cluster-robust standard errors (sandwich estimator), valid when
                    the error variance is not constant and the rows of one group
                    (here: one mixture) are correlated.
    Returns the coefficient table and a dict with R^2, adjusted R^2, the F-test of
    "all slopes = 0" (classical, or a cluster-robust Wald test when groups are given),
    RMSE, fitted values and residuals.'''
    Xc, y = design(X), np.asarray(y, float)
    n, k = Xc.shape[0], Xc.shape[1] - 1
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    fitted = Xc @ beta
    resid = y - fitted
    dof = n - k - 1
    bread = np.linalg.inv(Xc.T @ Xc)
    if groups is None:
        cov = resid @ resid / dof * bread
        dof_t = dof
    else:
        scores = pd.DataFrame(Xc * resid[:, None]).groupby(np.asarray(groups)).sum()
        scores = scores.to_numpy()
        G = len(scores)
        cov = G / (G - 1) * (n - 1) / dof * bread @ (scores.T @ scores) @ bread
        dof_t = G - 1
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof_t)
    r2 = r2_score(y, fitted)
    if groups is None:   # classical F-test of H0: all slopes are 0
        f_stat = (r2 / k) / ((1 - r2) / dof)
    else:                # cluster-robust Wald test of the same H0
        slopes = beta[1:]
        f_stat = slopes @ np.linalg.solve(cov[1:, 1:], slopes) / k
    table = pd.DataFrame({"coef": beta, "std_err": se, "t": t, "p_value": p},
                         index=["Intercept"] + list(names))
    info = {"n": n, "k": k, "R2": r2, "adj_R2": 1 - (1 - r2) * (n - 1) / dof,
            "F": f_stat, "F_p": stats.f.sf(f_stat, k, dof_t),
            "RMSE": np.sqrt(np.mean(resid ** 2)), "fitted": fitted, "resid": resid,
            "cov": cov, "dof_t": dof_t}
    return table, info


def wald_test(table, info, terms):
    '''Wald test of H0: the coefficients of all the given terms are 0, with the
    covariance returned by ols() (cluster-robust when ols got groups)'''
    idx = [table.index.get_loc(t) for t in terms]
    b = table["coef"].to_numpy()[idx]
    f_stat = b @ np.linalg.solve(info["cov"][np.ix_(idx, idx)], b) / len(idx)
    return f_stat, stats.f.sf(f_stat, len(idx), info["dof_t"])


def delta_r2(df, cols, y):
    '''Unique contribution of every predictor: drop of R^2 when it is removed'''
    full = ols(df[cols], y, cols)[1]["R2"]
    out = {}
    for c in cols:
        rest = [x for x in cols if x != c]
        out[c] = full - ols(df[rest], y, rest)[1]["R2"]
    return pd.Series(out, name="delta_R2")


def group_folds(groups, k=N_FOLDS, seed=SEED):
    '''Splits the rows into k folds so that all rows of one group (mixture) fall in
    the same fold. Returns a list of boolean masks (True = test rows of the fold).'''
    groups = np.asarray(groups)
    unique = np.unique(groups)
    np.random.default_rng(seed).shuffle(unique)
    return [np.isin(groups, part) for part in np.array_split(unique, k)]


def cross_validate(X, y, groups, k=N_FOLDS, seed=SEED):
    '''Grouped k-fold cross-validation of the linear model: it is always tested on
    mixtures it has never seen. Returns the out-of-fold predictions and R^2 / RMSE
    (pooled over all folds, plus the standard deviation between folds).'''
    X, y = np.asarray(X, float), np.asarray(y, float)
    pred = np.empty_like(y)
    fold_r2, fold_rmse = [], []
    for test in group_folds(groups, k, seed):
        beta, *_ = np.linalg.lstsq(design(X[~test]), y[~test], rcond=None)
        pred[test] = design(X[test]) @ beta
        fold_r2.append(r2_score(y[test], pred[test]))
        fold_rmse.append(np.sqrt(np.mean((y[test] - pred[test]) ** 2)))
    return pred, {"R2": r2_score(y, pred), "RMSE": np.sqrt(np.mean((y - pred) ** 2)),
                  "R2_sd": np.std(fold_r2, ddof=1), "RMSE_sd": np.std(fold_rmse, ddof=1)}


def sd_by_third(info):
    '''Residual standard deviation in the lower, middle and upper third of the
    predicted values (shows whether the error grows with the prediction)'''
    lo, hi = np.quantile(info["fitted"], [1 / 3, 2 / 3])
    parts = [info["fitted"] < lo, (info["fitted"] >= lo) & (info["fitted"] < hi),
             info["fitted"] >= hi]
    return [info["resid"][m].std() for m in parts]


def breusch_pagan(X, resid):
    '''Breusch-Pagan test (Koenker form), H0: the residual variance is constant.
    LM = n * R^2 of the regression of the squared residuals on the predictors.'''
    X, e2 = np.asarray(X, float), np.asarray(resid, float) ** 2
    beta, *_ = np.linalg.lstsq(design(X), e2, rcond=None)
    lm = len(e2) * r2_score(e2, design(X) @ beta)
    return lm, stats.chi2.sf(lm, X.shape[1])


# ------------------------------------------------------------------- figures
def set_style():
    '''Small, print-sized figure style (figures are made for a two-column paper)'''
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": GREY, "axes.titlecolor": INK,
        "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def minus(text):
    '''Typographic minus sign for numbers printed on figures'''
    return text.replace("-", "\u2212")


def plot_heatmap(corr, path):
    '''Lower triangle of the Pearson correlation matrix, diverging blue-grey-red scale'''
    labels = [LABELS[c] for c in corr.columns]
    values = corr.to_numpy()[1:, :-1]            # drop the diagonal row/column
    mask = np.triu(np.ones_like(values, bool), k=1)
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#c0363a"])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(np.ma.array(values, mask=mask), cmap=cmap, vmin=-1, vmax=1)
    for i in range(values.shape[0]):
        for j in range(i + 1):
            v = values[i, j]
            ax.text(j, i, minus(f"{v:.2f}"), ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.55 else INK)
    ax.set_xticks(range(len(labels) - 1))
    ax.set_xticklabels(labels[:-1], rotation=45, ha="right")
    ax.set_yticks(range(len(labels) - 1))
    ax.set_yticklabels(labels[1:])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Pearson r", color=GREY)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0)
    fig.savefig(path)
    plt.close(fig)


def plot_laws(d28, ab, ratios, aci, path):
    '''(a) Abrams' law for the 28-day strength, (b) ACI 209 strength development'''
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    (A, B), (sA, sB), r2 = ab
    ax1.scatter(d28["WB"], d28[TARGET], s=7, color=BLUE, alpha=0.5, linewidths=0,
                label=f"samples tested at 28 days (n = {len(d28)})")
    x = np.linspace(d28["WB"].min(), d28["WB"].max(), 200)
    ax1.plot(x, abrams(x, A, B), color=ORANGE, lw=1.6,
             label=f"fit: A = {A:.0f} \u00b1 {sA:.0f} MPa, B = {B:.1f} \u00b1 {sB:.1f}")
    ax1.text(0.97, 0.62, f"$f_{{28}} = A / B^{{\\,w/b}}$\n$R^2$ = {r2:.2f}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7)
    ax1.set_xlabel("Water/binder ratio  w / (cement + slag + fly ash)")
    ax1.set_ylabel("28-day strength (MPa)")
    ax1.set_title("(a) Abrams' law", loc="left")
    ax1.legend(loc="upper right")

    (beta,), (s_beta,) = aci
    ax2.axhline(1, color=AXIS, lw=0.6)
    ax2.scatter(ratios["Age"], ratios["ratio"], s=7, color=BLUE, alpha=0.4,
                linewidths=0, label=f"same mixture, f(t)/f(28) (n = {len(ratios)})")
    t = np.geomspace(1, 365, 300)
    ax2.plot(t, aci_ratio(t, beta), color=ORANGE, lw=1.6,
             label=f"fit: \u03b2 = {beta:.3f} \u00b1 {s_beta:.3f}")
    ax2.plot(t, aci_ratio(t, ACI_BETA), color=GREY, lw=1.1, ls="--",
             label=f"ACI 209 default: \u03b2 = {ACI_BETA}")
    ax2.set_xscale("log")
    ticks = [1, 3, 7, 14, 28, 56, 90, 180, 365]
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([str(v) for v in ticks])
    ax2.minorticks_off()
    ax2.set_xlabel("Age (days, log scale)")
    ax2.set_ylabel("Strength / strength at 28 days")
    ax2.set_title("(b) Strength development with age", loc="left")
    ax2.legend(loc="upper left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path)
    plt.close(fig)


def plot_regression_check(y, cv_pred, cv_info, resid, shapiro_p, path):
    '''(a) cross-validated predictions vs measured strength, (b) Q-Q plot of residuals'''
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.45, 1.95))
    lim = [min(y.min(), cv_pred.min()) - 2, max(y.max(), cv_pred.max()) + 2]
    ax1.plot(lim, lim, color=GREY, lw=0.8, ls="--")
    ax1.scatter(y, cv_pred, s=4, color=BLUE, alpha=0.45, linewidths=0)
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_aspect("equal")
    ax1.text(0.04, 0.96, f"CV $R^2$ = {cv_info['R2']:.2f}\nRMSE = {cv_info['RMSE']:.1f} MPa",
             transform=ax1.transAxes, ha="left", va="top", fontsize=6)
    ax1.set_xlabel("Measured (MPa)", fontsize=6.5)
    ax1.set_ylabel("Predicted (MPa)", fontsize=6.5)
    ax1.set_title("(a) Unseen mixtures", loc="left", fontsize=7)

    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    ax2.scatter(osm, osr, s=4, color=BLUE, alpha=0.45, linewidths=0)
    ax2.plot(osm, intercept + slope * osm, color=ORANGE, lw=1.2)
    ax2.text(0.04, 0.96, minus(f"Shapiro\u2013Wilk\np = {shapiro_p:.1e}"),
             transform=ax2.transAxes, ha="left", va="top", fontsize=6)
    ax2.set_xlabel("Normal quantiles", fontsize=6.5)
    ax2.set_ylabel("Residual (MPa)", fontsize=6.5)
    ax2.set_title("(b) Normal Q\u2013Q plot", loc="left", fontsize=7)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=6)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def plot_factor_summary(corr_tab, dr2, path):
    '''(a) Pearson r with 95% bootstrap CI, (b) unique contribution delta R^2'''
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.3))
    c = corr_tab.sort_values("pearson_r")
    pos = np.arange(len(c))
    err = np.vstack([c["pearson_r"] - c["ci_low"], c["ci_high"] - c["pearson_r"]])
    ax1.barh(pos, c["pearson_r"], height=0.55, color=BLUE)
    ax1.errorbar(c["pearson_r"], pos, xerr=err, fmt="none", ecolor=INK, elinewidth=0.8,
                 capsize=2)
    ax1.axvline(0, color=AXIS, lw=0.8)
    ax1.set_yticks(pos)
    ax1.set_yticklabels([LABELS[v] for v in c.index])
    ax1.set_xlabel("Pearson r with strength (95% bootstrap CI)")
    ax1.set_title("(a) Simple correlation", loc="left")
    ax1.grid(axis="y", visible=False)

    d = (100 * dr2).sort_values()
    ax2.barh(np.arange(len(d)), d, height=0.55, color=BLUE)
    ax2.set_yticks(np.arange(len(d)))
    ax2.set_yticklabels([LABELS[v] for v in d.index])
    ax2.set_xlabel("Drop of $R^2$ when removed from model B (%)")
    ax2.set_title("(b) Unique contribution in the regression", loc="left")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------- summary
def fmt(table):
    '''Formats a table for the text summary'''
    return table.to_string(float_format=lambda v: f"{v:.4g}")


def fmt_p(p):
    '''Formats a p-value (p = 0 means it is below the floating-point limit)'''
    return "< 1e-300" if p == 0 else f"{p:.3g}"


def main():
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_derived(load_clean())
    y = df[TARGET].to_numpy(float)
    mixes = df["Mix"].to_numpy()
    lines = ["STATISTICAL ANALYSIS OF CONCRETE COMPRESSIVE STRENGTH (part 3)",
             f"rows: {len(df)}, different mixtures: {df['Mix'].nunique()}, "
             f"alpha = {ALPHA}, bootstrap resamples = {N_BOOT}, CV folds = {N_FOLDS}, "
             f"seed = {SEED}", ""]

    # 1. correlations
    pearson = correlation_matrix(df, FEATURES + [TARGET], "pearson")
    spearman = correlation_matrix(df, FEATURES + [TARGET], "spearman")
    pearson.round(4).to_csv(OUT_DIR / "correlation_matrix_pearson.csv")
    spearman.round(4).to_csv(OUT_DIR / "correlation_matrix_spearman.csv")
    plot_heatmap(pearson, OUT_DIR / "correlation_heatmap.png")
    corr_tab = strength_correlations(df, FEATURES + ["WB"])
    lines += ["1. CORRELATIONS",
              "Pearson correlation matrix:", fmt(pearson.round(3)), "",
              "Spearman correlation matrix:", fmt(spearman.round(3)), "",
              "Correlation of each variable with strength. CI: cluster bootstrap over "
              f"mixtures ({N_BOOT} resamples). p_perm: cluster permutation test "
              f"({N_PERM} shuffles, smallest possible p = {1 / (N_PERM + 1):.4f}); "
              f"significance uses p_perm with Bonferroni over {len(corr_tab)} variables "
              f"(threshold {ALPHA / len(corr_tab):.4f}).",
              "p_naive (scipy.stats.pearsonr) treats the 1005 rows as independent and is "
              "shown only for comparison:",
              fmt(corr_tab.sort_values("pearson_r", key=abs, ascending=False).assign(
                  p_perm=lambda t: t["p_perm"].map(lambda p: f"{p:.4f}"))), ""]

    # 2. relationships between features
    pairs = strong_pairs(pearson.loc[FEATURES, FEATURES])
    vifs = vif(df, FEATURES)
    mass = df["TotalMass"]
    lines += ["2. RELATIONSHIPS BETWEEN FEATURES",
              "Feature pairs with |r| >= 0.35:", fmt(pairs), "",
              f"Total mass of the 7 ingredients: mean {mass.mean():.0f} kg/m3, "
              f"SD {mass.std():.0f} kg/m3 (CV {100 * mass.std() / mass.mean():.1f}%), "
              f"range {mass.min():.0f}-{mass.max():.0f} kg/m3",
              "-> the ingredients add up to an almost constant mass, so they cannot vary "
              "independently", "",
              "Variance inflation factors (VIF > 5 = strong multicollinearity):",
              fmt(vifs.round(2)), ""]

    # 3. statistical tests
    paired = paired_age_tests(df)
    ratios = age_ratio_table(df)
    scm = scm_tests(ratios)
    lines += ["3. STATISTICAL TESTS",
              "Wilcoxon signed-rank test, same mixture at two ages "
              f"(Bonferroni over {len(paired)} tests):", fmt(paired), "",
              "Mann-Whitney U test, f(t)/f(28) of mixtures with vs without slag/fly ash:",
              fmt(scm), ""]

    # 4. curve fitting
    d28 = df[df["Age"] == 28]
    ab = fit_curve(abrams, d28["WB"], d28[TARGET], p0=[100, 5],
                   bounds=([0, 1], [np.inf, np.inf]))
    ab_wc = fit_curve(abrams, d28["Water"] / d28["Cement"], d28[TARGET], p0=[100, 5],
                      bounds=([0, 1], [np.inf, np.inf]))
    r_wb28, p_wb28 = stats.pearsonr(d28["WB"], d28[TARGET])
    ab_se, ab_ci = cluster_bootstrap_fit(abrams, d28["WB"], d28[TARGET], d28["Mix"],
                                         p0=ab[0], bounds=([0, 1], [np.inf, np.inf]))
    later = ratios[ratios["Age"] != 28]
    beta, s_beta_naive, r2_aci = fit_curve(aci_ratio, later["Age"], later["ratio"],
                                           p0=[0.8], bounds=(0.01, 0.99))
    beta_se, beta_ci = cluster_bootstrap_fit(aci_ratio, later["Age"], later["ratio"],
                                             later["Mix"], p0=beta, bounds=(0.01, 0.99))
    r2_aci_default = r2_score(later["ratio"], aci_ratio(later["Age"], ACI_BETA))
    plot_laws(d28, (ab[0], ab_se, ab[2]), later, (beta, beta_se),
              OUT_DIR / "empirical_laws.png")
    lines += ["4. CURVE FITTING (scipy.optimize.curve_fit)",
              f"Uncertainties: SE and 95% CI from a cluster bootstrap over mixtures "
              f"({N_BOOT_FIT} refits); curve_fit's own SE assumes independent points.",
              f"Abrams' law f28 = A / B^(w/b), {len(d28)} samples at 28 days "
              f"({d28['Mix'].nunique()} mixtures):",
              f"  A = {ab[0][0]:.1f} MPa, bootstrap SE {ab_se[0]:.1f}, 95% CI "
              f"[{ab_ci[0][0]:.1f}, {ab_ci[1][0]:.1f}] (curve_fit SE {ab[1][0]:.1f})",
              f"  B = {ab[0][1]:.2f}, bootstrap SE {ab_se[1]:.2f}, 95% CI "
              f"[{ab_ci[0][1]:.2f}, {ab_ci[1][1]:.2f}] (curve_fit SE {ab[1][1]:.2f})",
              f"  R^2 = {ab[2]:.3f}; Pearson r(w/b, f28) = {r_wb28:.3f}, p = {fmt_p(p_wb28)}",
              f"  same law with water/cement instead of water/binder: R^2 = {ab_wc[2]:.3f}",
              f"ACI 209 f(t)/f28 = t / (28(1-beta) + beta t), {len(later)} ratios from "
              f"{later['Mix'].nunique()} mixtures:",
              f"  beta = {beta[0]:.3f}, bootstrap SE {beta_se[0]:.3f}, 95% CI "
              f"[{beta_ci[0][0]:.3f}, {beta_ci[1][0]:.3f}] (curve_fit SE {s_beta_naive[0]:.3f})",
              f"  a = {28 * (1 - beta[0]):.2f} days, R^2 = {r2_aci:.3f}, "
              f"long-term limit 1/beta = {1 / beta[0]:.2f}",
              f"  ACI default beta = {ACI_BETA}: R^2 = {r2_aci_default:.3f}, "
              f"long-term limit = {1 / ACI_BETA:.2f}", ""]

    # 5. regression
    comparison, cv_main = [], None
    for key, (desc, cols) in MODELS.items():
        _, info = ols(df[cols], y, cols, groups=mixes)
        pred, cv = cross_validate(df[cols], y, mixes)
        comparison.append({"model": key, "predictors": desc, "R2": info["R2"],
                           "adj_R2": info["adj_R2"], "RMSE": info["RMSE"],
                           "CV_R2": cv["R2"], "CV_R2_sd": cv["R2_sd"],
                           "CV_RMSE": cv["RMSE"], "CV_RMSE_sd": cv["RMSE_sd"],
                           "Wald_F": info["F"], "Wald_p": info["F_p"]})
        if key == MAIN_MODEL:
            cv_main, cv_pred = cv, pred
    comparison = pd.DataFrame(comparison).set_index("model")
    comparison["Wald_p"] = comparison["Wald_p"].map(fmt_p)

    cols = MODELS[MAIN_MODEL][1]
    robust, info = ols(df[cols], y, cols, groups=mixes)
    classic, _ = ols(df[cols], y, cols)
    coef = robust.rename(columns={"std_err": "robust_se", "p_value": "robust_p"})
    coef["classic_p"] = classic["p_value"]
    dr2 = delta_r2(df, cols, y)
    coef["delta_R2"] = dr2
    w_sw, p_sw = stats.shapiro(info["resid"])
    lm, p_bp = breusch_pagan(df[cols], info["resid"])
    _, info_log = ols(df[cols], np.log(y), cols, groups=mixes)
    p_bp_log = breusch_pagan(df[cols], info_log["resid"])[1]
    inter = [f"lnAge_x_{c}" for c in INTERACTIONS]
    table_d, info_d = ols(df[MODELS["D"][1]], y, MODELS["D"][1], groups=mixes)
    f_int, p_int = wald_test(table_d, info_d, inter)
    f_sq, p_sq = wald_test(table_d, info_d, ["lnAge2"])
    paired["model_B_gain_MPa"] = (robust.loc["lnAge", "coef"]
                                  * np.log(paired["to_day"] / paired["from_day"]))
    plot_regression_check(y, cv_pred, cv_main, info["resid"], p_sw,
                          OUT_DIR / "regression_check.png")
    plot_factor_summary(corr_tab, dr2, OUT_DIR / "factor_summary.png")
    lines += ["5. MULTIPLE LINEAR REGRESSION",
              f"Model comparison (CV = grouped {N_FOLDS}-fold cross-validation, "
              "mixtures never shared between training and test folds; Wald_F/Wald_p = "
              "cluster-robust test of 'all slopes = 0'):",
              fmt(comparison), "",
              f"Model {MAIN_MODEL} ({MODELS[MAIN_MODEL][0]}) coefficients, "
              "cluster-robust standard errors by mixture:",
              fmt(coef), "",
              f"Residual checks of model {MAIN_MODEL}:",
              f"  Shapiro-Wilk: W = {w_sw:.4f}, p = {fmt_p(p_sw)}",
              f"  Breusch-Pagan: LM = {lm:.1f}, p = {fmt_p(p_bp)}",
              f"  residual SD for fitted < 30 MPa: {info['resid'][info['fitted'] < 30].std():.2f}"
              f" MPa, fitted >= 50 MPa: {info['resid'][info['fitted'] >= 50].std():.2f} MPa",
              "  residual SD by third of the predicted strength (low/middle/high): "
              + ", ".join(f"{v:.2f}" for v in sd_by_third(info)) + " MPa",
              "  same model for log(strength): residual SD by third "
              + ", ".join(f"{v:.3f}" for v in sd_by_third(info_log))
              + f", Breusch-Pagan p = {fmt_p(p_bp_log)} -> the log transform over-corrects",
              "",
              f"Model D ({MODELS['D'][0]}): extra terms, cluster-robust:",
              fmt(table_d.loc[["lnAge", "lnAge2"] + inter]), "",
              f"  joint Wald test of the 4 age x composition terms: F = {f_int:.2f}, "
              f"p = {fmt_p(p_int)}",
              f"  Wald test of ln(Age)^2: F = {f_sq:.2f}, p = {fmt_p(p_sq)}", "",
              f"Strength gain between ages implied by the ln(Age) term of model {MAIN_MODEL} "
              "vs the measured median gain of the same mixtures:",
              fmt(paired[["from_day", "to_day", "median_gain_MPa", "model_B_gain_MPa"]])]

    summary = "\n".join(lines)
    SUMMARY_PATH.write_text(summary)
    print(summary)
    print(f"\nSaved {SUMMARY_PATH} and figures in {OUT_DIR}/")


if __name__ == "__main__":
    main()
