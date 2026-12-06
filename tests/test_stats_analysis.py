'''Tests for src/stats_analysis.py (part 3, statistical analysis).
Run from the project root:   python -m pytest tests/
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import stats_analysis as sa  # noqa: E402


def test_ols_recovers_known_coefficients():
    '''On synthetic data y = 2 + 3*x1 - 1.5*x2 + noise the regression finds 2, 3, -1.5'''
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = 2.0 + 3.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.1, size=500)
    table, info = sa.ols(X, y, ["x1", "x2"])
    assert np.allclose(table["coef"], [2.0, 3.0, -1.5], atol=0.05)
    assert info["R2"] > 0.99


def test_cluster_robust_errors_do_not_trust_repeated_rows():
    '''Copying every row 5 times makes the classical standard error ~sqrt(5) times
    too small; the cluster-robust one (copies = one group) stays honest'''
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 1))
    y = 1 + X[:, 0] + rng.normal(size=100)
    X5, y5, groups = np.repeat(X, 5, axis=0), np.repeat(y, 5), np.repeat(np.arange(100), 5)
    classic = sa.ols(X5, y5, ["x"])[0].loc["x", "std_err"]
    robust = sa.ols(X5, y5, ["x"], groups=groups)[0].loc["x", "std_err"]
    assert robust > 1.8 * classic


def test_wald_test_of_a_group_of_terms():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(400, 3))
    y = 1 + 2 * X[:, 0] + rng.normal(size=400)            # x2 and x3 have no effect
    table, info = sa.ols(X, y, ["x1", "x2", "x3"], groups=np.arange(400))
    assert sa.wald_test(table, info, ["x1"])[1] < 1e-10
    assert sa.wald_test(table, info, ["x2", "x3"])[1] > 0.01


def test_vif_is_one_for_independent_and_large_for_collinear_features():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    assert np.allclose(sa.vif(df, ["a", "b"]), 1.0, atol=0.05)
    df["c"] = df["a"] + df["b"] + rng.normal(scale=0.05, size=2000)
    assert sa.vif(df, ["a", "b", "c"]).min() > 50


def test_group_folds_keep_each_group_in_one_fold():
    groups = np.repeat(np.arange(30), 4)
    folds = sa.group_folds(groups, k=5, seed=0)
    assert np.all(np.sum(folds, axis=0) == 1)      # every row is tested exactly once
    for g in np.unique(groups):
        assert sum(fold[groups == g].all() for fold in folds) == 1


def test_curve_fit_recovers_abrams_parameters():
    wb = np.linspace(0.3, 0.9, 50)
    params, se, r2 = sa.fit_curve(sa.abrams, wb, sa.abrams(wb, 120, 15), p0=[100, 5])
    assert np.allclose(params, [120, 15], rtol=1e-3)
    assert r2 > 0.999


def test_aci_ratio_is_one_at_28_days_and_increasing():
    ratio = sa.aci_ratio(np.array([1, 7, 28, 90, 365]), 0.85)
    assert ratio[2] == pytest.approx(1.0)
    assert np.all(np.diff(ratio) > 0)


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    df = pd.DataFrame({"x": x, sa.TARGET: x + rng.normal(size=300), "Mix": np.arange(300)})
    ci = sa.cluster_bootstrap_corr(df, ["x"], n_boot=500)
    r = np.corrcoef(df["x"], df[sa.TARGET])[0, 1]
    assert ci.loc["x", "ci_low"] < r < ci.loc["x", "ci_high"]


def test_permutation_p_value_small_for_real_and_large_for_no_correlation():
    rng = np.random.default_rng(5)
    x = rng.normal(size=300)
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=300),
                       sa.TARGET: x + rng.normal(size=300), "Mix": np.arange(300)})
    p = sa.cluster_permutation_corr(df, ["x", "noise"], n_perm=2000)
    assert p["x"] < 0.001
    assert p["noise"] > 0.01


def test_permutation_p_value_is_not_fooled_by_repeated_rows():
    '''A weak correlation copied 5 times looks "significant" to pearsonr,
    but not to the permutation test that shuffles whole groups'''
    rng = np.random.default_rng(10)
    x = rng.normal(size=60)
    y = 0.15 * x + rng.normal(size=60)          # 60 independent points: p = 0.30
    df = pd.DataFrame({"x": np.repeat(x, 5), sa.TARGET: np.repeat(y, 5),
                       "Mix": np.repeat(np.arange(60), 5)})
    p_naive = sa.stats.pearsonr(df["x"], df[sa.TARGET])[1]
    p_perm = sa.cluster_permutation_corr(df, ["x"], n_perm=2000)["x"]
    assert p_naive < 0.05          # copies make pearsonr call it significant
    assert p_perm > 0.1            # the cluster permutation test does not


def test_permutation_inside_groups_for_a_variable_that_changes_in_a_group():
    '''Age-like variable: shuffled between the rows of the same group'''
    rng = np.random.default_rng(11)
    age = np.tile([1.0, 2.0, 3.0, 4.0], 50)
    level = np.repeat(rng.normal(size=50), 4)            # differences between groups
    df = pd.DataFrame({"Age": age, "Mix": np.repeat(np.arange(50), 4),
                       sa.TARGET: level + 0.5 * age + rng.normal(scale=0.5, size=200)})
    assert sa.cluster_permutation_corr(df, ["Age"], n_perm=999)["Age"] < 0.01
    df[sa.TARGET] = level + rng.normal(scale=0.5, size=200)   # no age effect
    assert sa.cluster_permutation_corr(df, ["Age"], n_perm=999)["Age"] > 0.01


def test_cluster_bootstrap_fit_is_not_fooled_by_repeated_rows():
    '''Copying every point 4 times halves curve_fit's standard error;
    the bootstrap over whole groups does not shrink'''
    rng = np.random.default_rng(6)
    wb = rng.uniform(0.3, 0.9, 80)
    y = sa.abrams(wb, 120, 15) + rng.normal(scale=3, size=80)
    wb4, y4, g4 = np.repeat(wb, 4), np.repeat(y, 4), np.repeat(np.arange(80), 4)
    _, se_naive, _ = sa.fit_curve(sa.abrams, wb4, y4, p0=[100, 5])
    se_boot, _ = sa.cluster_bootstrap_fit(sa.abrams, wb4, y4, g4, p0=[120, 15], n_boot=300)
    assert np.all(se_boot > 1.5 * se_naive)


def test_cluster_robust_f_test_is_not_fooled_by_repeated_rows():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, 2))
    y = 0.3 * X[:, 0] + rng.normal(size=60)
    X5, y5, groups = np.repeat(X, 5, axis=0), np.repeat(y, 5), np.repeat(np.arange(60), 5)
    p_classic = sa.ols(X5, y5, ["a", "b"])[1]["F_p"]
    p_robust = sa.ols(X5, y5, ["a", "b"], groups=groups)[1]["F_p"]
    assert p_robust > 10 * p_classic


def test_breusch_pagan_detects_growing_variance():
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 10, size=(1000, 1))
    assert sa.breusch_pagan(x, rng.normal(size=1000))[1] > 0.01
    assert sa.breusch_pagan(x, rng.normal(size=1000) * x[:, 0])[1] < 1e-6


def test_cleaned_data_loads_with_short_names():
    if not sa.CLEAN_PATH.exists():
        pytest.skip("run src/data.py first")
    df = sa.add_derived(sa.load_clean())
    assert list(df.columns[:9]) == sa.FEATURES + [sa.TARGET]
    assert df["Mix"].nunique() < len(df)    # mixtures are repeated at several ages
    assert df[sa.FEATURES + [sa.TARGET]].notna().all().all()
