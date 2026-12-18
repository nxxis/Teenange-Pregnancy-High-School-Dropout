"""
Sensitivity checks for the Phase 3 fertility-dropout association
(design_document.pdf sec. 10.3 pt. 7 and sec. 11). Uses the same sample
and model formulas as src/analysis.py.

  1. Oster (2019) coefficient stability: how strong would unmeasured
     confounding have to be, relative to the measured controls, to push
     the fertility coefficient to zero? (delta above 1 is the usual bar)
  2. Wild cluster bootstrap p-values: with only 51 state clusters, the
     usual cluster-robust p-values can be too small. This bootstrap is
     the standard correction (Cameron, Gelbach & Miller 2008; Webb 2023).
  3. Spatial dependence: Moran's I on state-level residuals, and Conley
     standard errors that allow nearby states' residuals to be correlated.
  4. Leave-one-out refits: does any single state or race group drive the
     result?
  5. Shapley (LMG) R^2 decomposition: how much of the explained variance
     belongs to fertility vs. poverty, uninsurance, region and race (RQ5).

Run from the repository root after src/data_cleaning.py:
    python3 src/robustness.py
"""

import warnings
from itertools import combinations
from math import factorial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from analysis import (
    COVARIATES, MULTIVARIABLE_FORMULA, PRIMARY_RACES,
    _fit_wls, association_sample, load_master,
)
from harmonization import STATE_CENTROID
from plotting import set_style

# numpy 2.x on macOS (Accelerate BLAS) emits false "divide by zero /
# overflow / invalid value encountered in matmul" warnings even for
# well-conditioned matrices. They are silenced here; _cluster_t checks its
# results for non-finite values instead.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

RANDOM_SEED = 42
N_BOOT = 9999          # wild bootstrap replications
N_PERM = 9999          # Moran's I permutations
K_NEIGHBORS = 5        # neighbors per state in the Moran's I weights
TERM = "teen_fertility_rate"   # the coefficient every check focuses on

# Regression-ladder models from analysis.phase3_regression_ladder that the
# checks below are run on (M2 is not needed here).
LADDER_FORMULAS = {
    "M1": "dropout_rate ~ teen_fertility_rate",
    "M3": MULTIVARIABLE_FORMULA,
    "M4": MULTIVARIABLE_FORMULA + " + C(race_ethnicity)",
    "M5": "dropout_rate ~ teen_fertility_rate + C(race_ethnicity) + C(fips)",
}


def _wls(formula: str, sub: pd.DataFrame):
    """Plain inverse-variance WLS fit (no clustering), for when only the
    coefficients, residuals or R^2 are needed."""
    return smf.wls(formula, data=sub, weights=sub["weight"]).fit()


# --- 1. Oster coefficient stability ----------------------------------------

def oster_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Oster (2019) coefficient stability, comparing M1 (no controls) with
    each controlled model (M3, M4, M5).

    delta is how important unmeasured confounders would need to be,
    relative to the measured controls, to make the fertility coefficient
    zero; |delta| > 1 is the usual threshold for a robust result.
    beta_star is the coefficient adjusted for confounding at delta = 1.

    Both depend on R_max, the R^2 a model with all confounders would
    reach. It is reported at Oster's suggested 1.3 x R^2 of the controlled
    model (capped at 1) and at the most conservative value, 1. Weighted
    R^2 is used because all models are WLS. Formulas are Oster's linear
    approximation."""
    sub = association_sample(df)
    base = _wls(LADDER_FORMULAS["M1"], sub)
    b0, r0 = base.params[TERM], base.rsquared
    rows = []
    for label in ["M3", "M4", "M5"]:
        m = _wls(LADDER_FORMULAS[label], sub)
        b1, r1 = m.params[TERM], m.rsquared
        for rmax_rule, rmax in [("1.3 x R_controlled", min(1.0, 1.3 * r1)), ("1.0", 1.0)]:
            movement = (b0 - b1) * (rmax - r1)
            delta = b1 * (r1 - r0) / movement if movement != 0 else np.inf
            beta_star = b1 - (b0 - b1) * (rmax - r1) / (r1 - r0)
            rows.append({
                "controlled_model": label, "rmax_rule": rmax_rule, "r_max": rmax,
                "beta_uncontrolled": b0, "r2_uncontrolled": r0,
                "beta_controlled": b1, "r2_controlled": r1,
                "delta_for_beta_zero": delta, "beta_star_delta_1": beta_star,
                "robust_delta_gt_1": abs(delta) > 1,
            })
    return pd.DataFrame(rows)


# --- 2. Wild cluster bootstrap ---------------------------------------------

# Webb six-point weight distribution (mean 0, variance 1). Recommended over
# the two-point Rademacher weights when there are few clusters.
_WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def _cluster_t(X, y_mat, k, cluster_idx, n_clusters, bread):
    """Cluster-robust (CR1) t-statistic for coefficient k.

    Each column of y_mat is one outcome vector (the observed data or one
    bootstrap draw), so all draws are computed in one pass. `bread` is
    (X'X)^-1 and `cluster_idx` gives each row's cluster number. Returns
    (t, beta_k, se_k), one value per column."""
    n, p = X.shape
    beta = bread @ X.T @ y_mat
    resid = y_mat - X @ beta
    # Sandwich variance for one coefficient: sum over clusters of the
    # squared cluster score for row k of (X'X)^-1 X'.
    z = X @ bread[k]
    scores = np.zeros((n_clusters, y_mat.shape[1]))
    np.add.at(scores, cluster_idx, z[:, None] * resid)
    # CR1 small-sample correction, the same one statsmodels applies.
    c = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - p))
    se = np.sqrt(c * (scores ** 2).sum(axis=0))
    if not (np.all(np.isfinite(beta[k])) and np.all(np.isfinite(se))):
        raise FloatingPointError("non-finite bootstrap statistic")
    return beta[k] / se, beta[k], se


def wild_cluster_bootstrap(df: pd.DataFrame) -> pd.DataFrame:
    """Wild cluster bootstrap-t for H0: fertility coefficient = 0, for M3,
    M4 and M5.

    p-value: the model is refit without the fertility term (imposing the
    null), and new outcomes are built by flipping that model's residuals
    with one Webb weight per state. The p-value is the share of bootstrap
    |t| values at least as large as the observed |t|.

    95% CI: the same procedure without imposing the null, using the
    percentiles of the bootstrap t-distribution.

    Works on the whitened data, so the bootstrap reproduces the WLS fit."""
    sub = association_sample(df)
    rng = np.random.default_rng(RANDOM_SEED)
    codes, cluster_idx = np.unique(sub["fips"].values, return_inverse=True)
    G = len(codes)
    rows = []
    for label in ["M3", "M4", "M5"]:
        m = _wls(LADDER_FORMULAS[label], sub)
        X = m.model.wexog
        y = m.model.wendog
        k = list(m.params.index).index(TERM)
        bread = np.linalg.pinv(X.T @ X)

        t_obs, b_obs, se_obs = _cluster_t(X, y[:, None], k, cluster_idx, G, bread)
        t_obs, b_obs, se_obs = t_obs[0], b_obs[0], se_obs[0]

        # Restricted fit: drop the fertility column, i.e. impose beta_k = 0.
        # Each state's rows share one random weight (v is indexed by cluster).
        X_r = np.delete(X, k, axis=1)
        beta_r = np.linalg.lstsq(X_r, y, rcond=None)[0]
        fit_r = X_r @ beta_r
        u_r = y - fit_r
        v = _WEBB[rng.integers(0, 6, size=(G, N_BOOT))][cluster_idx]
        t_boot, _, _ = _cluster_t(X, fit_r[:, None] + u_r[:, None] * v, k, cluster_idx, G, bread)
        p_wild = (np.abs(t_boot) >= abs(t_obs)).mean()

        # Unrestricted bootstrap-t for the CI: center each draw's t-statistic
        # at the observed coefficient, then invert its percentiles.
        fit_u = X @ (bread @ X.T @ y)
        u_u = y - fit_u
        v2 = _WEBB[rng.integers(0, 6, size=(G, N_BOOT))][cluster_idx]
        t_u, b_u, se_u = _cluster_t(X, fit_u[:, None] + u_u[:, None] * v2, k, cluster_idx, G, bread)
        t_centered = (b_u - b_obs) / se_u
        q_lo, q_hi = np.percentile(t_centered, [2.5, 97.5])

        sm_fit = _fit_wls(LADDER_FORMULAS[label], sub)
        rows.append({
            "model": label, "n": len(sub), "n_clusters": G,
            "fertility_coef": b_obs, "cluster_se_CR1": se_obs, "t_stat": t_obs,
            "p_asymptotic_cluster": sm_fit.pvalues[TERM],
            "p_wild_cluster_bootstrap": p_wild,
            "ci_low_bootstrap_t": b_obs - q_hi * se_obs,
            "ci_high_bootstrap_t": b_obs - q_lo * se_obs,
            "n_boot": N_BOOT, "weights": "Webb 6-point, null imposed",
        })
    return pd.DataFrame(rows)


# --- 3. Spatial dependence ---------------------------------------------------

def _knn_weights(states: list[str], k: int) -> np.ndarray:
    """Row-standardized spatial weights: each state's k nearest states by
    great-circle distance between centroids get weight 1/k, all others 0."""
    lat = np.radians([STATE_CENTROID[s][0] for s in states])
    lon = np.radians([STATE_CENTROID[s][1] for s in states])
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dist = 2 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(dist, np.inf)
    W = np.zeros_like(dist)
    for i in range(len(states)):
        W[i, np.argsort(dist[i])[:k]] = 1.0
    return W / W.sum(axis=1, keepdims=True)


def _morans_i(x: np.ndarray, W: np.ndarray) -> float:
    """Moran's I of values x under weights W. Positive values mean
    neighboring states have similar values."""
    z = x - x.mean()
    return (len(x) / W.sum()) * (z @ W @ z) / (z @ z)


def spatial_moran(df: pd.DataFrame) -> pd.DataFrame:
    """Moran's I test for spatial correlation in model residuals.

    Run on two residual series: the weighted mean residual per state
    (M3 and M4) and the White cells only, the one group observed in all 51
    states (M3, M4, M5). Neighbors are the K_NEIGHBORS nearest states. The
    two-sided p-value comes from randomly reassigning residuals to states
    N_PERM times. Significant correlation would mean clustering by state
    alone understates the uncertainty; conley_standard_errors addresses
    that case."""
    sub = association_sample(df)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for label in ["M3", "M4", "M5"]:
        m = _wls(LADDER_FORMULAS[label], sub)
        r = sub.assign(resid=m.resid.values)
        variants = {"White cells only": r[r["race_ethnicity"] == "White"].set_index("state")["resid"]}
        if label != "M5":
            # Under state FE the weighted state-mean residual is zero by
            # construction, so only the within-state (White) residual is
            # informative for M5.
            variants["state mean residual (weighted)"] = r.groupby("state").apply(
                lambda g: np.average(g["resid"], weights=g["weight"]), include_groups=False)
        for variant, series in variants.items():
            states = list(series.index)
            W = _knn_weights(states, K_NEIGHBORS)
            x = series.values
            i_obs = _morans_i(x, W)
            perm = np.array([_morans_i(rng.permutation(x), W) for _ in range(N_PERM)])
            expected = -1 / (len(x) - 1)
            p = (np.abs(perm - expected) >= abs(i_obs - expected)).mean()
            rows.append({"model": label, "residual": variant, "n_states": len(x),
                         "morans_I": i_obs, "expected_I": expected, "p_permutation": p,
                         "weights": f"{K_NEIGHBORS}-nearest neighbors, row-standardized"})
    return pd.DataFrame(rows)


def _cell_distance_km(states: pd.Series) -> np.ndarray:
    """Great-circle distance in km between the centroids of every pair of
    rows' states (zero for two rows in the same state)."""
    lat = np.radians(states.map(lambda s: STATE_CENTROID[s][0]).values)
    lon = np.radians(states.map(lambda s: STATE_CENTROID[s][1]).values)
    a = (np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def conley_standard_errors(df: pd.DataFrame, cutoffs_km=(500, 1000, 1500)) -> pd.DataFrame:
    """Conley (1999) spatial standard errors for the fertility coefficient
    at several distance cutoffs, next to the usual state-clustered SE.

    Two cells' residuals may be correlated with weight
    max(0, 1 - distance / cutoff) (Bartlett kernel). Cells in the same
    state are at distance 0 and get weight 1, so this includes clustering
    by state and also allows correlation between nearby states. Computed
    on the whitened WLS data; p-values use the normal approximation."""
    sub = association_sample(df)
    dist = _cell_distance_km(sub["state"])
    rows = []
    for label in ["M3", "M4", "M5"]:
        m = _wls(LADDER_FORMULAS[label], sub)
        X, u = m.model.wexog, m.model.wendog - m.model.wexog @ m.params.values
        k = list(m.params.index).index(TERM)
        bread = np.linalg.pinv(X.T @ X)
        scores = X * u[:, None]
        n, p = X.shape
        clustered = _fit_wls(LADDER_FORMULAS[label], sub)
        rows.append({"model": label, "se_type": "clustered by state (CR1)", "cutoff_km": 0,
                     "fertility_coef": m.params[TERM], "se": clustered.bse[TERM],
                     "p_value": clustered.pvalues[TERM]})
        for cutoff in cutoffs_km:
            # Sandwich estimator: bread x (scores' K scores) x bread.
            K = np.clip(1 - dist / cutoff, 0, None)
            V = bread @ (scores.T @ K @ scores) @ bread * n / (n - p)
            se = np.sqrt(V[k, k])
            z = m.params[TERM] / se
            rows.append({"model": label, "se_type": "Conley spatial HAC (Bartlett)", "cutoff_km": cutoff,
                         "fertility_coef": m.params[TERM], "se": se,
                         "p_value": 2 * stats.norm.sf(abs(z))})
    return pd.DataFrame(rows)


# --- 4. Leave-one-out --------------------------------------------------------

def leave_one_out(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit M3, M4 and M5 leaving out one state at a time, then one race
    group at a time.

    Returns (detail, summary): `detail` has the coefficient and p-value
    for every refit; `summary` gives, per model and type of unit dropped,
    the range of coefficients, the largest p-value, which unit produced
    each, and how many refits lose significance at 0.05."""
    sub = association_sample(df)
    detail = []
    for label in ["M3", "M4", "M5"]:
        for state in sorted(sub["state"].unique()):
            m = _fit_wls(LADDER_FORMULAS[label], sub[sub["state"] != state].reset_index(drop=True))
            detail.append({"model": label, "dropped": "state", "dropped_unit": state,
                           "fertility_coef": m.params[TERM], "p_value": m.pvalues[TERM]})
        for race in PRIMARY_RACES:
            m = _fit_wls(LADDER_FORMULAS[label], sub[sub["race_ethnicity"] != race].reset_index(drop=True))
            detail.append({"model": label, "dropped": "race group", "dropped_unit": race,
                           "fertility_coef": m.params[TERM], "p_value": m.pvalues[TERM]})
    detail = pd.DataFrame(detail)
    full = {label: _fit_wls(LADDER_FORMULAS[label], sub).params[TERM] for label in ["M3", "M4", "M5"]}

    summary = []
    for (label, dropped), g in detail.groupby(["model", "dropped"], sort=False):
        lo, hi = g.loc[g["fertility_coef"].idxmin()], g.loc[g["fertility_coef"].idxmax()]
        summary.append({
            "model": label, "dropped": dropped, "n_refits": len(g),
            "full_sample_coef": full[label],
            "min_coef": lo["fertility_coef"], "min_coef_when_dropping": lo["dropped_unit"],
            "max_coef": hi["fertility_coef"], "max_coef_when_dropping": hi["dropped_unit"],
            "max_p_value": g["p_value"].max(),
            "max_p_when_dropping": g.loc[g["p_value"].idxmax(), "dropped_unit"],
            "n_refits_p_ge_0.05": int((g["p_value"] >= 0.05).sum()),
        })
    return detail, pd.DataFrame(summary)


def figure_leave_one_state_out(detail: pd.DataFrame, out_path: str = "figures/phase3_leave_one_state_out.png"):
    """Plot the fertility coefficient from each leave-one-state-out refit,
    sorted, against the full-sample estimate (dashed line), one panel per
    model. Red points are refits where p >= 0.05; the two extreme states
    are labeled."""
    set_style()
    sub_full = association_sample(load_master())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    for ax, label in zip(axes, ["M3", "M4", "M5"]):
        d = detail[(detail["model"] == label) & (detail["dropped"] == "state")].sort_values("fertility_coef")
        full = _fit_wls(LADDER_FORMULAS[label], sub_full).params[TERM]
        colors = np.where(d["p_value"] < 0.05, "#4C72B0", "#C44E52")
        ax.scatter(range(len(d)), d["fertility_coef"], c=colors, s=14)
        ax.axhline(full, color="black", linewidth=1, linestyle="--")
        ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":")
        for _, row in pd.concat([d.head(1), d.tail(1)]).iterrows():
            ax.annotate(row["dropped_unit"], (list(d.index).index(row.name), row["fertility_coef"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_xlabel("states, sorted by coefficient")
    axes[0].set_ylabel("Fertility coefficient (pp per +1/1,000)")
    fig.suptitle("Leave-one-state-out fertility coefficient (dashed = full sample; red = p >= 0.05)",
                 fontsize=12, fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)


# --- 5. Shapley R^2 decomposition --------------------------------------------

# Predictor groups for the Shapley decomposition (name -> formula term).
# Region and race are treated as single groups, not separate dummies.
PREDICTOR_GROUPS = {
    "teen_fertility_rate": "teen_fertility_rate",
    "poverty_rate": "poverty_rate",
    "uninsured_rate": "uninsured_rate",
    "census_region": "C(census_region)",
    "race_ethnicity": "C(race_ethnicity)",
}


def shapley_r2(df: pd.DataFrame) -> pd.DataFrame:
    """Shapley (LMG) decomposition of M4's weighted R^2.

    Each predictor group's share is its average gain in R^2 when added to
    the model, averaged over every possible order of adding the groups.
    The shares sum to the full-model R^2 and, unlike the attenuation
    percentages in the regression ladder, do not depend on the order in
    which controls are added."""
    sub = association_sample(df)
    names = list(PREDICTOR_GROUPS)
    n = len(names)
    # Fit every subset of predictor groups once (2^5 = 32 models). Subsets
    # are stored as tuples in PREDICTOR_GROUPS order so lookups match.
    r2_cache = {(): 0.0}
    for size in range(1, n + 1):
        for subset in combinations(names, size):
            rhs = " + ".join(PREDICTOR_GROUPS[g] for g in subset)
            r2_cache[subset] = _wls(f"dropout_rate ~ {rhs}", sub).rsquared

    # Shapley value of g: weighted average over subsets S not containing g
    # of R^2(S + g) - R^2(S), with weight |S|! (n - |S| - 1)! / n!.
    rows = []
    for g in names:
        others = [x for x in names if x != g]
        value = 0.0
        for size in range(len(others) + 1):
            for subset in combinations(others, size):
                with_g = tuple(x for x in names if x in subset or x == g)
                weight = factorial(size) * factorial(n - size - 1) / factorial(n)
                value += weight * (r2_cache[with_g] - r2_cache[tuple(subset)])
        rows.append({"predictor_group": g, "shapley_r2": value})
    out = pd.DataFrame(rows)
    total = r2_cache[tuple(names)]
    out["share_of_explained_pct"] = 100 * out["shapley_r2"] / total
    out["full_model_r2"] = total
    return out.sort_values("shapley_r2", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    df = load_master()
    pd.set_option("display.width", 200)

    oster = oster_delta(df)
    oster.to_csv("tables/phase3_sensitivity_oster.csv", index=False)
    print("1. Oster coefficient stability:")
    print(oster.round(3).to_string(index=False))

    wild = wild_cluster_bootstrap(df)
    wild.to_csv("tables/phase3_wild_cluster_bootstrap.csv", index=False)
    print("\n2. Wild cluster bootstrap:")
    print(wild.round(4).to_string(index=False))

    moran = spatial_moran(df)
    moran.to_csv("tables/phase3_spatial_moran.csv", index=False)
    print("\n3. Spatial dependence (Moran's I):")
    print(moran.round(4).to_string(index=False))
    conley = conley_standard_errors(df)
    conley.to_csv("tables/phase3_conley_se.csv", index=False)
    print("\n3b. Conley spatial-HAC standard errors:")
    print(conley.round(4).to_string(index=False))

    loo_detail, loo_summary = leave_one_out(df)
    loo_detail.to_csv("tables/phase3_leave_one_out_detail.csv", index=False)
    loo_summary.to_csv("tables/phase3_leave_one_out_summary.csv", index=False)
    figure_leave_one_state_out(loo_detail)
    print("\n4. Leave-one-out:")
    print(loo_summary.round(4).to_string(index=False))

    shap_r2 = shapley_r2(df)
    shap_r2.to_csv("tables/phase3_r2_decomposition.csv", index=False)
    print("\n5. Shapley R^2 decomposition (M4):")
    print(shap_r2.round(4).to_string(index=False))
