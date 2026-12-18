"""
Phases 4-5: machine learning and explainability (design_document.pdf
sec. 10.4-10.5).

With about 200 state-race cells the data cannot support strong prediction
claims, so the models are used to answer three narrower questions:
  (a) Do socioeconomic variables improve prediction beyond teen fertility
      alone? (H4)
  (b) Are prediction errors systematically larger or biased for some race
      groups? (H5 / RQ7)
  (c) Does race add predictive information beyond the measured fertility
      and socioeconomic variables?

Feature sets, all fit on the same rows and the same folds:

  fertility_only : teen_fertility_rate                         (H4 reference)
  A (no race)    : teen_fertility_rate + poverty_rate + uninsured_rate +
                   census_region. Race is not a feature, so we can check
                   whether a model that never sees race still makes
                   uneven errors across race groups.
  B (with race)  : A + race_ethnicity. Large SHAP values for race here
                   point to differences the measured covariates do not
                   explain.

Each model is trained twice and both results are reported:
"inverse_variance" (sample_weight = 1/dropout_se^2, as in the Phase 3
WLS) and "unweighted". This matters for the fairness results. With
inverse-variance weights, American Indian/Alaska Native cells (large SEs)
get well under 1% of the total weight, so the model is fit almost entirely
to the White, Asian and Black cells. Comparing both versions shows whether
a group's errors come from the features or from the group having almost
no weight in training.

Evaluation uses repeated grouped K-fold cross-validation. Whole states,
not single rows, are assigned to folds, because all race rows in a state
share the same state-level covariates and would otherwise leak between
training and test folds. The random fold assignment is repeated N_REPEATS
times because, with only 51 states, results vary noticeably between
assignments. For the fairness analysis, each row's out-of-fold prediction
is averaged across repeats.

SHAP models are fit on the full sample, since SHAP describes what the
fitted model relies on; generalization is measured by the CV results.

The sample is analysis.association_sample(), the same rows as the Phase 3
regressions. Hispanic and Total (no fertility value) and Pacific Islander
(too few states) are excluded, so the fairness results say nothing about
Hispanic students.

Run from the repository root after src/data_cleaning.py:
    python3 src/modeling.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from analysis import association_sample, load_master, PRIMARY_RACES, SPARSE_RACES
from plotting import RACE_PALETTE, set_style

RANDOM_SEED = 42
N_FOLDS = 5        # folds per CV repeat (about 10 states per fold)
N_REPEATS = 20     # independent random fold assignments

NUMERIC_FEATURES = ["teen_fertility_rate", "poverty_rate", "uninsured_rate"]

# Which columns each feature set uses; region and race enter as one-hot
# dummies (see _design_matrix).
FEATURE_SETS = {
    "fertility_only": {"numeric": ["teen_fertility_rate"], "region": False, "race": False},
    "A_no_race": {"numeric": NUMERIC_FEATURES, "region": True, "race": False},
    "B_with_race": {"numeric": NUMERIC_FEATURES, "region": True, "race": True},
}

WEIGHTINGS = ["inverse_variance", "unweighted"]

# Models to evaluate: (model name, feature set, function returning a new
# unfitted estimator). The mean-only baseline ignores the features, so its
# feature set does not matter. Random forests use min_samples_leaf=3 to
# limit overfitting on this small sample.
MODEL_SPECS = [
    ("baseline_mean", "A_no_race", lambda: DummyRegressor(strategy="mean")),
    ("linear", "fertility_only", lambda: LinearRegression()),
    ("random_forest", "fertility_only",
     lambda: RandomForestRegressor(n_estimators=500, random_state=RANDOM_SEED, min_samples_leaf=3, n_jobs=-1)),
    ("linear", "A_no_race", lambda: LinearRegression()),
    ("random_forest", "A_no_race",
     lambda: RandomForestRegressor(n_estimators=500, random_state=RANDOM_SEED, min_samples_leaf=3, n_jobs=-1)),
    ("linear", "B_with_race", lambda: LinearRegression()),
    ("random_forest", "B_with_race",
     lambda: RandomForestRegressor(n_estimators=500, random_state=RANDOM_SEED, min_samples_leaf=3, n_jobs=-1)),
]


def _design_matrix(sub: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Build the feature matrix for one feature set. Region and race are
    one-hot encoded with the first category dropped as the reference."""
    spec = FEATURE_SETS[feature_set]
    X = sub[spec["numeric"]].reset_index(drop=True).copy()
    if spec["region"]:
        X = pd.concat([X, pd.get_dummies(sub["census_region"], prefix="census_region",
                                         drop_first=True).reset_index(drop=True)], axis=1)
    if spec["race"]:
        X = pd.concat([X, pd.get_dummies(sub["race_ethnicity"], prefix="race",
                                         drop_first=True).reset_index(drop=True)], axis=1)
    return X.astype(float)


def _grouped_folds(groups: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Randomly assign each state to one of N_FOLDS folds (as equal in size
    as possible) and return the row indices of each fold's test set."""
    unique = rng.permutation(np.unique(groups))
    fold_of = {g: i % N_FOLDS for i, g in enumerate(unique)}
    assignment = np.array([fold_of[g] for g in groups])
    return [np.where(assignment == k)[0] for k in range(N_FOLDS)]


def _weights(sub: pd.DataFrame, weighting: str) -> np.ndarray:
    """Training sample weights for the given weighting scheme."""
    return sub["weight"].values if weighting == "inverse_variance" else np.ones(len(sub))


def repeated_grouped_cv(sub: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run repeated grouped cross-validation for every model, feature set
    and weighting.

    Within a repeat, all models use the same folds, so their results can
    be compared repeat by repeat. Returns (per-repeat metrics table,
    dict of out-of-fold predictions averaged over repeats, keyed by
    (model, feature_set, weighting))."""
    y = sub["dropout_rate"].values
    groups = sub["fips"].values
    X_by_set = {fs: _design_matrix(sub, fs) for fs in FEATURE_SETS}
    rng = np.random.default_rng(RANDOM_SEED)
    keys = [(m, fs, wt) for m, fs, _ in MODEL_SPECS for wt in WEIGHTINGS]
    makers = {(m, fs): make for m, fs, make in MODEL_SPECS}

    metric_rows = []
    oof_sum = {k: np.zeros(len(sub)) for k in keys}
    for repeat in range(N_REPEATS):
        folds = _grouped_folds(groups, rng)
        oof = {k: np.full(len(sub), np.nan) for k in keys}
        for test_idx in folds:
            train_idx = np.setdiff1d(np.arange(len(sub)), test_idx)
            for name, fs, wt in keys:
                X = X_by_set[fs]
                w = _weights(sub, wt)
                est = makers[(name, fs)]().fit(X.iloc[train_idx], y[train_idx], sample_weight=w[train_idx])
                oof[(name, fs, wt)][test_idx] = est.predict(X.iloc[test_idx])
        for (name, fs, wt), preds in oof.items():
            oof_sum[(name, fs, wt)] += preds
            metric_rows.append({
                "repeat": repeat, "model": name, "feature_set": fs, "weighting": wt,
                "MAE": mean_absolute_error(y, preds),
                "RMSE": np.sqrt(mean_squared_error(y, preds)),
                "R2": r2_score(y, preds),
                "weighted_R2": r2_score(y, preds, sample_weight=sub["weight"].values),
            })
    oof_mean = {k: v / N_REPEATS for k, v in oof_sum.items()}
    return pd.DataFrame(metric_rows), oof_mean


def model_comparison_table(per_repeat: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric across CV repeats. The
    SD shows how much a metric depends on the particular fold split."""
    agg = per_repeat.groupby(["weighting", "model", "feature_set"], sort=False).agg(
        MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
        R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
        weighted_R2_mean=("weighted_R2", "mean"), weighted_R2_sd=("weighted_R2", "std"),
    )
    return agg.reset_index()


def h4_test(per_repeat: pd.DataFrame) -> pd.DataFrame:
    """H4: does adding poverty, uninsurance and region (feature set A)
    predict better than fertility alone?

    For each learner and weighting, compares the two feature sets repeat
    by repeat (same folds). Reports the mean and SD of the RMSE reduction,
    the share of repeats where A has lower RMSE, and the mean R^2 gain."""
    rows = []
    for wt in WEIGHTINGS:
        for name in ["linear", "random_forest"]:
            pr = per_repeat[(per_repeat["model"] == name) & (per_repeat["weighting"] == wt)]
            a = pr[pr["feature_set"] == "fertility_only"].set_index("repeat")
            b = pr[pr["feature_set"] == "A_no_race"].set_index("repeat")
            diff = a["RMSE"] - b["RMSE"]
            rows.append({
                "weighting": wt, "learner": name,
                "comparison": "A_no_race vs fertility_only",
                "mean_RMSE_reduction": diff.mean(), "sd_RMSE_reduction": diff.std(),
                "share_repeats_A_better": (diff > 0).mean(),
                "mean_R2_gain": (b["R2"] - a["R2"]).mean(),
            })
    return pd.DataFrame(rows)


def fairness_report(sub: pd.DataFrame, oof_predictions: np.ndarray, model_label: str) -> pd.DataFrame:
    """Out-of-fold prediction error by race group (RQ7).

    Residual = actual - predicted, so a positive mean residual means the
    model under-predicts dropout for that group and a negative one means it
    over-predicts. The 95% CI for the mean residual comes from resampling
    states (2,000 draws), since cells are not independent. `systematic_bias`
    is True when the CI excludes zero; `reliable_n` marks groups with at
    least 15 cells. A Kruskal-Wallis test compares residuals across groups."""
    residuals = sub["dropout_rate"].values - oof_predictions
    report = pd.DataFrame({"race_ethnicity": sub["race_ethnicity"].values,
                           "fips": sub["fips"].values, "residual": residuals})
    rng = np.random.default_rng(RANDOM_SEED)

    rows = []
    for race, grp in report.groupby("race_ethnicity"):
        states = grp["fips"].unique()
        by_state = {s: grp.loc[grp["fips"] == s, "residual"].values for s in states}
        boot = []
        for _ in range(2000):
            draw = rng.choice(states, size=len(states), replace=True)
            boot.append(np.concatenate([by_state[s] for s in draw]).mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({
            "model": model_label, "race_ethnicity": race, "n": len(grp),
            "MAE": grp["residual"].abs().mean(),
            "mean_residual": grp["residual"].mean(),
            "mean_residual_ci_low": lo, "mean_residual_ci_high": hi,
            "systematic_bias": not (lo <= 0 <= hi),
            "reliable_n": len(grp) >= 15,
        })
    result = pd.DataFrame(rows).sort_values("race_ethnicity")
    stat, p = stats.kruskal(*[g["residual"].values for _, g in report.groupby("race_ethnicity")])
    result["kruskal_wallis_H"] = stat
    result["kruskal_wallis_p"] = p
    return result


def shap_analysis(sub: pd.DataFrame, feature_set: str, out_path: str, title: str) -> pd.Series:
    """Fit a random forest on the full sample (inverse-variance weights, as
    in Phase 3), save a SHAP beeswarm plot to `out_path`, and return the
    mean |SHAP| per feature. One-hot region and race columns are summed
    back into one value per original variable."""
    set_style()
    X = _design_matrix(sub, feature_set)
    rf = RandomForestRegressor(n_estimators=500, random_state=RANDOM_SEED, min_samples_leaf=3, n_jobs=-1)
    rf.fit(X, sub["dropout_rate"].values, sample_weight=sub["weight"].values)

    shap_values = shap.TreeExplainer(rf).shap_values(X)
    shap.summary_plot(shap_values, X, show=False, plot_size=(8.5, 0.45 * X.shape[1] + 2))
    fig, ax = plt.gcf(), plt.gca()
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("SHAP value (impact on predicted dropout rate, pp)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=X.columns)

    def _parent(col: str) -> str:
        """Map a one-hot column name back to its original variable."""
        if col.startswith("census_region_"):
            return "census_region"
        if col.startswith("race_"):
            return "race_ethnicity"
        return col

    return mean_abs.groupby(_parent).sum().sort_values(ascending=False)


# Models shown in the fairness figure:
# (model label in the fairness report, legend text, marker, color).
FAIRNESS_FIGURE_SERIES = [
    ("random_forest / A_no_race / inverse_variance", "RF, race excluded, inverse-variance weights", "o", "#222222"),
    ("random_forest / A_no_race / unweighted", "RF, race excluded, unweighted", "o", "#999999"),
    ("linear / B_with_race / inverse_variance", "Linear, race included, inverse-variance weights", "s", "#222222"),
    ("linear / B_with_race / unweighted", "Linear, race included, unweighted", "s", "#999999"),
]


def figure_fairness_errors(fairness: pd.DataFrame, out_path: str = "figures/phase5_fairness_errors.png"):
    """Mean out-of-fold residual by race group with 95% CIs (positive =
    under-predicted). Circles: random forest without race; squares: linear
    model with race. Dark: inverse-variance weights; light: unweighted.
    Shows whether a model that does not see race is biased for a group,
    whether that depends on the weights, and whether adding race removes it."""
    set_style()
    ref = fairness[fairness["model"] == FAIRNESS_FIGURE_SERIES[0][0]]
    races = list(ref.sort_values("mean_residual")["race_ethnicity"])
    n = ref.set_index("race_ethnicity")["n"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    offsets = np.linspace(-0.27, 0.27, len(FAIRNESS_FIGURE_SERIES))
    for (model_label, legend, marker, color), off in zip(FAIRNESS_FIGURE_SERIES, offsets):
        d = fairness[fairness["model"] == model_label].set_index("race_ethnicity").loc[races]
        y = np.arange(len(races)) + off
        ax.errorbar(d["mean_residual"], y,
                    xerr=[d["mean_residual"] - d["mean_residual_ci_low"],
                          d["mean_residual_ci_high"] - d["mean_residual"]],
                    fmt=marker, color=color, markersize=5, capsize=2.5, label=legend)
    ax.set_yticks(np.arange(len(races)))
    ax.set_yticklabels([f"{r} (n={n[r]})" for r in races])
    ax.axvline(0, color="#999999", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Mean out-of-fold residual, pp (positive = under-predicted)")
    ax.set_title("Group-wise prediction bias (95% state-cluster bootstrap CI)")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    df = load_master()
    sub = association_sample(df)
    print(f"Modeling sample: {len(sub)} rows, {sub['fips'].nunique()} states, races: {', '.join(PRIMARY_RACES)}")
    print(f"Excluded: Hispanic, Total (no fertility value); {', '.join(SPARSE_RACES)} (insufficient N)")
    print(f"Repeated grouped CV: {N_REPEATS} x {N_FOLDS}-fold by state, seed {RANDOM_SEED}")

    # Phase 4: cross-validated model comparison and H4
    per_repeat, oof = repeated_grouped_cv(sub)
    comparison = model_comparison_table(per_repeat)
    comparison.to_csv("results/phase4_model_comparison.csv", index=False)
    print("\nModel comparison (mean +/- SD over CV repeats):")
    print(comparison.round(3).to_string(index=False))

    h4 = h4_test(per_repeat)
    h4.to_csv("results/phase4_h4_feature_value.csv", index=False)
    print("\nH4 -- value of socioeconomic features beyond fertility:")
    print(h4.round(3).to_string(index=False))

    # Phase 5: group-wise errors (fairness) and SHAP
    fairness = pd.concat([
        fairness_report(sub, oof[(m, fs, wt)], f"{m} / {fs} / {wt}")
        for m, fs in [("random_forest", "A_no_race"), ("linear", "A_no_race"),
                      ("random_forest", "B_with_race"), ("linear", "B_with_race")]
        for wt in WEIGHTINGS
    ], ignore_index=True)
    fairness.to_csv("results/phase5_fairness_report.csv", index=False)
    print("\nGroup-wise out-of-fold error:")
    print(fairness.drop(columns=["reliable_n"]).round(3).to_string(index=False))
    figure_fairness_errors(fairness)

    shap_a = shap_analysis(sub, "A_no_race", "figures/phase5_shap_model_a_no_race.png",
                           "SHAP feature impact (Model A: race excluded)")
    shap_b = shap_analysis(sub, "B_with_race", "figures/phase5_shap_model_b_with_race.png",
                           "SHAP feature impact (Model B: race included)")
    shap_table = pd.concat([shap_a.rename("model_A_mean_abs_shap"),
                            shap_b.rename("model_B_mean_abs_shap")], axis=1)
    shap_table.to_csv("results/phase5_shap_importance.csv", index_label="feature")
    print("\nMean |SHAP| by feature:")
    print(shap_table.round(3).to_string())
