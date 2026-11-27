import itertools
import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import SEED
from config import ALL_MODELS, CONFIG, MAIN_MODELS
from data import F52, FEATURE_NAMES, stratified_group_split
from explain import ROBUST_COLS
from metrics import (
    COST_COL, confusion_counts, fmt_mean_sd, friedman_nemenyi, paired_scenario_tests,
    scenario_cluster_bootstrap_ci, scenario_table, summarize_repeats,
)
from models import make_learner, positive_proba


KEY_METRICS = ["Accuracy", "Balanced Accuracy", "Precision", "Recall", "Specificity", "FPR", "F1", "MCC",
               "ROC-AUC", "PR-AUC", "Brier", "LogLoss", "ECE (equal-mass)", "ECE (equal-width)",
               "Brier (calibrated)", "LogLoss (calibrated)", "ECE equal-mass (calibrated)", COST_COL]


def aggregate_main(results, cfg: dict = CONFIG):
    long = pd.concat([r["metrics"].assign(repeat=i, seed=r["seed"]) for i, r in enumerate(results)],
                     ignore_index=True)
    n_fit = int(np.mean([r["audit"]["n_fit"] for r in results]))
    n_te = int(np.mean([r["audit"]["n_test_final"] for r in results]))
    summ = summarize_repeats(long, KEY_METRICS, n_fit, n_te, cfg["stats"]["alpha"])
    table = pd.DataFrame({m: fmt_mean_sd(summ, m) for m in
                          ["Accuracy", "Precision", "Recall", "Specificity", "F1", "MCC", "ROC-AUC", "PR-AUC"]})
    ci = summ[summ.Metric == "Accuracy"].set_index("Model")
    table["Accuracy 95% CI (Nadeau-Bengio)"] = ci.apply(
        lambda r: f"[{r.ci95_low_NB:.4f}, {r.ci95_high_NB:.4f}]" if pd.notna(r.ci95_low_NB) else "n/a", axis=1)
    table = table.loc[[m for m in ALL_MODELS if m in table.index]]
    print(f"\n=== Test performance, mean ± SD over {len(results)} scenario-level repetitions "
          f"(fit n≈{n_fit}, test n≈{n_te}) ===")
    print(table.to_string())
    return long, summ, table


def calibration_summary(long):
    cols = ["Brier", "Brier (calibrated)", "LogLoss", "LogLoss (calibrated)", "ECE (equal-mass)",
            "ECE equal-mass (calibrated)", "ECE (equal-width)", "ECE equal-width (calibrated)"]
    g = long.groupby("Model", sort=False)[cols]
    out = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    print("\n=== Calibration of the probabilities (raw vs. Platt/isotonic-calibrated on VAL_CAL) ===")
    print(out.to_string())
    return out


def threshold_summary(results):
    rows = []
    for i, r in enumerate(results):
        sw = r["sweep"]
        c = sw[sw.variant == "calibrated"]
        rows.append({"repeat": i, "tau_selected_calibrated": r["tau"], "tau_selected_uncalibrated": r["tau_raw"],
                     "val_F1_range_over_grid": c.f1.max() - c.f1.min(),
                     "val_F1_at_selected": float(c.loc[c.threshold == r["tau"], "f1"].iloc[0]),
                     "val_F1_at_default_0.7": float(c.loc[np.isclose(c.threshold, 0.7), "f1"].iloc[0])})
    df = pd.DataFrame(rows)
    print("\n=== Confidence-threshold selection (validation data only) ===")
    print(df.round(4).to_string(index=False))
    print(f"Selected tau: median={df.tau_selected_calibrated.median()}, "
          f"min={df.tau_selected_calibrated.min()}, max={df.tau_selected_calibrated.max()}")
    return df


def statistical_analysis(results, long, cfg: dict = CONFIG):
    alpha = cfg["stats"]["alpha"]
    print("\n=== Friedman + Nemenyi (blocks = independent repetitions) ===")
    out = {}
    for metric in ("Accuracy", "F1", "MCC"):
        mat = long[long.Model.isin(MAIN_MODELS)].pivot(index="repeat", columns="Model", values=metric)[MAIN_MODELS]
        res, ranks, P = friedman_nemenyi(mat)
        if res is None:
            print(f"{metric}: not computable (fewer than 3 repetitions or no variation)")
            continue
        stat, p, n, k = res
        print(f"{metric}: Friedman chi2={stat:.3f}, df={k - 1}, p={p:.4f}  (N={n} repetitions, k={k} models)")
        print("   mean ranks:", {m: round(v, 2) for m, v in ranks.sort_values().items()})
        out[metric] = {"stat": stat, "p": p, "N": n, "k": k, "mean_ranks": ranks.to_dict()}

    best = long[long.Model.isin(MAIN_MODELS)].groupby("Model")["Accuracy"].mean().idxmax()
    print(f"\nReference model for paired tests (highest mean accuracy): {best}")
    fam_all = []
    for i, r in enumerate(results):
        preds = {n: (r["probs"][n] > 0.5).astype(int) for n in ALL_MODELS}
        t = paired_scenario_tests(r["y_test"], r["g_test"], preds, best, alpha)
        fam_all.append(t.assign(repeat=i))
    fam = pd.concat(fam_all)
    summ = fam.groupby("Comparator", sort=False).agg(
        mean_scenario_acc_diff=("mean_scenario_acc_diff", "mean"),
        repeats_significant_holm=("significant_after_holm (scenario-level)", "sum"),
        median_p_wilcoxon_holm=("p_wilcoxon_holm", "median"),
        median_p_mcnemar_holm=("p_mcnemar_holm", "median"),
        n_repeats=("repeat", "nunique"))
    print(summ.round(4).to_string())

    r0 = results[0]
    rows = []
    for n in ALL_MODELS:
        c, s = scenario_table(r0["y_test"], (r0["probs"][n] > 0.5).astype(int), r0["g_test"])
        a, lo, hi = scenario_cluster_bootstrap_ci(c, s, cfg["stats"]["n_bootstrap"])
        rows.append({"Model": n, "accuracy_repeat0": a, "scenario_bootstrap_ci_low": lo,
                     "scenario_bootstrap_ci_high": hi, "n_test_scenarios": len(c), "n_test_rows": int(s.sum())})
    ci = pd.DataFrame(rows)
    print("\nAccuracy with scenario-level (cluster) bootstrap 95 % CI, repetition 0:")
    print(ci.round(4).to_string(index=False))
    return out, summ, ci


def timing_summary(results):
    t = pd.concat([r["timing"].assign(repeat=i) for i, r in enumerate(results)])
    g = t.groupby(level=0, sort=False)[["train_time_s", "infer_time_s", "mean_latency_ms", "throughput_samples_per_s"]]
    out = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    print("\n=== Computational efficiency (mean ± SD; ensemble inference includes all base learners, ensemble train time = OOF stacking + meta-fit only) ===")
    print(out.to_string())
    return out


def robustness_summary(results):
    noise = pd.concat([r["robust_noise"].assign(repeat=i) for i, r in enumerate(results)])
    prev = pd.concat([r["robust_prev"].assign(repeat=i) for i, r in enumerate(results)])
    cs = pd.concat([r["cost_sens"].assign(repeat=i) for i, r in enumerate(results)])
    agg = lambda df, by: df.groupby(by, sort=False)[ROBUST_COLS].agg(["mean", "std"])
    n_s = agg(noise, ["perturbation", "sigma", "Model"])
    p_s = agg(prev, ["target_prevalence", "Model"])
    cs_s = cs.groupby(["FN:FP cost ratio", "Model"], sort=False)["cost_per_1000"].agg(["mean", "std"])
    print("\n=== Robustness: additive Gaussian noise (mean over repetitions) ===")
    show = noise[noise.perturbation == "additive"].groupby(["sigma", "Model"], sort=False)[
        ["Accuracy", "Specificity", "FPR", "PR-AUC", "ECE (equal-mass)", COST_COL]].mean().round(4)
    print(show.to_string())
    print("\n=== Robustness: deployment prevalence (mean over repetitions) ===")
    show = prev.groupby(["target_prevalence", "Model"], sort=False)[
        ["Precision", "Recall", "Specificity", "FPR", "PR-AUC", COST_COL]].mean().round(4)
    print(show.to_string())
    return noise, prev, cs


def explanation_reliability(results, pool):
    rng_pairs = list(itertools.combinations(range(len(results)), 2))
    top10 = lambda v: set(np.argsort(-v)[:10])
    rows, imp_tab = [], {}
    for model in ("XGBoost", "LightGBM"):
        S = np.array([r["explain"]["shap"][model] for r in results])
        P = np.array([r["explain"]["perm"][model] for r in results])
        share = S / S.sum(axis=1, keepdims=True)
        imp_tab[model] = pd.DataFrame({"feature": FEATURE_NAMES, "mean_abs_SHAP_mean": S.mean(0), "mean_abs_SHAP_sd": S.std(0, ddof=1) if len(S) > 1 else np.nan,
                                       "share_of_total_SHAP": share.mean(0), "perm_importance_mean": P.mean(0)}
                                      ).sort_values("mean_abs_SHAP_mean", ascending=False)
        rho = [spearmanr(S[a], S[b])[0] for a, b in rng_pairs] or [np.nan]
        jac = [len(top10(S[a]) & top10(S[b])) / len(top10(S[a]) | top10(S[b])) for a, b in rng_pairs] or [np.nan]
        sp_perm = [spearmanr(S[i], P[i])[0] for i in range(len(S))]
        top5 = lambda v: set(np.argsort(-v)[:5])
        ov_perm = [len(top5(S[i]) & top5(P[i])) / 5 for i in range(len(S))]
        rows.append({"model": model, "n_repeats": len(S),
                     "F52_share_of_SHAP_mean": share[:, F52].mean(), "F52_share_sd": share[:, F52].std(ddof=1) if len(S) > 1 else np.nan,
                     "F52_rank1_in_repeats": int(sum(np.argmax(s) == F52 for s in S)),
                     "SHAP_rank_corr_between_repeats(Spearman)": np.nanmean(rho),
                     "SHAP_top10_Jaccard_between_repeats": np.nanmean(jac),
                     "SHAP_vs_permutation_Spearman(all 53)": np.mean(sp_perm),
                     "SHAP_vs_permutation_top5_overlap": np.mean(ov_perm),
                     "F52_rank1_in_permutation_repeats": int(sum(np.argmax(p) == F52 for p in P))})
    Sx = np.array([r["explain"]["shap"]["XGBoost"] for r in results])
    Sl = np.array([r["explain"]["shap"]["LightGBM"] for r in results])
    cross = np.mean([spearmanr(Sx[i], Sl[i])[0] for i in range(len(Sx))])
    summ = pd.DataFrame(rows)
    summ["SHAP_XGB_vs_LGBM_Spearman"] = cross
    r0h = results[0]["heavy"]
    if "lime_df" in r0h:
        lime_df = r0h["lime_df"]
        summ["LIME_vs_SHAP_Spearman(XGB,rep0)"] = [spearmanr(r0h["lime_mean_abs"], results[0]["explain"]["shap"]["XGBoost"])[0], np.nan]
        print("\n=== LIME fidelity / stability (XGBoost, repetition 0) ===")
        print(lime_df.drop(columns=["instance"]).describe().loc[["mean", "std", "min"]].round(3).to_string())
    if "shap_deletion" in r0h:
        print("\n=== SHAP deletion fidelity (XGBoost, repetition 0) ===")
        print(r0h["shap_deletion"].round(4).to_string(index=False))
    print("\n=== Explanation stability across repetitions / methods ===")
    print(summ.round(3).T.to_string())

    X, y, g, = pool["X"], pool["y"], pool["scenario"]
    s = X[:, F52]
    df = pd.DataFrame({"s": s, "y": y, "g": g})
    purity = float((df.groupby("g")["y"].nunique() == 1).mean())
    thr_acc = max(((np.mean((s < t) == (y == 1)), t) for t in np.unique(s)), key=lambda z: z[0])
    mech = pd.DataFrame([{
        "share_of_scenarios_with_a_single_label": purity,
        "single_threshold_on_F52_accuracy(pooled data, resubstitution)": thr_acc[0],
        "best_threshold_ms": thr_acc[1],
        "F52_range_class1_saturated": f"{s[y == 1].min():.4f}-{s[y == 1].max():.4f}",
        "F52_range_class0_unsaturated": f"{s[y == 0].min():.4f}-{s[y == 0].max():.4f}",
        "spearman_F52_vs_label": spearmanr(s, y)[0]}])
    print("\n=== Feature 52 vs. the labelling mechanism ===")
    print(mech.T.to_string(header=False))
    return summ, imp_tab


def quick_eval(name, Xtr, ytr, Xte, yte, seed, cols=None):
    cols = list(range(Xtr.shape[1])) if cols is None else cols
    sc = StandardScaler().fit(Xtr[:, cols])
    m = make_learner(name, seed).fit(sc.transform(Xtr[:, cols]), ytr)
    p = positive_proba(m, sc.transform(Xte[:, cols]))
    pred = (p > 0.5).astype(int)
    tn, fp, fn, tp = confusion_counts(yte, pred)
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"Accuracy": (tp + tn) / len(yte), "F1": f1_score(yte, pred, zero_division=0),
            "Recall": rec, "Specificity": spec, "Balanced Accuracy": np.nanmean([rec, spec]),
            "ROC-AUC": roc_auc_score(yte, p) if len(np.unique(yte)) > 1 else np.nan}


def split_strategy_comparison(pool, seeds, cfg: dict = CONFIG):
    y, g, X = pool["y"], pool["scenario"], pool["X"]
    rows = []
    for seed in seeds:
        for kind in ("random row-level split", "scenario-level split"):
            if kind.startswith("random"):
                dev, te = train_test_split(np.arange(len(y)), test_size=cfg["data"]["test_fraction"], stratify=y, random_state=seed)
            else:
                dev, te = stratified_group_split(np.arange(len(y)), y, g, round(1 / cfg["data"]["test_fraction"]), seed)
            for name in ["XGBoost", "LightGBM", "Single-feature baseline (F52)"]:
                rows.append({"seed": seed, "split": kind, "Model": name, **quick_eval(name, X[dev], y[dev], X[te], y[te], seed)})
    df = pd.DataFrame(rows)
    s = df.groupby(["Model", "split"])[["Accuracy", "F1", "ROC-AUC"]].agg(["mean", "std"]).round(4)
    print("\n=== Random row-level split vs. scenario-level split (same models, same data) ===")
    print(s.to_string())
    return df


def feature_ablation(pool, seeds, cfg: dict = CONFIG):
    y, g, X = pool["y"], pool["scenario"], pool["X"]
    sets = {
        "All 53 features": list(range(53)),
        "Without F52 (s)": [i for i in range(53) if i != 52],
        "Without F52 and F25 (x26: max IFS)": [i for i in range(53) if i not in (52, 25)],
        "IFS bin counts only (F26-F51)": list(range(26, 52)),
        "IFS bin edges only (F0-F25)": list(range(0, 26)),
        "F52 only": [52],
        "F52 + F25": [25, 52],
    }
    rows = []
    for seed in seeds:
        dev, te = stratified_group_split(np.arange(len(y)), y, g, round(1 / cfg["data"]["test_fraction"]), seed)
        for name in cfg["ablation"]["models"]:
            for label, cols in sets.items():
                rows.append({"seed": seed, "Model": name, "feature_set": label, "n_features": len(cols),
                             **quick_eval(name, X[dev], y[dev], X[te], y[te], seed, cols)})
    df = pd.DataFrame(rows)
    s = df.groupby(["Model", "feature_set"], sort=False)[["Accuracy", "F1", "ROC-AUC"]].agg(["mean", "std"]).round(4)
    print("\n=== Feature ablation under the scenario-level split ===")
    print(s.to_string())
    return df


def scenario_cluster_holdout(pool, cfg: dict = CONFIG, model="LightGBM", seed=SEED):
    y, g, X = pool["y"], pool["scenario"], pool["X"]
    Z = StandardScaler().fit_transform(X)
    n_s = g.max() + 1
    S = np.vstack([Z[g == k].mean(axis=0) for k in range(n_s)])
    km = KMeans(n_clusters=cfg["ablation"]["cluster_k"], n_init=10, random_state=seed).fit(S)
    c_row = km.labels_[g]
    rows = []
    for c in range(cfg["ablation"]["cluster_k"]):
        te, tr = np.where(c_row == c)[0], np.where(c_row != c)[0]
        r = quick_eval(model, X[tr], y[tr], X[te], y[te], seed)
        rows.append({"held_out_cluster": c, "n_test_rows": len(te), "n_test_scenarios": int(len(np.unique(g[te]))),
                     "prevalence_saturated": y[te].mean(), **r})
    df = pd.DataFrame(rows)
    print(f"\n=== Leave-one-scenario-cluster-out ({model}) ===")
    print(df.round(4).to_string(index=False))
    return df
