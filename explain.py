import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from data import F52, FEATURE_NAMES
from metrics import COST_COL, compute_metrics, cost_of
from models import positive_proba


def shap_importance(model, X, max_rows, seed):
    import shap
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(max_rows, len(X)), replace=False)
    sv = shap.TreeExplainer(model).shap_values(X[idx])
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return np.abs(sv).mean(axis=0), sv, idx


def perm_importance(model, X, y, rows, n_rep, seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(rows, len(X)), replace=False)
    r = permutation_importance(model, X[idx], y[idx], scoring="balanced_accuracy",
                               n_repeats=n_rep, random_state=seed, n_jobs=1)
    return r.importances_mean


def shap_deletion_fidelity(model, X, sv, baseline_row, ks, seed, n_random=5):
    rng = np.random.default_rng(seed)
    p0 = positive_proba(model, X)
    order = np.argsort(-np.abs(sv), axis=1)
    rows = []
    for k in ks:
        Xd = X.copy()
        for i in range(len(X)):
            Xd[i, order[i, :k]] = baseline_row[order[i, :k]]
        p_top = positive_proba(model, Xd)
        shift_top = np.abs(p_top - p0).mean()
        flip_top = np.mean((p_top > 0.5) != (p0 > 0.5))
        shifts, flips = [], []
        for _ in range(n_random):
            Xr = X.copy()
            for i in range(len(X)):
                cols = rng.choice(X.shape[1], size=k, replace=False)
                Xr[i, cols] = baseline_row[cols]
            pr = positive_proba(model, Xr)
            shifts.append(np.abs(pr - p0).mean())
            flips.append(np.mean((pr > 0.5) != (p0 > 0.5)))
        rows.append({"k_removed": k, "mean_abs_prob_shift_top_SHAP": shift_top,
                     "mean_abs_prob_shift_random": float(np.mean(shifts)),
                     "label_flip_rate_top_SHAP": flip_top, "label_flip_rate_random": float(np.mean(flips))})
    return pd.DataFrame(rows)


def lime_stability_fidelity(model, X_fit, X_test, y_test, cfg, seed):
    import lime.lime_tabular
    ec = cfg["explain"]
    rng = np.random.default_rng(seed)
    per = max(1, ec["lime_instances"] // 2)
    sel = np.concatenate([rng.choice(np.where(y_test == c)[0], size=min(per, int((y_test == c).sum())), replace=False)
                          for c in (0, 1)])
    runs = []
    for r in range(ec["lime_runs"]):
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_fit, feature_names=FEATURE_NAMES, class_names=["Unsaturated", "Saturated"],
            mode="classification", random_state=seed + 1000 * r)
        recs = []
        for i in sel:
            exp = explainer.explain_instance(X_test[i], model.predict_proba, num_features=10,
                                             num_samples=ec["lime_samples"], labels=(1,))
            vec = np.zeros(X_test.shape[1])
            for f, w in exp.as_map()[1]:
                vec[f] = w
            recs.append({"instance": int(i), "vec": vec, "r2": float(exp.score),
                         "p_model": float(model.predict_proba(X_test[i:i + 1])[0, 1]),
                         "p_surrogate": float(np.ravel(exp.local_pred)[0])})
        runs.append(recs)
    rows = []
    for j, i in enumerate(sel):
        a, b = np.abs(runs[0][j]["vec"]), np.abs(runs[-1][j]["vec"])
        top = lambda v: set(np.argsort(-v)[:5])
        rows.append({"instance": int(i), "true_label": int(y_test[i]),
                     "local_surrogate_R2": runs[0][j]["r2"],
                     "abs_gap_model_vs_surrogate": abs(runs[0][j]["p_model"] - runs[0][j]["p_surrogate"]),
                     "top5_jaccard_between_runs": len(top(a) & top(b)) / len(top(a) | top(b)),
                     "spearman_between_runs": float(spearmanr(a, b)[0]) if ec["lime_runs"] > 1 else np.nan,
                     "F52_in_top5_run1": bool(F52 in top(a))})
    mean_abs_lime = np.mean([np.abs(r["vec"]) for r in runs[0]], axis=0)
    return pd.DataFrame(rows), mean_abs_lime, runs[0]


ROBUST_COLS = ["Accuracy", "Recall", "Specificity", "FPR", "Precision", "F1", "ROC-AUC", "PR-AUC",
               "Brier", "ECE (equal-mass)", COST_COL]


def robustness_noise(predict_fn, X, y, cfg, seed):
    rc = cfg["robustness"]
    rng = np.random.default_rng(seed)
    rows = []
    for kind in ("additive", "multiplicative"):
        for sigma in rc["noise_std_levels"]:
            draws = 1 if sigma == 0 else rc["n_noise_draws"]
            acc = {}
            for _ in range(draws):
                if sigma == 0:
                    Xn = X
                elif kind == "additive":
                    Xn = X + rng.normal(0, sigma, X.shape).astype("float32")
                else:
                    Xn = X * (1 + rng.normal(0, sigma, X.shape)).astype("float32")
                for name, p in predict_fn(Xn).items():
                    acc.setdefault(name, []).append(compute_metrics(y, p))
            for name, lst in acc.items():
                m = pd.DataFrame(lst)[ROBUST_COLS].mean()
                rows.append({"perturbation": kind, "sigma": sigma, "Model": name, **m.to_dict()})
    return pd.DataFrame(rows)


def robustness_prevalence(probs: dict, y, cfg, seed):
    rc = cfg["robustness"]
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rows = []
    for pi in rc["deployment_prevalences"]:
        n_pos = int(min(len(pos), round(pi / (1 - pi) * len(neg)))) if pi < 1 else len(pos)
        n_pos = max(n_pos, 2)
        acc = {}
        for _ in range(rc["n_prevalence_draws"] if n_pos < len(pos) else 1):
            idx = np.concatenate([rng.choice(pos, n_pos, replace=False), neg])
            for name, p in probs.items():
                acc.setdefault(name, []).append(compute_metrics(y[idx], p[idx]))
        for name, lst in acc.items():
            m = pd.DataFrame(lst)[ROBUST_COLS].mean()
            rows.append({"target_prevalence": pi, "actual_prevalence": n_pos / (n_pos + len(neg)),
                         "Model": name, **m.to_dict()})
    return pd.DataFrame(rows)


def cost_ratio_sensitivity(y, preds: dict, cfg):
    rows = []
    for ratio in cfg["robustness"]["cost_ratios_fn_to_fp"]:
        for name, pr in preds.items():
            rows.append({"FN:FP cost ratio": ratio, "Model": name,
                         "cost_per_1000": 1000 * cost_of(y, pr, 1, ratio) / len(y)})
    return pd.DataFrame(rows)
