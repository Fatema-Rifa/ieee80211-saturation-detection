import itertools
import numpy as np
import pandas as pd
import time

from scipy import stats
from scipy.stats import friedmanchisquare, studentized_range, wilcoxon
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, matthews_corrcoef, roc_auc_score,
)
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests

from common import SEED
from config import CONFIG


def ece_score(y, p, n_bins=10, strategy="uniform"):
    y, p = np.asarray(y), np.asarray(p)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        m = ids == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def confusion_counts(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def cost_of(y, pred, fp_cost, fn_cost):
    _, fp, fn, _ = confusion_counts(y, pred)
    return fp * fp_cost + fn * fn_cost


def compute_metrics(y, p, thr=0.5, cost=CONFIG["cost_benefit"]):
    pred = (p > thr).astype(int)
    tn, fp, fn, tp = confusion_counts(y, pred)
    n = len(y)
    div = lambda a, b: a / b if b else np.nan
    prec, rec, spec = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    only_one_class = len(np.unique(y)) < 2
    return {
        "Accuracy": (tp + tn) / n, "Balanced Accuracy": balanced_accuracy_score(y, pred),
        "Precision": prec, "Recall": rec, "Specificity": spec,
        "FPR": div(fp, fp + tn), "FNR": div(fn, fn + tp),
        "F1": f1_score(y, pred, zero_division=0), "MCC": matthews_corrcoef(y, pred),
        "ROC-AUC": np.nan if only_one_class else roc_auc_score(y, p),
        "PR-AUC": np.nan if only_one_class else average_precision_score(y, p),
        "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
        "ECE (equal-width)": ece_score(y, p), "ECE (equal-mass)": ece_score(y, p, strategy="quantile"),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        f"Cost (FP={cost['fp_cost']}, FN={cost['fn_cost']}) per 1000": 1000 * (fp * cost["fp_cost"] + fn * cost["fn_cost"]) / n,
    }


COST_COL = f"Cost (FP={CONFIG['cost_benefit']['fp_cost']}, FN={CONFIG['cost_benefit']['fn_cost']}) per 1000"


def summarize_repeats(df_long, value_cols, n_train, n_test, alpha=0.05):
    out = []
    for model, sub in df_long.groupby("Model", sort=False):
        for c in value_cols:
            v = sub[c].dropna().values.astype(float)
            n = len(v)
            if n < 2:
                out.append({"Model": model, "Metric": c, "n_repeats": n, "mean": v.mean() if n else np.nan,
                            "sd": np.nan, "ci95_low_t": np.nan, "ci95_high_t": np.nan,
                            "ci95_low_NB": np.nan, "ci95_high_NB": np.nan})
                continue
            m, sd = v.mean(), v.std(ddof=1)
            tcrit = stats.t.ppf(1 - alpha / 2, n - 1)
            se_plain = sd / np.sqrt(n)
            se_nb = sd * np.sqrt(1 / n + n_test / n_train)
            bounded = any(k in c for k in ("Accuracy", "Precision", "Recall", "Specificity", "FPR", "F1", "AUC"))
            lim = (lambda v: float(np.clip(v, 0.0, 1.0))) if bounded else (lambda v: float(v))
            out.append({"Model": model, "Metric": c, "n_repeats": n, "mean": m, "sd": sd,
                        "ci95_low_t": lim(m - tcrit * se_plain), "ci95_high_t": lim(m + tcrit * se_plain),
                        "ci95_low_NB": lim(m - tcrit * se_nb), "ci95_high_NB": lim(m + tcrit * se_nb)})
    return pd.DataFrame(out)


def fmt_mean_sd(summary, metric, digits=4):
    s = summary[summary.Metric == metric].set_index("Model")
    return s.apply(lambda r: f"{r['mean']:.{digits}f} ± {r['sd']:.{digits}f}" if pd.notna(r["sd"]) else f"{r['mean']:.{digits}f}", axis=1)


def friedman_nemenyi(score_matrix: pd.DataFrame):
    n, k = score_matrix.shape
    ranks = score_matrix.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks.mean(axis=0)
    if n < 3 or score_matrix.nunique().max() < 2:
        return None, mean_ranks, None
    stat, p = friedmanchisquare(*[score_matrix[c].values for c in score_matrix.columns])
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    P = pd.DataFrame(np.ones((k, k)), index=score_matrix.columns, columns=score_matrix.columns)
    for a, b in itertools.combinations(score_matrix.columns, 2):
        q = abs(mean_ranks[a] - mean_ranks[b]) / se * np.sqrt(2)
        P.loc[a, b] = P.loc[b, a] = float(studentized_range.sf(q, k, np.inf))
    return (float(stat), float(p), n, k), mean_ranks, P


def scenario_table(y, pred, g):
    df = pd.DataFrame({"g": g, "ok": (y == pred).astype(int)})
    t = df.groupby("g")["ok"].agg(["sum", "count"])
    return t["sum"].values, t["count"].values


def scenario_cluster_bootstrap_ci(correct, size, n_boot=2000, alpha=0.05, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(correct)
    idx = rng.integers(0, n, size=(n_boot, n))
    accs = correct[idx].sum(axis=1) / size[idx].sum(axis=1)
    return float(correct.sum() / size.sum()), float(np.quantile(accs, alpha / 2)), float(np.quantile(accs, 1 - alpha / 2))


def paired_scenario_tests(y, g, preds: dict, reference: str, alpha=0.05):
    rows = []
    ref_c, ref_n = scenario_table(y, preds[reference], g)
    for name, pr in preds.items():
        if name == reference:
            continue
        c, n = scenario_table(y, pr, g)
        diff = ref_c / ref_n - c / n
        try:
            p_w = 1.0 if np.allclose(diff, 0) else wilcoxon(diff, zero_method="wilcox").pvalue
        except ValueError:
            p_w = 1.0
        b = int(np.sum((preds[reference] == y) & (pr != y)))
        cc = int(np.sum((preds[reference] != y) & (pr == y)))
        p_m = sm_mcnemar([[0, b], [cc, 0]], exact=True).pvalue if (b + cc) > 0 else 1.0
        rows.append({"Reference": reference, "Comparator": name, "n_scenarios": len(diff),
                     "mean_scenario_acc_diff": diff.mean(), "p_wilcoxon_scenario": p_w,
                     "discordant_ref_right": b, "discordant_other_right": cc, "p_mcnemar_exact_rows": p_m})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_wilcoxon_holm"] = multipletests(df["p_wilcoxon_scenario"], method="holm")[1]
        df["p_mcnemar_holm"] = multipletests(df["p_mcnemar_exact_rows"], method="holm")[1]
        df["significant_after_holm (scenario-level)"] = df["p_wilcoxon_holm"] < alpha
    return df


def time_call(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0
