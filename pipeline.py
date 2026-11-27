import numpy as np
import os
import pandas as pd
import pickle
import time

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from common import HAS_TF, set_global_seed, tf
from config import ALL_MODELS, BASELINES, BASE_MODELS, CONFIG, ENSEMBLES, MAIN_MODELS, OUT
from explain import (
    cost_ratio_sensitivity, lime_stability_fidelity, perm_importance, robustness_noise,
    robustness_prevalence, shap_deletion_fidelity, shap_importance,
)
from metrics import compute_metrics, time_call
from models import (
    FittedStack, ProbabilityCalibrator, confidence_weighted_ensemble, fit_meta_learner,
    generate_oof_meta_features, logit, make_learner, meta_predict, positive_proba, select_threshold,
)


def run_repeat(tag: str, seed: int, data: dict, heavy_explain: bool, cfg: dict = CONFIG, verbose=True):
    set_global_seed(seed)
    if HAS_TF:
        tf.keras.backend.clear_session()
    Xf, yf, gf = data["X_fit"], data["y_fit"], data["g_fit"]
    Xc, yc, Xt, yt_thr = data["X_cal"], data["y_cal"], data["X_thr"], data["y_thr"]
    Xte, yte, gte = data["X_test"], data["y_test"], data["g_test"]
    stack, timing = FittedStack(), {}
    log = (lambda *a: print("  ", *a, flush=True)) if verbose else (lambda *a: None)

    log("fitting base learners and baselines ...")
    for name in BASE_MODELS + [b for b in BASELINES if b in ("Logistic Regression", "Random Forest",
                                                              "kNN (k=5)", "Single-feature baseline (F52)")]:
        m = make_learner(name, seed)
        if name == "Advanced Hybrid CNN":
            _, t = time_call(lambda: m.fit(Xf, yf, Xc, yc))
        else:
            _, t = time_call(lambda: m.fit(Xf, yf))
        (stack.base if name in BASE_MODELS else stack.baselines)[name] = m
        timing[name] = {"train_time_s": t}
        log(f"{name:32s} fit {t:8.1f}s")

    log("building scenario-grouped OOF meta-features ...")
    oof, t_oof = time_call(lambda: generate_oof_meta_features(Xf, yf, gf, seed, cfg))
    stack.meta, t_meta = time_call(lambda: fit_meta_learner(oof, yf, gf, seed))
    stack.lr_stack = LogisticRegression(max_iter=2000).fit(logit(oof), yf)
    timing["Neural Meta-Learner"] = {"train_time_s": t_oof + t_meta, "oof_time_s": t_oof, "meta_fit_s": t_meta}
    timing["Logistic Stacking"] = {"train_time_s": t_oof}

    log("calibration + threshold selection on validation splits ...")
    t_cal0 = time.perf_counter()
    pc, pt = stack.predict_all(Xc, include_conf=False), stack.predict_all(Xt, include_conf=False)
    for name in BASE_MODELS:
        stack.cal[name] = ProbabilityCalibrator(cfg["calibration"]["method"]).fit(pc[name], yc)
    Pt_raw = np.column_stack([pt[n] for n in BASE_MODELS])
    Pt_cal = np.column_stack([stack.cal[n].transform(pt[n]) for n in BASE_MODELS])
    stack.tau, sweep = select_threshold(Pt_cal, yt_thr)
    stack.tau_raw, sweep_raw = select_threshold(Pt_raw, yt_thr)
    sweep["variant"], sweep_raw["variant"] = "calibrated", "uncalibrated"
    timing["Confidence-Weighted Ensemble"] = {"train_time_s": time.perf_counter() - t_cal0}
    timing["Soft Voting (mean)"] = {"train_time_s": 0.0}
    log(f"tau (calibrated) = {stack.tau}, tau (uncalibrated) = {stack.tau_raw}; "
        f"validation-F1 range over the grid = {sweep.f1.max() - sweep.f1.min():.4f}")

    pc_all = stack.predict_all(Xc)
    for name in ALL_MODELS:
        if name not in stack.cal:
            stack.cal[name] = ProbabilityCalibrator(cfg["calibration"]["method"]).fit(pc_all[name], yc)

    log("evaluating on the test split ...")
    infer, base_p = {}, {}
    for n, m in stack.base.items():
        base_p[n], infer[n] = time_call(lambda m=m: positive_proba(m, Xte))
    for n, m in stack.baselines.items():
        _, infer[n] = time_call(lambda m=m: positive_proba(m, Xte))
    probs = stack.predict_all(Xte)
    ens_overhead = {}
    P_raw = np.column_stack([base_p[n] for n in BASE_MODELS])
    _, ens_overhead["Neural Meta-Learner"] = time_call(lambda: meta_predict(stack.meta, P_raw))
    P_cal = np.column_stack([stack.cal[n].transform(base_p[n]) for n in BASE_MODELS])
    _, ens_overhead["Confidence-Weighted Ensemble"] = time_call(lambda: confidence_weighted_ensemble(P_cal, stack.tau))
    base_total = sum(infer[n] for n in BASE_MODELS)
    for n in ENSEMBLES + ["Soft Voting (mean)", "Logistic Stacking"]:
        infer[n] = base_total + ens_overhead.get(n, 0.0)
    for n, v in infer.items():
        timing.setdefault(n, {}).update(infer_time_s=v, mean_latency_ms=1000 * v / len(yte),
                                        throughput_samples_per_s=len(yte) / v if v > 0 else np.inf)

    metrics, calib_rows, correct = [], [], {}
    for name in ALL_MODELS:
        m = compute_metrics(yte, probs[name])
        pcal = stack.cal[name].transform(probs[name])
        m_cal = compute_metrics(yte, pcal)
        metrics.append({"Model": name, **m,
                        "Brier (calibrated)": m_cal["Brier"], "LogLoss (calibrated)": m_cal["LogLoss"],
                        "ECE equal-mass (calibrated)": m_cal["ECE (equal-mass)"],
                        "ECE equal-width (calibrated)": m_cal["ECE (equal-width)"]})
        correct[name] = ((probs[name] > 0.5).astype(int) == yte)
    metrics = pd.DataFrame(metrics)

    tau_test = []
    for t in cfg["confidence_ensemble"]["threshold_grid"]:
        pr, _ = confidence_weighted_ensemble(P_cal, t)
        tau_test.append({"threshold": t, "test_accuracy": accuracy_score(yte, pr), "test_f1": f1_score(yte, pr)})

    log("explainability ...")
    ec = cfg["explain"]
    explain = {"shap": {}, "perm": {}}
    shap_store = {}
    for name in ("XGBoost", "LightGBM"):
        imp, sv, idx = shap_importance(stack.base[name], Xte, ec["shap_max_rows"], seed)
        explain["shap"][name] = imp
        explain["perm"][name] = perm_importance(stack.base[name], Xte, yte, ec["perm_rows"], ec["perm_repeats"], seed)
        shap_store[name] = (sv, idx)
    heavy = {}
    if heavy_explain:
        sv, idx = shap_store["XGBoost"]
        sub = np.arange(min(ec["deletion_rows"], len(idx)))
        heavy["shap_deletion"] = shap_deletion_fidelity(stack.base["XGBoost"], Xte[idx[sub]], sv[sub],
                                                        np.median(Xf, axis=0), ec["deletion_ks"], seed)
        lime_df, lime_mean, lime_recs = lime_stability_fidelity(stack.base["XGBoost"], Xf, Xte, yte, cfg, seed)
        heavy.update(lime_df=lime_df, lime_mean_abs=lime_mean, lime_example=lime_recs[:3])
        heavy["shap_beeswarm"] = (shap_store["XGBoost"][0], Xte[shap_store["XGBoost"][1]])

    log("robustness stress tests ...")
    robust_models = MAIN_MODELS + ["Single-feature baseline (F52)"]
    pf = lambda X: {k: v for k, v in stack.predict_all(X).items() if k in robust_models}
    rob_noise = robustness_noise(pf, Xte, yte, cfg, seed)
    rob_prev = robustness_prevalence({k: probs[k] for k in robust_models}, yte, cfg, seed)
    cost_sens = cost_ratio_sensitivity(yte, {k: (probs[k] > 0.5).astype(int) for k in robust_models}, cfg)

    res = {
        "tag": tag, "seed": seed, "audit": data["audit"], "tau": stack.tau, "tau_raw": stack.tau_raw,
        "sweep": pd.concat([sweep, sweep_raw]), "tau_test_sensitivity": pd.DataFrame(tau_test),
        "metrics": metrics, "timing": pd.DataFrame(timing).T, "y_test": yte, "g_test": gte,
        "probs": probs, "probs_cal": {n: stack.cal[n].transform(probs[n]) for n in ALL_MODELS},
        "explain": explain, "heavy": heavy,
        "robust_noise": rob_noise, "robust_prev": rob_prev, "cost_sens": cost_sens,
        "oof_acc": {n: accuracy_score(yf, (oof[:, j] > 0.5).astype(int)) for j, n in enumerate(BASE_MODELS)},
    }
    return res


def run_or_load(tag, seed, data, heavy, cfg: dict = CONFIG):
    path = f"{OUT}/checkpoint_{tag}.pkl"
    if cfg["protocol"]["resume"] and os.path.exists(path):
        print(f"[resume] loading {path}")
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    res = run_repeat(tag, seed, data, heavy, cfg)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    print(f"[done] {tag} in {(time.time() - t0) / 60:.1f} min -> {path}")
    return res
