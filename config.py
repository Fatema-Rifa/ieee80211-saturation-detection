import os

from common import HAS_TF, QUICK_RUN, SEED


CONFIG = {
    "output_dir": "outputs",
    "data": {
        "train_path": "data/trainset.csv",
        "test_path": "data/testset.csv",
        "n_features": 53,
        "ratio_col": 53,
        "label_col": 54,
        "scenario_cols": [25, 52],
        "feature_round": 6,
        "scenario_round": 5,
        "near_dup_eps": 0.10,
        "drop_near_dup_from_test": True,
        "test_fraction": 0.20,
        "val_fraction_of_train": 0.15,
    },
    "protocol": {
        "n_repeats": 5,
        "base_seed": SEED,
        "run_file_holdout": True,
        "resume": True,
    },
    "hybrid_cnn": {
        "kernel_sizes": [2, 3, 5, 7], "conv_filters": 64, "cnn_dropout": 0.4,
        "mlp_dense_1": 128, "mlp_dense_2": 64, "mlp_dropout_1": 0.4, "mlp_dropout_2": 0.3,
        "head_dense_1": 96, "head_dense_2": 48, "head_dropout_1": 0.5, "head_dropout_2": 0.3,
        "learning_rate": 3e-4, "epochs": 150, "batch_size": 64,
        "early_stopping_patience": 20, "oof_epochs": 30,
    },
    "xgboost": {"n_estimators": 1000, "learning_rate": 0.005, "max_depth": 7,
                "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 0.1,
                "objective": "binary:logistic", "eval_metric": "logloss", "n_jobs": -1},
    "lightgbm": {"n_estimators": 1000, "learning_rate": 0.005, "max_depth": 7,
                 "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 0.1,
                 "objective": "binary", "verbosity": -1, "n_jobs": -1},
    "svm": {"kernel": "rbf", "C": 10, "gamma": "scale", "calibration_cv": 3},
    "mlp": {"hidden_layer_sizes": (100, 50), "alpha": 0.01, "learning_rate_init": 0.001, "max_iter": 500},
    "baselines": {"rf_trees": 300, "knn_k": 5, "lr_C": 1.0},
    "meta_learner": {"n_folds": 5, "dense_units": [64, 32, 16], "dropout": [0.4, 0.3],
                     "learning_rate": 1e-3, "epochs": 100, "batch_size": 64,
                     "early_stopping_patience": 10},
    "calibration": {"method": "sigmoid"},
    "confidence_ensemble": {
        "default_threshold": 0.7,
        "threshold_grid": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
        "selection_metric": "f1",
    },
    "robustness": {
        "noise_std_levels": [0.0, 0.05, 0.1, 0.2],
        "n_noise_draws": 5,
        "deployment_prevalences": [0.5, 0.2, 0.1, 0.05, 0.01],
        "n_prevalence_draws": 100,
        "cost_ratios_fn_to_fp": [1, 2, 5, 10, 20],
    },
    "cost_benefit": {"fp_cost": 1, "fn_cost": 5},
    "explain": {"shap_max_rows": 1000, "perm_rows": 600, "perm_repeats": 3,
                "lime_instances": 30, "lime_runs": 2, "lime_samples": 3000,
                "deletion_ks": [1, 2, 3, 5, 10], "deletion_rows": 400},
    "stats": {"alpha": 0.05, "n_bootstrap": 2000},
    "ablation": {"models": ["XGBoost", "LightGBM"], "cluster_k": 6},
}


def apply_quick_mode(cfg: dict) -> None:
    cfg["protocol"].update(n_repeats=2, run_file_holdout=True)
    cfg["hybrid_cnn"].update(epochs=3, oof_epochs=2)
    for k in ("xgboost", "lightgbm"):
        cfg[k].update(n_estimators=60, learning_rate=0.1)
    cfg["mlp"].update(max_iter=60)
    cfg["baselines"].update(rf_trees=40)
    cfg["meta_learner"].update(epochs=5, n_folds=3)
    cfg["robustness"].update(n_noise_draws=2, n_prevalence_draws=10)
    cfg["explain"].update(shap_max_rows=200, perm_rows=150, perm_repeats=2, lime_instances=6,
                          lime_samples=500, deletion_rows=100)
    cfg["stats"].update(n_bootstrap=200)
    cfg["output_dir"] = "outputs_QUICK"


if QUICK_RUN:
    apply_quick_mode(CONFIG)
    print(">>> QUICK_RUN enabled: shrunken configuration, results are not reportable. <<<")

OUT = CONFIG["output_dir"]
os.makedirs(OUT, exist_ok=True)

BASE_MODELS = (["Advanced Hybrid CNN"] if HAS_TF else []) + ["XGBoost", "LightGBM", "SVM", "MLP"]
ENSEMBLES = ["Neural Meta-Learner", "Confidence-Weighted Ensemble"]
MAIN_MODELS = BASE_MODELS + ENSEMBLES
BASELINES = ["Logistic Regression", "Random Forest", "kNN (k=5)", "Single-feature baseline (F52)",
             "Soft Voting (mean)", "Logistic Stacking"]
ABLATION_MODELS = ["Confidence-Weighted (uncalibrated)"]
ALL_MODELS = MAIN_MODELS + BASELINES + ABLATION_MODELS
