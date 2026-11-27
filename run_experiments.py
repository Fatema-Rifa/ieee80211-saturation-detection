import pandas as pd

from analysis import (
    aggregate_main, calibration_summary, explanation_reliability, feature_ablation,
    robustness_summary, scenario_cluster_holdout, split_strategy_comparison, statistical_analysis,
    threshold_summary, timing_summary,
)
from common import print_environment_report
from config import ALL_MODELS, CONFIG
from data import (
    audit_random_vs_scenario_split, load_and_clean, make_file_split,
    make_scenario_split, prepare_data,
)
from metrics import COST_COL, scenario_cluster_bootstrap_ci, scenario_table
from pipeline import run_or_load


def main():
    print_environment_report()
    pool, ledger = load_and_clean(CONFIG)

    n_rep = CONFIG["protocol"]["n_repeats"]
    seeds = [CONFIG["protocol"]["base_seed"] + i for i in range(n_rep)]

    audit_df = audit_random_vs_scenario_split(pool, seeds)
    print(audit_df.groupby("split").mean(numeric_only=True).round(3).to_string())

    results = []
    for i, seed in enumerate(seeds):
        print(f"\nREPETITION {i + 1}/{n_rep}  (seed {seed})")
        split = make_scenario_split(pool, seed)
        data = prepare_data(pool, split)
        results.append(run_or_load(f"scenario_rep{i}", seed, data, heavy=(i == 0)))

    long, summary, table = aggregate_main(results)
    calibration_summary(long)
    threshold_summary(results)
    statistical_analysis(results, long)
    timing_summary(results)
    robustness_summary(results)
    explanation_reliability(results, pool)

    if CONFIG["protocol"]["run_file_holdout"]:
        split = make_file_split(pool, seeds[0])
        data = prepare_data(pool, split)
        file_res = run_or_load("file_holdout", seeds[0], data, heavy=False)
        cols = ["Model", "Accuracy", "Precision", "Recall", "Specificity", "FPR", "F1", "MCC", "ROC-AUC", "PR-AUC",
                "Brier", "ECE (equal-mass)", COST_COL]
        fh = file_res["metrics"][cols].set_index("Model").round(4)
        rows = []
        for n in ALL_MODELS:
            c, s = scenario_table(file_res["y_test"], (file_res["probs"][n] > 0.5).astype(int), file_res["g_test"])
            a, lo, hi = scenario_cluster_bootstrap_ci(c, s, CONFIG["stats"]["n_bootstrap"])
            rows.append({"Model": n, "accuracy": a, "ci95_low": lo, "ci95_high": hi})
        n_sc = file_res["audit"]["n_scenarios_test_final"]
        print(f"\nFile hold-out ({file_res['audit']['n_test_final']} rows, {n_sc} unseen scenarios)")
        print(fh.to_string())
        print(pd.DataFrame(rows).round(4).to_string(index=False))

    split_strategy_comparison(pool, seeds)
    feature_ablation(pool, seeds)
    scenario_cluster_holdout(pool)


if __name__ == "__main__":
    main()
