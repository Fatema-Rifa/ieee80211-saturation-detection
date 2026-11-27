# Saturation detection in IEEE 802.11 networks: scenario-level evaluation

Code for the experiments of the manuscript *Neural Meta-Learner and Confidence-Weighted Ensemble Methods for
Wireless Network Saturation Detection*. The pipeline compares a hybrid CNN-MLP, XGBoost, LightGBM, an SVM and an MLP with two ensembles (a neural meta-learner and a confidence-weighted ensemble) and six simple baselines. Evaluation is leakage-aware:
measurement windows from the same simulation scenario never appear in both training and test data.

## Protocol

1. **Cleaning.** Exact and contradictory duplicate windows are removed (20,500 raw rows give 20,216 windows).
2. **Scenario grouping.** No scenario identifier is released, so windows are grouped with a proxy key
   (column 25, maximum inter-frame spacing, and column 52, mean inter-frame spacing), giving 1,823 scenarios.
3. **Scenario-level splits.** In each repetition the scenarios are split into FIT (about 69 %), CAL (about 6 %),
   THR (about 6 %) and TEST (about 20 %). All cross-validation folds are grouped by scenario as well.
4. **Calibration and threshold.** Platt scaling is fitted on CAL. The confidence threshold of the ensemble is
   chosen on THR only. TEST is used once.
5. **Repetitions.** 5 independent splits and model seeds (42 to 46).
6. **Analysis.** Mean and SD, Nadeau-Bengio confidence intervals, scenario-cluster bootstrap, Friedman and
   Nemenyi tests, paired Wilcoxon and McNemar tests with Holm correction, calibration, robustness to noise,
   prevalence and cost ratio, SHAP, LIME and permutation importance, feature ablation, validation on the unseen
   scenarios of `testset.csv`, and a leave-one-scenario-cluster-out test.

## Files

| File | Content |
|---|---|
| `config.py` | all hyper-parameters and protocol settings |
| `common.py` | imports, seeding, TensorFlow setup |
| `data.py` | loading, cleaning, scenario grouping, splits, leakage audit |
| `models.py` | hybrid CNN, learners, calibration, confidence-weighted ensemble, neural meta-learner |
| `metrics.py` | metrics, Nadeau-Bengio intervals, Friedman/Nemenyi, paired tests, bootstrap |
| `explain.py` | SHAP, LIME, permutation importance, robustness and cost tests |
| `pipeline.py` | one repetition of the protocol, with checkpoints |
| `analysis.py` | aggregation over repetitions and supplementary analyses |
| `run_experiments.py` | entry point; prints all result tables |

## Setup

The reported run used Python 3.12.

```
pip install -r requirements.txt
```

## Data

Create a `data/` folder and put the two CSV files of the ns-3 dataset in it:

```
data/trainset.csv   # 20,000 rows
data/testset.csv    # 500 rows
```

Each row has 53 input features (columns 0 to 52), the ratio `r` (column 53, not used as input) and the label
(column 54: 1 = saturated).

## Run

```
python run_experiments.py
```

The full run (5 repetitions, 150 CNN epochs, 1000-tree boosters, SHAP, LIME, robustness tests) took about
2.5 hours on a CPU without a GPU. Results of every repetition are checkpointed in `outputs/`, so an interrupted
run resumes where it stopped. A smoke test with reduced settings takes about 15 minutes; its results must not
be reported:

```
QUICK_RUN=1 python run_experiments.py
```

(on Windows PowerShell: `$env:QUICK_RUN = "1"; python run_experiments.py`)

All result tables are printed to the console. Checkpoints of every repetition are written to `outputs/`.

## Results of the reported run

Test accuracy, mean over 5 scenario-level repetitions (standard deviation over repetitions in brackets):

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Confidence-weighted ensemble | 0.9895 (0.0026) | 0.9897 | 0.9990 |
| Neural meta-learner | 0.9894 (0.0034) | 0.9896 | 0.9982 |
| Soft voting | 0.9896 (0.0032) | 0.9897 | 0.9992 |
| XGBoost | 0.9893 (0.0031) | 0.9895 | 0.9996 |
| LightGBM | 0.9880 (0.0038) | 0.9881 | 0.9996 |
| Hybrid CNN | 0.9822 (0.0051) | 0.9825 | 0.9987 |
| MLP | 0.9813 (0.0029) | 0.9817 | 0.9966 |
| SVM | 0.9781 (0.0031) | 0.9784 | 0.9958 |
| Single-feature rule (feature 52) | 0.9723 (0.0059) | 0.9732 | 0.9930 |

The ensembles are not significantly better than gradient-boosted trees, random forest or soft voting. On the
446 windows of `testset.csv` from scenarios unseen in training, accuracy drops to between 0.93 and 0.96.
All data are simulated; the results say nothing about real wireless traces.

## Reproducibility notes

Seeds are fixed per repetition. Tree models and baselines are deterministic given the seed; the neural networks
can differ slightly between machines and TensorFlow builds.
