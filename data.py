import numpy as np
import os
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from config import CONFIG


def build_feature_names(n_features: int = 53):
    full, short, group = [], [], []
    for i in range(26):
        full.append(f"x{i + 1}: IFS bin edge {i + 1} (ms)")
        short.append(f"F{i} (x{i + 1}{': max IFS' if i == 25 else ''})")
        group.append("IFS bin edges (x)")
    for i in range(26):
        full.append(f"y{i + 1}: IFS bin count {i + 1} (fraction)")
        short.append(f"F{26 + i} (y{i + 1})")
        group.append("IFS bin counts (y)")
    full.append("s: mean IFS duration (ms)")
    short.append("F52 (s: mean IFS)")
    group.append("Mean IFS (s)")
    return full[:n_features], short[:n_features], group[:n_features]


FEATURE_FULL, FEATURE_NAMES, FEATURE_GROUPS = build_feature_names(CONFIG["data"]["n_features"])
N_FEAT = CONFIG["data"]["n_features"]
F52 = 52


def load_and_clean(cfg: dict = CONFIG):
    d = cfg["data"]
    for p in (d["train_path"], d["test_path"]):
        if not os.path.exists(p):
            raise FileNotFoundError(f"'{p}' not found. Place trainset.csv and testset.csv in the data/ folder.")
    frames, src = [], []
    for name, path in [("train_file", d["train_path"]), ("test_file", d["test_path"])]:
        df = pd.read_csv(path, header=None)
        assert df.shape[1] > d["label_col"], f"{name}: {df.shape[1]} columns, expected > {d['label_col']}"
        assert not df.isna().any().any(), f"{name} contains NaNs"
        frames.append(df)
        src += [name] * len(df)
    raw = pd.concat(frames, ignore_index=True)
    src = np.array(src)
    ledger = [("raw rows: trainset.csv", int((src == "train_file").sum())),
              ("raw rows: testset.csv", int((src == "test_file").sum()))]

    keep = raw[d["label_col"]].isin([0, 1]).values
    ledger.append(("invalid labels removed", int((~keep).sum())))
    raw, src = raw[keep].reset_index(drop=True), src[keep]

    feats = list(range(d["n_features"]))
    Xr = raw[feats].round(d["feature_round"])
    y = raw[d["label_col"]].astype(int).values
    gid = Xr.groupby(feats, sort=False).ngroup().values

    test_gid = set(gid[src == "test_file"])
    train_gid = set(gid[src == "train_file"])
    ledger.append(("testset.csv rows duplicating a trainset.csv row (exact, 53 features)",
                   int(np.isin(gid[src == "test_file"], list(train_gid)).sum())))

    n_lab = pd.Series(y).groupby(gid).transform("nunique").values
    conflict = n_lab > 1
    ledger.append(("rows with contradictory duplicate labels removed", int(conflict.sum())))
    keep = ~conflict
    dup = pd.Series(gid).duplicated().values
    ledger.append(("exact duplicate rows removed (first occurrence kept)", int((dup & keep).sum())))
    keep &= ~dup

    raw, src, y = raw[keep].reset_index(drop=True), src[keep], y[keep]
    X = raw[feats].values.astype("float64")
    r = raw[d["ratio_col"]].values.astype("float64")

    a, b = d["scenario_cols"]
    key = pd.Series(list(zip(raw[a].round(d["scenario_round"]), raw[b].round(d["scenario_round"]))))
    scen = pd.factorize(key)[0]

    pool = {"X": X, "y": y, "scenario": scen, "source": src, "r": r}
    sizes = np.bincount(scen)
    mixed = int((pd.Series(y).groupby(scen).nunique() > 1).sum())
    ledger += [
        ("FINAL pooled rows", len(y)),
        ("  of which from trainset.csv", int((src == "train_file").sum())),
        ("  of which from testset.csv", int((src == "test_file").sum())),
        ("  class 0 (unsaturated) / class 1 (saturated)", f"{int((y == 0).sum())} / {int((y == 1).sum())}"),
        ("scenario groups (proxy key = columns 25 & 52)", int(scen.max() + 1)),
        ("rows per scenario: median / max", f"{int(np.median(sizes))} / {int(sizes.max())}"),
        ("scenarios containing both labels", mixed),
    ]
    ledger_df = pd.DataFrame(ledger, columns=["step", "count"])
    print("\n--- Dataset ledger (single source of truth for all sample sizes) ---")
    print(ledger_df.to_string(index=False))
    return pool, ledger_df


def stratified_group_split(idx, y, groups, n_splits, seed, which=0):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, te = list(sgkf.split(np.zeros(len(idx)), y[idx], groups[idx]))[which]
    return idx[tr], idx[te]


def make_scenario_split(pool, seed, cfg: dict = CONFIG):
    d = cfg["data"]
    y, g = pool["y"], pool["scenario"]
    all_idx = np.arange(len(y))
    dev, test = stratified_group_split(all_idx, y, g, round(1 / d["test_fraction"]), seed)
    fit, val = stratified_group_split(dev, y, g, round(1 / d["val_fraction_of_train"]), seed)
    val_cal, val_thr = stratified_group_split(val, y, g, 2, seed)
    return {"fit": fit, "val_cal": val_cal, "val_thr": val_thr, "test": test, "name": "scenario-split"}


def make_file_split(pool, seed, cfg: dict = CONFIG):
    y, g, src = pool["y"], pool["scenario"], pool["source"]
    dev_all = np.where(src == "train_file")[0]
    test_all = np.where(src == "test_file")[0]
    test = test_all[~np.isin(g[test_all], g[dev_all])]
    fit, val = stratified_group_split(dev_all, y, g, round(1 / cfg["data"]["val_fraction_of_train"]), seed)
    val_cal, val_thr = stratified_group_split(val, y, g, 2, seed)
    return {"fit": fit, "val_cal": val_cal, "val_thr": val_thr, "test": test, "name": "file-holdout"}


def nn_distance(A, B):
    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(A)
    return nn.kneighbors(B)[0].ravel()


def prepare_data(pool, split, cfg: dict = CONFIG):
    d = cfg["data"]
    X, y, g = pool["X"], pool["y"], pool["scenario"]
    scaler = StandardScaler().fit(X[split["fit"]])
    S = lambda idx: scaler.transform(X[idx]).astype("float32")
    dev_idx = np.concatenate([split["fit"], split["val_cal"], split["val_thr"]])
    A_dev = scaler.transform(X[dev_idx])
    test_idx = split["test"]
    B = scaler.transform(X[test_idx])
    dist = nn_distance(A_dev, B)
    near = dist <= d["near_dup_eps"]
    audit = {
        "split": split["name"], "n_fit": len(split["fit"]), "n_val_cal": len(split["val_cal"]),
        "n_val_thr": len(split["val_thr"]), "n_test_before_filter": len(test_idx),
        "n_test_rows_with_near_duplicate_in_dev": int(near.sum()),
        "test_rows_sharing_scenario_with_dev": int(np.isin(g[test_idx], g[dev_idx]).sum()),
        "scenarios_in_test": int(len(np.unique(g[test_idx]))),
        "nn_dist_median": float(np.median(dist)), "nn_dist_p05": float(np.quantile(dist, 0.05)),
    }
    if d["drop_near_dup_from_test"]:
        test_idx = test_idx[~near]
    audit["n_test_final"] = len(test_idx)
    audit["n_scenarios_test_final"] = int(len(np.unique(g[test_idx])))
    out = {k: S(split[k]) for k in ("fit", "val_cal", "val_thr")}
    out.update({"test": S(test_idx)})
    data = {
        "X_fit": out["fit"], "y_fit": y[split["fit"]], "g_fit": g[split["fit"]],
        "X_cal": out["val_cal"], "y_cal": y[split["val_cal"]],
        "X_thr": out["val_thr"], "y_thr": y[split["val_thr"]],
        "X_test": out["test"], "y_test": y[test_idx], "g_test": g[test_idx],
        "idx_test": test_idx, "scaler": scaler, "audit": audit,
    }
    return data


def audit_random_vs_scenario_split(pool, seeds, cfg: dict = CONFIG):
    rows = []
    y, g = pool["y"], pool["scenario"]
    for seed in seeds:
        for kind in ("random row-level split", "scenario-level split"):
            if kind.startswith("random"):
                dev, te = train_test_split(np.arange(len(y)), test_size=cfg["data"]["test_fraction"],
                                           stratify=y, random_state=seed)
            else:
                dev, te = stratified_group_split(np.arange(len(y)), y, g,
                                                 round(1 / cfg["data"]["test_fraction"]), seed)
            sc = StandardScaler().fit(pool["X"][dev])
            dist = nn_distance(sc.transform(pool["X"][dev]), sc.transform(pool["X"][te]))
            rows.append({"seed": seed, "split": kind, "n_test": len(te),
                         "pct_test_rows_sharing_scenario_with_train": 100 * np.isin(g[te], g[dev]).mean(),
                         "pct_test_rows_with_near_duplicate": 100 * (dist <= cfg["data"]["near_dup_eps"]).mean(),
                         "median_nn_distance": float(np.median(dist))})
    df = pd.DataFrame(rows)
    return df
