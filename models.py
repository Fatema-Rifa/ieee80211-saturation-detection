import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from common import Adam, EarlyStopping, HAS_TF, Model, ReduceLROnPlateau, layers, tf
from config import BASE_MODELS, CONFIG
from data import F52, N_FEAT, stratified_group_split


def build_hybrid_model(input_shape, cfg: dict = CONFIG["hybrid_cnn"]):
    inp = layers.Input(shape=input_shape)
    branches = []
    for k in cfg["kernel_sizes"]:
        b = layers.Conv1D(cfg["conv_filters"], k, activation="relu", padding="same")(inp)
        b = layers.BatchNormalization()(b)
        b = layers.MaxPooling1D(2)(b)
        branches.append(layers.GlobalAveragePooling1D()(b))
    cnn = layers.concatenate(branches) if len(branches) > 1 else branches[0]
    cnn = layers.Dropout(cfg["cnn_dropout"])(cnn)

    m = layers.Flatten()(inp)
    mean_f = layers.Lambda(lambda x: tf.reduce_mean(x, axis=1))(inp)
    std_f = layers.Lambda(lambda x: tf.math.reduce_std(x, axis=1))(inp)
    max_f = layers.Lambda(lambda x: tf.reduce_max(x, axis=1))(inp)
    m = layers.concatenate([m, mean_f, std_f, max_f])
    m = layers.Dense(cfg["mlp_dense_1"], activation="relu")(m)
    m = layers.BatchNormalization()(m)
    m = layers.Dropout(cfg["mlp_dropout_1"])(m)
    m = layers.Dense(cfg["mlp_dense_2"], activation="relu")(m)
    m = layers.Dropout(cfg["mlp_dropout_2"])(m)

    c = layers.concatenate([cnn, m])
    c = layers.Dense(cfg["head_dense_1"], activation="relu")(c)
    c = layers.BatchNormalization()(c)
    c = layers.Dropout(cfg["head_dropout_1"])(c)
    c = layers.Dense(cfg["head_dense_2"], activation="relu")(c)
    c = layers.Dropout(cfg["head_dropout_2"])(c)
    out = layers.Dense(1, activation="sigmoid")(c)
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(cfg["learning_rate"]), loss="binary_crossentropy", metrics=["accuracy"])
    return model


class HybridCNNClassifier:
    def __init__(self, seed, epochs=None, n_feat=N_FEAT, verbose=0):
        self.seed, self.epochs, self.n_feat, self.verbose = seed, epochs, n_feat, verbose

    def fit(self, X, y, X_val=None, y_val=None):
        cfg = CONFIG["hybrid_cnn"]
        tf.keras.utils.set_random_seed(self.seed)
        self.model = build_hybrid_model((self.n_feat, 1), cfg)
        kw = {}
        if X_val is not None:
            kw["validation_data"] = (X_val.reshape(-1, self.n_feat, 1), y_val)
            kw["callbacks"] = [EarlyStopping(patience=cfg["early_stopping_patience"], restore_best_weights=True),
                               ReduceLROnPlateau(factor=0.5, patience=5)]
        self.model.fit(X.reshape(-1, self.n_feat, 1), y, epochs=self.epochs or cfg["epochs"],
                       batch_size=cfg["batch_size"], verbose=self.verbose, **kw)
        return self

    def predict_proba(self, X):
        p = self.model.predict(X.reshape(-1, self.n_feat, 1), verbose=0, batch_size=1024).ravel()
        return np.column_stack([1 - p, p])


class SingleFeatureBaseline:
    def __init__(self, col=F52):
        self.col = col

    def fit(self, X, y):
        self.iso = IsotonicRegression(increasing="auto", y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.iso.fit(X[:, self.col], y)
        return self

    def predict_proba(self, X):
        p = self.iso.predict(X[:, self.col])
        return np.column_stack([1 - p, p])


def make_learner(name: str, seed: int):
    if name == "Advanced Hybrid CNN":
        return HybridCNNClassifier(seed)
    if name == "XGBoost":
        return xgb.XGBClassifier(**CONFIG["xgboost"], random_state=seed)
    if name == "LightGBM":
        return lgb.LGBMClassifier(**CONFIG["lightgbm"], random_state=seed)
    if name == "SVM":
        c = CONFIG["svm"]
        return CalibratedClassifierCV(SVC(kernel=c["kernel"], C=c["C"], gamma=c["gamma"], random_state=seed),
                                      cv=c["calibration_cv"])
    if name == "MLP":
        return MLPClassifier(**CONFIG["mlp"], random_state=seed)
    if name == "Logistic Regression":
        return LogisticRegression(C=CONFIG["baselines"]["lr_C"], max_iter=3000)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=CONFIG["baselines"]["rf_trees"], n_jobs=-1, random_state=seed)
    if name == "kNN (k=5)":
        return KNeighborsClassifier(n_neighbors=CONFIG["baselines"]["knn_k"], n_jobs=-1)
    if name == "Single-feature baseline (F52)":
        return SingleFeatureBaseline()
    raise KeyError(name)


def positive_proba(model, X):
    return np.asarray(model.predict_proba(X))[:, 1]


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class ProbabilityCalibrator:
    def __init__(self, method="sigmoid"):
        self.method = method

    def fit(self, p, y):
        self.identity = len(np.unique(y)) < 2
        if self.identity:
            return self
        if self.method == "isotonic":
            self.m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        else:
            self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        return self

    def transform(self, p):
        if self.identity:
            return p
        if self.method == "isotonic":
            return self.m.predict(p)
        return self.m.predict_proba(logit(p)[:, None])[:, 1]


def confidence_weighted_ensemble(prob_matrix: np.ndarray, threshold: float):
    conf = 2 * np.abs(prob_matrix - 0.5)
    mask = conf > threshold
    has = mask.any(axis=1)
    num = np.sum(np.where(mask, conf * prob_matrix, 0.0), axis=1)
    den = np.sum(np.where(mask, conf, 0.0), axis=1)
    sel = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    probs = np.where(has, sel, prob_matrix.mean(axis=1))
    return (probs > 0.5).astype(int), probs


def select_threshold(prob_matrix, y, cfg: dict = CONFIG["confidence_ensemble"]):
    rows = []
    for t in cfg["threshold_grid"]:
        pred, _ = confidence_weighted_ensemble(prob_matrix, t)
        rows.append({"threshold": t, "accuracy": accuracy_score(y, pred),
                     "precision": precision_score(y, pred, zero_division=0),
                     "recall": recall_score(y, pred, zero_division=0),
                     "f1": f1_score(y, pred, zero_division=0)})
    sweep = pd.DataFrame(rows)
    best = sweep[cfg["selection_metric"]].max()
    tau = float(sweep.loc[np.isclose(sweep[cfg["selection_metric"]], best), "threshold"].min())
    return tau, sweep


def fit_meta_learner(meta_X, y, g, seed, cfg: dict = CONFIG["meta_learner"]):
    idx = np.arange(len(y))
    tr, va = stratified_group_split(idx, y, g, 5, seed)
    if not HAS_TF:
        return MLPClassifier(hidden_layer_sizes=tuple(cfg["dense_units"]), early_stopping=True,
                             max_iter=300, random_state=seed).fit(meta_X, y)
    tf.keras.utils.set_random_seed(seed)
    u, dr = cfg["dense_units"], cfg["dropout"]
    model = tf.keras.Sequential([
        layers.Input(shape=(meta_X.shape[1],)),
        layers.Dense(u[0], activation="relu"), layers.BatchNormalization(), layers.Dropout(dr[0]),
        layers.Dense(u[1], activation="relu"), layers.Dropout(dr[1]),
        layers.Dense(u[2], activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=Adam(cfg["learning_rate"]), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(meta_X[tr], y[tr], epochs=cfg["epochs"], batch_size=cfg["batch_size"], verbose=0,
              validation_data=(meta_X[va], y[va]),
              callbacks=[EarlyStopping(patience=cfg["early_stopping_patience"], restore_best_weights=True)])
    return model


def meta_predict(meta_model, meta_X):
    if HAS_TF and not isinstance(meta_model, MLPClassifier):
        return meta_model.predict(meta_X, verbose=0).ravel()
    return meta_model.predict_proba(meta_X)[:, 1]


def generate_oof_meta_features(X, y, g, seed, cfg: dict = CONFIG):
    k = cfg["meta_learner"]["n_folds"]
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    oof = np.zeros((len(y), len(BASE_MODELS)))
    for f, (tr, va) in enumerate(sgkf.split(X, y, g), start=1):
        print(f"    [OOF] fold {f}/{k}", flush=True)
        for j, name in enumerate(BASE_MODELS):
            m = make_learner(name, seed)
            if name == "Advanced Hybrid CNN":
                m.epochs = cfg["hybrid_cnn"]["oof_epochs"]
            m.fit(X[tr], y[tr])
            oof[va, j] = positive_proba(m, X[va])
    return oof


class FittedStack:
    def __init__(self):
        self.base, self.baselines = {}, {}
        self.meta, self.lr_stack = None, None
        self.cal, self.tau, self.tau_raw = {}, None, None

    def base_probs(self, X):
        return {n: positive_proba(m, X) for n, m in self.base.items()}

    def predict_all(self, X, include_conf=True):
        out = self.base_probs(X)
        P = np.column_stack([out[n] for n in BASE_MODELS])
        for n, m in self.baselines.items():
            out[n] = positive_proba(m, X)
        out["Neural Meta-Learner"] = meta_predict(self.meta, P)
        out["Soft Voting (mean)"] = P.mean(axis=1)
        out["Logistic Stacking"] = self.lr_stack.predict_proba(logit(P))[:, 1]
        if include_conf and self.tau is not None:
            Pc = np.column_stack([self.cal[n].transform(out[n]) for n in BASE_MODELS])
            out["Confidence-Weighted Ensemble"] = confidence_weighted_ensemble(Pc, self.tau)[1]
            out["Confidence-Weighted (uncalibrated)"] = confidence_weighted_ensemble(P, self.tau_raw)[1]
        return out
