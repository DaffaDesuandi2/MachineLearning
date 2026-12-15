"""Baselines on the FINAL 15-feature schema (TRAIN rows only; test set never loaded).

Same 7 models and settings as notebook 05_baseline_training, but uses the
current ml/src API (features.FEATURE_ORDER + preprocessing.build_preprocessor)
and the locked team CV folds from cv_manifest.json.
"""

import time
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config
import features
import preprocessing
import validation

ROOT = Path(__file__).resolve().parents[2]  # ml/src -> ml -> project root
DATA_PATH = ROOT / config.RAW_DATA_PATH
PROCESSED = ROOT / "ml" / "data" / "processed"
SPLIT_PATH = PROCESSED / "split_manifest.json"
CV_PATH = PROCESSED / "cv_manifest.json"
OUT = PROCESSED / "baseline_f15"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = config.RANDOM_STATE
LABEL_MAP = config.LABEL_MAP
CLASSES = list(LABEL_MAP.values())
HIGH = LABEL_MAP["Berat / Kritis"]
JOBS = 2


def make_pipeline(clf, scale=False):
    # Preprocessing fitted inside each fold; current 15-feature preprocessor.
    return Pipeline([("prep", preprocessing.build_preprocessor(scale=scale)), ("clf", clf)])


# Same 7 models/settings as notebook 05 (cell 5), rebuilt with the current API.
models = {
    "Dummy majority": (make_pipeline(DummyClassifier(strategy="most_frequent")), False),
    "Dummy stratified": (make_pipeline(DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)), False),
    "Logistic Regression": (make_pipeline(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), scale=True), False),
    "Random Forest": (make_pipeline(RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=JOBS)), False),
    "Random Forest balanced": (make_pipeline(RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=JOBS)), False),
    "XGBoost": (make_pipeline(XGBClassifier(n_estimators=100, objective="multi:softprob", eval_metric="mlogloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=JOBS)), False),
    "XGBoost balanced": (make_pipeline(XGBClassifier(n_estimators=100, objective="multi:softprob", eval_metric="mlogloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=JOBS)), True),
}

# TRAIN only: load_training_data never returns test rows/labels.
X_train, y_train, train_ids, split = validation.load_training_data(DATA_PATH, SPLIT_PATH)
cv_folds = validation.load_cv_folds(CV_PATH, train_ids, y_train, split)
assert list(X_train.columns) == features.FEATURE_ORDER
assert all(not (set(X_train.index[a]) | set(X_train.index[b])) & set(split["test_ids"]) for a, b in cv_folds)
print("Features:", len(features.FEATURE_ORDER), "| Train:", X_train.shape, "| Folds:", [len(v) for _, v in cv_folds])

rows = []
for name, (template, weighted) in models.items():
    for fold, (fit_idx, val_idx) in enumerate(cv_folds, 1):
        X_fit, y_fit = X_train.iloc[fit_idx], y_train.iloc[fit_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
        model = clone(template)
        kwargs = {"clf__sample_weight": compute_sample_weight("balanced", y_fit)} if weighted else {}
        t = time.perf_counter()
        model.fit(X_fit, y_fit, **kwargs)
        fit_seconds = time.perf_counter() - t
        pred = model.predict(X_val)
        pred_train = model.predict(X_fit)
        rows.append(dict(
            model=name, fold=fold, n_train=len(y_fit), n_validation=len(y_val),
            accuracy=accuracy_score(y_val, pred),
            precision_macro=precision_score(y_val, pred, labels=CLASSES, average="macro", zero_division=0),
            recall_macro=recall_score(y_val, pred, labels=CLASSES, average="macro", zero_division=0),
            f1_macro=f1_score(y_val, pred, labels=CLASSES, average="macro", zero_division=0),
            recall_high=recall_score(y_val, pred, labels=[HIGH], average="macro", zero_division=0),
            train_f1_macro=f1_score(y_fit, pred_train, labels=CLASSES, average="macro", zero_division=0),
            fit_seconds=fit_seconds,
        ))
    print(name, "done", flush=True)

fold_results = pd.DataFrame(rows)
assert len(fold_results) == len(models) * len(cv_folds)
fold_results.to_csv(OUT / "baseline_cv_folds_f15.csv", index=False)

# Same aggregation as notebook 05 (cell 9).
metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "recall_high", "train_f1_macro", "fit_seconds"]
groups = fold_results.groupby("model", sort=False)[metrics]
summary = groups.mean().add_suffix("_mean").join(groups.std(ddof=0).add_suffix("_std"))
summary["f1_gap"] = summary["train_f1_macro_mean"] - summary["f1_macro_mean"]
summary = summary.sort_values("f1_macro_mean", ascending=False)
summary.to_csv(OUT / "baseline_cv_summary_f15.csv")

# Comparison: 16-feature baselines (existing file) vs 15-feature baselines.
old = pd.read_csv(PROCESSED / "baseline_cv_summary.csv").set_index("model")["f1_macro_mean"]
order = list(models)
table = pd.DataFrame({
    "macro_F1_16f": old.reindex(order),
    "macro_F1_15f": summary["f1_macro_mean"].reindex(order),
})
table["difference"] = table["macro_F1_15f"] - table["macro_F1_16f"]
print("\nBaseline macro-F1: 16 features vs 15 features")
print(table.round(6).to_string())
