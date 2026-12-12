"""Tahap 7 - Evaluation of the tuned XGBoost (main) and Random Forest (comparison).

Rules this module enforces (see AGENTS.md)
------------------------------------------
* Model hyper-parameters come from ``ml/data/processed/tuning/best_params_*.json`` (Tahap 6).
* Model selection, the high-risk decision threshold and the permutation importance are all
  computed from **TRAIN only** (team CV folds, out-of-fold predictions).
* The locked test set is read in exactly one function, :func:`load_test_data`, which also
  appends to ``test_usage_log.json`` so that every use of the test set is visible.
* Final pipelines contain only scikit-learn / XGBoost classes (no custom classes), so the
  joblib file loads in a fresh interpreter such as the backend container. XGBoost's balanced
  ``sample_weight`` is therefore passed at fit time instead of through a subclass.

MindCare is a **screening** tool, not a diagnosis tool.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

_THIS = Path(__file__).resolve()
PROJECT_ROOT = _THIS.parents[2]
_SRC = str(PROJECT_ROOT / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import config  # noqa: E402
from preprocessing import build_preprocessor, build_xy  # noqa: E402
from splits import load_split_frames  # noqa: E402
from validation import load_cv_folds, load_training_data  # noqa: E402

DATA_PATH = PROJECT_ROOT / config.RAW_DATA_PATH
SPLIT_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "split_manifest.json"
CV_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "cv_manifest.json"
TUNING_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "tuning"
EVAL_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "evaluation"
FIG_DIR = EVAL_DIR / "figures"
ARTIFACT_DIR = PROJECT_ROOT / "ml" / "model_artifacts"

LABEL_NAMES = [k for k, _ in sorted(config.LABEL_MAP.items(), key=lambda kv: kv[1])]
K = len(LABEL_NAMES)
HI = K - 1  # most severe class ("Berat / Kritis")

HIGH_RECALL_TARGET = 0.85  # team decision: minimum recall for the most severe class
THRESHOLD_GRID = np.round(np.arange(0.10, 0.61, 0.01), 2)


# --------------------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------------------


def load_train_data():
    """Return ``(X, y, train_ids, folds)``: TRAIN rows only, manifest order, team CV folds."""
    X, y, train_ids, split = load_training_data(DATA_PATH, SPLIT_PATH)
    folds = load_cv_folds(CV_PATH, train_ids, y, split)
    return X.reset_index(drop=True), y.reset_index(drop=True), train_ids, folds


def load_test_data(purpose: str):
    """Return the locked test rows ``(X_test, y_test, test_ids, df_test_raw)`` and log the access.

    Call this only for the final scores (Tahap 7 step 3). ``purpose`` is written to
    ``test_usage_log.json`` together with a timestamp.
    """
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    log_path = EVAL_DIR / "test_usage_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    log.append({"purpose": purpose, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"[test set] access #{len(log)}: {purpose}")

    _, df_test = load_split_frames()
    X_test, y_test = build_xy(df_test)
    return (
        X_test.reset_index(drop=True),
        y_test.reset_index(drop=True),
        df_test[config.ID_COLUMN].tolist(),
        df_test.reset_index(drop=True),  # raw frame, only for the fairness audit columns
    )


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


def apply_threshold(proba: np.ndarray, thr: float | None = None) -> np.ndarray:
    """argmax, except: predict the most severe class when ``P(HI) >= thr``.

    This is exactly the rule implemented in ``backend/app/model_service.py``.
    """
    pred = proba.argmax(1)
    if thr is not None:
        pred = np.where(proba[:, HI] >= thr, HI, pred)
    return pred


def metric_dict(y_true, proba, thr: float | None = None) -> dict:
    y_true = np.asarray(y_true)
    pred = apply_threshold(proba, thr)
    yh, ph = y_true == HI, pred == HI
    d = {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "weighted_f1": f1_score(y_true, pred, average="weighted"),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "qwk": cohen_kappa_score(y_true, pred, weights="quadratic"),
        "recall_high": recall_score(yh, ph, zero_division=0),
        "precision_high": precision_score(yh, ph, zero_division=0),
        "roc_auc_ovr": roc_auc_score(
            y_true, proba, multi_class="ovr", average="macro", labels=list(range(K))
        ),
        "log_loss": log_loss(y_true, proba, labels=list(range(K))),
        "brier": float(np.mean(np.sum((proba - np.eye(K)[y_true]) ** 2, axis=1))),
    }
    return {k: float(v) for k, v in d.items()}


# --------------------------------------------------------------------------------------
# Final pipelines (tuned hyper-parameters, no custom classes)
# --------------------------------------------------------------------------------------


def load_best_params(model: str) -> dict:
    blob = json.loads((TUNING_DIR / f"best_params_{model}.json").read_text(encoding="utf-8"))
    return {k.removeprefix("clf__"): v for k, v in blob["best_params"].items()}


def build_final_pipeline(model: str, n_jobs: int = -1) -> Pipeline:
    params = load_best_params(model)
    if model == "xgb":
        clf = XGBClassifier(
            objective="multi:softprob",
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=config.RANDOM_STATE,
            n_jobs=n_jobs,
            **params,
        )
    elif model == "rf":
        clf = RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=n_jobs, **params)
    else:
        raise ValueError(f"unknown model {model!r}")
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])


def fit_pipeline(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, model: str) -> Pipeline:
    if model == "xgb":
        pipe.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    else:  # RF: class_weight was tuned inside the search space
        pipe.fit(X, y)
    return pipe


# --------------------------------------------------------------------------------------
# Cross-validation on TRAIN (team folds): fold metrics, OOF probabilities, importance
# --------------------------------------------------------------------------------------


def cv_oof(model: str, X: pd.DataFrame, y: pd.Series, folds, importance: bool = False, n_repeats: int = 5):
    """Return ``(fold_metrics_df, oof_proba, permutation_importance_or_None)``."""
    rows, imps = [], []
    oof = np.zeros((len(y), K))
    for tr, va in folds:
        pipe = build_final_pipeline(model)
        t0 = time.time()
        fit_pipeline(pipe, X.iloc[tr], y.iloc[tr], model)
        fit_s = time.time() - t0
        pv = pipe.predict_proba(X.iloc[va])
        oof[va] = pv
        row = metric_dict(y.iloc[va].values, pv)
        row["train_macro_f1"] = f1_score(y.iloc[tr], pipe.predict(X.iloc[tr]), average="macro")
        row["fit_s"] = fit_s
        rows.append(row)
        if importance:
            pi = permutation_importance(
                pipe, X.iloc[va], y.iloc[va], scoring="f1_macro",
                n_repeats=n_repeats, random_state=config.RANDOM_STATE, n_jobs=1,
            )
            imps.append(pi.importances_mean)
    imp = pd.Series(np.mean(imps, axis=0), index=X.columns) if importance else None
    return pd.DataFrame(rows), oof, imp


def summarize_cv(fold_df: pd.DataFrame, cols=None) -> pd.Series:
    cols = cols or ["accuracy", "macro_f1", "balanced_accuracy", "qwk", "recall_high", "train_macro_f1"]
    return pd.Series({c: f"{fold_df[c].mean():.4f} +/- {fold_df[c].std():.4f}" for c in cols})


# --------------------------------------------------------------------------------------
# Decision threshold for the most severe class (from OOF predictions, never from test)
# --------------------------------------------------------------------------------------


def pick_threshold(oof: np.ndarray, y, target_recall: float = HIGH_RECALL_TARGET):
    """Return ``(table, best_row)``.

    Among thresholds whose OOF recall for the severe class is >= ``target_recall`` take the
    one with the best macro-F1 (ties -> higher precision). If none reaches the target, take
    the best F2 score instead.
    """
    y = np.asarray(y)
    rows = []
    for t in THRESHOLD_GRID:
        p = apply_threshold(oof, float(t))
        yh, ph = y == HI, p == HI
        r, pr = recall_score(yh, ph), precision_score(yh, ph, zero_division=0)
        rows.append(
            {
                "thr": float(t), "recall": r, "precision": pr,
                "macro_f1": f1_score(y, p, average="macro"),
                "f2": (5 * pr * r / (4 * pr + r)) if (4 * pr + r) > 0 else 0.0,
            }
        )
    tab = pd.DataFrame(rows)
    ok = tab[tab.recall >= target_recall]
    if len(ok):
        best = ok.sort_values(["macro_f1", "precision"], ascending=False).iloc[0]
    else:
        best = tab.sort_values("f2", ascending=False).iloc[0]
    return tab, best


def effective_threshold(best_thr: float) -> float | None:
    """A threshold >= 0.5 can never change an argmax decision, so store ``None``."""
    return float(best_thr) if best_thr < 0.5 else None


# --------------------------------------------------------------------------------------
# Subgroup analysis
# --------------------------------------------------------------------------------------


def subgroup_table(X: pd.DataFrame, y, pred, columns, min_n: int = 30) -> pd.DataFrame:
    y = np.asarray(y)
    pred = np.asarray(pred)
    rows = []
    for col in columns:
        for g in X[col].dropna().unique():
            idx = np.where(X[col].values == g)[0]
            if len(idx) >= min_n:
                rows.append(
                    {
                        "column": col, "group": g, "n": len(idx),
                        "macro_f1": f1_score(y[idx], pred[idx], average="macro"),
                        "recall_high": recall_score(y[idx] == HI, pred[idx] == HI, zero_division=0),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def plot_confusions(y, preds: dict, path: Path):
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    fig, axes = plt.subplots(2, len(preds), figsize=(5.6 * len(preds), 9), squeeze=False)
    for j, (name, p) in enumerate(preds.items()):
        cm = confusion_matrix(y, p, labels=range(K))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0, j],
                    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
        axes[0, j].set_title(f"{name} - counts")
        sns.heatmap(cm / cm.sum(1, keepdims=True), annot=True, fmt=".0%", cmap="Greens", cbar=False,
                    ax=axes[1, j], xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
        axes[1, j].set_title(f"{name} - row % (recall)")
        for i in (0, 1):
            axes[i, j].set_xlabel("Predicted"); axes[i, j].set_ylabel("Actual")
    plt.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=120); plt.close(fig)


def plot_roc_calibration(y, probas: dict, path: Path):
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import roc_curve

    y = np.asarray(y)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    first = next(iter(probas.values()))
    for k in range(K):
        fpr, tpr, _ = roc_curve((y == k).astype(int), first[:, k])
        axes[0].plot(fpr, tpr, label=LABEL_NAMES[k])
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_title(f"ROC per class ({next(iter(probas))}, one-vs-rest)"); axes[0].legend()
    for name, p in probas.items():
        frac, mean_p = calibration_curve((y == HI).astype(int), p[:, HI], n_bins=10, strategy="quantile")
        axes[1].plot(mean_p, frac, "o-", label=name)
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].set_title(f"Calibration - class '{LABEL_NAMES[HI]}'")
    axes[1].set_xlabel("Predicted probability"); axes[1].set_ylabel("Observed frequency"); axes[1].legend()
    plt.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=120); plt.close(fig)
