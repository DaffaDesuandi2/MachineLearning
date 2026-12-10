"""Tahap 6 — randomized hyperparameter search for XGBoost and Random Forest.

Protocol
--------
* Rows: locked TRAIN rows only, loaded through ``validation.load_training_data``.
* Folds: the team CV folds from ``ml/data/processed/cv_manifest.json`` via
  ``validation.load_cv_folds``; identical folds for both models.
* Search: ``RandomizedSearchCV(n_iter=60, cv=folds, scoring="f1_macro",
  refit=True, random_state=RANDOM_STATE)``.
* XGBoost uses balanced ``sample_weight`` computed inside each fold's train part.
* Random Forest tunes ``class_weight`` inside the search space.
* Preprocessing is the production ``build_preprocessor`` and lives inside each
  pipeline, so it is fitted on fold-train rows only.

Outputs (``ml/data/processed/tuning/``)
--------------------------------------
``cv_results_xgb.csv``, ``cv_results_rf.csv`` — full ``search.cv_results_``.
``best_params_xgb.json``, ``best_params_rf.json`` — best params + summary.

The test set is never touched. MindCare is a screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

_THIS = Path(__file__).resolve()
PROJECT_ROOT = _THIS.parents[2]
_SRC = str(PROJECT_ROOT / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import config  # noqa: E402
import validation  # noqa: E402
from preprocessing import build_preprocessor  # noqa: E402
from splits import assert_train_only  # noqa: E402

DATA_PATH = PROJECT_ROOT / config.RAW_DATA_PATH
SPLIT_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "split_manifest.json"
CV_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "cv_manifest.json"
TUNING_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "tuning"

N_ITER = 60
SCORING = "f1_macro"
BASELINES = {"xgb": 0.9298, "rf": 0.8888}


class BalancedXGBClassifier(XGBClassifier):
    """XGBClassifier that computes balanced class weights on each fit's y."""

    def fit(self, X, y, sample_weight=None, **kwargs):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)


def xgb_search_space() -> dict:
    return {
        "clf__n_estimators": stats.randint(200, 801),
        "clf__learning_rate": stats.loguniform(0.01, 0.3),
        "clf__max_depth": stats.randint(3, 9),
        "clf__min_child_weight": stats.randint(1, 11),
        "clf__subsample": stats.uniform(0.6, 0.4),
        "clf__colsample_bytree": stats.uniform(0.5, 0.5),
        "clf__gamma": stats.uniform(0.0, 5.0),
        "clf__reg_lambda": stats.loguniform(0.5, 10.0),
    }


def rf_search_space() -> dict:
    max_features = ["sqrt", "log2"] + [round(v, 2) for v in np.linspace(0.3, 0.7, 9)]
    return {
        "clf__n_estimators": stats.randint(200, 801),
        "clf__max_depth": [None, 8, 12, 16, 24],
        "clf__min_samples_split": stats.randint(2, 21),
        "clf__min_samples_leaf": stats.randint(1, 11),
        "clf__max_features": max_features,
        "clf__class_weight": ["balanced", "balanced_subsample", None],
    }


def build_xgb_search_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                BalancedXGBClassifier(
                    objective="multi:softprob",
                    tree_method="hist",
                    eval_metric="mlogloss",
                    n_jobs=1,
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )


def build_rf_search_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                RandomForestClassifier(n_jobs=1, random_state=config.RANDOM_STATE),
            ),
        ]
    )


EDGE_RANGES = {
    "xgb": {
        "clf__n_estimators": (200, 800),
        "clf__learning_rate": (0.01, 0.3),
        "clf__max_depth": (3, 8),
        "clf__min_child_weight": (1, 10),
        "clf__subsample": (0.6, 1.0),
        "clf__colsample_bytree": (0.5, 1.0),
        "clf__gamma": (0.0, 5.0),
        "clf__reg_lambda": (0.5, 10.0),
    },
    "rf": {
        "clf__n_estimators": (200, 800),
        "clf__max_depth": (8, 24),
        "clf__min_samples_split": (2, 20),
        "clf__min_samples_leaf": (1, 10),
        "clf__max_features": (0.3, 0.7),
    },
}


def edge_warnings(model: str, best_params: dict) -> list[str]:
    warnings: list[str] = []
    for param, (lo, hi) in EDGE_RANGES[model].items():
        value = best_params[param]
        if isinstance(value, str):
            continue
        if value is None:
            continue
        if isinstance(value, (int, np.integer)):
            at_edge = value <= lo or value >= hi
        else:
            at_edge = value <= lo + 1e-12 or value >= hi - 1e-12
        if at_edge:
            warnings.append(f"{param}={value!r} sits on the edge of [{lo}, {hi}]")
    return warnings


def top5_frame(cv_results: pd.DataFrame) -> pd.DataFrame:
    cols = ["rank_test_score", "mean_test_score", "std_test_score", "params"]
    return cv_results.sort_values("rank_test_score").head(5)[cols].reset_index(drop=True)


def run_search(
    name: str,
    pipeline: Pipeline,
    space: dict,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=space,
        n_iter=N_ITER,
        scoring=SCORING,
        cv=folds,
        refit=True,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X, y)

    cv_results = pd.DataFrame(search.cv_results_)
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(TUNING_DIR / f"cv_results_{name}.csv", index=False)

    best_idx = int(search.best_index_)
    best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    train_pred = search.best_estimator_.predict(X)
    train_f1 = float(
        f1_score(y, train_pred, labels=sorted(config.LABEL_MAP.values()), average="macro", zero_division=0)
    )
    summary = {
        "model": name,
        "n_iter": N_ITER,
        "scoring": SCORING,
        "cv": "team CV folds (StratifiedKFold, 5, shuffle, random_state=42)",
        "best_params": best_params,
        "best_cv_macro_f1": float(search.best_score_),
        "best_cv_macro_f1_sd": float(cv_results.loc[best_idx, "std_test_score"]),
        "train_macro_f1": train_f1,
        "train_cv_gap": train_f1 - float(search.best_score_),
        "untuned_baseline_macro_f1": BASELINES[name],
        "delta_vs_untuned_baseline": float(search.best_score_) - BASELINES[name],
        "edge_warnings": edge_warnings(name, best_params),
    }
    with open(TUNING_DIR / f"best_params_{name}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=False)
    summary["cv_results"] = cv_results
    summary["search"] = search
    return summary


def run_all(verbose: bool = True) -> dict:
    X, y, train_ids, split = validation.load_training_data(DATA_PATH, SPLIT_PATH)
    folds = validation.load_cv_folds(CV_PATH, train_ids, y, split)
    assert_train_only(X.index, context="tahap6 tuning")

    results = {}
    for name, builder, space in [
        ("xgb", build_xgb_search_pipeline, xgb_search_space()),
        ("rf", build_rf_search_pipeline, rf_search_space()),
    ]:
        if verbose:
            print(f"[{name}] RandomizedSearchCV n_iter={N_ITER} ...", flush=True)
        res = run_search(name, builder(), space, X, y, folds)
        results[name] = res
        if verbose:
            print(f"[{name}] best CV macro-F1 {res['best_cv_macro_f1']:.4f} "
                  f"+/- {res['best_cv_macro_f1_sd']:.4f} | train-CV gap {res['train_cv_gap']:.4f}")
            print(top5_frame(res["cv_results"]).to_string(index=False))
            for warning in res["edge_warnings"]:
                print(f"  WARNING: {warning}")

    return results


if __name__ == "__main__":
    run_all(verbose=True)
