"""Depth edge-check: repeat the XGBoost search with max_depth widened to 1..8.

The original search used max_depth 3..8 and picked 3 (the lower edge). The plan
says to widen an edge-touching range and search again. This script repeats ONLY
the XGBoost search, exactly as tuning.py does (same TRAIN data, same team CV
folds, same scoring, same n_iter=60, same random_state), but with max_depth 1..8.

Outputs go to a NEW folder ``ml/data/processed/tuning/depth_check/`` and never
overwrite the original tuning results. Test set is never loaded. This is a
screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RandomizedSearchCV

_THIS = Path(__file__).resolve()
PROJECT_ROOT = _THIS.parents[2]
_SRC = str(PROJECT_ROOT / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import config  # noqa: E402
import validation  # noqa: E402
from splits import assert_train_only  # noqa: E402
from tuning import build_xgb_search_pipeline  # noqa: E402

DATA_PATH = PROJECT_ROOT / config.RAW_DATA_PATH
SPLIT_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "split_manifest.json"
CV_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "cv_manifest.json"
OLD_XGB_JSON = PROJECT_ROOT / "ml" / "data" / "processed" / "tuning" / "best_params_xgb.json"
OUT_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "tuning" / "depth_check"

N_ITER = 60
SCORING = "f1_macro"


def xgb_search_space() -> dict:
    # Same as tuning.py, except max_depth widened from [3, 8] to [1, 8].
    return {
        "clf__n_estimators": stats.randint(200, 801),
        "clf__learning_rate": stats.loguniform(0.01, 0.3),
        "clf__max_depth": stats.randint(1, 9),
        "clf__min_child_weight": stats.randint(1, 11),
        "clf__subsample": stats.uniform(0.6, 0.4),
        "clf__colsample_bytree": stats.uniform(0.5, 0.5),
        "clf__gamma": stats.uniform(0.0, 5.0),
        "clf__reg_lambda": stats.loguniform(0.5, 10.0),
    }


def main() -> None:
    # TRAIN-only data and the team CV folds (identical to tuning.py).
    X, y, train_ids, split = validation.load_training_data(DATA_PATH, SPLIT_PATH)
    folds = validation.load_cv_folds(CV_PATH, train_ids, y, split)
    assert_train_only(X.index, context="depth check")

    search = RandomizedSearchCV(
        build_xgb_search_pipeline(),
        param_distributions=xgb_search_space(),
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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(OUT_DIR / "cv_results_xgb_depth_check.csv", index=False)

    best_idx = int(search.best_index_)
    best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    new_score = float(search.best_score_)
    new_sd = float(cv_results.loc[best_idx, "std_test_score"])

    summary = {
        "model": "xgb_depth_check",
        "n_iter": N_ITER,
        "scoring": SCORING,
        "cv": "team CV folds (StratifiedKFold, 5, shuffle, random_state=42)",
        "max_depth_range": [1, 8],
        "best_params": best_params,
        "best_cv_macro_f1": new_score,
        "best_cv_macro_f1_sd": new_sd,
    }
    with open(OUT_DIR / "best_params_xgb_depth_check.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=False)

    # Compare against the original (old) XGBoost best.
    old_score = float(json.loads(OLD_XGB_JSON.read_text(encoding="utf-8"))["best_cv_macro_f1"])
    gain = new_score - old_score

    print(f"[depth_check] new best max_depth   : {best_params['clf__max_depth']}")
    print(f"[depth_check] old best CV macro-F1 : {old_score:.6f}")
    print(f"[depth_check] new best CV macro-F1 : {new_score:.6f}")
    print(f"[depth_check] difference (new-old) : {gain:+.6f}")
    print(f"[depth_check] new best fold SD     : {new_sd:.6f}")
    print(f"[depth_check] gain > fold SD?      : {gain > new_sd}")


if __name__ == "__main__":
    main()
