"""Tahap 8 - Interpretability helpers.

* Global: XGBoost gain importance and TRAIN-only out-of-fold permutation importance, both
  aggregated from one-hot columns back to the original input column.
* Local: per-person factors from XGBoost's built-in ``pred_contribs`` (equal to tree SHAP),
  which is what the backend uses, so no ``shap`` package is needed on the server.

Importance shows association inside the model, **not** causation.
MindCare is a **screening** tool, not a diagnosis tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

_SRC = str(Path(__file__).resolve().parents[2] / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from preprocessing import map_features_to_original  # noqa: E402


def gain_importance(pipe) -> pd.Series:
    """XGBoost built-in importance, summed per original column, sorted descending."""
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    names = [str(n) for n in prep.get_feature_names_out()]
    mapping = map_features_to_original(names)
    imp = pd.Series(clf.feature_importances_, index=names)
    return imp.groupby(imp.index.map(mapping)).sum().sort_values(ascending=False)


def contributions(pipe, df: pd.DataFrame):
    """Return ``(contribs[n, K, F+1], margin[n, K], transformed_X)`` for the rows of ``df``."""
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    X = prep.transform(df)
    booster = clf.get_booster()
    dm = xgb.DMatrix(X)
    return (
        booster.predict(dm, pred_contribs=True),
        booster.predict(dm, output_margin=True),
        X,
    )


def check_consistency(pipe, df: pd.DataFrame, atol: float = 1e-3) -> bool:
    """sum(contributions) == margin, and softmax(margin) == predict_proba."""
    contrib, margin, X = contributions(pipe, df)
    n, k = margin.shape
    assert contrib.shape == (n, k, X.shape[1] + 1), contrib.shape
    assert np.allclose(contrib.sum(-1), margin, atol=atol), "sum of contributions != margin"
    e = np.exp(margin - margin.max(1, keepdims=True))
    assert np.allclose(e / e.sum(1, keepdims=True), pipe.predict_proba(df), atol=1e-4)
    return True


def top_factors(pipe, df_row: pd.DataFrame, class_idx: int, display: dict, k: int = 3):
    """Top-k original features by |contribution| towards ``class_idx`` for ONE row.

    Same logic as ``ModelService.compute_top_factors`` in the backend, but the
    transformed-to-original mapping comes from ``preprocessing.map_features_to_original``.
    """
    prep = pipe.named_steps["prep"]
    contrib, _, _ = contributions(pipe, df_row)
    c = contrib[0, class_idx, :-1]  # drop the bias column
    names = [str(n) for n in prep.get_feature_names_out()]
    mapping = map_features_to_original(names)
    agg: dict[str, float] = {}
    for n, v in zip(names, c):
        agg[mapping[n]] = agg.get(mapping[n], 0.0) + float(v)
    ranked = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
    return [
        {
            "feature": f,
            "label": display.get(f, f),
            "direction": "meningkatkan" if v > 0 else "menurunkan",
            "impact": round(abs(v), 3),
        }
        for f, v in ranked
    ]


def mean_abs_contribution(pipe, df: pd.DataFrame, class_idx: int) -> pd.Series:
    """Mean |tree-SHAP| per original column for one class, over the rows of ``df``."""
    prep = pipe.named_steps["prep"]
    contrib, _, _ = contributions(pipe, df)
    names = [str(n) for n in prep.get_feature_names_out()]
    mapping = map_features_to_original(names)
    per_row = pd.DataFrame(contrib[:, class_idx, :-1], columns=names).T.groupby(mapping).sum().T
    return per_row.abs().mean().sort_values(ascending=False)
