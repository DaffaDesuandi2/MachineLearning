"""Preprocessing pipelines for MindCare (Tahap 3).

This module builds **only** scikit-learn / XGBoost objects, so a pipeline saved with
``joblib.dump`` loads in a fresh interpreter that has no ``ml/src`` on ``sys.path``.
There are deliberately no custom transformer classes here.

Design (locked by the Tahap 3 plan and ``docs/feature_decisions.md``)
--------------------------------------------------------------------
* ``NUM_COLS`` (6 continuous/count) and ``ORD_COLS`` (5 ordinal scores) are treated as
  **numeric**: ``SimpleImputer(strategy="median")`` and, only if ``scale=True``,
  ``StandardScaler``. The 1-5 Likert / 0-7 somatic columns stay numeric because they are
  already integers with a meaningful order — an ``OrdinalEncoder`` would add nothing and
  would cost the tree models the direct split threshold.
* ``CAT_COLS`` (5 nominal): ``SimpleImputer(strategy="most_frequent")`` then
  ``OneHotEncoder(handle_unknown="ignore", sparse_output=False)`` so an unseen level at
  inference time produces an all-zero block instead of an error.
* The ``ColumnTransformer`` is switched to pandas output
  (``set_output(transform="pandas")``) when the installed scikit-learn supports it.

Column handling contract
------------------------
* Columns are selected **by name**, so the order of columns in the input DataFrame does
  not matter.
* Extra columns in the input are ignored (``remainder="drop"``); they never enter the
  model.
* A *missing* required column raises scikit-learn's ``ValueError`` ("columns are not
  present in the input"), which is the clear error we want — it is never silently
  imputed.

MindCare is a **screening** tool, not a diagnosis tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# --------------------------------------------------------------------------------------
# Project root + config (same discovery pattern as splits.py / ablation.py)
# --------------------------------------------------------------------------------------


def find_project_root(start: Path | None = None) -> Path:
    """Walk upwards until the directory containing ``ml/src/config.py`` is found."""
    root = Path(start or Path.cwd()).resolve()
    while not (root / "ml" / "src" / "config.py").exists():
        if root == root.parent:
            raise RuntimeError("Could not locate project root containing ml/src/config.py")
        root = root.parent
    return root


PROJECT_ROOT = find_project_root()
_SRC = str(PROJECT_ROOT / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import config  # noqa: E402  pylint: disable=wrong-import-position
import features  # noqa: E402  pylint: disable=wrong-import-position

NUM_COLS = list(features.NUM_COLS)
ORD_COLS = list(features.ORD_COLS)
CAT_COLS = list(features.CAT_COLS)
FEATURE_ORDER = list(features.FEATURE_ORDER)

# ColumnTransformer transformer names — also the prefixes of the output feature names.
NUM_BLOCK = "numeric"
CAT_BLOCK = "categorical"


# --------------------------------------------------------------------------------------
# Step 1 — preprocessor
# --------------------------------------------------------------------------------------


def build_preprocessor(cat_cols: list[str] = CAT_COLS, scale: bool = False) -> ColumnTransformer:
    """Return the fitted-on-train-only preprocessor for the final feature schema.

    Parameters
    ----------
    cat_cols:
        Nominal columns to one-hot encode. Pass ``[]`` to get the numeric/ordinal-only
        preprocessor (used by the Tahap 3 proxy check, set D).
    scale:
        Add ``StandardScaler`` after the median imputer for the numeric block. Trees do
        not need it; it exists for distance/linear baselines and for SHAP work later.

    Notes
    -----
    Only scikit-learn classes are used, so a joblib dump of a pipeline that contains this
    preprocessor is self-contained.
    """
    cat_cols = list(cat_cols)

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    transformers = [(NUM_BLOCK, num_pipe, NUM_COLS + ORD_COLS)]
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append((CAT_BLOCK, cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)

    # pandas output keeps the column names attached (needed for SHAP in Tahap 8).
    if hasattr(preprocessor, "set_output"):
        try:
            preprocessor.set_output(transform="pandas")
        except (ValueError, RuntimeError):  # pragma: no cover - very old sklearn
            pass
    return preprocessor


# --------------------------------------------------------------------------------------
# Step 1 — model pipelines (default hyperparameters, NO tuning in Tahap 3)
# --------------------------------------------------------------------------------------


def build_xgb_pipeline(scale: bool = False, cat_cols: list[str] = CAT_COLS) -> Pipeline:
    """``Pipeline([("prep", ...), ("clf", XGBClassifier(defaults))])``.

    Plan section 9.2 defaults: ``objective="multi:softprob"``, ``tree_method="hist"``,
    ``eval_metric="mlogloss"``, ``RANDOM_STATE``. No hyperparameter tuning here.
    """
    clf = XGBClassifier(
        objective="multi:softprob",
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=config.RANDOM_STATE,
    )
    return Pipeline([("prep", build_preprocessor(cat_cols=cat_cols, scale=scale)), ("clf", clf)])


def build_rf_pipeline(scale: bool = False, cat_cols: list[str] = CAT_COLS) -> Pipeline:
    """``Pipeline([("prep", ...), ("clf", RandomForestClassifier(defaults))])``.

    Plan section 9.2 defaults: ``n_estimators=400``, ``class_weight="balanced"``,
    ``RANDOM_STATE``. No hyperparameter tuning here.
    """
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("prep", build_preprocessor(cat_cols=cat_cols, scale=scale)), ("clf", clf)])


# --------------------------------------------------------------------------------------
# Step 1 — feature-name helpers (needed for SHAP in Tahap 8)
# --------------------------------------------------------------------------------------


def transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Output column names of a **fitted** preprocessor, as a plain ``list[str]``."""
    return [str(n) for n in preprocessor.get_feature_names_out()]


def map_features_to_original(
    feature_names_out: list[str] | np.ndarray,
    cat_cols: list[str] = CAT_COLS,
) -> dict[str, str]:
    """Map each transformed column back to the original input column.

    ``numeric__durasi_tidur_harian_jam`` -> ``durasi_tidur_harian_jam``
    ``categorical__golongan_ukt_UKT Golongan 3-4 (Rp 2jt - 4jt)`` -> ``golongan_ukt``

    The categorical part is resolved by longest-prefix match against the known nominal
    columns, so a category value containing spaces, ``/`` or ``-`` is handled safely.
    """
    cat_cols = list(cat_cols)
    numeric_cols = NUM_COLS + ORD_COLS
    mapping: dict[str, str] = {}

    for name in feature_names_out:
        name = str(name)
        if name.startswith(f"{NUM_BLOCK}__"):
            col = name[len(NUM_BLOCK) + 2 :]
            if col not in numeric_cols:
                raise KeyError(f"Unknown numeric column in feature name: {name!r}")
            mapping[name] = col
        elif name.startswith(f"{CAT_BLOCK}__"):
            rest = name[len(CAT_BLOCK) + 2 :]
            candidates = [c for c in cat_cols if rest == c or rest.startswith(f"{c}_")]
            if not candidates:
                raise KeyError(f"Unknown categorical column in feature name: {name!r}")
            mapping[name] = max(candidates, key=len)
        else:
            raise KeyError(f"Unrecognised feature name (unexpected transformer): {name!r}")

    return mapping


def group_features_by_original(
    feature_names_out: list[str] | np.ndarray,
    cat_cols: list[str] = CAT_COLS,
) -> dict[str, list[str]]:
    """Inverse of :func:`map_features_to_original`: original column -> its transformed columns.

    Useful in Tahap 8 to aggregate one-hot SHAP values per original feature.
    """
    grouped: dict[str, list[str]] = {}
    for feat, original in map_features_to_original(feature_names_out, cat_cols=cat_cols).items():
        grouped.setdefault(original, []).append(feat)
    return grouped


# --------------------------------------------------------------------------------------
# Convenience: build (X, y) from a locked-split frame
# --------------------------------------------------------------------------------------


def build_xy(df: pd.DataFrame, cols: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` with X in the canonical feature order and y as int labels."""
    cols = list(FEATURE_ORDER if cols is None else cols)
    X = df[cols].copy()
    y = df[config.TARGET_COL].map(config.LABEL_MAP).astype("int64")
    return X, y


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    from splits import load_train

    df_train = load_train()
    X, y = build_xy(df_train)
    prep = build_preprocessor()
    Xt = prep.fit_transform(X)
    names = transformed_feature_names(prep)
    mapping = map_features_to_original(names)
    print(f"input columns : {X.shape[1]}")
    print(f"output columns: {len(names)}")
    print("first 5       :", names[:5])
    print("mapping sample:", {k: mapping[k] for k in names[:2] + names[-1:]})
    print("NaN in output :", int(pd.DataFrame(Xt).isna().sum().sum()))
