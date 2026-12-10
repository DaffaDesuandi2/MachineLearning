"""MindCare: immutable holdout and reusable stratified CV folds.

Ported from the team repository's ``model/src/validation.py``. The only change is
that imports come from this project's ``config.py`` and ``features.py`` instead of
the team module's local constants. Every integrity check is preserved:

* the raw CSV hash must match ``split_manifest.json``;
* train/test IDs must be unique, disjoint, and cover the CSV exactly;
* the locked test size must be 20%;
* CV folds must match the split fingerprint and StratifiedKFold contract;
* every training ID must appear in exactly one validation fold;
* fold sizes and class counts must be stratified.

Test IDs are checked for membership only. No test labels/features are returned.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

# --------------------------------------------------------------------------------------
# Project root + project contracts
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
from features import FEATURE_ORDER as FEATURES  # noqa: E402

TARGET = config.TARGET_COL
ID_COLUMN = config.ID_COLUMN
LABEL_MAP = config.LABEL_MAP
RANDOM_STATE = config.RANDOM_STATE
N_SPLITS = config.N_FOLDS


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fingerprint(obj):
    payload = json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_training_data(data_path, split_path):
    """Return raw X, encoded y, ordered train IDs and verified split manifest.

    Test IDs are checked for membership only. No test labels/features are returned.
    """
    data_path, split_path = Path(data_path), Path(split_path)
    if not split_path.is_file():
        raise FileNotFoundError("split_manifest.json not found; use the team manifest.")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    _require(
        hashlib.sha256(data_path.read_bytes()).hexdigest() == split["dataset_sha256"],
        "CSV differs from split_manifest.json. Do not regenerate the split without team approval.",
    )
    _require(
        split["target"] == TARGET
        and split["label_map"] == LABEL_MAP
        and split["random_state"] == RANDOM_STATE,
        "Target/seed contract changed.",
    )
    tr, te = split["train_ids"], split["test_ids"]
    ids = pd.read_csv(data_path, usecols=[ID_COLUMN])[ID_COLUMN]
    _require(ids.notna().all() and ids.is_unique, "CSV IDs are not unique or are missing.")
    _require(len(tr) == len(set(tr)) and len(te) == len(set(te)), "Duplicate IDs in split.")
    _require(not set(tr).intersection(te), "Train and test overlap.")
    _require(set(tr).union(te) == set(ids), "Split does not cover all CSV IDs.")
    _require(len(te) == int(np.ceil(0.2 * len(ids))), "Test size is not 20%.")
    # Read in chunks, retain only train rows. Never inspect test features or targets.
    train_parts = []
    tr_set = set(tr)
    for chunk in pd.read_csv(
        data_path, usecols=[ID_COLUMN, TARGET] + FEATURES, chunksize=2000
    ):
        train_parts.append(chunk.loc[chunk[ID_COLUMN].isin(tr_set)])
    train = pd.concat(train_parts, ignore_index=True).set_index(ID_COLUMN).loc[tr]
    X = train[FEATURES].copy()
    y = train[TARGET].map(LABEL_MAP)
    _require(
        y.notna().all() and set(y) == set(LABEL_MAP.values()),
        "Invalid training labels.",
    )
    return X, y.astype(int), list(tr), split


def _validate_cv(cv, train_ids, y, split):
    _require(
        cv["split_sha256"] == _fingerprint(split),
        "CV manifest does not match the split manifest.",
    )
    _require(
        cv["n_splits"] == N_SPLITS
        and cv["random_state"] == RANDOM_STATE
        and cv["shuffle"] is True
        and cv["method"] == "StratifiedKFold",
        "CV configuration changed.",
    )
    _require(list(y.index) == list(train_ids), "Training order/index does not match manifest.")
    _require(len(cv["validation_ids"]) == N_SPLITS, "Wrong number of folds.")
    positions = {v: i for i, v in enumerate(train_ids)}
    all_val = []
    folds = []
    counts = []
    for val_ids in cv["validation_ids"]:
        _require(
            len(val_ids) == len(set(val_ids)) and set(val_ids) <= set(positions),
            "Validation IDs are duplicated or outside the training set.",
        )
        val_idx = np.array(sorted(positions[v] for v in val_ids), dtype=int)
        train_idx = np.setdiff1d(np.arange(len(train_ids)), val_idx)
        _require(len(val_idx) > 0 and len(train_idx) > 0, "Empty fold.")
        _require(
            set(y.iloc[val_idx]) == set(LABEL_MAP.values())
            and set(y.iloc[train_idx]) == set(LABEL_MAP.values()),
            "A class is missing from a fold.",
        )
        all_val.extend(val_ids)
        counts.append(
            y.iloc[val_idx]
            .value_counts()
            .reindex(list(LABEL_MAP.values()), fill_value=0)
            .to_numpy()
        )
        folds.append((train_idx, val_idx))
    _require(
        len(all_val) == len(train_ids) and set(all_val) == set(train_ids),
        "Each training ID must be validation exactly once.",
    )
    _require(
        max(map(len, cv["validation_ids"])) - min(map(len, cv["validation_ids"])) <= 1,
        "Fold sizes are not balanced.",
    )
    _require(
        np.all(np.ptp(np.array(counts), axis=0) <= 1),
        "Fold class distribution is not stratified.",
    )
    return folds


def load_cv_folds(cv_path, train_ids, y, split):
    """Load fixed positional indices for sklearn. Call with manifest-ordered X/y."""
    cv_path = Path(cv_path)
    if not cv_path.is_file():
        raise FileNotFoundError("cv_manifest.json not found; use the team manifest.")
    return _validate_cv(
        json.loads(cv_path.read_text(encoding="utf-8")), train_ids, y, split
    )


def create_or_load_cv(cv_path, train_ids, y, split):
    """Load the locked CV manifest. Never create a replacement CV split."""
    cv_path = Path(cv_path)
    if cv_path.exists():
        return load_cv_folds(cv_path, train_ids, y, split), False
    raise FileNotFoundError(
        "cv_manifest.json not found. The team manifest is the single source of truth; "
        "do not create a new CV split."
    )


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    data_path = PROJECT_ROOT / config.RAW_DATA_PATH
    split_path = PROJECT_ROOT / "ml" / "data" / "processed" / "split_manifest.json"
    cv_path = PROJECT_ROOT / "ml" / "data" / "processed" / "cv_manifest.json"
    X, y, train_ids, split = load_training_data(data_path, split_path)
    folds = load_cv_folds(cv_path, train_ids, y, split)
    print("train:", X.shape, "| test locked:", len(split["test_ids"]))
    print("folds:", [(len(a), len(b)) for a, b in folds])
    print("sklearn:", sklearn.__version__)
