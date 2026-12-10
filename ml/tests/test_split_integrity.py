"""Integrity checks for the team split and CV manifests.

These tests prove that the local project uses the team's immutable split exactly:
8000 train / 2000 test, no ID or positional overlap, the expected class counts in
each part, and five stratified CV folds that partition the train IDs.

The manifests are the single source of truth; nothing here regenerates a split.
MindCare is a screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# --------------------------------------------------------------------------------------
# Project root on sys.path (same discovery pattern as ml/src/*.py)
# --------------------------------------------------------------------------------------


def _find_project_root() -> Path:
    root = Path(__file__).resolve()
    while not (root / "ml" / "src" / "config.py").exists():
        if root == root.parent:
            raise RuntimeError("Could not locate project root containing ml/src/config.py")
        root = root.parent
    return root


PROJECT_ROOT = _find_project_root()
SRC = PROJECT_ROOT / "ml" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402
import splits  # noqa: E402
import validation  # noqa: E402

SPLIT_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "split_manifest.json"
CV_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "cv_manifest.json"
DATA_PATH = PROJECT_ROOT / config.RAW_DATA_PATH

EXPECTED_TRAIN_COUNTS = {
    "Minimal": 775,
    "Ringan": 1778,
    "Sedang": 4297,
    "Berat / Kritis": 1150,
}
EXPECTED_TEST_COUNTS = {
    "Minimal": 194,
    "Ringan": 445,
    "Sedang": 1074,
    "Berat / Kritis": 287,
}


@pytest.fixture(scope="session")
def manifest() -> dict:
    return json.loads(SPLIT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def cv_manifest() -> dict:
    return json.loads(CV_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def raw_labels() -> pd.DataFrame:
    return pd.read_csv(
        DATA_PATH, usecols=[config.ID_COLUMN, config.TARGET_COL]
    ).set_index(config.ID_COLUMN)


def _counts(labels: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in labels.value_counts().sort_index().items()}


# --------------------------------------------------------------------------------------
# Dataset hash + split shape
# --------------------------------------------------------------------------------------


def test_local_raw_csv_matches_manifest_sha256(manifest):
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    assert digest == manifest["dataset_sha256"]


def test_split_sizes_are_8000_train_2000_test(manifest):
    assert len(manifest["train_ids"]) == 8000
    assert len(manifest["test_ids"]) == 2000
    assert len(manifest["train_ids"]) + len(manifest["test_ids"]) == 10000


def test_split_ids_unique_and_disjoint(manifest):
    train_ids, test_ids = manifest["train_ids"], manifest["test_ids"]
    assert len(train_ids) == len(set(train_ids))
    assert len(test_ids) == len(set(test_ids))
    assert not set(train_ids) & set(test_ids)


def test_split_covers_every_raw_id_once(manifest, raw_labels):
    all_ids = set(manifest["train_ids"]) | set(manifest["test_ids"])
    assert all_ids == set(raw_labels.index)


def test_split_loader_returns_manifest_order_and_no_overlap():
    split = splits.load_split()
    assert len(split["train"]) == 8000
    assert len(split["test"]) == 2000
    assert split["train_ids"] == list(split["manifest"]["train_ids"])
    assert not set(split["train"].tolist()) & set(split["test"].tolist())
    assert len(set(split["train"].tolist()) | set(split["test"].tolist())) == 10000


def test_load_split_frames_are_train_and_test_only():
    df_train, df_test = splits.load_split_frames()
    splits.assert_train_only(df_train.index, context="split integrity train frame")
    with pytest.raises(AssertionError):
        splits.assert_train_only(df_test.index, context="split integrity test frame")
    with pytest.raises(AssertionError):
        splits.assert_train_only([df_test[config.ID_COLUMN].iloc[0]], context="test ID")


# --------------------------------------------------------------------------------------
# Class counts per part
# --------------------------------------------------------------------------------------


def test_train_class_counts(manifest, raw_labels):
    y = raw_labels.loc[manifest["train_ids"], config.TARGET_COL]
    assert _counts(y) == EXPECTED_TRAIN_COUNTS


def test_test_class_counts(manifest, raw_labels):
    y = raw_labels.loc[manifest["test_ids"], config.TARGET_COL]
    assert _counts(y) == EXPECTED_TEST_COUNTS


def test_all_classes_present_in_both_parts(manifest, raw_labels):
    for part in ("train_ids", "test_ids"):
        y = raw_labels.loc[manifest[part], config.TARGET_COL]
        assert set(y.unique()) == set(config.LABEL_MAP)


# --------------------------------------------------------------------------------------
# CV folds
# --------------------------------------------------------------------------------------


def test_cv_manifest_contract_and_sha(cv_manifest, manifest):
    fingerprint = validation._fingerprint(manifest)
    assert cv_manifest["split_sha256"] == fingerprint
    assert cv_manifest["method"] == "StratifiedKFold"
    assert cv_manifest["n_splits"] == 5
    assert cv_manifest["shuffle"] is True
    assert cv_manifest["random_state"] == config.RANDOM_STATE
    assert len(cv_manifest["validation_ids"]) == 5


def test_all_five_cv_folds_load_and_partition_train(manifest):
    X, y, train_ids, split = validation.load_training_data(DATA_PATH, SPLIT_PATH)
    folds = validation.load_cv_folds(CV_PATH, train_ids, y, split)

    assert len(folds) == 5
    assert X.shape[0] == 8000
    assert list(X.index) == list(train_ids)

    all_val = np.concatenate([val for _, val in folds])
    assert np.array_equal(np.sort(all_val), np.arange(len(train_ids)))

    for train_idx, val_idx in folds:
        assert len(train_idx) == 6400
        assert len(val_idx) == 1600
        assert not set(train_idx.tolist()) & set(val_idx.tolist())
        assert set(y.iloc[val_idx]) == set(config.LABEL_MAP.values())
        assert set(train_ids[i] for i in val_idx) <= set(manifest["train_ids"])
        assert not set(train_ids[i] for i in val_idx) & set(manifest["test_ids"])


def test_cv_folds_are_stratified(manifest, raw_labels):
    cv_manifest = json.loads(CV_PATH.read_text(encoding="utf-8"))
    class_order = [k for k, _ in sorted(config.LABEL_MAP.items(), key=lambda kv: kv[1])]
    counts = []
    for val_ids in cv_manifest["validation_ids"]:
        y = raw_labels.loc[val_ids, config.TARGET_COL]
        counts.append(y.value_counts().reindex(class_order, fill_value=0).to_numpy())

    counts = np.asarray(counts)
    assert counts.shape == (5, 4)
    assert (counts > 0).all()
    assert np.all(np.ptp(counts, axis=0) <= 1)
