"""Locked train/test split for MindCare, backed by the team split manifest.

The team's ``ml/data/processed/split_manifest.json`` is the single source of truth.
It stores ``responden_id`` values, not row positions, so every load maps those IDs
onto the current raw CSV. This prevents a silent re-split and keeps the held-out
test set frozen until the single final evaluation.

Rules honoured:
- The split is **never regenerated** here.
- ``ml/data/raw/`` is only read, never written.
- ``RANDOM_STATE`` / ``LABEL_MAP`` come from ``ml/src/config.py``.
- Feature decisions use TRAIN rows only; :func:`assert_train_only` guards that.
- MindCare is a screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Project root + config (same discovery pattern as the other ml/src modules)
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

SPLIT_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "split_manifest.json"
CV_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "cv_manifest.json"


# --------------------------------------------------------------------------------------
# Manifest loading
# --------------------------------------------------------------------------------------


def _load_manifest(split_path: Path | str | None = None) -> dict:
    split_path = Path(split_path) if split_path is not None else SPLIT_PATH
    if not split_path.exists():
        raise FileNotFoundError(
            f"{split_path} not found. The team split manifest is required; "
            "do not regenerate the split."
        )
    with open(split_path, "r", encoding="utf-8") as fh:
        split = json.load(fh)

    required = {"dataset_sha256", "random_state", "target", "label_map", "train_ids", "test_ids"}
    missing = required - set(split)
    if missing:
        raise ValueError(f"Split manifest is missing keys: {sorted(missing)}")
    if split["target"] != config.TARGET_COL or split["label_map"] != config.LABEL_MAP:
        raise ValueError("Split manifest target/label contract does not match config.py.")
    if int(split["random_state"]) != int(config.RANDOM_STATE):
        raise ValueError("Split manifest random_state does not match config.RANDOM_STATE.")
    return split


def _raw_ids() -> pd.Series:
    ids = pd.read_csv(PROJECT_ROOT / config.RAW_DATA_PATH, usecols=[config.ID_COLUMN])[
        config.ID_COLUMN
    ]
    if not ids.notna().all() or not ids.is_unique:
        raise ValueError("Raw CSV responden_id is missing or not unique.")
    return ids


def _ids_to_positions(ids: pd.Series, wanted_ids: list, label: str) -> np.ndarray:
    indexer = pd.Index(ids)
    positions = indexer.get_indexer(wanted_ids)
    if np.any(positions < 0):
        missing = [wanted_ids[i] for i in np.flatnonzero(positions < 0)[:5]]
        raise ValueError(f"{label} IDs not found in raw CSV (first few): {missing}")
    return positions.astype(np.int64)


# --------------------------------------------------------------------------------------
# Load (always)
# --------------------------------------------------------------------------------------


def load_split(split_path: Path | str | None = None) -> dict:
    """Load the team split as positional indices plus manifest ID lists.

    Returns ``{"train": ndarray, "test": ndarray, "train_ids": list, "test_ids": list,
    "manifest": dict}``. Positions follow the manifest ID order, not raw CSV order.
    """
    split = _load_manifest(split_path)
    ids = _raw_ids()

    train_ids = list(split["train_ids"])
    test_ids = list(split["test_ids"])

    if len(train_ids) != len(set(train_ids)) or len(test_ids) != len(set(test_ids)):
        raise ValueError("Split manifest contains duplicate IDs.")
    if set(train_ids) & set(test_ids):
        raise ValueError("Split manifest has train/test ID overlap.")
    if set(train_ids) | set(test_ids) != set(ids):
        raise ValueError("Split manifest does not cover every raw CSV ID.")
    expected_test = int(np.ceil(0.2 * len(ids)))
    if len(test_ids) != expected_test:
        raise ValueError(f"Test size is {len(test_ids)}, expected {expected_test} (20%).")

    train_pos = _ids_to_positions(ids, train_ids, "train")
    test_pos = _ids_to_positions(ids, test_ids, "test")
    if set(train_pos.tolist()) & set(test_pos.tolist()):
        raise ValueError("Mapped train/test positions overlap.")

    return {
        "train": train_pos,
        "test": test_pos,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "manifest": split,
    }


def load_split_frames(split_path: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(df_train, df_test)`` in manifest ID order for the locked rows."""
    df = pd.read_csv(PROJECT_ROOT / config.RAW_DATA_PATH)
    split = load_split(split_path)
    df_train = df.iloc[split["train"]].copy()
    df_test = df.iloc[split["test"]].copy()
    return df_train, df_test


def load_train(split_path: Path | str | None = None) -> pd.DataFrame:
    """Train rows only — the frame every feature decision must be made on."""
    return load_split_frames(split_path)[0]


# --------------------------------------------------------------------------------------
# Guardrail
# --------------------------------------------------------------------------------------


def _as_rows(row_index) -> np.ndarray:
    arr = np.asarray(row_index)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr


def assert_train_only(
    row_index,
    split_path: Path | str | None = None,
    context: str = "ablation",
) -> None:
    """Assert that ``row_index`` refers exclusively to locked TRAIN rows.

    Accepts either positional row indices (the old interface) or ``responden_id``
    values. The check is always resolved against the team manifest, never a fresh
    split.
    """
    split = load_split(split_path)
    rows = _as_rows(row_index)

    if rows.size == 0:
        return

    is_id_input = rows.dtype.kind in {"U", "S", "O"} or any(
        isinstance(v, str) for v in rows.tolist()
    )
    if is_id_input:
        row_ids = [str(v) for v in rows.tolist()]
        test_ids = set(split["test_ids"])
        train_ids = set(split["train_ids"])
        leaked = set(row_ids) & test_ids
        if leaked:
            raise AssertionError(
                f"[{context}] {len(leaked)} TEST ID(s) passed into a train-only routine. "
                "The test set is locked and must not influence any decision."
            )
        if not set(row_ids).issubset(train_ids):
            raise AssertionError(
                f"[{context}] row IDs are not all members of the locked train set."
            )
        return

    rows_int = rows.astype(np.int64)
    train_set = set(split["train"].tolist())
    test_set = set(split["test"].tolist())
    rows_set = set(rows_int.tolist())
    leaked = rows_set & test_set
    if leaked:
        raise AssertionError(
            f"[{context}] {len(leaked)} TEST row(s) passed into a train-only routine. "
            "The test set is locked and must not influence any decision."
        )
    if not rows_set.issubset(train_set):
        raise AssertionError(
            f"[{context}] row indices are not all members of the locked train set."
        )


# --------------------------------------------------------------------------------------
# Superseded creation API
# --------------------------------------------------------------------------------------


def create_split(*args, **kwargs):
    """Refuse to create a split: the team manifest is the single source of truth."""
    raise RuntimeError(
        "create_split() is disabled. Use the team split_manifest.json and load_split(); "
        "do not regenerate the split."
    )


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------


def class_counts(y: pd.Series) -> pd.DataFrame:
    """Class counts + share for an ordinal target series, ordered by LABEL_MAP."""
    inv = {v: k for k, v in sorted(config.LABEL_MAP.items(), key=lambda kv: kv[1])}
    counts = y.value_counts().sort_index()
    total = int(counts.sum())
    return pd.DataFrame(
        {
            "label": [inv[int(i)] for i in counts.index],
            "count": counts.to_numpy(),
            "share_%": (counts.to_numpy() / total * 100).round(2),
        }
    )


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    split = load_split()
    df_train, df_test = load_split_frames()
    y_tr = df_train[config.TARGET_COL].map(config.LABEL_MAP)
    y_te = df_test[config.TARGET_COL].map(config.LABEL_MAP)
    print("train:", len(df_train), "test:", len(df_test))
    print(class_counts(y_tr))
    print(class_counts(y_te))
