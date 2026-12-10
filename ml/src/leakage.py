"""Derivability / leakage diagnostics (Tahap 2, Step 2).

Question answered here: can the two "psychometric" columns
(``indeks_beban_stres_kumulatif`` and ``skor_resiliensi_psikologis``) be reproduced
from the legitimate, form-answerable columns?

Method (TRAIN rows only):
- features = the legitimate form-answerable columns (numeric + categorical one-hot);
- target   = one psychometric column at a time;
- model    = ``GradientBoostingRegressor`` with default hyperparameters;
- score    = 5-fold CV R^2 (same folds, RANDOM_STATE from config).

Interpretation:
- R^2 near 1  -> the column is a deterministic/derived function of the inputs;
                 dropping it loses (almost) nothing.
- R^2 low     -> it carries information a student cannot supply on the web form,
                 so it must not be a feature (leakage / unavailable at screening).

These numbers are diagnostics only — never used to select or tune a model.
MindCare is a screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# --------------------------------------------------------------------------------------
# Project root + config
# --------------------------------------------------------------------------------------


def find_project_root(start: Path | None = None) -> Path:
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

# --------------------------------------------------------------------------------------
# Feature groups
# --------------------------------------------------------------------------------------

# The legitimate columns a student can supply on the web form (no psychometric block).
LEGIT_NUMERIC = [
    "semester_studi",
    "indeks_prestasi_kumulatif_ipk",
    "beban_sks_semester_ini",
    "durasi_layar_harian_jam",
    "durasi_tidur_harian_jam",
    "pengeluaran_bulanan_total_idr",
    "skor_tekanan_finansial",
    "skor_kecemasan_akademik",
    "skor_tekanan_masa_depan_karir",
    "skor_kesepian_dan_isolasi_sosial",
    "frekuensi_keluhan_somatik_mingguan",
]

LEGIT_CATEGORICAL = [
    "jenjang_dan_rumpun_studi",
    "status_perguruan_tinggi",
    "provinsi_domisili_kampus",
    "golongan_ukt",
    "kondisi_tempat_tinggal",
    "aktivitas_pekerjaan_sampingan",
    "akses_layanan_konseling",
]

# The two columns under investigation.
PSYCHOMETRIC_TARGETS = [
    "indeks_beban_stres_kumulatif",
    "skor_resiliensi_psikologis",
]


def _preprocess() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                LEGIT_CATEGORICAL,
            ),
            ("num", "passthrough", LEGIT_NUMERIC),
        ]
    )


def derivability_r2(
    df_train: pd.DataFrame,
    targets: list[str] | None = None,
    n_splits: int | None = None,
) -> pd.DataFrame:
    """5-fold CV R^2 for reproducing each psychometric column from legit features.

    Parameters
    ----------
    df_train : TRAIN rows only (caller must guarantee this).
    targets  : columns to test (default: the two psychometric columns).
    """
    targets = targets or PSYCHOMETRIC_TARGETS
    n_splits = n_splits or config.N_FOLDS

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    X = df_train[LEGIT_NUMERIC + LEGIT_CATEGORICAL]

    rows = []
    for target in targets:
        y = df_train[target].to_numpy(dtype=float)
        pipe = Pipeline(
            [
                ("prep", _preprocess()),
                ("gbr", GradientBoostingRegressor(random_state=config.RANDOM_STATE)),
            ]
        )
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="r2", n_jobs=1)
        rows.append(
            {
                "target": target,
                "r2_mean": float(np.mean(scores)),
                "r2_sd": float(np.std(scores)),
                "fold_scores": [round(float(s), 4) for s in scores],
                "verdict": "DERIVED (dropping loses ~nothing)"
                if np.mean(scores) >= 0.9
                else "NOT derivable (student cannot supply it)",
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":  # pragma: no cover
    from splits import load_train

    print(derivability_r2(load_train()).to_string(index=False))
