"""Tahap 3, Step 3 — pipeline correctness checks.

Run from the project root::

    .venv/bin/python -m pytest ml/tests/test_preprocessing.py -v

What is proven here
-------------------
1. Fit on TRAIN only -> transform has no NaN and the expected number of columns.
2. A row with every feature blank (all NaN) still returns a probability vector.
3. An unseen category does not crash (``handle_unknown="ignore"``).
4. Column order in the input DataFrame is irrelevant (selection is by name) and a
   *missing* required column raises a clear ``ValueError``.
5. No leakage: the imputer statistics differ between CV folds, i.e. the imputer is
   re-fitted inside every fold rather than once on all rows.
6. The joblib dump is self-contained: it loads and predicts in a **fresh Python
   subprocess that never imports** ``ml/src``.
7. ``cross_validate`` runs end to end with both pipelines (default params, TRAIN only).

Everything here uses the locked TRAIN rows through ``splits.load_train()``; the test set
is never touched. MindCare is a screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate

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
import features  # noqa: E402
import preprocessing as pp  # noqa: E402
import splits  # noqa: E402

EXPECTED_N_OUT = len(features.NUM_COLS) + len(features.ORD_COLS) + sum(
    len(features.CATEGORY_VALUES[c]) for c in features.CAT_COLS
)


# --------------------------------------------------------------------------------------
# Fixtures (session scope: the data load and the fitted pipeline are reused)
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def df_train() -> pd.DataFrame:
    df = splits.load_train()
    # The whole test module is TRAIN only; fail loudly if that ever changes.
    splits.assert_train_only(df.index, context="test_preprocessing")
    return df


@pytest.fixture(scope="session")
def Xy(df_train):
    return pp.build_xy(df_train)


@pytest.fixture(scope="session")
def fitted_prep(Xy):
    X, _ = Xy
    prep = pp.build_preprocessor()
    prep.fit(X)
    return prep


@pytest.fixture(scope="session")
def fitted_xgb(Xy):
    X, y = Xy
    pipe = pp.build_xgb_pipeline()
    pipe.fit(X, y)
    return pipe


# --------------------------------------------------------------------------------------
# 1. Fit on train only -> no NaN, expected column count, column list
# --------------------------------------------------------------------------------------


def test_transform_no_nan_and_expected_columns(fitted_prep, Xy):
    X, _ = Xy
    Xt = fitted_prep.transform(X)
    assert isinstance(Xt, pd.DataFrame), "set_output(transform='pandas') should give a DataFrame"
    assert Xt.isna().sum().sum() == 0, "preprocessor must leave no NaN behind"
    assert Xt.shape == (len(X), EXPECTED_N_OUT), (
        f"expected {EXPECTED_N_OUT} columns, got {Xt.shape[1]}"
    )

    names = pp.transformed_feature_names(fitted_prep)
    assert names == list(Xt.columns)
    print(f"\nTransformed column count: {len(names)}")
    for i, name in enumerate(names):
        print(f"  {i:02d}  {name}")


def test_unfitted_transform_of_blank_row_is_imputed(fitted_prep):
    """Every numeric/ordinal cell blank -> median; every category blank -> most frequent."""
    blank = pd.DataFrame([{c: np.nan for c in features.FEATURE_ORDER}])
    Xt = fitted_prep.transform(blank)
    assert Xt.isna().sum().sum() == 0
    for col in features.NUM_COLS + features.ORD_COLS:
        stats = fitted_prep.named_transformers_[pp.NUM_BLOCK].named_steps["imputer"].statistics_
        idx = (features.NUM_COLS + features.ORD_COLS).index(col)
        assert Xt[f"{pp.NUM_BLOCK}__{col}"].iloc[0] == pytest.approx(stats[idx])


# --------------------------------------------------------------------------------------
# 2. All-blank row does not crash predict_proba
# --------------------------------------------------------------------------------------


def test_all_blank_row_predict_proba(fitted_xgb):
    blank = pd.DataFrame([{c: np.nan for c in features.FEATURE_ORDER}])
    proba = fitted_xgb.predict_proba(blank)
    assert proba.shape == (1, 4)
    assert proba.sum() == pytest.approx(1.0, abs=1e-5)
    assert np.isfinite(proba).all()
    print(f"\nAll-NaN row probabilities: {np.round(proba[0], 4).tolist()}")


# --------------------------------------------------------------------------------------
# 3. Unseen category does not crash
# --------------------------------------------------------------------------------------


def test_unseen_category_does_not_crash(fitted_xgb, Xy):
    X, _ = Xy
    row = X.iloc[[0]].copy()
    row["golongan_ukt"] = "UKT Golongan 99 (tidak ada)"
    row["jenjang_dan_rumpun_studi"] = "Kategori Baru Yang Belum Pernah Dilihat"
    proba = fitted_xgb.predict_proba(row)
    assert proba.shape == (1, 4) and np.isfinite(proba).all()

    # The unseen level maps to an all-zero one-hot block.
    prep = fitted_xgb.named_steps["prep"]
    Xt = prep.transform(row)
    ukt_cols = [c for c in Xt.columns if c.startswith(f"{pp.CAT_BLOCK}__golongan_ukt_")]
    assert Xt[ukt_cols].to_numpy().sum() == 0, "unseen category must not be encoded as any level"


# --------------------------------------------------------------------------------------
# 4. Column order does not matter / missing column raises
# --------------------------------------------------------------------------------------


def test_column_order_does_not_matter(fitted_xgb, Xy):
    X, _ = Xy
    row = X.iloc[[3]].copy()
    shuffled = row[list(reversed(row.columns))]
    assert list(shuffled.columns) != list(row.columns)
    p_orig = fitted_xgb.predict_proba(row)
    p_shuf = fitted_xgb.predict_proba(shuffled)
    np.testing.assert_allclose(p_orig, p_shuf, rtol=0, atol=1e-12)


def test_extra_columns_are_ignored(fitted_xgb, Xy):
    X, _ = Xy
    row = X.iloc[[3]].copy()
    row["kolom_liar"] = "abaikan saya"
    np.testing.assert_allclose(
        fitted_xgb.predict_proba(row), fitted_xgb.predict_proba(X.iloc[[3]].copy()), atol=1e-12
    )


def test_missing_required_column_raises_clear_error(fitted_prep, Xy):
    X, _ = Xy
    broken = X.drop(columns=["golongan_ukt"])
    with pytest.raises(ValueError, match="golongan_ukt"):
        fitted_prep.transform(broken)


# --------------------------------------------------------------------------------------
# 5. No leakage: imputer is re-fitted per fold
# --------------------------------------------------------------------------------------


def _probe_with_missing(X: pd.DataFrame, rate: float = 0.05) -> tuple[pd.DataFrame, np.ndarray]:
    """Copy of X with seeded NaN injected into the numeric/ordinal block.

    The production data has **no missing values**, so every fold median is identical and
    "statistics differ between folds" cannot be demonstrated on it. Injecting NaN into a
    *probe copy* (never written back, never touching the raw CSV) makes the fold-wise
    refit observable: if the imputer were fitted once on all rows, every fold would carry
    the same statistic and the per-fold equality check below would fail.
    """
    numeric = features.NUM_COLS + features.ORD_COLS
    rng = np.random.default_rng(config.RANDOM_STATE)
    Xp = X.copy()
    values = Xp[numeric].to_numpy(dtype=float)
    values[rng.random(values.shape) < rate] = np.nan
    Xp[numeric] = values
    return Xp, values


def test_imputer_statistics_differ_between_folds(Xy):
    """Two decisive proofs that the preprocessor is re-fitted inside every fold.

    (a) The imputer's ``statistics_`` equal the median of **that fold's train slice**
        only — not of the whole train set.
    (b) The scaler's ``n_samples_seen_`` equals the fold-train row count (6,400), never the
        full train count (8,000), so no validation row can ever have been seen.
    """
    X, y = Xy
    Xp, values = _probe_with_missing(X)
    assert np.isnan(values).any(), "probe frame must actually contain missing values"

    cv = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    fold_stats = []
    for tr, _ in cv.split(Xp, y):
        # scale=True only to expose n_samples_seen_ on the StandardScaler.
        prep = clone(pp.build_preprocessor(scale=True)).fit(Xp.iloc[tr])
        num_pipe = prep.named_transformers_[pp.NUM_BLOCK]
        stats = num_pipe.named_steps["imputer"].statistics_.copy()

        # (a) statistic == median of THIS fold's train part, computed independently here.
        np.testing.assert_allclose(stats, np.nanmedian(values[tr], axis=0), rtol=0, atol=1e-9)

        # (b) the scaler saw exactly the fold-train rows, after median imputation.
        scaler = num_pipe.named_steps["scaler"]
        assert int(scaler.n_samples_seen_) == len(tr)
        assert int(scaler.n_samples_seen_) != len(Xp)

        imputed = np.where(np.isnan(values[tr]), stats, values[tr])
        np.testing.assert_allclose(scaler.mean_, imputed.mean(axis=0), rtol=1e-12, atol=1e-9)
        fold_stats.append(stats)

    stacked = np.vstack(fold_stats)
    diffs = stacked.max(axis=0) - stacked.min(axis=0)
    assert np.any(diffs > 0), "fold imputer statistics are identical -> fitted outside the folds"

    whole = clone(pp.build_preprocessor()).fit(Xp)
    whole_stats = whole.named_transformers_[pp.NUM_BLOCK].named_steps["imputer"].statistics_
    print(f"\nmax per-fold median shift: {float(diffs.max()):.6g} "
          f"| max |fold-train median - full-train median|: "
          f"{float(np.abs(stacked - whole_stats).max()):.6g}")
    print(f"rows seen by scaler per fold: "
          f"{[int(clone(pp.build_preprocessor(scale=True)).fit(Xp.iloc[tr]).named_transformers_[pp.NUM_BLOCK].named_steps['scaler'].n_samples_seen_) for tr, _ in cv.split(Xp, y)]}"
          f" (full train = {len(Xp)})")

    # The pipeline used by cross_validate must show the same per-fold refit.
    scores = cross_validate(
        pp.build_xgb_pipeline(),
        Xp,
        y,
        cv=cv,
        scoring="f1_macro",
        return_estimator=True,
        n_jobs=1,
    )
    spread = np.vstack(
        [
            est.named_steps["prep"]
            .named_transformers_[pp.NUM_BLOCK]
            .named_steps["imputer"]
            .statistics_
            for est in scores["estimator"]
        ]
    )
    np.testing.assert_allclose(spread, stacked, rtol=0, atol=1e-9)


# --------------------------------------------------------------------------------------
# 6. Standalone joblib load in a fresh subprocess (no ml/src import)
# --------------------------------------------------------------------------------------


def test_joblib_roundtrip_in_fresh_subprocess(fitted_xgb, Xy, tmp_path):
    X, _ = Xy
    model_path = tmp_path / "xgb_pipeline.joblib"
    joblib.dump(fitted_xgb, model_path)

    sample = X.iloc[[7]].copy()
    sample_path = tmp_path / "sample_row.csv"
    sample.to_csv(sample_path, index=False)
    expected = fitted_xgb.predict_proba(sample)

    script = textwrap.dedent(
        f"""
        import json, sys
        import joblib, numpy as np, pandas as pd

        # Prove the file is self-contained: our package must not be importable here.
        try:
            import preprocessing  # noqa: F401
            print("ERROR: preprocessing was importable; test is not isolated")
            sys.exit(3)
        except ImportError:
            pass
        assert not any(m.startswith("ml.src") for m in sys.modules)

        model = joblib.load(r"{model_path}")
        row = pd.read_csv(r"{sample_path}")
        proba = model.predict_proba(row)
        print(json.dumps({{"proba": np.asarray(proba).tolist(),
                          "classes": [int(c) for c in model.classes_],
                          "n_features": int(model.named_steps["prep"].n_features_in_)}}))
        """
    )
    script_path = tmp_path / "load_in_fresh_process.py"
    script_path.write_text(script, encoding="utf-8")

    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": "",
        "PYTHONNOUSERSITE": "1",
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=tmp_path,  # a directory where ml/src is not importable
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"

    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    np.testing.assert_allclose(payload["proba"], expected, rtol=1e-6, atol=1e-9)
    assert payload["classes"] == [0, 1, 2, 3]
    assert payload["n_features"] == len(features.FEATURE_ORDER)
    print("\nstandalone load OK, proba =", np.round(payload["proba"][0], 4).tolist())


# --------------------------------------------------------------------------------------
# 7. End-to-end cross_validate with both pipelines (default params, TRAIN only)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("builder", ["build_xgb_pipeline", "build_rf_pipeline"])
def test_cross_validate_runs_end_to_end(builder, Xy):
    X, y = Xy
    cv = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_validate(
        getattr(pp, builder)(),
        X,
        y,
        cv=cv,
        scoring={"macro_f1": "f1_macro", "recall_berat": "recall_macro"},
        n_jobs=1,
    )
    f1 = scores["test_macro_f1"]
    assert np.isfinite(f1).all()
    assert f1.mean() > 0.5, f"{builder}: suspiciously low CV macro-F1 {f1.mean():.4f}"
    print(
        f"\n{builder}: macro-F1 {f1.mean():.4f} +/- {f1.std(ddof=1):.4f} "
        f"(folds {np.round(f1, 4).tolist()})"
    )


# --------------------------------------------------------------------------------------
# 8. Feature-name mapping helper (used by SHAP in Tahap 8)
# --------------------------------------------------------------------------------------


def test_map_features_to_original(fitted_prep):
    names = pp.transformed_feature_names(fitted_prep)
    mapping = pp.map_features_to_original(names)

    assert set(mapping) == set(names)
    assert len(mapping) == EXPECTED_N_OUT
    # Every transformed column maps to a declared feature, never to something else.
    assert set(mapping.values()) <= set(features.FEATURE_ORDER)
    # All 16 originals are represented.
    assert set(mapping.values()) == set(features.FEATURE_ORDER)

    grouped = pp.group_features_by_original(names)
    assert len(grouped["golongan_ukt"]) == len(features.CATEGORY_VALUES["golongan_ukt"])
    assert grouped["semester_studi"] == ["numeric__semester_studi"]


def test_preprocessor_is_sklearn_only(fitted_prep):
    """Guard the 'no custom classes' rule that makes the joblib file portable."""
    for _, transformer, _ in fitted_prep.transformers:
        module = type(transformer).__module__
        assert module.startswith("sklearn."), f"non-sklearn transformer: {module}"

    pipe = pp.build_xgb_pipeline()
    assert type(pipe.named_steps["clf"]).__module__.startswith("xgboost")
