"""Tahap 10 - model contract tests (what the backend relies on).

Run from the project root after ``python ml/src/train.py all``::

    python -m pytest ml/tests/test_model_contract.py -v

Everything is read from ``ml/model_artifacts``; the tests never touch the locked test set.
MindCare is a **screening** tool, not a diagnosis tool.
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

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "ml" / "src"
ART = ROOT / "ml" / "model_artifacts"
MODEL_FILE = ART / "mindcare_xgboost_pipeline.joblib"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pytestmark = pytest.mark.skipif(not MODEL_FILE.exists(), reason="run `python ml/src/train.py all` first")

import features  # noqa: E402


@pytest.fixture(scope="module")
def pipe():
    return joblib.load(MODEL_FILE)


@pytest.fixture(scope="module")
def meta():
    return json.loads((ART / "metadata.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def samples():
    return json.loads((ART / "sample_inputs.json").read_text(encoding="utf-8"))


def mid_row(meta, pick="mid") -> pd.DataFrame:
    row = {}
    for f in meta["features"]:
        if f["type"] == "numeric":
            row[f["name"]] = {"mid": (f["min"] + f["max"]) / 2, "min": f["min"], "max": f["max"]}[pick]
        else:
            row[f["name"]] = f["values"][0]
    return pd.DataFrame([row])[meta["columns"]]


def test_predict_proba_shape_and_sum(pipe, meta):
    p = pipe.predict_proba(mid_row(meta))
    assert p.shape == (1, len(meta["label_names"])) and abs(p.sum() - 1) < 1e-6


def test_four_ordinal_classes_in_contract_order(meta):
    assert meta["label_names"] == ["Minimal", "Ringan", "Sedang", "Berat / Kritis"]
    assert [meta["label_map"][k] for k in meta["label_names"]] == [0, 1, 2, 3]


def test_pipeline_step_names_are_prep_and_clf(pipe):
    assert list(pipe.named_steps) == ["prep", "clf"]


def test_columns_match_metadata_and_features_py(meta):
    assert meta["columns"] == list(features.FEATURE_ORDER)
    assert [f["name"] for f in meta["features"]] == meta["columns"]


def test_metadata_ranges_and_categories_match_features_py(meta):
    for f in meta["features"]:
        if f["type"] == "numeric":
            r = features.VALID_RANGES[f["name"]]
            assert (f["min"], f["max"]) == (r["min"], r["max"])
        else:
            assert f["values"] == list(features.CATEGORY_VALUES[f["name"]])
    assert set(meta["categories"]) == set(features.CAT_COLS)


def test_unknown_category_does_not_crash(pipe, meta):
    df = mid_row(meta)
    cat = [f["name"] for f in meta["features"] if f["type"] == "categorical"][0]
    df[cat] = "KategoriBaruYangTidakAda"
    assert pipe.predict_proba(df).shape[1] == 4


def test_missing_values_are_imputed(pipe, meta):
    df = mid_row(meta)
    df.loc[:, :] = np.nan
    assert abs(pipe.predict_proba(df).sum() - 1) < 1e-6


@pytest.mark.parametrize("pick", ["min", "max"])
def test_boundary_values(pipe, meta, pick):
    assert abs(pipe.predict_proba(mid_row(meta, pick)).sum() - 1) < 1e-6


def test_missing_required_column_raises(pipe, meta):
    with pytest.raises(ValueError):
        pipe.predict_proba(mid_row(meta).drop(columns=[meta["columns"][0]]))


def test_pred_contribs_match_model_output(pipe, meta, samples):
    import explain

    df = pd.DataFrame([s["input"] for s in samples["samples"]])[meta["columns"]]
    assert explain.check_consistency(pipe, df)


def test_top_factors_use_original_feature_names(pipe, meta, samples):
    import explain

    display = {f["name"]: f["display"] for f in meta["features"]}
    for s in samples["samples"]:
        df = pd.DataFrame([s["input"]])[meta["columns"]]
        for fac in explain.top_factors(pipe, df, s["expected"]["risk_index"], display):
            assert fac["feature"] in meta["columns"]
            assert fac["direction"] in ("meningkatkan", "menurunkan")


def test_sample_inputs_reproduce_expected(pipe, meta, samples):
    thr = meta["decision"]["high_risk_threshold"]
    for s in samples["samples"]:
        p = pipe.predict_proba(pd.DataFrame([s["input"]])[meta["columns"]])[0]
        idx = int(np.argmax(p))
        if thr is not None and p[-1] >= thr:
            idx = len(p) - 1
        assert idx == s["expected"]["risk_index"]
        for j, name in enumerate(meta["label_names"]):
            assert abs(p[j] - s["expected"]["probabilities"][name]) < samples["tolerance"]


def test_joblib_loads_in_fresh_interpreter_without_ml_src(meta):
    """The backend container will not have ml/src on sys.path."""
    code = textwrap.dedent(
        f"""
        import joblib, json, pandas as pd
        pipe = joblib.load(r"{MODEL_FILE}")
        s = json.load(open(r"{ART / 'sample_inputs.json'}", encoding="utf-8"))["samples"][0]
        cols = json.load(open(r"{ART / 'metadata.json'}", encoding="utf-8"))["columns"]
        p = pipe.predict_proba(pd.DataFrame([s["input"]])[cols])
        assert p.shape == (1, 4)
        print("ok")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd="/")
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]
