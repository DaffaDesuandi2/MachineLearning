"""Feature-set ablation harness (Tahap 2, Step 3).

All scoring happens on **locked TRAIN rows only** (guarded by
``splits.assert_train_only``). Folds are ``StratifiedKFold(n_splits=5,
shuffle=True, random_state=RANDOM_STATE)`` and identical for every feature set.

Model: ``XGBClassifier(objective="multi:softprob", tree_method="hist",
random_state=RANDOM_STATE)`` with **default hyperparameters** (no tuning here —
tuning belongs to Tahap 3), ``sample_weight=compute_sample_weight("balanced", y_fold)``
computed inside each fold on that fold's training part only.

Reported per set: macro-F1 (mean +/- sd), recall for "Berat / Kritis", recall for
"Minimal", quadratic weighted kappa, accuracy, and the train-minus-CV macro-F1 gap.

S4 (the two psychometric columns) is a **LEAKAGE EXPERIMENT**: it must never be used
for production. MindCare is a screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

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

S0_CORE = [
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

# The 6 low-cardinality categoricals (provinsi excluded — 38 levels, tested separately).
CAT_LOW_CARD = [
    "jenjang_dan_rumpun_studi",
    "status_perguruan_tinggi",
    "golongan_ukt",
    "kondisi_tempat_tinggal",
    "aktivitas_pekerjaan_sampingan",
    "akses_layanan_konseling",
]

PROVINSI = "provinsi_domisili_kampus"
RASIO = "rasio_defisit_tidur_terhadap_layar"
PSYCHOMETRIC = ["indeks_beban_stres_kumulatif", "skor_resiliensi_psikologis"]
SCORES = [
    "skor_tekanan_finansial",
    "skor_kecemasan_akademik",
    "skor_tekanan_masa_depan_karir",
    "skor_kesepian_dan_isolasi_sosial",
    "frekuensi_keluhan_somatik_mingguan",
]
TIMESTAMP_MONTH = "__timestamp_month_index__"


def feature_sets() -> "dict[str, dict]":
    """Ordered mapping of set name -> {num, cat, note, experiment_only}."""
    return {
        "S0": {
            "num": list(S0_CORE),
            "cat": [],
            "note": "strict core (student-answerable, no leakage)",
            "experiment_only": False,
        },
        "S1": {
            "num": list(S0_CORE),
            "cat": list(CAT_LOW_CARD),
            "note": "S0 + 6 low-cardinality categoricals",
            "experiment_only": False,
        },
        "S2": {
            "num": list(S0_CORE),
            "cat": CAT_LOW_CARD + [PROVINSI],
            "note": "S1 + provinsi_domisili_kampus (38 levels)",
            "experiment_only": False,
        },
        "S3": {
            "num": S0_CORE + [RASIO],
            "cat": [],
            "note": "S0 + rasio_defisit_tidur_terhadap_layar (exact derived ratio)",
            "experiment_only": False,
        },
        "S4": {
            "num": S0_CORE + PSYCHOMETRIC,
            "cat": [],
            "note": "LEAKAGE EXPERIMENT: S0 + psychometric block (never production)",
            "experiment_only": True,
        },
        "S5": {
            "num": [c for c in S0_CORE if c not in SCORES],
            "cat": [],
            "note": "S0 minus the 5 score columns (how much do scores matter?)",
            "experiment_only": False,
        },
    }


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


def _make_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    transformers = []
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        )
    if num_cols:
        transformers.append(("num", "passthrough", num_cols))
    prep = ColumnTransformer(transformers)
    clf = XGBClassifier(
        objective="multi:softprob",
        tree_method="hist",
        random_state=config.RANDOM_STATE,
    )
    return Pipeline([("prep", prep), ("clf", clf)])


def _metric_block(y_true, y_pred) -> dict[str, float]:
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_berat": recall_score(
            y_true, y_pred, labels=[3], average="macro", zero_division=0
        ),
        "recall_minimal": recall_score(
            y_true, y_pred, labels=[0], average="macro", zero_division=0
        ),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def evaluate_feature_set(
    df_train: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    n_splits: int | None = None,
    context: str = "ablation",
) -> dict:
    """Run the fixed 5-fold evaluation for one feature set. TRAIN rows only."""
    from splits import assert_train_only  # local import keeps module importable standalone

    n_splits = n_splits or config.N_FOLDS
    assert_train_only(df_train.index, context=context)

    y = df_train[config.TARGET_COL].map(config.LABEL_MAP).astype("int64").to_numpy()
    X = df_train[num_cols + cat_cols]

    cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE
    )

    fold_rows = []
    for fold, (tr, va) in enumerate(cv.split(X, y)):
        # Sample weights computed on the fold's TRAIN part only.
        w = compute_sample_weight("balanced", y[tr])
        pipe = _make_pipeline(num_cols, cat_cols)
        pipe.fit(X.iloc[tr], y[tr], clf__sample_weight=w)

        pred_va = pipe.predict(X.iloc[va])
        pred_tr = pipe.predict(X.iloc[tr])

        va_metrics = _metric_block(y[va], pred_va)
        tr_macro_f1 = f1_score(y[tr], pred_tr, average="macro", zero_division=0)
        fold_rows.append(
            {
                "fold": fold,
                **va_metrics,
                "train_macro_f1": tr_macro_f1,
                "gap": tr_macro_f1 - va_metrics["macro_f1"],
            }
        )

    folds = pd.DataFrame(fold_rows)
    out = {"fold_metrics": folds}
    for col in ["macro_f1", "recall_berat", "recall_minimal", "qwk", "accuracy", "gap"]:
        out[f"{col}_mean"] = float(folds[col].mean())
        out[f"{col}_sd"] = float(folds[col].std(ddof=1))
    return out


def add_timestamp_month_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add a numeric month index (months since first survey month) for the signal check."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp_survei"], errors="coerce")
    months = (ts.dt.year - ts.dt.year.min()) * 12 + (ts.dt.month - ts.dt.month.min())
    out[TIMESTAMP_MONTH] = months.astype("float64")
    return out


def run_ablation(
    df_train: pd.DataFrame,
    include_timestamp_check: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Evaluate S0-S5 (+ optional timestamp-ordinal check) and return a tidy table."""
    sets = feature_sets()
    if include_timestamp_check:
        sets["S0+ts"] = {
            "num": S0_CORE + [TIMESTAMP_MONTH],
            "cat": [],
            "note": "S0 + timestamp_survei as numeric month index (signal check)",
            "experiment_only": False,
        }

    frame = (
        add_timestamp_month_index(df_train) if include_timestamp_check else df_train
    )

    rows = []
    for name, spec in sets.items():
        if verbose:
            print(f"[{name}] {spec['note']} ...", flush=True)
        res = evaluate_feature_set(
            frame,
            spec["num"],
            spec["cat"],
            context=f"ablation {name}",
        )
        rows.append(
            {
                "set": name,
                "n_features": len(spec["num"]) + len(spec["cat"]),
                "note": spec["note"],
                "experiment_only": spec["experiment_only"],
                "macro_f1_mean": res["macro_f1_mean"],
                "macro_f1_sd": res["macro_f1_sd"],
                "recall_berat_mean": res["recall_berat_mean"],
                "recall_berat_sd": res["recall_berat_sd"],
                "recall_minimal_mean": res["recall_minimal_mean"],
                "recall_minimal_sd": res["recall_minimal_sd"],
                "qwk_mean": res["qwk_mean"],
                "qwk_sd": res["qwk_sd"],
                "accuracy_mean": res["accuracy_mean"],
                "accuracy_sd": res["accuracy_sd"],
                "gap_mean": res["gap_mean"],
                "gap_sd": res["gap_sd"],
                "fold_macro_f1": res["fold_metrics"]["macro_f1"].round(4).tolist(),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Decision rule
# --------------------------------------------------------------------------------------

MIN_GAIN = 0.01  # required absolute improvement of CV macro-F1 over S0


def apply_decision_rule(results: pd.DataFrame, baseline: str = "S0") -> pd.DataFrame:
    """A group enters only if it beats S0 by >= 0.01 AND by more than one fold SD."""
    base = results.loc[results["set"] == baseline].iloc[0]
    base_f1 = base["macro_f1_mean"]
    base_sd = base["macro_f1_sd"]

    out = results.copy()
    out["delta_vs_S0"] = out["macro_f1_mean"] - base_f1
    out["gain_ge_0.01"] = out["delta_vs_S0"] >= MIN_GAIN
    out["gain_gt_1sd"] = out["delta_vs_S0"] > base_sd
    out["passes_rule"] = out["gain_ge_0.01"] & out["gain_gt_1sd"]
    return out


def summarize_decision(results: pd.DataFrame) -> pd.DataFrame:
    """Compact pass/fail table for the decision rule."""
    d = apply_decision_rule(results)
    return d[
        ["set", "macro_f1_mean", "macro_f1_sd", "delta_vs_S0", "gain_ge_0.01", "gain_gt_1sd", "passes_rule"]
    ].round(4)


# --------------------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------------------


def plot_ablation(results: pd.DataFrame, filename: str = "fig13_ablation.png"):
    """Grouped bar chart: macro-F1 (with fold SD) and Berat/Kritis recall per set."""
    import matplotlib.pyplot as plt

    import eda_utils as eu

    eu.set_plot_style(dpi=150)

    labels = results["set"].tolist()
    f1 = results["macro_f1_mean"].to_numpy()
    f1_sd = results["macro_f1_sd"].to_numpy()
    rec = results["recall_berat_mean"].to_numpy()
    rec_sd = results["recall_berat_sd"].to_numpy()

    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(
        x - width / 2,
        f1,
        width,
        yerr=f1_sd,
        capsize=3,
        color="#2a9d8f",
        label="Macro-F1 (CV mean ± SD)",
    )
    b2 = ax.bar(
        x + width / 2,
        rec,
        width,
        yerr=rec_sd,
        capsize=3,
        color="#e76f51",
        label='Recall "Berat / Kritis" (CV mean ± SD)',
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylim(0, 1.18)

    # Highlight the leakage experiment bar (headroom kept free for the label).
    if "S4" in labels:
        i = labels.index("S4")
        ax.axvspan(i - 0.5, i + 0.5, color="#e9c46a", alpha=0.18, zorder=0)
        ax.annotate(
            "LEAKAGE - experiment only",
            xy=(i, 1.13),
            ha="center",
            va="center",
            fontsize=8,
            color="#b5651d",
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("score")
    ax.set_title("MindCare feature-set ablation (TRAIN only, 5-fold, XGBoost defaults)")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out = eu.save_fig(fig, filename, dpi=150)
    return fig, out


if __name__ == "__main__":  # pragma: no cover
    from splits import load_train

    res = run_ablation(load_train())
    print(res.to_string(index=False))
    print()
    print(summarize_decision(res).to_string(index=False))
