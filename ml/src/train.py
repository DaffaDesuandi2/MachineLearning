"""Tahap 7-8: evaluate and explain the tuned models.

Run from the repository root::

    python ml/src/train.py evaluate   # Tahap 7 (uses the locked test set ONCE for final scores)
    python ml/src/train.py explain    # Tahap 8
    python ml/src/train.py all

The notebooks ``05_evaluation.ipynb`` and ``06_explainability.ipynb`` call the same
functions and show the saved results. Export for the backend is Tahap 9 (not done yet).
MindCare is a **screening** tool, not a diagnosis tool.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_SRC = str(Path(__file__).resolve().parents[2] / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import config  # noqa: E402
import evaluation as ev  # noqa: E402
import explain  # noqa: E402
import features  # noqa: E402

XGB_PATH = ev.ARTIFACT_DIR / "mindcare_xgboost_pipeline.joblib"
RF_PATH = ev.ARTIFACT_DIR / "mindcare_rf_pipeline.joblib"

# Display names shown in the web form and in "main factors" (same wording as the backend specs).
DISPLAY = {
    "jenjang_dan_rumpun_studi": "Jenjang & Rumpun Studi",
    "golongan_ukt": "Golongan UKT",
    "semester_studi": "Semester Studi",
    "indeks_prestasi_kumulatif_ipk": "Indeks Prestasi Kumulatif (IPK)",
    "beban_sks_semester_ini": "Beban SKS Semester Ini",
    "durasi_layar_harian_jam": "Durasi Layar Harian (Jam)",
    "durasi_tidur_harian_jam": "Durasi Tidur Harian (Jam)",
    "kondisi_tempat_tinggal": "Kondisi Tempat Tinggal",
    "pengeluaran_bulanan_total_idr": "Pengeluaran Bulanan Total (IDR)",
    "aktivitas_pekerjaan_sampingan": "Aktivitas Pekerjaan Sampingan",
    "skor_tekanan_finansial": "Skor Tekanan Finansial",
    "skor_kecemasan_akademik": "Skor Kecemasan Akademik",
    "skor_tekanan_masa_depan_karir": "Skor Tekanan Masa Depan & Karier",
    "skor_kesepian_dan_isolasi_sosial": "Skor Kesepian & Isolasi Sosial",
    "frekuensi_keluhan_somatik_mingguan": "Frekuensi Keluhan Somatik Mingguan",
}
def _native(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def _dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_native), encoding="utf-8")


def _size_mb(model) -> float:
    b = io.BytesIO()
    joblib.dump(model, b, compress=3)
    return b.getbuffer().nbytes / 1e6


# ======================================================================================
# Tahap 7 - evaluation
# ======================================================================================


def run_evaluation(verbose: bool = True) -> dict:
    ev.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ev.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    X, y, _, folds = ev.load_train_data()

    # 1) CV on TRAIN with the team folds: both tuned models, same folds
    cv = {"xgb": ev.cv_oof("xgb", X, y, folds, importance=True), "rf": ev.cv_oof("rf", X, y, folds)}
    for m, (fold_df, _, _) in cv.items():
        fold_df.to_csv(ev.EVAL_DIR / f"cv_folds_{m}.csv", index=False)
    cv["xgb"][2].sort_values(ascending=False).to_csv(
        ev.EVAL_DIR / "perm_importance_oof.csv", header=["importance"], index_label="feature"
    )
    np.save(ev.EVAL_DIR / "oof_proba_xgb.npy", cv["xgb"][1])

    # 2) decision threshold for the severe class, from OOF only
    thr_tab, best = ev.pick_threshold(cv["xgb"][1], y)
    thr_tab.to_csv(ev.EVAL_DIR / "threshold_table.csv", index=False)
    thr = ev.effective_threshold(best.thr)

    # 3) model choice from CV only (plan 11.4): XGBoost unless RF is clearly better
    fx, fr = cv["xgb"][0], cv["rf"][0]
    rf_clearly_better = bool(
        fr.macro_f1.mean() > fx.macro_f1.mean() + 0.01 and fr.recall_high.mean() >= fx.recall_high.mean()
    )

    # 4) final fit on the whole TRAIN set, then the locked test set ONCE
    pipes = {m: ev.fit_pipeline(ev.build_final_pipeline(m), X, y, m) for m in ("xgb", "rf")}
    joblib.dump(pipes["xgb"], XGB_PATH, compress=3)
    joblib.dump(pipes["rf"], RF_PATH, compress=3)

    X_te, y_te, te_ids, df_te = ev.load_test_data("Tahap 7 final scores (XGBoost + RF, evaluated once)")
    proba = {m: p.predict_proba(X_te) for m, p in pipes.items()}
    majority = int(y.value_counts().idxmax())
    dummy = np.tile(np.eye(ev.K)[majority], (len(y_te), 1))
    test = {
        "dummy_majority": ev.metric_dict(y_te, dummy),
        "xgboost": ev.metric_dict(y_te, proba["xgb"], thr),
        "xgboost_argmax": ev.metric_dict(y_te, proba["xgb"]),
        "random_forest": ev.metric_dict(y_te, proba["rf"]),
    }

    # 5) figures, error analysis, subgroup audit (test predictions; nothing here selects a model)
    xp = ev.apply_threshold(proba["xgb"], thr)
    ev.plot_confusions(y_te, {"XGBoost": xp, "Random Forest": proba["rf"].argmax(1)}, ev.FIG_DIR / "confusion_matrix.png")
    ev.plot_roc_calibration(y_te, {"XGBoost": proba["xgb"], "Random Forest": proba["rf"]}, ev.FIG_DIR / "roc_calibration.png")

    err = df_te.loc[xp != y_te.values, [config.ID_COLUMN]].assign(
        actual=[ev.LABEL_NAMES[i] for i in y_te.values[xp != y_te.values]],
        predicted=[ev.LABEL_NAMES[i] for i in xp[xp != y_te.values]],
    )
    err.sample(min(50, len(err)), random_state=config.RANDOM_STATE).to_csv(ev.EVAL_DIR / "error_sample50.csv", index=False)
    distance = pd.Series(np.abs(y_te.values - xp)).value_counts().sort_index().to_dict()

    audit_cols = list(features.CAT_COLS) + ["provinsi_domisili_kampus", "status_perguruan_tinggi"]
    sub = ev.subgroup_table(df_te[audit_cols], y_te, xp, audit_cols)
    sub.to_csv(ev.EVAL_DIR / "subgroup_audit.csv", index=False)
    gap = sub.groupby("column").macro_f1.agg(lambda s: s.max() - s.min()).sort_values(ascending=False)

    summary = {
        "n_train": len(y), "n_test": len(y_te),
        "class_counts_train": {ev.LABEL_NAMES[k]: int(v) for k, v in y.value_counts().sort_index().items()},
        "cv": {m: {c: [float(cv[m][0][c].mean()), float(cv[m][0][c].std())] for c in cv[m][0].columns} for m in cv},
        "threshold": thr, "threshold_row": best.to_dict(), "high_recall_target": ev.HIGH_RECALL_TARGET,
        "rf_clearly_better_in_cv": rf_clearly_better, "final_model": "xgboost",
        "test": test, "error_distance": {int(k): int(v) for k, v in distance.items()},
        "n_errors": int(len(err)),
        "subgroup_gap": {k: float(v) for k, v in gap.items()},
        "model_size_mb": {"xgboost": _size_mb(pipes["xgb"]), "random_forest": _size_mb(pipes["rf"])},
        "params": {"xgboost": ev.load_best_params("xgb"), "random_forest": ev.load_best_params("rf")},
    }
    _dump_json(summary, ev.EVAL_DIR / "summary.json")
    if verbose:
        print(f"CV macro-F1  XGB {fx.macro_f1.mean():.4f}  RF {fr.macro_f1.mean():.4f}")
        print("threshold:", thr, "| test macro-F1 XGB", round(test["xgboost"]["macro_f1"], 4),
              "RF", round(test["random_forest"]["macro_f1"], 4))
    return summary


# ======================================================================================
# Tahap 8 - interpretability
# ======================================================================================


def run_explain(verbose: bool = True) -> dict:
    import matplotlib.pyplot as plt

    X, y, _, _ = ev.load_train_data()
    pipe = joblib.load(XGB_PATH)
    perm = pd.read_csv(ev.EVAL_DIR / "perm_importance_oof.csv", index_col="feature")["importance"]
    gain = explain.gain_importance(pipe)

    rng = np.random.RandomState(config.RANDOM_STATE)
    sample = X.iloc[rng.choice(len(X), size=1500, replace=False)]
    assert explain.check_consistency(pipe, sample.iloc[:300])
    shap_hi = explain.mean_abs_contribution(pipe, sample, ev.HI)

    # local examples from TRAIN rows (one per predicted class)
    proba = pipe.predict_proba(X)
    pred = proba.argmax(1)
    examples = []
    for k in range(ev.K):
        idx = np.where(pred == k)[0]
        if len(idx):
            i = int(idx[len(idx) // 2])
            examples.append(
                {"class": ev.LABEL_NAMES[k],
                 "factors": explain.top_factors(pipe, X.iloc[[i]], k, DISPLAY)}
            )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    perm.head(10)[::-1].rename(DISPLAY).plot(kind="barh", ax=axes[0], color="#3b8ea5")
    axes[0].set_title("Top-10: permutation importance (TRAIN, out-of-fold)\ndrop in macro-F1 when the column is shuffled")
    shap_hi.head(10)[::-1].rename(DISPLAY).plot(kind="barh", ax=axes[1], color="#e0a458")
    axes[1].set_title(f"Mean |tree-SHAP| for class '{ev.LABEL_NAMES[ev.HI]}' (one-hot summed)")
    plt.tight_layout(); fig.savefig(ev.FIG_DIR / "importance_top10.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    out = {
        "permutation_oof": perm.to_dict(), "gain": gain.to_dict(), "mean_abs_shap_high": shap_hi.to_dict(),
        "consistency_check": "passed", "local_examples": examples,
        "note": "Importance = association inside the model, not causation.",
    }
    _dump_json(out, ev.EVAL_DIR / "explain_summary.json")
    if verbose:
        print("top-3 permutation:", perm.head(3).round(4).to_dict())
        print("top-1 share of gain importance:", round(float(gain.iloc[0]), 3))
    return out


def main(argv: list[str]) -> None:
    step = argv[1] if len(argv) > 1 else "all"
    if step in ("evaluate", "all"):
        run_evaluation()
    if step in ("explain", "all"):
        run_explain()


if __name__ == "__main__":
    main(sys.argv)
