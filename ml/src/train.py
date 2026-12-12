"""Tahap 7-10 end to end: evaluate, explain, export and hand off the model.

Run from the repository root::

    python ml/src/train.py evaluate   # Tahap 7 (uses the locked test set ONCE for final scores)
    python ml/src/train.py explain    # Tahap 8
    python ml/src/train.py export     # Tahap 9 (artifacts for the backend)
    python ml/src/train.py all

The notebooks ``05_evaluation.ipynb``, ``06_explainability.ipynb`` and
``07_export_handoff.ipynb`` call the same functions and show the saved results.
MindCare is a **screening** tool, not a diagnosis tool.
"""

from __future__ import annotations

import io
import json
import platform
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

_SRC = str(Path(__file__).resolve().parents[2] / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import config  # noqa: E402
import evaluation as ev  # noqa: E402
import explain  # noqa: E402
import features  # noqa: E402

XGB_PATH = ev.ARTIFACT_DIR / "mindcare_xgboost_pipeline.joblib"
RF_PATH = ev.ARTIFACT_DIR / "mindcare_rf_pipeline.joblib"
MODEL_VERSION = "1.0.0"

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
LIMITATIONS = [
    "Model berfungsi sebagai alat skrining awal dan bukan diagnosis klinis.",
    "Data pelatihan bukan data klinis dan kemungkinan sintetis/diperkaya model bahasa; skor tinggi bukan akurasi klinis.",
    "Model belum divalidasi pada mahasiswa nyata dan dapat berkinerja berbeda antar kelompok.",
    "Faktor yang ditampilkan menunjukkan keterkaitan dalam model, bukan hubungan sebab-akibat.",
]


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


# ======================================================================================
# Tahap 9 - export for the backend
# ======================================================================================


def _feature_specs(X: pd.DataFrame) -> list[dict]:
    specs = []
    for col in features.FEATURE_ORDER:
        if col in features.CAT_COLS:
            values = list(features.CATEGORY_VALUES[col])
            seen = set(X[col].dropna().astype(str).unique())
            assert seen <= set(values), f"{col}: categories in data not in features.CATEGORY_VALUES: {seen - set(values)}"
            specs.append({"name": col, "type": "categorical", "values": values, "display": DISPLAY[col]})
        else:
            r = features.VALID_RANGES[col]
            specs.append({"name": col, "type": "numeric", "dtype": "float" if r["type"] == "float" else "int",
                          "min": r["min"], "max": r["max"], "unit": r["unit"], "display": DISPLAY[col]})
    return specs


def _sample_inputs(pipe, X: pd.DataFrame, y: pd.Series, thr) -> list[dict]:
    """One realistic fixture per class: a correctly predicted TRAIN row of median confidence."""
    proba = pipe.predict_proba(X)
    pred = ev.apply_threshold(proba, thr)
    out = []
    for k in range(ev.K):
        ok = np.where((pred == k) & (y.values == k) & (~X.isna().any(axis=1).values))[0]
        if not len(ok):
            continue
        order = ok[np.argsort(proba[ok, k])]
        i = int(order[len(order) // 2])
        out.append({
            "note": f"fixture for class {ev.LABEL_NAMES[k]} (median-confidence correct TRAIN row)",
            "input": {c: _native(X.iloc[i][c]) if not isinstance(X.iloc[i][c], str) else X.iloc[i][c] for c in X.columns},
            "expected": {"risk_index": k, "risk_level": ev.LABEL_NAMES[k],
                         "probabilities": {ev.LABEL_NAMES[j]: round(float(proba[i, j]), 4) for j in range(ev.K)}},
        })
    return out


def _model_card(meta: dict, summary: dict) -> str:
    t, tr = summary["test"], summary["test"]["random_forest"]
    mx = t["xgboost"]
    rows = [("Accuracy", "accuracy"), ("Macro-F1", "macro_f1"), ("Balanced accuracy", "balanced_accuracy"),
            ("QWK", "qwk"), (f"Recall '{ev.LABEL_NAMES[ev.HI]}'", "recall_high"),
            (f"Precision '{ev.LABEL_NAMES[ev.HI]}'", "precision_high"), ("ROC-AUC (OvR)", "roc_auc_ovr"),
            ("Log loss", "log_loss")]
    perf = "| Metrik (test set) | XGBoost | Random Forest | Baseline (kelas mayoritas) |\n|---|---|---|---|\n" + "\n".join(
        f"| {n} | {mx[k]:.3f} | {tr[k]:.3f} | {t['dummy_majority'][k]:.3f} |" for n, k in rows)
    cvx, cvr = summary["cv"]["xgb"]["macro_f1"], summary["cv"]["rf"]["macro_f1"]
    dropped = "\n".join(f"- `{c}`: {r}" for c, r in features.DROPPED_COLS.items())
    exp_only = "\n".join(f"- `{c}`: {r}" for c, r in features.EXPERIMENT_ONLY_COLS.items())
    top = ", ".join(f"{DISPLAY[k]} ({v:.3f})" for k, v in list(meta["top10_features_raw"].items())[:5])
    gap = summary["subgroup_gap"]
    return f"""# MODEL CARD - MindCare v{meta['version']}

## Tujuan penggunaan
Skrining awal edukatif tingkat keparahan depresi/kecemasan mahasiswa ({ev.K} kelas ordinal: {', '.join(ev.LABEL_NAMES)}). **Bukan diagnosis.**

## Data
- Dataset: `indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv` (Kaggle), 10.000 baris. SHA-256: `{meta['dataset_sha256'][:16]}...`
- Cara pembuatan: **kemungkinan sintetis / diperkaya model bahasa** (ada kolom CoT dan `posterior_confidence`). Konfirmasi dari deskripsi dan lisensi Kaggle.
- Split resmi tim: 80/20 stratified (train {summary['n_train']}, test {summary['n_test']}), `RANDOM_STATE={config.RANDOM_STATE}`, 5-fold CV dari `cv_manifest.json`. Test set dipakai sekali untuk skor akhir (lihat `test_usage_log.json`).
- Distribusi kelas train: {summary['class_counts_train']}
- Fitur ({len(meta['columns'])}): {', '.join(meta['columns'])}

### Kolom dibuang
{dropped}

### Kolom khusus eksperimen (bukan input model)
{exp_only}

## Model
Pipeline scikit-learn `prep` (imputasi, OneHotEncoder) + `clf` (XGBoost `multi:softprob`, sample weight balanced). Hyper-parameter dari Tahap 6 (`best_params_xgb.json`).
Pembanding: Random Forest. Pemilihan model dilakukan dari CV (XGBoost macro-F1 {cvx[0]:.3f} +/- {cvx[1]:.3f}; RF {cvr[0]:.3f} +/- {cvr[1]:.3f}), bukan dari test set.
Ambang kelas '{ev.LABEL_NAMES[ev.HI]}': {meta['decision']['high_risk_threshold']} (None = argmax biasa; dipilih dari prediksi out-of-fold dengan target recall {summary['high_recall_target']}).
Versi pustaka: {meta['versions']}

## Kinerja
{perf}

Salah tebak test: {summary['n_errors']} dari {summary['n_test']}; jarak kelas salah tebak: {summary['error_distance']} (0 = benar).
Fitur terpenting (permutation importance, out-of-fold, train): {top}.
Selisih macro-F1 maksimum antar subkelompok (n >= 30): {({k: round(v, 3) for k, v in gap.items()})}

## Keterbatasan
{chr(10).join('- ' + s for s in meta['limitations'])}
- Probabilitas belum dikalibrasi: tampilkan sebagai "tingkat keyakinan model", bukan peluang pasti.

## Penggunaan yang tidak disarankan
Keputusan akademik, seleksi, sanksi, atau penilaian pribadi seseorang oleh pihak lain.
"""


def run_export(verbose: bool = True) -> dict:
    summary = json.loads((ev.EVAL_DIR / "summary.json").read_text(encoding="utf-8"))
    explain_out = json.loads((ev.EVAL_DIR / "explain_summary.json").read_text(encoding="utf-8"))
    X, y, _, _ = ev.load_train_data()
    pipe = joblib.load(XGB_PATH)
    split = json.loads(ev.SPLIT_PATH.read_text(encoding="utf-8"))
    cvm = json.loads(ev.CV_PATH.read_text(encoding="utf-8"))
    thr = summary["threshold"]

    perm = explain_out["permutation_oof"]
    top10_raw = dict(sorted(perm.items(), key=lambda kv: kv[1], reverse=True)[:10])
    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                "xgboost": xgboost.__version__, "pandas": pd.__version__,
                "numpy": np.__version__, "joblib": joblib.__version__}
    t = summary["test"]
    meta = {
        "model_name": "mindcare_xgboost", "version": MODEL_VERSION, "trained_at": date.today().isoformat(),
        "random_state": config.RANDOM_STATE, "target_column": config.TARGET_COL,
        "label_names": ev.LABEL_NAMES, "label_map": config.LABEL_MAP,
        "decision": {"high_risk_threshold": thr, "high_risk_label": ev.LABEL_NAMES[ev.HI]},
        "columns": list(features.FEATURE_ORDER), "features": _feature_specs(X),
        "categories": {c: list(features.CATEGORY_VALUES[c]) for c in features.CAT_COLS},
        "metrics_test": {"xgboost": t["xgboost"], "xgboost_argmax": t["xgboost_argmax"], "random_forest": t["random_forest"]},
        "top10_features": [{"feature": k, "display": DISPLAY[k], "importance": round(float(v), 4)} for k, v in top10_raw.items()],
        "top10_method": "permutation importance (drop in macro-F1), out-of-fold on TRAIN with the team CV folds",
        "top10_features_raw": top10_raw,
        "subgroup_max_macro_f1_gap": max(summary["subgroup_gap"].values()) if summary["subgroup_gap"] else None,
        "dataset_sha256": split["dataset_sha256"], "split_sha256": cvm.get("split_sha256"),
        "versions": versions, "limitations": LIMITATIONS,
    }
    out_meta = {k: v for k, v in meta.items() if k != "top10_features_raw"}
    art = ev.ARTIFACT_DIR
    _dump_json(out_meta, art / "metadata.json")
    _dump_json({"label_names": ev.LABEL_NAMES}, art / "label_map.json")
    _dump_json(
        {"versions": versions, "columns": out_meta["columns"], "label_names": ev.LABEL_NAMES,
         "categories": out_meta["categories"],
         "metrics_test": {"xgboost": t["xgboost"], "random_forest": t["random_forest"]},
         "top10_features": [{"feature": f["feature"], "importance": f["importance"]} for f in out_meta["top10_features"]]},
        art / "handoff.json",
    )
    _dump_json({"tolerance": 0.001, "samples": _sample_inputs(pipe, X, y, thr)}, art / "sample_inputs.json")
    (art / "requirements_model.txt").write_text(
        "\n".join(f"{p}=={versions[p]}" for p in ["scikit-learn", "xgboost", "pandas", "numpy", "joblib"])
        + f"\n# python {versions['python']}; versions must match EXACTLY in the backend/Docker image\n",
        encoding="utf-8",
    )
    (art / "MODEL_CARD.md").write_text(_model_card(meta, summary), encoding="utf-8")
    pipe.named_steps["clf"].save_model(str(art / "mindcare_xgboost_model.json"))  # optional backup
    if verbose:
        print("artifacts:", sorted(p.name for p in art.iterdir()))
    return out_meta


def main(argv: list[str]) -> None:
    step = argv[1] if len(argv) > 1 else "all"
    if step in ("evaluate", "all"):
        run_evaluation()
    if step in ("explain", "all"):
        run_explain()
    if step in ("export", "all"):
        run_export()


if __name__ == "__main__":
    main(sys.argv)
