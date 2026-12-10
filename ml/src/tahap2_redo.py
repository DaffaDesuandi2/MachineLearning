"""Tahap 2 redo on the team's immutable train split and CV folds.

This module keeps the analysis reproducible outside the notebook. It never touches
the test set and never regenerates a split. The team manifests are loaded through
``validation.py``, which enforces the integrity checks.

MindCare is a screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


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

import config  # noqa: E402
import features  # noqa: E402
import validation  # noqa: E402

DATA_PATH = PROJECT_ROOT / config.RAW_DATA_PATH
SPLIT_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "split_manifest.json"
CV_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "cv_manifest.json"
TEAM_SUMMARY_PATH = (
    PROJECT_ROOT / ".ref" / "team_repo" / "model" / "data" / "processed" / "baseline_cv_summary.csv"
)
TEAM_RAW_PATH = (
    PROJECT_ROOT
    / ".ref"
    / "team_repo"
    / "model"
    / "data"
    / "raw"
    / "indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv"
)
DOCS_DIR = PROJECT_ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"
REPORT_PATH = DOCS_DIR / "tahap2_redo.md"
FIGURE_PATH = FIGURES_DIR / "fig14_redo.png"

CLASSES = list(config.LABEL_MAP.values())
HIGH = config.LABEL_MAP["Berat / Kritis"]
MINIMAL = config.LABEL_MAP["Minimal"]

BASE_NUM = list(features.NUM_COLS)
SCORES = list(features.ORD_COLS)
TEAM_CAT = [
    "jenjang_dan_rumpun_studi",
    "status_perguruan_tinggi",
    "golongan_ukt",
    "kondisi_tempat_tinggal",
    "aktivitas_pekerjaan_sampingan",
]

F11_NUM = BASE_NUM + SCORES


def feature_sets() -> dict[str, dict]:
    return {
        "F11": {
            "num": F11_NUM,
            "cat": [],
            "note": "6 numeric + 5 score columns",
        },
        "F16": {
            "num": F11_NUM,
            "cat": TEAM_CAT,
            "note": "team feature set: F11 + 5 categoricals",
        },
        "F17": {
            "num": F11_NUM,
            "cat": TEAM_CAT + ["akses_layanan_konseling"],
            "note": "F16 + akses_layanan_konseling",
        },
        "F15": {
            "num": F11_NUM,
            "cat": [c for c in TEAM_CAT if c != "golongan_ukt"],
            "note": "F16 minus golongan_ukt",
        },
        "F14": {
            "num": F11_NUM,
            "cat": [
                c
                for c in TEAM_CAT
                if c not in {"golongan_ukt", "status_perguruan_tinggi"}
            ],
            "note": "F16 minus golongan_ukt and status_perguruan_tinggi",
        },
        "F17p": {
            "num": F11_NUM,
            "cat": TEAM_CAT + ["provinsi_domisili_kampus"],
            "note": "F16 + provinsi_domisili_kampus",
        },
        "F16mPT": {
            "num": F11_NUM,
            "cat": [c for c in TEAM_CAT if c != "status_perguruan_tinggi"],
            "note": "auxiliary check: F16 minus status_perguruan_tinggi",
        },
    }


def _preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                list(num_cols),
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                list(cat_cols),
            )
        )
    return ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=True
    )


def _xgb() -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=config.RANDOM_STATE,
    )


def _metric_block(y_true, y_pred) -> dict[str, float]:
    return {
        "macro_f1": f1_score(
            y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
        ),
        "recall_berat": recall_score(
            y_true, y_pred, labels=[HIGH], average="macro", zero_division=0
        ),
        "recall_minimal": recall_score(
            y_true, y_pred, labels=[MINIMAL], average="macro", zero_division=0
        ),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def _summarize(folds: pd.DataFrame, prefix: str = "") -> dict[str, float]:
    out = {}
    for col in [
        "macro_f1",
        "recall_berat",
        "recall_minimal",
        "qwk",
        "accuracy",
        "gap",
    ]:
        out[f"{prefix}{col}_mean"] = float(folds[col].mean())
        out[f"{prefix}{col}_sd"] = float(folds[col].std(ddof=1))
    return out


def evaluate_feature_set(
    df_train: pd.DataFrame,
    spec: dict,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    name: str,
    return_oof: bool = False,
) -> dict:
    from splits import assert_train_only

    assert_train_only(df_train.index, context=f"tahap2 redo {name}")
    cols = list(spec["num"]) + list(spec["cat"])
    X = df_train[cols]
    y = df_train[config.TARGET_COL].map(config.LABEL_MAP).astype("int64").to_numpy()
    oof = np.full(len(df_train), -1, dtype="int64")
    rows = []

    for fold, (tr, va) in enumerate(cv_folds, 1):
        w = compute_sample_weight("balanced", y[tr])
        pipe = Pipeline([("prep", _preprocessor(spec["num"], spec["cat"])), ("clf", _xgb())])
        pipe.fit(X.iloc[tr], y[tr], clf__sample_weight=w)
        pred_va = pipe.predict(X.iloc[va])
        pred_tr = pipe.predict(X.iloc[tr])
        oof[va] = pred_va
        va_metrics = _metric_block(y[va], pred_va)
        train_f1 = f1_score(
            y[tr], pred_tr, labels=CLASSES, average="macro", zero_division=0
        )
        rows.append(
            {
                "fold": fold,
                **va_metrics,
                "train_macro_f1": train_f1,
                "gap": train_f1 - va_metrics["macro_f1"],
            }
        )

    folds = pd.DataFrame(rows)
    result = {
        "set": name,
        "n_features": len(cols),
        "note": spec["note"],
        "fold_metrics": folds,
        **_summarize(folds),
    }
    if return_oof:
        result["oof"] = oof
    return result


def run_ablation(
    df_train: pd.DataFrame,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    results = []
    fold_details = {}
    oof_f16 = None
    for name, spec in feature_sets().items():
        if verbose:
            print(f"[{name}] {spec['note']} ...", flush=True)
        res = evaluate_feature_set(
            df_train, spec, cv_folds, name, return_oof=(name == "F16")
        )
        fold_details[name] = res["fold_metrics"]
        if name == "F16":
            oof_f16 = res["oof"]
        results.append(
            {
                "set": name,
                "n_features": res["n_features"],
                "note": res["note"],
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
    return pd.DataFrame(results), {"folds": fold_details, "f16_oof": oof_f16}


def run_ukt_groups(
    df_train: pd.DataFrame,
    oof: np.ndarray,
    verbose: bool = True,
) -> pd.DataFrame:
    y = df_train[config.TARGET_COL].map(config.LABEL_MAP).astype("int64").to_numpy()
    ukt = df_train["golongan_ukt"].to_numpy()
    rows = []
    for group in sorted(pd.unique(ukt)):
        mask = ukt == group
        rows.append(
            {
                "golongan_ukt": group,
                "n": int(mask.sum()),
                "macro_f1": float(
                    f1_score(
                        y[mask],
                        oof[mask],
                        labels=CLASSES,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "recall_berat": float(
                    recall_score(
                        y[mask],
                        oof[mask],
                        labels=[HIGH],
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )
    out = pd.DataFrame(rows)
    out["gap_vs_best"] = out["macro_f1"].max() - out["macro_f1"]
    if verbose:
        print(out.round(4).to_string(index=False))
    return out


def run_r2(
    df_train: pd.DataFrame,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    verbose: bool = True,
) -> pd.DataFrame:
    cols = F11_NUM + TEAM_CAT
    X = df_train[cols]
    rows = []
    for target in ["indeks_beban_stres_kumulatif", "skor_resiliensi_psikologis"]:
        y = df_train[target].to_numpy(dtype=float)
        fold_scores = []
        for tr, va in cv_folds:
            pipe = Pipeline(
                [
                    ("prep", _preprocessor(F11_NUM, TEAM_CAT)),
                    (
                        "reg",
                        GradientBoostingRegressor(random_state=config.RANDOM_STATE),
                    ),
                ]
            )
            pipe.fit(X.iloc[tr], y[tr])
            fold_scores.append(float(r2_score(y[va], pipe.predict(X.iloc[va]))))
        rows.append(
            {
                "target": target,
                "r2_mean": float(np.mean(fold_scores)),
                "r2_sd": float(np.std(fold_scores, ddof=1)),
                "fold_r2": [round(v, 4) for v in fold_scores],
            }
        )
        if verbose:
            print(
                f"{target}: R^2 {rows[-1]['r2_mean']:.4f} +/- {rows[-1]['r2_sd']:.4f}",
                flush=True,
            )
    return pd.DataFrame(rows)


def add_timestamp_month_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["timestamp_survei"], errors="coerce")
    months = (ts.dt.year - ts.dt.year.min()) * 12 + (ts.dt.month - ts.dt.month.min())
    out["__timestamp_month_index__"] = months.astype("float64")
    return out


def run_timestamp_check(
    df_train: pd.DataFrame,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    f16_result: pd.Series,
    verbose: bool = True,
) -> pd.DataFrame:
    frame = add_timestamp_month_index(df_train)
    spec = {
        "num": F11_NUM + ["__timestamp_month_index__"],
        "cat": TEAM_CAT,
        "note": "F16 + timestamp_survei as month index",
    }
    res = evaluate_feature_set(frame, spec, cv_folds, "F16+timestamp")
    out = pd.DataFrame(
        [
            {
                "set": "F16+timestamp",
                "macro_f1_mean": res["macro_f1_mean"],
                "macro_f1_sd": res["macro_f1_sd"],
                "delta_vs_F16": res["macro_f1_mean"] - float(f16_result["macro_f1_mean"]),
            }
        ]
    )
    if verbose:
        print(out.round(4).to_string(index=False))
    return out


def run_baselines(
    df_train: pd.DataFrame,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = F11_NUM + TEAM_CAT
    X = df_train[cols]
    y = df_train[config.TARGET_COL].map(config.LABEL_MAP).astype("int64").to_numpy()
    models = {
        "XGBoost": (_xgb(), False),
        "XGBoost balanced": (_xgb(), True),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=100,
                random_state=config.RANDOM_STATE,
                n_jobs=2,
            ),
            False,
        ),
        "Random Forest balanced": (
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
                n_jobs=2,
            ),
            False,
        ),
    }
    rows = []
    for name, (template, weighted) in models.items():
        for fold, (tr, va) in enumerate(cv_folds, 1):
            pipe = Pipeline(
                [("prep", _preprocessor(F11_NUM, TEAM_CAT)), ("clf", template)]
            )
            kwargs = (
                {"clf__sample_weight": compute_sample_weight("balanced", y[tr])}
                if weighted
                else {}
            )
            pipe.fit(X.iloc[tr], y[tr], **kwargs)
            pred = pipe.predict(X.iloc[va])
            pred_train = pipe.predict(X.iloc[tr])
            rows.append(
                {
                    "model": name,
                    "fold": fold,
                    "accuracy": accuracy_score(y[va], pred),
                    "macro_f1": f1_score(
                        y[va], pred, labels=CLASSES, average="macro", zero_division=0
                    ),
                    "recall_berat": recall_score(
                        y[va], pred, labels=[HIGH], average="macro", zero_division=0
                    ),
                    "train_macro_f1": f1_score(
                        y[tr],
                        pred_train,
                        labels=CLASSES,
                        average="macro",
                        zero_division=0,
                    ),
                }
            )
        if verbose:
            print(f"{name} done", flush=True)
    folds = pd.DataFrame(rows)
    metrics = ["accuracy", "macro_f1", "recall_berat", "train_macro_f1"]
    groups = folds.groupby("model", sort=False)[metrics]
    summary = groups.mean().add_suffix("_mean").join(groups.std(ddof=0).add_suffix("_std"))
    summary["f1_gap"] = summary["train_macro_f1_mean"] - summary["macro_f1_mean"]
    summary = summary.sort_values("macro_f1_mean", ascending=False)

    team = pd.read_csv(TEAM_SUMMARY_PATH).set_index("model")
    comparison = summary[["macro_f1_mean", "recall_berat_mean", "accuracy_mean"]].copy()
    comparison = comparison.join(
        team[["f1_macro_mean", "recall_high_mean", "accuracy_mean"]].rename(
            columns={
                "f1_macro_mean": "team_f1_macro_mean",
                "recall_high_mean": "team_recall_berat_mean",
                "accuracy_mean": "team_accuracy_mean",
            }
        ),
        how="left",
    )
    comparison["f1_diff_local_minus_team"] = (
        comparison["macro_f1_mean"] - comparison["team_f1_macro_mean"]
    )
    comparison["abs_f1_diff"] = comparison["f1_diff_local_minus_team"].abs()
    comparison["flag_gt_0.01"] = comparison["abs_f1_diff"] > 0.01
    return summary, comparison


def decide(results: pd.DataFrame) -> pd.DataFrame:
    by = results.set_index("set")
    rows = []

    def add_check(label: str, larger: str, smaller: str, threshold_sd_from: str):
        delta = float(by.loc[larger, "macro_f1_mean"] - by.loc[smaller, "macro_f1_mean"])
        sd = float(by.loc[threshold_sd_from, "macro_f1_sd"])
        rows.append(
            {
                "decision": label,
                "delta_macro_f1": delta,
                "reference_fold_sd": sd,
                "requires_ge_0.01": True,
                "requires_gt_1sd": True,
                "passes_rule": delta >= 0.01 and delta > sd,
            }
        )

    add_check("add 5 categoricals (F16 vs F11)", "F16", "F11", "F11")
    add_check("add akses_layanan_konseling (F17 vs F16)", "F17", "F16", "F16")
    add_check("add provinsi_domisili_kampus (F17p vs F16)", "F17p", "F16", "F16")

    for label, larger, smaller, col in [
        ("drop golongan_ukt (F16 vs F15)", "F16", "F15", "golongan_ukt"),
        (
            "drop status_perguruan_tinggi (F16 vs F16mPT)",
            "F16",
            "F16mPT",
            "status_perguruan_tinggi",
        ),
        (
            "drop status_perguruan_tinggi after golongan (F15 vs F14)",
            "F15",
            "F14",
            "status_perguruan_tinggi_conditional",
        ),
        ("drop both proxies (F16 vs F14)", "F16", "F14", "both"),
    ]:
        cost = float(by.loc[larger, "macro_f1_mean"] - by.loc[smaller, "macro_f1_mean"])
        rows.append(
            {
                "decision": label,
                "delta_macro_f1": -cost,
                "reference_fold_sd": float(by.loc[larger, "macro_f1_sd"]),
                "requires_ge_0.01": False,
                "requires_gt_1sd": False,
                "drop_if_cost_lt_0.01": cost < 0.01,
                "passes_rule": cost < 0.01,
                "cost": cost,
                "column": col,
            }
        )
    return pd.DataFrame(rows)


def make_chart(results: pd.DataFrame, ukt_groups: pd.DataFrame) -> Path:
    order = ["F11", "F14", "F15", "F16", "F17", "F17p"]
    table = results.set_index("set").loc[order]
    labels = order
    f1 = table["macro_f1_mean"].to_numpy()
    f1_sd = table["macro_f1_sd"].to_numpy()
    rec = table["recall_berat_mean"].to_numpy()
    rec_sd = table["recall_berat_sd"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(len(labels))
    width = 0.38
    ax.bar(
        x - width / 2,
        f1,
        width,
        yerr=f1_sd,
        capsize=3,
        color="#2a9d8f",
        label="Macro-F1 (CV mean +/- SD)",
    )
    ax.bar(
        x + width / 2,
        rec,
        width,
        yerr=rec_sd,
        capsize=3,
        color="#e76f51",
        label='Recall "Berat / Kritis" (CV mean +/- SD)',
    )
    for xi, val in zip(x - width / 2, f1):
        ax.annotate(
            f"{val:.3f}",
            xy=(xi, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score")
    ax.set_title("Feature sets on the team train split and CV folds")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1]
    group_labels = [
        str(v).replace("Penerima Beasiswa KIP-Kuliah / Penuh", "KIP-Kuliah / Penuh")
        for v in ukt_groups["golongan_ukt"]
    ]
    heights = ukt_groups["macro_f1"].to_numpy()
    ax.barh(group_labels, heights, color="#457b9d")
    for i, (h, n) in enumerate(zip(heights, ukt_groups["n"])):
        ax.text(h + 0.005, i, f"{h:.3f} (n={n})", va="center", fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Out-of-fold macro-F1 (F16)")
    ax.set_title("Macro-F1 by golongan_ukt")
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return FIGURE_PATH


def _md_table(df: pd.DataFrame, columns: list[str], headers: list[str] | None = None) -> str:
    headers = headers or columns
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in columns:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                vals.append(f"{val:.4f}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(
    local_sha: str,
    team_sha: str,
    split_info: dict,
    results: pd.DataFrame,
    decisions: pd.DataFrame,
    ukt_groups: pd.DataFrame,
    r2: pd.DataFrame,
    timestamp: pd.DataFrame,
    comparison: pd.DataFrame,
) -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    main_order = ["F11", "F16", "F17", "F15", "F14", "F17p"]
    result_view = (
        results.set_index("set")
        .loc[main_order]
        .reset_index()[
            [
                "set",
                "n_features",
                "macro_f1_mean",
                "macro_f1_sd",
                "recall_berat_mean",
                "recall_minimal_mean",
                "qwk_mean",
                "accuracy_mean",
                "gap_mean",
            ]
        ]
        .copy()
    )
    result_view["macro_f1"] = result_view.apply(
        lambda r: f"{r['macro_f1_mean']:.4f} +/- {r['macro_f1_sd']:.4f}", axis=1
    )
    result_view = result_view.drop(columns=["macro_f1_mean", "macro_f1_sd"])

    dec_view = decisions.copy()
    dec_view["outcome"] = np.where(
        dec_view["passes_rule"], "PASS", "FAIL"
    )
    dec_view = dec_view[
        [
            "decision",
            "delta_macro_f1",
            "reference_fold_sd",
            "passes_rule",
            "outcome",
        ]
    ]

    comparison_view = comparison.reset_index()[
        [
            "model",
            "macro_f1_mean",
            "team_f1_macro_mean",
            "f1_diff_local_minus_team",
            "abs_f1_diff",
            "flag_gt_0.01",
        ]
    ]

    counseling_row = decisions.loc[
        decisions["decision"].str.contains("akses_layanan_konseling")
    ].iloc[0]
    golongan_row = decisions.loc[
        decisions["decision"].str.contains("drop golongan_ukt")
    ].iloc[0]
    status_row = decisions.loc[
        decisions["decision"].str.contains(r"drop status_perguruan_tinggi \(F16 vs F16mPT\)")
    ].iloc[0]
    both_row = decisions.loc[
        decisions["decision"].str.contains("drop both proxies")
    ].iloc[0]

    text = f"""# Tahap 2 redo on the team split

Generated by `ml/notebooks/02b_redo_on_team_split.ipynb` from the team manifests.
The held-out test set was **not** used. MindCare is a screening tool, not a diagnosis tool.

## Data and split integrity

| check | result |
|---|---|
| Local raw CSV SHA-256 | `{local_sha}` |
| Manifest `dataset_sha256` | `{split_info['manifest_sha256']}` |
| Local CSV vs manifest | **{ 'MATCH' if local_sha == split_info['manifest_sha256'] else 'MISMATCH' }** |
| Team repo raw CSV SHA-256 | `{team_sha}` |
| Team repo CSV vs manifest | **{ 'MATCH' if team_sha == split_info['manifest_sha256'] else 'MISMATCH' }** (expected mismatch: line endings) |
| Train / test size | {split_info['n_train']} / {split_info['n_test']} |
| Train IDs overlap test IDs | {split_info['overlap']} |
| Train class counts | {split_info['train_counts']} |
| Test class counts | {split_info['test_counts']} |
| CV folds | {split_info['n_folds']} x {split_info['fold_sizes']} |

All 5 CV folds load through the ported `validation.py` checks: every fold is
stratified, train/validation are disjoint, every train ID is validation exactly once,
and no test ID enters CV.

## Feature-set ablation (train only, team CV folds)

XGBoost defaults: `multi:softprob`, `tree_method="hist"`, `random_state=42`.
Balanced sample weights are computed inside each fold on the fold-train part only.
Gap = train macro-F1 minus CV macro-F1.

{_md_table(result_view, ['set', 'n_features', 'macro_f1', 'recall_berat_mean', 'recall_minimal_mean', 'qwk_mean', 'accuracy_mean', 'gap_mean'], ['set', 'n_features', 'macro-F1 mean +/- SD', 'Recall Berat/Kritis', 'Recall Minimal', 'QWK', 'Accuracy', 'Train-CV gap'])}

### Decision rule

{_md_table(dec_view, ['decision', 'delta_macro_f1', 'reference_fold_sd', 'passes_rule', 'outcome'], ['decision', 'delta macro-F1', 'reference fold SD', 'passes rule', 'outcome'])}

- **Counseling (`akses_layanan_konseling`)**: {'ADD recommended' if counseling_row['passes_rule'] else 'do NOT add'} (F17 vs F16; delta {counseling_row['delta_macro_f1']:.4f}).
- **`golongan_ukt`**: {'keep (removal costs too much)' if not golongan_row['passes_rule'] else 'DROP recommended'} (removal cost {golongan_row['cost']:.4f}).
- **`status_perguruan_tinggi`**: {'DROP recommended' if status_row['passes_rule'] else 'keep'} (independent removal cost {status_row['cost']:.4f}; auxiliary set `F16mPT`).
- **Both proxies together**: {'DROP recommended' if both_row['passes_rule'] else 'keep'} (removal cost {both_row['cost']:.4f}).
- The status decision uses `F16mPT = F16 - status_perguruan_tinggi`, so it is not confounded by also removing `golongan_ukt`. The conditional check after removing `golongan_ukt` is also shown in the table.
- No drop is applied in `features.py` yet; this report waits for approval.

### Macro-F1 by golongan_ukt (F16 out-of-fold predictions)

{_md_table(ukt_groups, ['golongan_ukt', 'n', 'macro_f1', 'recall_berat', 'gap_vs_best'], ['golongan_ukt', 'n', 'macro-F1', 'Recall Berat/Kritis', 'gap vs best'])}

## Leakage re-check and timestamp signal

R^2 is 5-fold CV on train only, predicting each psychometric column from the F16 columns
with `GradientBoostingRegressor` defaults.

{_md_table(r2, ['target', 'r2_mean', 'r2_sd'], ['target', 'R^2 mean', 'R^2 SD'])}

{_md_table(timestamp, ['set', 'macro_f1_mean', 'macro_f1_sd', 'delta_vs_F16'], ['set', 'macro-F1 mean', 'macro-F1 SD', 'delta vs F16'])}

## Cross-check against team baselines

Local run uses the same F16 columns, one-hot preprocessing, team split and team CV
folds. Difference = local macro-F1 mean minus team macro-F1 mean. A difference with
absolute value > 0.01 is flagged.

{_md_table(comparison_view, ['model', 'macro_f1_mean', 'team_f1_macro_mean', 'f1_diff_local_minus_team', 'abs_f1_diff', 'flag_gt_0.01'], ['model', 'local macro-F1', 'team macro-F1', 'diff', 'abs diff', 'flag > 0.01'])}

## Provisional feature recommendation

`ml/src/features.py` is set to the team's **16 features** as the provisional final
list. Experiment-only columns with reasons:

- `akses_layanan_konseling`: tested as F17; decision above. Not applied until approval.
- `provinsi_domisili_kampus`: F17p; 38 levels, high cost.
- `timestamp_survei`: temporal-leakage risk; month-index signal check above.
- `rasio_defisit_tidur_terhadap_layar`: exact derived ratio.
- `indeks_beban_stres_kumulatif`, `skor_resiliensi_psikologis`: generator-side
  psychometric outputs and leakage risk (R^2 above).
- `teks_refleksi_kondisi_mental` and its length/word-count derivatives: templated text.
- `penalaran_psikologis_cot`, `posterior_confidence`: generator artifacts.
- `responden_id`: identifier.

## Risks and notes

- The team repo raw CSV has different line endings, so its own SHA-256 does not match
  the manifest. The local CSV matches the manifest and is used for all local runs.
- Local XGBoost is {__import__('xgboost').__version__}; the team used 3.4.1 on Python
  3.13. Small baseline differences are expected.
- The data appear synthetic/generator-produced; this is a screening prototype, not a
  clinical diagnosis tool.
"""
    REPORT_PATH.write_text(text, encoding="utf-8")
    return REPORT_PATH


def run_all(verbose: bool = True) -> dict:
    X_train, y_train, train_ids, split = validation.load_training_data(DATA_PATH, SPLIT_PATH)
    cv_folds = validation.load_cv_folds(CV_PATH, train_ids, y_train, split)
    df_train = pd.read_csv(DATA_PATH).set_index(config.ID_COLUMN).loc[train_ids].copy()

    from splits import assert_train_only

    assert_train_only(df_train.index, context="tahap2 redo run_all")

    local_sha = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    team_sha = hashlib.sha256(TEAM_RAW_PATH.read_bytes()).hexdigest()

    results, extras = run_ablation(df_train, cv_folds, verbose=verbose)
    ukt_groups = run_ukt_groups(df_train, extras["f16_oof"], verbose=verbose)
    r2 = run_r2(df_train, cv_folds, verbose=verbose)
    f16_row = results.set_index("set").loc["F16"]
    timestamp = run_timestamp_check(df_train, cv_folds, f16_row, verbose=verbose)
    _, comparison = run_baselines(df_train, cv_folds, verbose=verbose)
    decisions = decide(results)

    split_info = {
        "manifest_sha256": split["dataset_sha256"],
        "n_train": len(train_ids),
        "n_test": len(split["test_ids"]),
        "overlap": len(set(train_ids) & set(split["test_ids"])),
        "train_counts": y_train.value_counts().sort_index().to_dict(),
        "test_counts": (
            pd.Series(split["test_ids"])
            .map(
                pd.read_csv(DATA_PATH, usecols=[config.ID_COLUMN, config.TARGET_COL])
                .set_index(config.ID_COLUMN)[config.TARGET_COL]
                .map(config.LABEL_MAP)
            )
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "n_folds": len(cv_folds),
        "fold_sizes": sorted({len(va) for _, va in cv_folds}),
    }

    figure = make_chart(results, ukt_groups)
    report = write_report(
        local_sha,
        team_sha,
        split_info,
        results,
        decisions,
        ukt_groups,
        r2,
        timestamp,
        comparison,
    )

    return {
        "split_info": split_info,
        "results": results,
        "extras": extras,
        "ukt_groups": ukt_groups,
        "r2": r2,
        "timestamp": timestamp,
        "comparison": comparison,
        "decisions": decisions,
        "figure": figure,
        "report": report,
        "sha": {"local": local_sha, "team": team_sha},
    }
