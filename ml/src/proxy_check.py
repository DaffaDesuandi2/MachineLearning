"""Socio-economic proxy check for MindCare (Tahap 3, Step 2).

Question: does ``golongan_ukt`` — or ``status_perguruan_tinggi`` — act as a
socio-economic *proxy* that the model leans on? A feature that mostly encodes who the
student is (family income bracket, campus type) is both a fairness risk and a weak
screening signal.

Protocol (identical to Tahap 2 Step 3, TRAIN rows only)
-------------------------------------------------------
* Rows: locked TRAIN rows only (``splits.load_split`` + ``assert_train_only``).
* Folds: ``StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)``.
* Model: ``XGBClassifier(multi:softprob, tree_method="hist", mlogloss, defaults)``.
* ``sample_weight = compute_sample_weight("balanced", y_fold_train)`` computed **inside**
  each fold on that fold's train part only.
* Preprocessing: the same ``preprocessing.build_preprocessor`` used in production,
  fitted inside the fold (never on the whole train set).

Sets compared
-------------
``A`` all 17 features
``B`` A minus ``golongan_ukt``
``C`` A minus ``golongan_ukt`` and ``status_perguruan_tinggi``
``D`` numeric + ordinal only (11 features, the Tahap 2 ``S0`` core)

Decision rule: drop a proxy column **only if** removing it costs less than **0.01**
macro-F1 (i.e. ``F1_A - F1_without <= 0.01``).

Also reported: out-of-fold macro-F1 per ``golongan_ukt`` group and the gap
(``max - min`` across groups) for each set — a large gap means the model behaves very
differently for rich and poor students.

MindCare is a **screening** tool, not a diagnosis tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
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
import features  # noqa: E402  pylint: disable=wrong-import-position
from preprocessing import build_preprocessor  # noqa: E402  pylint: disable=wrong-import-position

PROXY_COLS = ["golongan_ukt", "status_perguruan_tinggi"]

# Cost threshold from the Tahap 3 plan: drop only if removing the column costs < 0.01 F1.
MAX_ALLOWED_COST = 0.01

BERAT_LABEL = max(config.LABEL_MAP.values())  # 3 -> "Berat / Kritis"
MINIMAL_LABEL = min(config.LABEL_MAP.values())  # 0 -> "Minimal"


# --------------------------------------------------------------------------------------
# Set definitions
# --------------------------------------------------------------------------------------


def proxy_sets() -> dict[str, dict]:
    """Ordered set definitions: name -> {num, ord, cat, note}."""
    all_num = list(features.NUM_COLS)
    all_ord = list(features.ORD_COLS)
    all_cat = list(features.CAT_COLS)

    return {
        "A": {
            "num": all_num,
            "ord": all_ord,
            "cat": all_cat,
            "note": "all 17 features (production schema)",
        },
        "B": {
            "num": all_num,
            "ord": all_ord,
            "cat": [c for c in all_cat if c != "golongan_ukt"],
            "note": "A minus golongan_ukt",
        },
        "C": {
            "num": all_num,
            "ord": all_ord,
            "cat": [c for c in all_cat if c not in PROXY_COLS],
            "note": "A minus golongan_ukt and status_perguruan_tinggi",
        },
        "D": {
            "num": all_num,
            "ord": all_ord,
            "cat": [],
            "note": "numeric + ordinal only (11 features, Tahap 2 S0)",
        },
    }


# --------------------------------------------------------------------------------------
# One fold
# --------------------------------------------------------------------------------------


def _fit_fold_pipeline(num_cols: list[str], ord_cols: list[str], cat_cols: list[str]) -> Pipeline:
    """Production preprocessor (restricted to this set) + default XGBoost."""
    # build_preprocessor already omits the categorical block when cat_cols is empty.
    preprocessor = build_preprocessor(cat_cols=cat_cols)
    clf = XGBClassifier(
        objective="multi:softprob",
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=config.RANDOM_STATE,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def evaluate_proxy_set(
    df_train: pd.DataFrame,
    spec: dict,
    n_splits: int | None = None,
    context: str = "proxy check",
) -> dict:
    """5-fold CV for one set on TRAIN rows only; returns metrics + OOF predictions."""
    from splits import assert_train_only  # local import keeps the module standalone

    n_splits = n_splits or config.N_FOLDS
    assert_train_only(df_train.index, context=context)

    cols = spec["num"] + spec["ord"] + spec["cat"]
    X = df_train[cols]
    y = df_train[config.TARGET_COL].map(config.LABEL_MAP).astype("int64").to_numpy()
    ukt = df_train["golongan_ukt"].to_numpy()

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    oof = np.full(len(df_train), -1, dtype="int64")
    rows = []

    for fold, (tr, va) in enumerate(cv.split(X, y)):
        w = compute_sample_weight("balanced", y[tr])  # fold-train part only
        pipe = _fit_fold_pipeline(spec["num"], spec["ord"], spec["cat"])
        pipe.fit(X.iloc[tr], y[tr], clf__sample_weight=w)
        pred_va = pipe.predict(X.iloc[va])
        oof[va] = pred_va
        rows.append(
            {
                "fold": fold,
                "macro_f1": f1_score(y[va], pred_va, average="macro", zero_division=0),
                "recall_berat": recall_score(
                    y[va], pred_va, labels=[BERAT_LABEL], average="macro", zero_division=0
                ),
                "recall_minimal": recall_score(
                    y[va], pred_va, labels=[MINIMAL_LABEL], average="macro", zero_division=0
                ),
            }
        )

    folds = pd.DataFrame(rows)
    assert (oof >= 0).all(), "some train rows never landed in a validation fold"

    # Macro-F1 per golongan_ukt group on the out-of-fold predictions.
    per_group = []
    for group in sorted(pd.unique(ukt)):
        mask = ukt == group
        labels = np.unique(y[mask])
        per_group.append(
            {
                "golongan_ukt": group,
                "n": int(mask.sum()),
                "macro_f1": float(
                    f1_score(y[mask], oof[mask], labels=labels, average="macro", zero_division=0)
                ),
            }
        )
    per_group_df = pd.DataFrame(per_group)
    gap = float(per_group_df["macro_f1"].max() - per_group_df["macro_f1"].min())

    out = {
        "n_features": len(cols),
        "macro_f1_mean": float(folds["macro_f1"].mean()),
        "macro_f1_sd": float(folds["macro_f1"].std(ddof=1)),
        "recall_berat_mean": float(folds["recall_berat"].mean()),
        "recall_minimal_mean": float(folds["recall_minimal"].mean()),
        "ukt_gap": gap,
        "per_group": per_group_df,
        "folds": folds,
        "oof": oof,
    }
    return out


# --------------------------------------------------------------------------------------
# Whole comparison
# --------------------------------------------------------------------------------------


def run_proxy_check(df_train: pd.DataFrame, verbose: bool = True) -> dict:
    """Evaluate sets A-D and apply the < 0.01 macro-F1 cost rule."""
    results = {}
    rows = []
    for name, spec in proxy_sets().items():
        if verbose:
            print(f"[{name}] {spec['note']} ...", flush=True)
        res = evaluate_proxy_set(df_train, spec, context=f"proxy check {name}")
        results[name] = res
        rows.append(
            {
                "set": name,
                "n_features": res["n_features"],
                "note": spec["note"],
                "macro_f1_mean": res["macro_f1_mean"],
                "macro_f1_sd": res["macro_f1_sd"],
                "recall_berat_mean": res["recall_berat_mean"],
                "recall_minimal_mean": res["recall_minimal_mean"],
                "ukt_group_gap": res["ukt_gap"],
            }
        )

    table = pd.DataFrame(rows)
    base_f1 = float(table.loc[table["set"] == "A", "macro_f1_mean"].iloc[0])
    table["delta_vs_A"] = table["macro_f1_mean"] - base_f1
    table["cost_vs_A"] = base_f1 - table["macro_f1_mean"]

    def _verdict(cost: float) -> str:
        return "keep (costs >= 0.01 F1)" if cost >= MAX_ALLOWED_COST else "droppable (costs < 0.01 F1)"

    b_cost = float(table.loc[table["set"] == "B", "cost_vs_A"].iloc[0])
    c_cost = float(table.loc[table["set"] == "C", "cost_vs_A"].iloc[0])

    return {
        "table": table,
        "results": results,
        "ukt_verdict": _verdict(b_cost),
        "both_verdict": _verdict(c_cost),
        "ukt_cost": b_cost,
        "both_cost": c_cost,
        "ukt_gap_A": results["A"]["ukt_gap"],
        "ukt_gap_B": results["B"]["ukt_gap"],
        "ukt_gap_C": results["C"]["ukt_gap"],
        "ukt_gap_D": results["D"]["ukt_gap"],
    }


if __name__ == "__main__":  # pragma: no cover - manual run
    from splits import load_train

    report = run_proxy_check(load_train())
    print()
    print(report["table"].round(4).to_string(index=False))
    print()
    print("cost of removing golongan_ukt              :", round(report["ukt_cost"], 4), "->", report["ukt_verdict"])
    print("cost of removing golongan_ukt + PT status  :", round(report["both_cost"], 4), "->", report["both_verdict"])
    print("UKT group macro-F1 gap (A/B/C/D)           :",
          [round(report[f"ukt_gap_{s}"], 4) for s in "ABCD"])
    print()
    for s in "ABCD":
        print(f"--- per-group macro-F1, set {s} ---")
        print(report["results"][s]["per_group"].round(4).to_string(index=False))
