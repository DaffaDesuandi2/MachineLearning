"""Province subgroup noise check on TRAIN out-of-fold predictions.

The test audit reported a 0.132 macro-F1 gap between provinces, but each province
only has ~40-70 test rows. This script asks whether such a gap is real or noise,
using the saved OOF probabilities on the TRAIN set (never the test set).

It computes, per province: macro-F1, recall for the severe class ("Berat /
Kritis"), n, bootstrap 95% CIs, and a permutation-test p-value for the
best-vs-worst province gap.

Output: ml/data/processed/evaluation/subgroup_province_check.csv
MindCare is a screening tool, not a diagnosis tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

_THIS = Path(__file__).resolve()
PROJECT_ROOT = _THIS.parents[2]
_SRC = str(PROJECT_ROOT / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import config  # noqa: E402
import validation  # noqa: E402

DATA_PATH = PROJECT_ROOT / config.RAW_DATA_PATH
SPLIT_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "split_manifest.json"
CV_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "cv_manifest.json"
EVAL_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "evaluation"
OOF_PATH = EVAL_DIR / "oof_proba_xgb.npy"
OUT_PATH = EVAL_DIR / "subgroup_province_check.csv"

PROV_COL = "provinsi_domisili_kampus"
HI = max(config.LABEL_MAP.values())  # most severe class ("Berat / Kritis")
N_BOOT = 1000
N_PERM = 1000
LOW_RECALL = 0.85  # team target for the severe class


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", zero_division=0)


def recall_high(y, pred):
    return recall_score(y == HI, pred == HI, zero_division=0)


def main() -> None:
    # TRAIN rows only; y/province share the same (train_ids) order as the OOF array.
    X, y, train_ids, split = validation.load_training_data(DATA_PATH, SPLIT_PATH)
    validation.load_cv_folds(CV_PATH, train_ids, y, split)  # validates same fold order
    y = np.asarray(y)

    # Map province via responden_id, reindexed to the exact train order.
    raw = pd.read_csv(DATA_PATH, usecols=[config.ID_COLUMN, PROV_COL])
    prov = raw.set_index(config.ID_COLUMN).loc[train_ids, PROV_COL].to_numpy()

    oof = np.load(OOF_PATH)
    assert oof.shape == (len(y), len(config.LABEL_MAP)), oof.shape
    pred = oof.argmax(1)

    rng = np.random.default_rng(config.RANDOM_STATE)
    provinces = sorted(pd.unique(prov))
    idx_by_prov = {p: np.where(prov == p)[0] for p in provinces}

    # Bootstrap 95% CI per province.
    rows = []
    for p in provinces:
        idx = idx_by_prov[p]
        f1 = macro_f1(y[idx], pred[idx])
        rh = recall_high(y[idx], pred[idx])
        b_f1, b_rh = [], []
        for _ in range(N_BOOT):
            s = rng.choice(idx, size=len(idx), replace=True)
            b_f1.append(macro_f1(y[s], pred[s]))
            b_rh.append(recall_high(y[s], pred[s]))
        f1_lo, f1_hi = np.percentile(b_f1, [2.5, 97.5])
        rh_lo, rh_hi = np.percentile(b_rh, [2.5, 97.5])
        rows.append(
            {
                "province": p, "n": len(idx),
                "macro_f1": f1, "macro_f1_ci_low": f1_lo, "macro_f1_ci_high": f1_hi,
                "recall_high": rh, "recall_ci_low": rh_lo, "recall_ci_high": rh_hi,
            }
        )
    table = pd.DataFrame(rows).sort_values("macro_f1").reset_index(drop=True)

    # Real best-vs-worst gap.
    real_gap = table["macro_f1"].max() - table["macro_f1"].min()

    # Permutation test: shuffle province labels, recompute gap each time.
    def gap_for(labels):
        f1s = [macro_f1(y[labels == p], pred[labels == p]) for p in provinces]
        return max(f1s) - min(f1s)

    count = sum(gap_for(rng.permutation(prov)) >= real_gap for _ in range(N_PERM))
    p_value = (count + 1) / (N_PERM + 1)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)

    print(f"[province] train OOF best-vs-worst macro-F1 gap : {real_gap:.4f}")
    print(f"[province] permutation p-value                 : {p_value:.4f} ({count}/{N_PERM})")
    low = table[table["recall_high"] < LOW_RECALL]
    if len(low):
        print(f"[province] recall(severe) < {LOW_RECALL}:")
        for _, r in low.sort_values("recall_high").iterrows():
            print(f"  {r['province']}: recall={r['recall_high']:.3f} "
                  f"(CI {r['recall_ci_low']:.3f}-{r['recall_ci_high']:.3f}), n={r['n']}")
    else:
        print(f"[province] no province below recall {LOW_RECALL}.")
    print(f"[province] saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
