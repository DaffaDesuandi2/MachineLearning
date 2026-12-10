"""Reusable EDA helpers for the MindCare project (Tahap 0 + Tahap 1).

Rules honoured here:
- RANDOM_STATE and paths always come from ``ml/src/config.py`` (never hard-coded).
- Nothing here cleans or modifies the raw CSV. These are read-only diagnostics.
- No train/test split happens at this stage. The cross-validated scores produced by
  ``single_feature_cv_macro_f1`` are *leakage diagnostics*, not model selection: they
  must never be used to pick a model or tune a hyperparameter.

MindCare is a screening tool, not a diagnosis tool. Keep wording consistent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------------------
# Project root + config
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

# Make ``import config`` work regardless of whether the notebook lives in ml/notebooks/.
_SRC = str(PROJECT_ROOT / "ml" / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import config  # noqa: E402  (ml/src/config.py)  pylint: disable=wrong-import-position

FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"

# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def load_raw(parse_timestamp: bool = False) -> pd.DataFrame:
    """Load the untouched raw CSV. Never writes back to ml/data/raw/."""
    df = pd.read_csv(PROJECT_ROOT / config.RAW_DATA_PATH)
    if parse_timestamp:
        df[config.TARGET_COL] = df[config.TARGET_COL].astype("string")
        df["timestamp_survei"] = pd.to_datetime(df["timestamp_survei"], errors="coerce")
    return df


def target_order() -> list[str]:
    """Class labels ordered from least to most severe, exactly as in config.LABEL_MAP."""
    return [k for k, _ in sorted(config.LABEL_MAP.items(), key=lambda kv: kv[1])]


def ordinal_target(df: pd.DataFrame) -> pd.Series:
    """Target mapped to its ordinal integer code (0 = Minimal ... 3 = Berat / Kritis)."""
    unknown = set(df[config.TARGET_COL].unique()) - set(config.LABEL_MAP)
    if unknown:
        raise ValueError(f"Unexpected target labels not in LABEL_MAP: {sorted(unknown)}")
    return df[config.TARGET_COL].map(config.LABEL_MAP).astype("int64")


def categorical_columns(df: pd.DataFrame) -> list[str]:
    """Nominal/ordinal-as-string columns, excluding target, id, timestamps and free text."""
    return [
        c
        for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and c
        not in (
            config.TARGET_COL,
            "responden_id",
            "timestamp_survei",
            "teks_refleksi_kondisi_mental",
            "penalaran_psikologis_cot",
        )
    ]


def text_columns() -> list[str]:
    return ["teks_refleksi_kondisi_mental", "penalaran_psikologis_cot"]


# --------------------------------------------------------------------------------------
# Profiling
# --------------------------------------------------------------------------------------


def profile_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column dtype / cardinality / missingness / example values."""
    rows = []
    for col in df.columns:
        s = df[col]
        ex = s.dropna().unique()[:3]
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "n_unique": int(s.nunique(dropna=True)),
                "n_missing": int(s.isna().sum()),
                "example_values": ", ".join(str(v)[:38] for v in ex),
            }
        )
    return pd.DataFrame(rows)


def memory_usage_report(df: pd.DataFrame) -> pd.DataFrame:
    """Deep memory usage per column in MB, sorted descending."""
    deep = df.memory_usage(deep=True)
    rep = (
        pd.DataFrame({"column": deep.index, "mb": deep.to_numpy() / 1024**2})
        .sort_values("mb", ascending=False)
        .reset_index(drop=True)
    )
    return rep


# --------------------------------------------------------------------------------------
# Association measures
# --------------------------------------------------------------------------------------


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-uncorrected Cramer's V between two categorical series."""
    ct = pd.crosstab(a, b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return float("nan")
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.to_numpy().sum()
    return float(np.sqrt((chi2 / n) / (min(ct.shape) - 1)))


def mutual_info_numeric(df: pd.DataFrame, cols: list[str], y: pd.Series) -> pd.Series:
    """Mutual information between each numeric column and the target."""
    mi = mutual_info_classif(df[cols], y, random_state=config.RANDOM_STATE)
    return pd.Series(mi, index=cols).sort_values(ascending=False)


def _cv_stratified():
    return StratifiedKFold(
        n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )


def single_feature_cv_macro_f1(
    df: pd.DataFrame, cols: list[str], y: pd.Series, categorical: bool = False
) -> pd.Series:
    """5-fold stratified macro-F1 of a depth-3 decision tree on ONE feature at a time.

    This is a leakage *diagnostic* (how far can a single column alone separate the
    classes?), not a model-selection step. Do not tune anything from these numbers.
    """
    scores = {}
    cv = _cv_stratified()
    for col in cols:
        if categorical:
            model = Pipeline(
                [
                    ("oh", OneHotEncoder(handle_unknown="ignore")),
                    ("tree", DecisionTreeClassifier(max_depth=3, random_state=config.RANDOM_STATE)),
                ]
            )
            X = df[[col]]
        else:
            model = DecisionTreeClassifier(max_depth=3, random_state=config.RANDOM_STATE)
            X = df[[col]].to_numpy()
        scores[col] = cross_val_score(model, X, y, cv=cv, scoring="f1_macro").mean()
    return pd.Series(scores).sort_values(ascending=False)


def majority_class_macro_f1(y: pd.Series) -> float:
    """Macro-F1 of the trivial 'always predict the majority class' baseline."""
    counts = y.value_counts()
    p = counts.max() / len(y)
    f1_majority = 2 * p / (p + 1)  # precision 1, recall p, for the majority class only
    return float(f1_majority / len(counts))


# --------------------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------------------


def set_plot_style(dpi: int = 150) -> None:
    """Consistent, deterministic plot style for every figure saved to docs/figures/.

    The backend is deliberately NOT forced here: inside a notebook the inline
    backend renders figures in the notebook, while ``fig.savefig`` still writes
    the PNG to docs/figures/. A headless backend is only installed when no
    GUI/inline backend is available at all.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    backend = matplotlib.get_backend().lower()
    if backend in ("", "agg") and "ipykernel" not in sys.modules:
        matplotlib.use("Agg")

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": False,
        }
    )


def save_fig(fig, name: str, dpi: int = 150) -> Path:
    """Save a figure as PNG into docs/figures/ and return the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / name
    fig.savefig(out, dpi=dpi)
    return out


# Severity palette, ordered least -> most severe (matches config.LABEL_MAP order).
SEVERITY_COLORS = ["#2a9d8f", "#8ab17d", "#e9c46a", "#e76f51"]
