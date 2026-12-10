"""Central configuration for the MindCare ML pipeline (Tahap 1: environment setup).

Note: feature/column lists are NOT decided here. Column selection, feature
engineering, and the final feature schema are decided in Tahap 2.
"""

RANDOM_STATE = 42

RAW_DATA_PATH = "ml/data/raw/indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv"

TARGET_COL = "kategori_keparahan_depresi_kecemasan"

ID_COLUMN = "responden_id"

# Ordinal target, 4 classes. Order is meaningful (0 = least severe, 3 = most severe)
# and must be kept exactly as-is.
LABEL_MAP = {"Minimal": 0, "Ringan": 1, "Sedang": 2, "Berat / Kritis": 3}

TEST_SIZE = 0.2

N_FOLDS = 5
