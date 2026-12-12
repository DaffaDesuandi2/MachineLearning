import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from .config import (
    DEFAULT_FEATURE_SPECS,
    DEFAULT_LABELS,
    METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION_FALLBACK,
    USE_MOCK_MODEL,
)

logger = logging.getLogger("mindcare.model_service")


class ModelService:
    def __init__(
        self,
        use_mock: bool = USE_MOCK_MODEL,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.use_mock = use_mock
        self.model_path = model_path
        self.metadata_path = metadata_path

        self.pipe: Any = None
        self.meta: Dict[str, Any] = {}
        self.feature_specs: List[Dict[str, Any]] = []
        self.features: List[str] = []
        self.display: Dict[str, str] = {}
        self.labels: List[str] = list(DEFAULT_LABELS)
        self.version: str = MODEL_VERSION_FALLBACK
        self.high_risk_threshold: Optional[float] = None
        self.metrics_test: Dict[str, Any] = {}
        self.top10_features: List[Dict[str, Any]] = []
        self.limitations: List[str] = [
            "Model berfungsi sebagai alat skrining awal dan bukan diagnosis klinis.",
            "Performa dan pola fitur bergantung pada karakteristik dataset survei/pengayaan yang digunakan saat pelatihan.",
            "Faktor yang ditampilkan menunjukkan keterkaitan/asosiasi dalam model, bukan hubungan sebab-akibat langsung.",
        ]
        self.model_loaded: bool = False

        self._load()

    def _load_metadata_if_exists(self) -> Optional[Dict[str, Any]]:
        if self.metadata_path.exists():
            return json.loads(self.metadata_path.read_text(encoding="utf-8"))
        return None

    def _load(self) -> None:
        meta_from_file = self._load_metadata_if_exists()

        if meta_from_file:
            self.meta = meta_from_file
            self.version = str(meta_from_file.get("version", self.version))
            self.labels = list(meta_from_file.get("label_names") or DEFAULT_LABELS)
            self.feature_specs = list(meta_from_file.get("features") or DEFAULT_FEATURE_SPECS)
            columns_from_meta = meta_from_file.get("columns")
            self.features = (
                list(columns_from_meta)
                if columns_from_meta
                else [item["name"] for item in self.feature_specs]
            )
            self.display = {
                item["name"]: item.get("display", item["name"])
                for item in self.feature_specs
            }
            self.high_risk_threshold = meta_from_file.get("decision", {}).get(
                "high_risk_threshold"
            )
            self.metrics_test = dict(meta_from_file.get("metrics_test") or {})
            self.top10_features = list(meta_from_file.get("top10_features") or [])
            if meta_from_file.get("limitations"):
                self.limitations = list(meta_from_file["limitations"])
        else:
            self.feature_specs = list(DEFAULT_FEATURE_SPECS)
            self.features = [item["name"] for item in self.feature_specs]
            self.display = {item["name"]: item["display"] for item in self.feature_specs}
            self.labels = list(DEFAULT_LABELS)
            self.version = MODEL_VERSION_FALLBACK if self.use_mock else "1.0.0"

        if self.use_mock:
            self.pipe = None
            self.model_loaded = True
            return

        if not self.model_path.exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {self.model_path}")

        self.pipe = joblib.load(self.model_path)
        self.model_loaded = self.pipe is not None

    def to_dataframe(self, payload: Dict[str, Any]) -> pd.DataFrame:
        missing = [col for col in self.features if col not in payload]
        if missing:
            raise ValueError(f"Kolom wajib tidak ada di payload: {missing}")
        row = {col: payload[col] for col in self.features}
        return pd.DataFrame([row], columns=self.features)

    def _select_class_index(self, proba: np.ndarray) -> int:
        idx = int(np.argmax(proba))
        last_idx = len(self.labels) - 1
        if (
            self.high_risk_threshold is not None
            and last_idx >= 0
            and float(proba[last_idx]) >= float(self.high_risk_threshold)
        ):
            idx = last_idx
        return idx

    def _mock_predict(self, row: Dict[str, Any]) -> Tuple[np.ndarray, int, List[Dict[str, Any]]]:
        kecemasan = float(row.get("skor_kecemasan_akademik", 3))
        finansial = float(row.get("skor_tekanan_finansial", 3))
        karier = float(row.get("skor_tekanan_masa_depan_karir", 3))
        kesepian = float(row.get("skor_kesepian_dan_isolasi_sosial", 3))
        somatik = float(row.get("frekuensi_keluhan_somatik_mingguan", 2))
        tidur = float(row.get("durasi_tidur_harian_jam", 7.0))
        layar = float(row.get("durasi_layar_harian_jam", 6.0))
        ipk = float(row.get("indeks_prestasi_kumulatif_ipk", 3.2))

        sleep_deficit = max(0.0, 7.5 - tidur) / 7.5
        screen_excess = max(0.0, layar - 6.0) / 10.0
        ipk_pressure = max(0.0, 3.0 - ipk) / 3.0

        burden_score = (
            0.22 * ((kecemasan - 1.0) / 4.0)
            + 0.14 * ((finansial - 1.0) / 4.0)
            + 0.14 * ((karier - 1.0) / 4.0)
            + 0.14 * ((kesepian - 1.0) / 4.0)
            + 0.14 * (somatik / 7.0)
            + 0.12 * sleep_deficit
            + 0.05 * screen_excess
            + 0.05 * ipk_pressure
        )
        burden_score = float(np.clip(burden_score, 0.0, 1.0))

        # Distribusi probabilitas 4 kelas (Minimal, Ringan, Sedang, Berat / Kritis)
        raw_weights = np.array(
            [
                max(0.03, (1.0 - burden_score) ** 2.2),
                max(0.05, 1.0 - abs(burden_score - 0.35) * 2.4),
                max(0.05, 1.0 - abs(burden_score - 0.62) * 2.4),
                max(0.02, (burden_score ** 2.3) * 1.35),
            ],
            dtype=float,
        )
        proba = raw_weights / np.sum(raw_weights)
        idx = self._select_class_index(proba)

        candidates: List[Tuple[str, float]] = [
            ("skor_kecemasan_akademik", (kecemasan - 3.0) * 0.16),
            ("durasi_tidur_harian_jam", (7.0 - tidur) * 0.09),
            ("frekuensi_keluhan_somatik_mingguan", (somatik - 2.0) * 0.08),
            ("skor_tekanan_finansial", (finansial - 3.0) * 0.08),
            ("skor_tekanan_masa_depan_karir", (karier - 3.0) * 0.08),
            ("skor_kesepian_dan_isolasi_sosial", (kesepian - 3.0) * 0.08),
            ("durasi_layar_harian_jam", (layar - 6.0) * 0.04),
            ("indeks_prestasi_kumulatif_ipk", (3.2 - ipk) * 0.12),
        ]
        ranked = sorted(candidates, key=lambda item: abs(item[1]), reverse=True)[:3]

        factors: List[Dict[str, Any]] = []
        for feat_name, delta in ranked:
            if abs(delta) < 1e-4:
                continue
            factors.append(
                {
                    "feature": feat_name,
                    "label": self.display.get(feat_name, feat_name),
                    "direction": "meningkatkan" if delta > 0 else "menurunkan",
                    "impact": round(float(abs(delta)), 3),
                }
            )

        return proba, idx, factors

    def _aggregate_base_feature(self, raw_feature_name: str) -> str:
        name = raw_feature_name
        for prefix in (
            "numeric__",
            "categorical__",
            "num__",
            "cat__",
            "ord__",
            "remainder__",
        ):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break

        for base_col in sorted(self.features, key=len, reverse=True):
            if name == base_col or name.startswith(f"{base_col}_"):
                return base_col
        return name

    def compute_top_factors(
        self, df_row: pd.DataFrame, class_idx: int, k: int = 3
    ) -> List[Dict[str, Any]]:
        if self.pipe is None:
            return []

        import xgboost as xgb

        prep = self.pipe.named_steps["prep"]
        clf = self.pipe.named_steps["clf"]

        transformed = prep.transform(df_row)
        booster = clf.get_booster()
        contribs = booster.predict(xgb.DMatrix(transformed), pred_contribs=True)

        # Untuk multi-class: shape (n_samples, n_classes, n_features + 1); buang kolom bias terakhir
        class_contribs = contribs[0, class_idx, :-1]
        feature_out_names = list(prep.get_feature_names_out())

        aggregated: Dict[str, float] = {}
        for out_name, val in zip(feature_out_names, class_contribs):
            base_feat = self._aggregate_base_feature(str(out_name))
            aggregated[base_feat] = aggregated.get(base_feat, 0.0) + float(val)

        ranked = sorted(aggregated.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
        return [
            {
                "feature": feat,
                "label": self.display.get(feat, feat),
                "direction": "meningkatkan" if val > 0 else "menurunkan",
                "impact": round(float(abs(val)), 3),
            }
            for feat, val in ranked
        ]

    def predict_screening(
        self, payload: Dict[str, Any]
    ) -> Tuple[pd.DataFrame, Dict[str, float], str, int, List[Dict[str, Any]]]:
        df_row = self.to_dataframe(payload)

        if self.use_mock or self.pipe is None:
            proba, idx, factors = self._mock_predict(payload)
        else:
            proba = np.asarray(self.pipe.predict_proba(df_row)[0], dtype=float)
            idx = self._select_class_index(proba)
            try:
                factors = self.compute_top_factors(df_row, idx, k=3)
            except Exception as exc:
                logger.warning(
                    "Gagal menghitung top_factors: %s", exc.__class__.__name__
                )
                factors = []

        probabilities = {
            label: round(float(prob), 4)
            for label, prob in zip(self.labels, proba)
        }
        risk_level = self.labels[idx]
        return df_row, probabilities, risk_level, idx, factors