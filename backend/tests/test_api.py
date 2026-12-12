import json

import joblib
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.model_service import ModelService

SAMPLE_LOW_RISK = {
    "jenjang_dan_rumpun_studi": "Ilmu Komputer & IT",
    "semester_studi": 5,
    "golongan_ukt": "UKT Golongan 3-4 (Rp 2jt - 4jt)",
    "indeks_prestasi_kumulatif_ipk": 3.65,
    "beban_sks_semester_ini": 18,
    "durasi_layar_harian_jam": 4.5,
    "durasi_tidur_harian_jam": 8.0,
    "kondisi_tempat_tinggal": "Kost Sendiri",
    "pengeluaran_bulanan_total_idr": 1800000,
    "aktivitas_pekerjaan_sampingan": "Tidak Bekerja / Fokus Kuliah",
    "skor_tekanan_finansial": 1,
    "skor_kecemasan_akademik": 1,
    "skor_tekanan_masa_depan_karir": 1,
    "skor_kesepian_dan_isolasi_sosial": 1,
    "frekuensi_keluhan_somatik_mingguan": 0,
}

SAMPLE_HIGH_RISK = {
    **SAMPLE_LOW_RISK,
    "indeks_prestasi_kumulatif_ipk": 2.1,
    "durasi_layar_harian_jam": 14.0,
    "durasi_tidur_harian_jam": 3.0,
    "skor_tekanan_finansial": 5,
    "skor_kecemasan_akademik": 5,
    "skor_tekanan_masa_depan_karir": 5,
    "skor_kesepian_dan_isolasi_sosial": 5,
    "frekuensi_keluhan_somatik_mingguan": 7,
}


class _DummyPreprocessor:
    def transform(self, df):
        # Menghasilkan 3 fitur hasil transformasi (1 numerik + 2 one-hot untuk jenjang_dan_rumpun_studi)
        kecemasan = float(df["skor_kecemasan_akademik"].iloc[0])
        is_it = (
            1.0
            if df["jenjang_dan_rumpun_studi"].iloc[0] == "Ilmu Komputer & IT"
            else 0.0
        )
        is_other = 1.0 - is_it
        return np.array([[kecemasan, is_it, is_other]], dtype=float)

    def get_feature_names_out(self):
        return np.array(
            [
                "numeric__skor_kecemasan_akademik",
                "categorical__jenjang_dan_rumpun_studi_Ilmu Komputer & IT",
                "categorical__jenjang_dan_rumpun_studi_Lainnya",
            ]
        )


class _DummyBooster:
    def predict(self, dmatrix, pred_contribs=False):
        assert pred_contribs is True
        # Shape multi-class: (n_samples=1, n_classes=4, n_features_out + 1 bias = 4)
        # Kelas 2 (Sedang): skor_kecemasan_akademik (+0.45), jenjang_dan_rumpun_studi (-0.10 + -0.05 = -0.15)
        # Kelas 3 (Berat / Kritis): skor_kecemasan_akademik (+0.62), jenjang_dan_rumpun_studi (+0.08 + 0.02 = +0.10)
        contribs = np.zeros((1, 4, 4), dtype=float)
        contribs[0, 2, :] = [0.45, -0.10, -0.05, 0.10]
        contribs[0, 3, :] = [0.62, 0.08, 0.02, 0.05]
        return contribs


class _DummyClassifier:
    def get_booster(self):
        return _DummyBooster()


class _DummyPipeline:
    def __init__(self, proba_row):
        self._proba_row = np.asarray(proba_row, dtype=float)
        self.named_steps = {
            "prep": _DummyPreprocessor(),
            "clf": _DummyClassifier(),
        }

    def predict_proba(self, df):
        return np.array([self._proba_row], dtype=float)


class _BrokenBooster:
    def predict(self, dmatrix, pred_contribs=False):
        raise RuntimeError("Simulasi gagal ekstrak kontribusi")


class _BrokenClf:
    def get_booster(self):
        return _BrokenBooster()


def test_health_schema_and_model_info():
    with TestClient(app) as client:
        res_health = client.get("/api/v1/health")
        assert res_health.status_code == 200
        health_body = res_health.json()
        assert health_body["model_loaded"] is True
        assert health_body["status"] == "ok"

        res_schema = client.get("/api/v1/form-schema")
        assert res_schema.status_code == 200
        schema_body = res_schema.json()
        assert len(schema_body["features"]) == 15

        res_info = client.get("/api/v1/model-info")
        assert res_info.status_code == 200
        info_body = res_info.json()
        assert len(info_body["labels"]) == 4


def test_screening_low_and_high_risk():
    with TestClient(app) as client:
        res_low = client.post("/api/v1/screening", json=SAMPLE_LOW_RISK)
        assert res_low.status_code == 200
        low_body = res_low.json()
        assert abs(sum(low_body["probabilities"].values()) - 1.0) < 1e-2
        assert low_body["help_cta"]["show_prominent"] is False
        assert len(low_body["top_factors"]) <= 3
        assert len(low_body["recommendations"]) >= 1
        assert "bukan alat diagnosis" in low_body["disclaimer"].lower()

        res_high = client.post("/api/v1/screening", json=SAMPLE_HIGH_RISK)
        assert res_high.status_code == 200
        high_body = res_high.json()
        assert high_body["risk_level"] == "Berat / Kritis"
        assert high_body["help_cta"]["show_prominent"] is True
        assert high_body["help_cta"]["emergency_note"] is not None


def test_boundary_values_accepted():
    with TestClient(app) as client:
        min_boundary = {
            **SAMPLE_LOW_RISK,
            "semester_studi": 1,
            "indeks_prestasi_kumulatif_ipk": 1.8,
            "beban_sks_semester_ini": 6,
            "durasi_layar_harian_jam": 3.0,
            "durasi_tidur_harian_jam": 2.5,
            "pengeluaran_bulanan_total_idr": 800000,
            "skor_tekanan_finansial": 1,
            "skor_kecemasan_akademik": 1,
            "skor_tekanan_masa_depan_karir": 1,
            "skor_kesepian_dan_isolasi_sosial": 1,
            "frekuensi_keluhan_somatik_mingguan": 0,
        }
        res_min = client.post("/api/v1/screening", json=min_boundary)
        assert res_min.status_code == 200

        max_boundary = {
            **SAMPLE_LOW_RISK,
            "semester_studi": 13,
            "indeks_prestasi_kumulatif_ipk": 4.0,
            "beban_sks_semester_ini": 24,
            "durasi_layar_harian_jam": 16.0,
            "durasi_tidur_harian_jam": 9.5,
            "pengeluaran_bulanan_total_idr": 7500000,
            "skor_tekanan_finansial": 5,
            "skor_kecemasan_akademik": 5,
            "skor_tekanan_masa_depan_karir": 5,
            "skor_kesepian_dan_isolasi_sosial": 5,
            "frekuensi_keluhan_somatik_mingguan": 7,
        }
        res_max = client.post("/api/v1/screening", json=max_boundary)
        assert res_max.status_code == 200


def test_validation_rejects_out_of_range_and_extra_field():
    with TestClient(app) as client:
        bad_ipk = {**SAMPLE_LOW_RISK, "indeks_prestasi_kumulatif_ipk": 5.0}
        res_ipk = client.post("/api/v1/screening", json=bad_ipk)
        assert res_ipk.status_code == 422
        assert res_ipk.json()["error"] == "validation_error"

        bad_score = {**SAMPLE_LOW_RISK, "skor_kecemasan_akademik": 0}
        res_score = client.post("/api/v1/screening", json=bad_score)
        assert res_score.status_code == 422
        assert res_score.json()["error"] == "validation_error"

        extra_field = {**SAMPLE_LOW_RISK, "kolom_tidak_dikenal": "abc"}
        res_extra = client.post("/api/v1/screening", json=extra_field)
        assert res_extra.status_code == 422
        assert res_extra.json()["error"] == "validation_error"


def test_returns_503_when_model_unavailable():
    with TestClient(app) as client:
        original_service = app.state.model_service
        try:
            app.state.model_service = None
            res = client.post("/api/v1/screening", json=SAMPLE_LOW_RISK)
            assert res.status_code == 503
            assert res.json() == {"error": "model_unavailable"}
        finally:
            app.state.model_service = original_service


def test_validation_rejects_invalid_category():
    with TestClient(app) as client:
        bad_category = {
            **SAMPLE_LOW_RISK,
            "golongan_ukt": "UKT Golongan 99 (tidak ada)",
        }
        res = client.post("/api/v1/screening", json=bad_category)
        assert res.status_code == 422
        assert res.json()["error"] == "validation_error"


def test_form_schema_and_model_info_structure():
    with TestClient(app) as client:
        res_schema = client.get("/api/v1/form-schema")
        assert res_schema.status_code == 200
        features = res_schema.json()["features"]
        assert len(features) == 15

        names = [item["name"] for item in features]
        assert len(set(names)) == 15
        for item in features:
            assert item["name"]
            assert item["type"] in {"numeric", "categorical"}
            assert item["display"]

        res_info = client.get("/api/v1/model-info")
        assert res_info.status_code == 200
        info = res_info.json()
        assert info["version"]
        assert info["labels"] == ["Minimal", "Ringan", "Sedang", "Berat / Kritis"]
        assert len(info["limitations"]) >= 1


def test_non_mock_model_service_and_screening_endpoint(tmp_path):
    model_file = tmp_path / "mindcare_xgboost_pipeline.joblib"
    metadata_file = tmp_path / "metadata.json"

    # Probabilitas tertinggi ada di kelas indeks 2 ("Sedang" = 0.45),
    # tetapi kelas indeks 3 ("Berat / Kritis" = 0.38) melewati high_risk_threshold = 0.35
    dummy_pipe = _DummyPipeline([0.05, 0.12, 0.45, 0.38])
    joblib.dump(dummy_pipe, model_file)

    metadata_payload = {
        "version": "1.0.0-test",
        "label_names": ["Minimal", "Ringan", "Sedang", "Berat / Kritis"],
        "decision": {"high_risk_threshold": 0.35},
        "metrics_test": {"xgboost": {"macro_f1": 0.91}},
        "top10_features": [{"feature": "skor_kecemasan_akademik", "importance": 0.32}],
    }
    metadata_file.write_text(json.dumps(metadata_payload), encoding="utf-8")

    svc = ModelService(
        use_mock=False,
        model_path=model_file,
        metadata_path=metadata_file,
    )
    assert svc.model_loaded is True
    assert svc.version == "1.0.0-test"

    with TestClient(app) as client:
        original_service = app.state.model_service
        try:
            app.state.model_service = svc

            res_info = client.get("/api/v1/model-info")
            assert res_info.status_code == 200
            assert res_info.json()["version"] == "1.0.0-test"
            assert res_info.json()["metrics_test"]["xgboost"]["macro_f1"] == 0.91

            res_screen = client.post("/api/v1/screening", json=SAMPLE_LOW_RISK)
            assert res_screen.status_code == 200
            body = res_screen.json()

            # Terangkat ke "Berat / Kritis" (index 3) karena 0.38 >= 0.35
            assert body["risk_level"] == "Berat / Kritis"
            assert body["risk_index"] == 3
            assert body["help_cta"]["show_prominent"] is True
            assert body["model_version"] == "1.0.0-test"

            # Pastikan agregasi one-hot jenjang_dan_rumpun_studi berjalan (0.08 + 0.02 = 0.10)
            factors_by_name = {f["feature"]: f for f in body["top_factors"]}
            assert "skor_kecemasan_akademik" in factors_by_name
            assert factors_by_name["skor_kecemasan_akademik"]["impact"] == 0.62
            assert factors_by_name["skor_kecemasan_akademik"]["direction"] == "meningkatkan"
            assert "jenjang_dan_rumpun_studi" in factors_by_name
            assert factors_by_name["jenjang_dan_rumpun_studi"]["impact"] == 0.1
        finally:
            app.state.model_service = original_service


def test_non_mock_top_factors_graceful_fallback(tmp_path):
    model_file = tmp_path / "broken_contribs.joblib"
    pipe = _DummyPipeline([0.70, 0.20, 0.07, 0.03])
    pipe.named_steps["clf"] = _BrokenClf()
    joblib.dump(pipe, model_file)

    svc = ModelService(
        use_mock=False,
        model_path=model_file,
        metadata_path=tmp_path / "missing_metadata.json",
    )

    _, probabilities, risk_level, risk_index, factors = svc.predict_screening(
        SAMPLE_LOW_RISK
    )
    assert risk_level == "Minimal"
    assert risk_index == 0
    assert probabilities["Minimal"] == 0.7
    assert factors == []