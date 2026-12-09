from fastapi.testclient import TestClient

from app.main import app

SAMPLE_LOW_RISK = {
    "jenjang_dan_rumpun_studi": "Ilmu Komputer & IT",
    "status_perguruan_tinggi": "PTN BLU / Satker",
    "provinsi_domisili_kampus": "Lampung",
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
        assert len(schema_body["features"]) == 17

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
            "indeks_prestasi_kumulatif_ipk": 0.0,
            "beban_sks_semester_ini": 0,
            "durasi_layar_harian_jam": 0.0,
            "durasi_tidur_harian_jam": 0.0,
            "pengeluaran_bulanan_total_idr": 0,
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
            "semester_studi": 14,
            "indeks_prestasi_kumulatif_ipk": 4.0,
            "beban_sks_semester_ini": 26,
            "durasi_layar_harian_jam": 24.0,
            "durasi_tidur_harian_jam": 24.0,
            "pengeluaran_bulanan_total_idr": 50000000,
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
            "provinsi_domisili_kampus": "Negeri Antah Berantah",
        }
        res = client.post("/api/v1/screening", json=bad_category)
        assert res.status_code == 422
        assert res.json()["error"] == "validation_error"