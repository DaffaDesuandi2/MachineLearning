import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent

MODEL_ARTIFACTS_DIR = Path(
    os.getenv("MODEL_ARTIFACTS_DIR", str(REPO_ROOT / "ml" / "model_artifacts"))
)
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(MODEL_ARTIFACTS_DIR / "mindcare_xgboost_pipeline.joblib"))
)
METADATA_PATH = Path(
    os.getenv("METADATA_PATH", str(MODEL_ARTIFACTS_DIR / "metadata.json"))
)

USE_MOCK_MODEL = os.getenv("USE_MOCK_MODEL", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
MODEL_VERSION_FALLBACK = os.getenv("MODEL_VERSION", "1.0.0-mock")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    ).split(",")
    if origin.strip()
]

DEFAULT_LABELS = ["Minimal", "Ringan", "Sedang", "Berat / Kritis"]

# Skema 15 fitur aktif yang selaras dengan ml/src/features.py
DEFAULT_FEATURE_SPECS = [
    {
        "name": "jenjang_dan_rumpun_studi",
        "type": "categorical",
        "display": "Jenjang & Rumpun Studi",
        "values": [
            "Ekonomi & Bisnis",
            "Hukum",
            "Ilmu Komputer & IT",
            "Ilmu Sosial & Politik",
            "Kedokteran & Kesehatan",
            "MIPA & Sains Murni",
            "Pendidikan & Keguruan",
            "Sastra & Seni Desain",
            "Teknik & Rekayasa",
        ],
    },
    {
        "name": "semester_studi",
        "type": "numeric",
        "display": "Semester Studi",
        "min": 1,
        "max": 13,
    },
    {
        "name": "golongan_ukt",
        "type": "categorical",
        "display": "Golongan UKT",
        "values": [
            "Penerima Beasiswa KIP-Kuliah / Penuh",
            "UKT Golongan 1-2 (Rp 500rb - 1jt)",
            "UKT Golongan 3-4 (Rp 2jt - 4jt)",
            "UKT Golongan 5-6 (Rp 5jt - 8jt)",
            "UKT Golongan 7-8 (> Rp 9jt)",
        ],
    },
    {
        "name": "indeks_prestasi_kumulatif_ipk",
        "type": "numeric",
        "display": "Indeks Prestasi Kumulatif (IPK)",
        "min": 1.8,
        "max": 4.0,
    },
    {
        "name": "beban_sks_semester_ini",
        "type": "numeric",
        "display": "Beban SKS Semester Ini",
        "min": 6,
        "max": 24,
    },
    {
        "name": "durasi_layar_harian_jam",
        "type": "numeric",
        "display": "Durasi Layar Harian (Jam)",
        "min": 3.0,
        "max": 16.0,
    },
    {
        "name": "durasi_tidur_harian_jam",
        "type": "numeric",
        "display": "Durasi Tidur Harian (Jam)",
        "min": 2.5,
        "max": 9.5,
    },
    {
        "name": "kondisi_tempat_tinggal",
        "type": "categorical",
        "display": "Kondisi Tempat Tinggal",
        "values": [
            "Asrama Mahasiswa",
            "Kontrakan Bersama Teman",
            "Kost Sendiri",
            "Rumah Saudara/Kerabat",
            "Tinggal Bersama Orang Tua",
        ],
    },
    {
        "name": "pengeluaran_bulanan_total_idr",
        "type": "numeric",
        "display": "Pengeluaran Bulanan Total (IDR)",
        "min": 800000.0,
        "max": 7500000.0,
    },
    {
        "name": "aktivitas_pekerjaan_sampingan",
        "type": "categorical",
        "display": "Aktivitas Pekerjaan Sampingan",
        "values": [
            "Freelance / Desain / Coding",
            "Kerja Part-Time F&B / Ritel",
            "Ojek Online / Kurir Logistik",
            "Tidak Bekerja / Fokus Kuliah",
            "Usaha Online / Jualan Medsos",
        ],
    },
    {
        "name": "skor_tekanan_finansial",
        "type": "numeric",
        "display": "Skor Tekanan Finansial",
        "min": 1,
        "max": 5,
    },
    {
        "name": "skor_kecemasan_akademik",
        "type": "numeric",
        "display": "Skor Kecemasan Akademik",
        "min": 1,
        "max": 5,
    },
    {
        "name": "skor_tekanan_masa_depan_karir",
        "type": "numeric",
        "display": "Skor Tekanan Masa Depan & Karier",
        "min": 1,
        "max": 5,
    },
    {
        "name": "skor_kesepian_dan_isolasi_sosial",
        "type": "numeric",
        "display": "Skor Kesepian & Isolasi Sosial",
        "min": 1,
        "max": 5,
    },
    {
        "name": "frekuensi_keluhan_somatik_mingguan",
        "type": "numeric",
        "display": "Frekuensi Keluhan Somatik Mingguan",
        "min": 0,
        "max": 7,
    },
]