"""Final feature schema for MindCare (15 features after the Step 3 drop).

This list is the team's 16-feature set with ``status_perguruan_tinggi`` removed:

- 6 numeric/count columns
- 5 ordinal Likert/somatic score columns
- 4 low-cardinality nominal categoricals

The Step 2 redo on the team split and CV folds is recorded in
``docs/tahap2_redo.md``. Removing ``status_perguruan_tinggi`` costs only
0.0023 macro-F1 and it is a socio-economic proxy, so it is dropped here (Tahap 6).

Experiment-only columns and reasons are kept in :data:`EXPERIMENT_ONLY_COLS`.
MindCare is a **screening** tool, not a diagnosis tool.
"""

from __future__ import annotations

# --------------------------------------------------------------------------------------
# Final production feature set (= team F16 minus status_perguruan_tinggi, 15 features)
# --------------------------------------------------------------------------------------

# Continuous / count numeric columns: impute + scale inside the Pipeline (Tahap 3).
NUM_COLS = [
    "semester_studi",
    "indeks_prestasi_kumulatif_ipk",
    "beban_sks_semester_ini",
    "durasi_layar_harian_jam",
    "durasi_tidur_harian_jam",
    "pengeluaran_bulanan_total_idr",
]

# Ordinal 1-5 Likert scores + the 0-7 weekly somatic-complaint count.
ORD_COLS = [
    "skor_tekanan_finansial",
    "skor_kecemasan_akademik",
    "skor_tekanan_masa_depan_karir",
    "skor_kesepian_dan_isolasi_sosial",
    "frekuensi_keluhan_somatik_mingguan",
]

# Final categoricals. `status_perguruan_tinggi` is dropped (see DROPPED_COLS);
# `akses_layanan_konseling` and `provinsi_domisili_kampus` stay experiment-only.
CAT_COLS = [
    "jenjang_dan_rumpun_studi",
    "golongan_ukt",
    "kondisi_tempat_tinggal",
    "aktivitas_pekerjaan_sampingan",
]

FEATURE_ORDER = NUM_COLS + ORD_COLS + CAT_COLS

# --------------------------------------------------------------------------------------
# Valid ranges — required by the web team for form validation
# --------------------------------------------------------------------------------------

VALID_RANGES = {
    "semester_studi": {"min": 1, "max": 13, "type": "int", "unit": "semester"},
    "indeks_prestasi_kumulatif_ipk": {
        "min": 1.8,
        "max": 4.0,
        "type": "float",
        "unit": "IPK (0-4 scale)",
    },
    "beban_sks_semester_ini": {"min": 6, "max": 24, "type": "int", "unit": "SKS"},
    "durasi_layar_harian_jam": {
        "min": 3.0,
        "max": 16.0,
        "type": "float",
        "unit": "hours/day",
    },
    "durasi_tidur_harian_jam": {
        "min": 2.5,
        "max": 9.5,
        "type": "float",
        "unit": "hours/day",
    },
    "pengeluaran_bulanan_total_idr": {
        "min": 800_000,
        "max": 7_500_000,
        "type": "int",
        "unit": "IDR/month",
    },
    "skor_tekanan_finansial": {"min": 1, "max": 5, "type": "ordinal", "unit": "Likert 1-5"},
    "skor_kecemasan_akademik": {"min": 1, "max": 5, "type": "ordinal", "unit": "Likert 1-5"},
    "skor_tekanan_masa_depan_karir": {
        "min": 1,
        "max": 5,
        "type": "ordinal",
        "unit": "Likert 1-5",
    },
    "skor_kesepian_dan_isolasi_sosial": {
        "min": 1,
        "max": 5,
        "type": "ordinal",
        "unit": "Likert 1-5",
    },
    "frekuensi_keluhan_somatik_mingguan": {
        "min": 0,
        "max": 7,
        "type": "ordinal",
        "unit": "days/week",
    },
}

CATEGORY_VALUES = {
    "jenjang_dan_rumpun_studi": [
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
    "status_perguruan_tinggi": [
        "PTN Badan Hukum (PTN-BH)",
        "PTN BLU / Satker",
        "PTS Akreditasi Unggul",
        "Politeknik Negeri / Vokasi",
        "Perguruan Tinggi Keagamaan",
    ],
    "golongan_ukt": [
        "Penerima Beasiswa KIP-Kuliah / Penuh",
        "UKT Golongan 1-2 (Rp 500rb - 1jt)",
        "UKT Golongan 3-4 (Rp 2jt - 4jt)",
        "UKT Golongan 5-6 (Rp 5jt - 8jt)",
        "UKT Golongan 7-8 (> Rp 9jt)",
    ],
    "kondisi_tempat_tinggal": [
        "Asrama Mahasiswa",
        "Kontrakan Bersama Teman",
        "Kost Sendiri",
        "Rumah Saudara/Kerabat",
        "Tinggal Bersama Orang Tua",
    ],
    "aktivitas_pekerjaan_sampingan": [
        "Freelance / Desain / Coding",
        "Kerja Part-Time F&B / Ritel",
        "Ojek Online / Kurir Logistik",
        "Tidak Bekerja / Fokus Kuliah",
        "Usaha Online / Jualan Medsos",
    ],
    "akses_layanan_konseling": [
        "Belum Pernah Karena Kendala Biaya",
        "Belum Pernah Karena Malu / Takut Stigma",
        "Konseling Komunitas / Teman Sebaya",
        "Pernah Konseling Psikolog Kampus",
        "Pernah Konseling Telemedisin Online",
    ],
}

# --------------------------------------------------------------------------------------
# Dropped / experiment-only columns (column -> short reason)
# --------------------------------------------------------------------------------------

DROPPED_COLS = {
    "responden_id": "Primary key; no predictive signal and must never leak into features.",
    "timestamp_survei": (
        "F16 + month index gives delta -0.0005 macro-F1 vs F16 (fails the rule); "
        "also a temporal-leakage risk."
    ),
    "rasio_defisit_tidur_terhadap_layar": (
        "Exactly round(clip((8 - tidur)/layar, 0, None), 4) on all rows; redundant."
    ),
    "panjang_karakter_refleksi": "Exactly len(teks_refleksi_kondisi_mental); the text is dropped.",
    "jumlah_kata_refleksi": "Exactly the whitespace word count of the reflection text.",
    "indeks_beban_stres_kumulatif": (
        "LEAKAGE: 98.3% derivable from F16 columns (CV R^2 0.983); generator-side "
        "psychometric output."
    ),
    "skor_resiliensi_psikologis": (
        "Generator-side psychometric output; CV R^2 0.501 from F16 columns on the team "
        "split. Still excluded from the screening inputs."
    ),
    "posterior_confidence": "Generation artifact; a student cannot supply it.",
    "penalaran_psikologis_cot": "LEAKAGE: the final label is quoted verbatim.",
    "teks_refleksi_kondisi_mental": (
        "Templated/synthetic text; generator output, not a screening input."
    ),
    "status_perguruan_tinggi": (
        "removal costs 0.0023 macro-F1, proxy"
    ),
    "provinsi_domisili_kampus": (
        "38 levels; F17p gives +0.0016 macro-F1 over F16 (fails the >= 0.01 rule "
        "and the > 1 fold SD rule) -> experiment-only."
    ),
    "akses_layanan_konseling": (
        "F17 gives -0.0006 macro-F1 vs F16 (fails the rule) -> experiment-only "
        "until approved."
    ),
    "kategori_keparahan_depresi_kecemasan": "Target column (ordinal, LABEL_MAP).",
}

EXPERIMENT_ONLY_COLS = {
    "akses_layanan_konseling": "F17 vs F16: delta -0.0006; not added until approval.",
    "provinsi_domisili_kampus": "F17p vs F16: delta +0.0016; 38 levels; not added.",
    "timestamp_survei": "Month-index check: delta -0.0005; temporal-leakage risk.",
    "rasio_defisit_tidur_terhadap_layar": "Exact derived ratio; redundant.",
    "indeks_beban_stres_kumulatif": "Leakage: CV R^2 0.983 from F16 columns.",
    "skor_resiliensi_psikologis": "Psychometric generator output; CV R^2 0.501.",
    "teks_refleksi_kondisi_mental": "Templated/synthetic text.",
    "panjang_karakter_refleksi": "Exact text-length derivative.",
    "jumlah_kata_refleksi": "Exact text word-count derivative.",
    "penalaran_psikologis_cot": "Leakage: label quoted verbatim.",
    "posterior_confidence": "Generation artifact.",
}


def get_X_columns() -> list[str]:
    """Column order the Tahap 3 pipeline must use to build X."""
    return list(FEATURE_ORDER)


def validate_record(record: dict) -> list[str]:
    """Validate one web-form record; return a list of human-readable errors."""
    errors: list[str] = []
    for col in FEATURE_ORDER:
        if col not in record or record[col] is None:
            errors.append(f"{col}: missing")
            continue
        val = record[col]

        if col in VALID_RANGES:
            spec = VALID_RANGES[col]
            try:
                num = float(val)
            except (TypeError, ValueError):
                errors.append(f"{col}: not numeric ({val!r})")
                continue
            if not (spec["min"] <= num <= spec["max"]):
                errors.append(f"{col}: {num} outside [{spec['min']}, {spec['max']}]")
            elif spec["type"] in ("int", "ordinal") and not float(num).is_integer():
                errors.append(f"{col}: must be an integer, got {num}")
        elif col in CATEGORY_VALUES:
            if val not in CATEGORY_VALUES[col]:
                errors.append(f"{col}: {val!r} not an allowed category")
    return errors


if __name__ == "__main__":  # pragma: no cover
    print(f"NUM_COLS ({len(NUM_COLS)}):", NUM_COLS)
    print(f"ORD_COLS ({len(ORD_COLS)}):", ORD_COLS)
    print(f"CAT_COLS ({len(CAT_COLS)}):", CAT_COLS)
    print(f"Total features: {len(FEATURE_ORDER)}")
    print(f"Dropped columns: {len(DROPPED_COLS)}")
