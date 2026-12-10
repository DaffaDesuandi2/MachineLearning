# MindCare — Final Features Table (Tahap 3)

> **MindCare adalah alat skrining, bukan alat diagnosis.** Model memberi tanda
> "perlu perhatian", tidak menegakkan diagnosis depresi/kecemasan.

Schema final: **15 fitur input** → **35 kolom model** setelah `build_preprocessor()`
(`status_perguruan_tinggi` sudah dibuang pada Tahap 6).
Bukti: [`ml/notebooks/03_preprocessing.ipynb`](../ml/notebooks/03_preprocessing.ipynb) ·
kode: [`ml/src/preprocessing.py`](../ml/src/preprocessing.py) ·
uji: [`ml/tests/test_preprocessing.py`](../ml/tests/test_preprocessing.py).

Semua rentang diambil dari baris **TRAIN saja** dan didefinisikan di
[`ml/src/features.py`](../ml/src/features.py) (`VALID_RANGES`, `CATEGORY_VALUES`).
Test set (2.000 baris) terkunci dan tidak dipakai untuk apa pun di tahap ini.

## 1. Fitur input (15)

| # | kolom | blok | tipe | rentang / kategori valid | label form (Bahasa Indonesia) | kolom hasil |
|---|-------|------|------|--------------------------|-------------------------------|-------------|
| 1 | `semester_studi` | NUM_COLS | integer | 1–13 (semester) | Semester studi saat ini | 1 |
| 2 | `indeks_prestasi_kumulatif_ipk` | NUM_COLS | desimal | 1.8–4.0 (skala IPK 0–4) | Indeks Prestasi Kumulatif (IPK) | 1 |
| 3 | `beban_sks_semester_ini` | NUM_COLS | integer | 6–24 (SKS) | Beban SKS semester ini | 1 |
| 4 | `durasi_layar_harian_jam` | NUM_COLS | desimal | 3.0–16.0 (jam/hari) | Durasi layar harian (jam) | 1 |
| 5 | `durasi_tidur_harian_jam` | NUM_COLS | desimal | 2.5–9.5 (jam/hari) | Durasi tidur harian (jam) | 1 |
| 6 | `pengeluaran_bulanan_total_idr` | NUM_COLS | integer | 800000–7500000 (Rupiah/bulan) | Pengeluaran bulanan total (Rupiah) | 1 |
| 7 | `skor_tekanan_finansial` | ORD_COLS | ordinal (integer) | 1–5 (Likert 1–5) | Skor tekanan finansial | 1 |
| 8 | `skor_kecemasan_akademik` | ORD_COLS | ordinal (integer) | 1–5 (Likert 1–5) | Skor kecemasan akademik | 1 |
| 9 | `skor_tekanan_masa_depan_karir` | ORD_COLS | ordinal (integer) | 1–5 (Likert 1–5) | Skor tekanan masa depan & karier | 1 |
| 10 | `skor_kesepian_dan_isolasi_sosial` | ORD_COLS | ordinal (integer) | 1–5 (Likert 1–5) | Skor kesepian & isolasi sosial | 1 |
| 11 | `frekuensi_keluhan_somatik_mingguan` | ORD_COLS | ordinal (integer) | 0–7 (hari/minggu) | Frekuensi keluhan fisik (hari/minggu) | 1 |
| 12 | `jenjang_dan_rumpun_studi` | CAT_COLS | nominal (one-hot) | 9 level, lihat §2.1 | Jenjang & rumpun studi | 9 |
| 13 | `golongan_ukt` | CAT_COLS | nominal (one-hot) | 5 level, lihat §2.3 | Golongan UKT | 5 |
| 14 | `kondisi_tempat_tinggal` | CAT_COLS | nominal (one-hot) | 5 level, lihat §2.4 | Kondisi tempat tinggal | 5 |
| 15 | `aktivitas_pekerjaan_sampingan` | CAT_COLS | nominal (one-hot) | 5 level, lihat §2.5 | Aktivitas pekerjaan sampingan | 5 |

Total: `11 × 1 + 9 + 5 + 5 + 5 = 35` kolom model.

`status_perguruan_tinggi` **dibuang** (biaya 0.0023 macro-F1, proksi sosial-ekonomi).
`akses_layanan_konseling` tetap experiment-only dan bukan bagian schema final.

## 2. Nilai kategori yang valid (closed set)

### 2.1 `jenjang_dan_rumpun_studi` (9)
Ekonomi & Bisnis · Hukum · Ilmu Komputer & IT · Ilmu Sosial & Politik ·
Kedokteran & Kesehatan · MIPA & Sains Murni · Pendidikan & Keguruan ·
Sastra & Seni Desain · Teknik & Rekayasa

### 2.2 `status_perguruan_tinggi` (5) — dibuang, bukan fitur final
PTN Badan Hukum (PTN-BH) · PTN BLU / Satker · PTS Akreditasi Unggul ·
Politeknik Negeri / Vokasi · Perguruan Tinggi Keagamaan

### 2.3 `golongan_ukt` (5)
Penerima Beasiswa KIP-Kuliah / Penuh · UKT Golongan 1-2 (Rp 500rb - 1jt) ·
UKT Golongan 3-4 (Rp 2jt - 4jt) · UKT Golongan 5-6 (Rp 5jt - 8jt) ·
UKT Golongan 7-8 (> Rp 9jt)

> ⚠️ `golongan_ukt` adalah **proksi sosial-ekonomi**, bukan sinyal klinis. Lihat §4.

### 2.4 `kondisi_tempat_tinggal` (5)
Asrama Mahasiswa · Kontrakan Bersama Teman · Kost Sendiri ·
Rumah Saudara/Kerabat · Tinggal Bersama Orang Tua

### 2.5 `aktivitas_pekerjaan_sampingan` (5)
Freelance / Desain / Coding · Kerja Part-Time F&B / Ritel · Ojek Online / Kurir Logistik ·
Tidak Bekerja / Fokus Kuliah · Usaha Online / Jualan Medsos

### 2.6 `akses_layanan_konseling` (5) — experiment-only, bukan fitur final
Belum Pernah Karena Kendala Biaya · Belum Pernah Karena Malu / Takut Stigma ·
Konseling Komunitas / Teman Sebaya · Pernah Konseling Psikolog Kampus ·
Pernah Konseling Telemedisin Online

## 3. Kontrak pemrosesan (perilaku pipeline)

| perilaku | keputusan | bukti |
|----------|-----------|-------|
| kolom numerik/ordinal | `SimpleImputer(median)`; `StandardScaler` hanya bila `scale=True` | `test_transform_no_nan_and_expected_columns` |
| skor 1–5 / 0–7 | tetap **numerik** (tidak di-`OrdinalEncoder`); urutannya sudah bermakna | uji 3.1 notebook |
| kolom kategorikal | `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` | uji 3.3 |
| baris kosong (semua NaN) | diimputasi, `predict_proba` tetap jalan | `test_all_blank_row_predict_proba` |
| kategori tak dikenal | menjadi blok one-hot nol, tidak error | `test_unseen_category_does_not_crash` |
| **urutan kolom input** | **tidak berpengaruh** — kolom dipilih **berdasarkan nama** | `test_column_order_does_not_matter` |
| kolom tambahan | diabaikan (`remainder="drop"`) | `test_extra_columns_are_ignored` |
| kolom wajib hilang | `ValueError` scikit-learn yang **menyebut nama kolom**; tidak diimputasi diam-diam | `test_missing_required_column_raises_clear_error` |
| output transformasi | DataFrame pandas dengan nama kolom (`set_output(transform="pandas")`) | uji 3.1 |
| portabilitas | hanya class scikit-learn/XGBoost; joblib dimuat di proses baru tanpa `ml/src` | `test_joblib_roundtrip_in_fresh_subprocess` |

**Untuk tim web:** kirim JSON dengan 15 kunci di atas. Urutan tidak penting, kunci tambahan
diabaikan, dan setiap kunci yang wajib harus ada — kalau ada yang hilang, API harus
mengembalikan 422 dengan nama kolomnya (bukan 500). Gunakan
`features.validate_record()` untuk validasi rentang/kategori sebelum memanggil model.

## 4. Cek proksi sosial-ekonomi (Tahap 3, Step 2)

TRAIN only, 5 fold `StratifiedKFold(shuffle=True, random_state=42)` yang sama, XGBoost
default, `sample_weight="balanced"` dihitung di dalam tiap fold.

| set | fitur | macro-F1 | recall Berat/Kritis | recall Minimal | gap antar-golongan UKT | biaya vs A |
|-----|-------|----------|---------------------|----------------|------------------------|------------|
| **A** semua | 17 | **0.9287 ± 0.0134** | 0.9130 | 0.9329 | 0.1347 | — |
| **B** −`golongan_ukt` | 16 | 0.8341 ± 0.0090 | 0.8017 | 0.8374 | 0.2612 | 0.0946 |
| **C** −`golongan_ukt` −`status_perguruan_tinggi` | 15 | 0.8335 ± 0.0059 | 0.7983 | 0.8374 | 0.2689 | 0.0952 |
| **D** numerik + ordinal | 11 | 0.8315 ± 0.0071 | 0.7965 | 0.8335 | 0.2702 | 0.0972 |

Macro-F1 per golongan UKT pada prediksi out-of-fold (set A):
KIP-Kuliah 0.9790 · Gol 1-2 0.9572 · Gol 3-4 0.9295 · Gol 5-6 0.8953 · Gol 7-8 0.8443.

**Keputusan (aturan: buang hanya jika biaya < 0.01 macro-F1).**

* `golongan_ukt` → **dipertahankan** (biaya 0.0946 ≥ 0.01), tetapi dicatat sebagai
  **faktor risiko sosial-ekonomi**, bukan sinyal klinis.
* `status_perguruan_tinggi` → **dibuang** pada Tahap 6 (biaya 0.0023 macro-F1; proksi
  sosial-ekonomi). `features.py` sudah mencerminkannya (15 fitur final).

## 5. Catatan risiko untuk Tahap 4–6

1. **Test set masih terkunci** — jangan dipakai sampai evaluasi akhir; satu kali baca saja.
2. **`golongan_ukt` mendominasi sinyal kategorikal** (0.0946 dari 0.0972 total). Risiko
   keadilan: model bisa memakai kemiskinan sebagai proksi keparahan. Pantau recall per
   golongan UKT di Tahap 4–6, bukan hanya macro-F1 keseluruhan.
3. **Skor CV 0.93 berasal dari data kemungkinan sintetis** — anggap batas atas, bukan
   akurasi lapangan.
4. **Random Forest default (0.8844)** lebih rendah dari XGBoost (0.9282); jangan tuning di
   Tahap 3. Perbandingan adil dilakukan di Tahap 5.
5. **Tidak ada nilai kosong di data latih** — jalur imputasi hanya diuji lewat probe NaN
   ber-seed. Uji lapangan dengan data nyata yang bolong masih diperlukan.
