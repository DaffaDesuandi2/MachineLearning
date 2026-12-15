# MODEL CARD - MindCare v1.0.0

## Tujuan penggunaan
Skrining awal edukatif tingkat keparahan depresi/kecemasan mahasiswa (4 kelas ordinal: Minimal, Ringan, Sedang, Berat / Kritis). **Bukan diagnosis.**

## Data
- Dataset: `indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv` (Kaggle), 10.000 baris. SHA-256: `03b7fd495bbdcdd9...`
- Cara pembuatan: **kemungkinan sintetis / diperkaya model bahasa** (ada kolom CoT dan `posterior_confidence`). Konfirmasi dari deskripsi dan lisensi Kaggle.
- Split resmi tim: 80/20 stratified (train 8000, test 2000), `RANDOM_STATE=42`, 5-fold CV dari `cv_manifest.json`. Test set dipakai sekali untuk skor akhir (lihat `test_usage_log.json`).
- Distribusi kelas train: {'Minimal': 775, 'Ringan': 1778, 'Sedang': 4297, 'Berat / Kritis': 1150}
- Fitur (15): semester_studi, indeks_prestasi_kumulatif_ipk, beban_sks_semester_ini, durasi_layar_harian_jam, durasi_tidur_harian_jam, pengeluaran_bulanan_total_idr, skor_tekanan_finansial, skor_kecemasan_akademik, skor_tekanan_masa_depan_karir, skor_kesepian_dan_isolasi_sosial, frekuensi_keluhan_somatik_mingguan, jenjang_dan_rumpun_studi, golongan_ukt, kondisi_tempat_tinggal, aktivitas_pekerjaan_sampingan

### Kolom dibuang
- `responden_id`: Primary key; no predictive signal and must never leak into features.
- `timestamp_survei`: F16 + month index gives delta -0.0005 macro-F1 vs F16 (fails the rule); also a temporal-leakage risk.
- `rasio_defisit_tidur_terhadap_layar`: Exactly round(clip((8 - tidur)/layar, 0, None), 4) on all rows; redundant.
- `panjang_karakter_refleksi`: Exactly len(teks_refleksi_kondisi_mental); the text is dropped.
- `jumlah_kata_refleksi`: Exactly the whitespace word count of the reflection text.
- `indeks_beban_stres_kumulatif`: LEAKAGE: 98.3% derivable from F16 columns (CV R^2 0.983); generator-side psychometric output.
- `skor_resiliensi_psikologis`: Generator-side psychometric output; CV R^2 0.501 from F16 columns on the team split. Still excluded from the screening inputs.
- `posterior_confidence`: Generation artifact; a student cannot supply it.
- `penalaran_psikologis_cot`: LEAKAGE: the final label is quoted verbatim.
- `teks_refleksi_kondisi_mental`: Templated/synthetic text; generator output, not a screening input.
- `status_perguruan_tinggi`: **not used as a model feature** (absent from `FEATURE_ORDER`; listed in `DROPPED_COLS`). Removing it costs 0.0023 macro-F1 (F16 vs F16mPT, see `docs/tahap2_redo.md`) and it is a socio-economic proxy, so it was dropped (Tahap 6).
- `provinsi_domisili_kampus`: 38 levels; F17p gives +0.0016 macro-F1 over F16 (fails the >= 0.01 rule and the > 1 fold SD rule) -> experiment-only.
- `akses_layanan_konseling`: F17 gives -0.0006 macro-F1 vs F16 (fails the rule) -> experiment-only until approved.
- `kategori_keparahan_depresi_kecemasan`: Target column (ordinal, LABEL_MAP).

### Kolom khusus eksperimen (bukan input model)
- `akses_layanan_konseling`: F17 vs F16: delta -0.0006; not added until approval.
- `provinsi_domisili_kampus`: F17p vs F16: delta +0.0016; 38 levels; not added.
- `timestamp_survei`: Month-index check: delta -0.0005; temporal-leakage risk.
- `rasio_defisit_tidur_terhadap_layar`: Exact derived ratio; redundant.
- `indeks_beban_stres_kumulatif`: Leakage: CV R^2 0.983 from F16 columns.
- `skor_resiliensi_psikologis`: Psychometric generator output; CV R^2 0.501.
- `teks_refleksi_kondisi_mental`: Templated/synthetic text.
- `panjang_karakter_refleksi`: Exact text-length derivative.
- `jumlah_kata_refleksi`: Exact text word-count derivative.
- `penalaran_psikologis_cot`: Leakage: label quoted verbatim.
- `posterior_confidence`: Generation artifact.

## Model
Pipeline scikit-learn `prep` (imputasi, OneHotEncoder) + `clf` (XGBoost `multi:softprob`, sample weight balanced). Hyper-parameter dari Tahap 6 (`best_params_xgb.json`).
Pembanding: Random Forest. Pemilihan model dilakukan dari CV (XGBoost macro-F1 0.937 +/- 0.010; RF 0.892 +/- 0.013), bukan dari test set.
Ambang kelas 'Berat / Kritis': None. Ambang dipilih dari prediksi out-of-fold dengan target recall 0.85, dan nilai terbaik yang terpilih adalah 0.5. Karena ambang >= 0.5 tidak pernah mengubah keputusan argmax, yang dipakai adalah aturan argmax bawaan (None).
Versi pustaka: {'python': '3.12.3', 'scikit-learn': '1.9.1', 'xgboost': '3.4.1', 'pandas': '3.0.6', 'numpy': '2.5.4', 'joblib': '1.6.0'}

## Kinerja
| Metrik (test set) | XGBoost | Random Forest | Baseline (kelas mayoritas) |
|---|---|---|---|
| Accuracy | 0.956 | 0.917 | 0.537 |
| Macro-F1 | 0.949 | 0.899 | 0.175 |
| Balanced accuracy | 0.961 | 0.892 | 0.250 |
| QWK | 0.968 | 0.938 | 0.000 |
| Recall 'Berat / Kritis' | 0.976 | 0.808 | 0.000 |
| Precision 'Berat / Kritis' | 0.930 | 0.955 | 0.000 |
| ROC-AUC (OvR) | 0.998 | 0.992 | 0.500 |
| Log loss | 0.116 | 0.233 | 16.688 |

Salah tebak test: 88 dari 2000; jarak kelas salah tebak: {'0': 1912, '1': 88} (0 = benar).
Fitur terpenting (permutation importance, out-of-fold, train): Frekuensi Keluhan Somatik Mingguan (0.369), Skor Kecemasan Akademik (0.303), Golongan UKT (0.157), Durasi Tidur Harian (Jam) (0.137), Skor Kesepian & Isolasi Sosial (0.116).
Selisih macro-F1 maksimum antar subkelompok (n >= 30): {'provinsi_domisili_kampus': 0.132, 'golongan_ukt': 0.054, 'kondisi_tempat_tinggal': 0.052, 'aktivitas_pekerjaan_sampingan': 0.039, 'status_perguruan_tinggi': 0.035, 'jenjang_dan_rumpun_studi': 0.034}

## Keterbatasan
- Model berfungsi sebagai alat skrining awal dan bukan diagnosis klinis.
- Data pelatihan bukan data klinis dan kemungkinan sintetis/diperkaya model bahasa; skor tinggi bukan akurasi klinis.
- Model belum divalidasi pada mahasiswa nyata dan dapat berkinerja berbeda antar kelompok.
- Faktor yang ditampilkan menunjukkan keterkaitan dalam model, bukan hubungan sebab-akibat.
- Probabilitas belum dikalibrasi: tampilkan sebagai "tingkat keyakinan model", bukan peluang pasti.
- Selisih provinsi: Pada test set terkunci, macro-F1 berbeda 0.132 antara provinsi terbaik dan terburuk, tetapi setiap provinsi hanya memiliki 40 hingga 70 baris. Pemeriksaan lanjutan pada training set (prediksi out-of-fold, sekitar 200 baris per provinsi) menghasilkan selisih 0.082. Uji permutasi (1000 kali pengacakan) memberikan p = 0.49, sehingga selisih tersebut konsisten dengan noise pengambilan sampel acak dan tidak ditemukan efek provinsi. Provinsi terlemah berbeda pada kedua pemeriksaan (test: DI Yogyakarta, Papua Tengah, Bali; train: Jambi, Kalimantan Utara, Papua Barat Daya). Recall untuk kelas 'Berat / Kritis' sedikit di bawah 0.85 di Jambi (0.833), Kalimantan Utara (0.844) dan Papua Barat Daya (0.846), dengan selang kepercayaan lebar yang mencakup 0.85. Provinsi bukan input model. Hasil per provinsi tetap harus dibaca dengan hati-hati karena ukuran kelompok yang kecil.
- Pemeriksaan kedalaman: Pencarian XGBoost diulang dengan max_depth 1 hingga 8. CV macro-F1 terbaik adalah 0.9397 dibandingkan 0.9376 sebelumnya (selisih +0.002, dalam simpangan baku fold sekitar 0.011), sehingga model final dipertahankan. Kedalaman terbaik berpindah ke tepi rentang baru (8), yang menunjukkan skor datar di berbagai kedalaman, sehingga rentang tidak diperluas lebih jauh.

## Penggunaan yang tidak disarankan
Keputusan akademik, seleksi, sanksi, atau penilaian pribadi seseorang oleh pihak lain.
