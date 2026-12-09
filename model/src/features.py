# MindCare feature contract v1: prototype only; label provenance unverified.

RANDOM_STATE = 42

TARGET = 'kategori_keparahan_depresi_kecemasan'

ID_COLUMN = 'responden_id'

LABEL_MAP = {'Minimal': 0, 'Ringan': 1, 'Sedang': 2, 'Berat / Kritis': 3}

BASE_NUMERIC_FEATURES = ['semester_studi', 'indeks_prestasi_kumulatif_ipk', 'beban_sks_semester_ini', 'durasi_layar_harian_jam', 'durasi_tidur_harian_jam', 'pengeluaran_bulanan_total_idr']

PSYCHOLOGICAL_FEATURES = ['skor_tekanan_finansial', 'skor_kecemasan_akademik', 'skor_tekanan_masa_depan_karir', 'skor_kesepian_dan_isolasi_sosial', 'frekuensi_keluhan_somatik_mingguan']

CATEGORICAL_FEATURES = ['jenjang_dan_rumpun_studi', 'status_perguruan_tinggi', 'golongan_ukt', 'kondisi_tempat_tinggal', 'aktivitas_pekerjaan_sampingan']

EXCLUDED_FEATURES = ['responden_id', 'timestamp_survei', 'teks_refleksi_kondisi_mental', 'panjang_karakter_refleksi', 'jumlah_kata_refleksi', 'penalaran_psikologis_cot', 'posterior_confidence', 'provinsi_domisili_kampus', 'akses_layanan_konseling', 'indeks_beban_stres_kumulatif', 'skor_resiliensi_psikologis', 'rasio_defisit_tidur_terhadap_layar']

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + PSYCHOLOGICAL_FEATURES
BASE_FEATURES = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LABEL_NAMES = list(LABEL_MAP)
