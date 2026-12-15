# MindCare ML

## Apa ini
MindCare adalah alat skrining awal yang bersifat edukatif untuk memperkirakan tingkat keparahan depresi/kecemasan mahasiswa ke dalam 4 kelas: Minimal, Ringan, Sedang, dan Berat / Kritis. Ini **bukan alat diagnosis**, dan hasilnya bukan diagnosis klinis.

## Kebutuhan
- Python 3.12. Model dibangun dengan Python 3.12.3; Python 3.12.13 sudah diuji.
- Buat virtual environment baru, lalu jalankan: `pip install -r ml/requirements.txt`.
- Virtual environment bersih yang dibangun hanya dari file ini sudah diuji dan semua 39 tes lulus.
- `ml/requirements.lock.txt` adalah environment dev lama yang disimpan sebagai referensi, **bukan** untuk instalasi.

## Dataset
- Unduh CSV "Indonesia Kesehatan Mental Gen Z Akademik 2026" dari Kaggle ke `ml/data/raw/` dengan nama file persis: `indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv` (lihat `ml/src/config.py`).
- Kode memeriksa hash file terhadap `ml/data/processed/split_manifest.json`. Hash yang salah biasanya berarti line ending berubah (CRLF vs LF), jadi gunakan file Kaggle asli tanpa diubah.

## Model
- File model sudah disertakan: `ml/model_artifacts/mindcare_xgboost_pipeline.joblib`.
- Jika file itu dihapus, model dapat dibangun ulang dengan `python ml/src/restore_pipeline.py` (membutuhkan dataset dan `ml/model_artifacts/mindcare_xgboost_model.json`; skrip tidak menimpa file yang sudah ada).

## Tes
`python -m pytest ml/tests -q` → 39 tes.

## Struktur folder

| Folder | Isi |
|---|---|
| `ml/notebooks` | Notebook eksplorasi dan tahapan (EDA, preprocessing, tuning, evaluasi, ekspor). |
| `ml/notebooks/legacy_f16` | Notebook lama (16 fitur, API lama) sebagai bukti; tidak berjalan dengan kode `ml/src` saat ini. |
| `ml/src` | Kode pipeline produksi: config, features, preprocessing, evaluation, train, dll. Skrip pemeriksaan tambahan: tune_depth_check.py (rentang max_depth), subgroup_province_check.py (selisih antar provinsi), baselines_final_features.py (baseline pada 15 fitur final). |
| `ml/model_artifacts` | Artefak model final untuk tim web (joblib, metadata, model card, dll). |
| `ml/data` | Data mentah (`raw`) dan hasil olahan/evaluasi (`processed`). |
| `ml/tests` | Tes pytest untuk kontrak model, preprocessing, dan integritas split. |
| `docs` | Dokumentasi proyek (kamus data, rencana tahapan). |
| `_archive_old_model` | Salinan lama folder `model/` untuk referensi. |

## Catatan
- (a) Baseline Tahap 5 yang dikutip di laporan ada di `ml/data/processed/baseline_f15/`.
- (b) Notebook 02, 04, dan 05 di `legacy_f16` memakai 16 fitur dan API lama; tidak berjalan dengan kode `ml/src` saat ini.
- (c) Hash manifest yang tercatat di `baseline_config.json` lama sudah usang; itu hanya soal pembukuan, bukan masalah data.
- (d) Ambang kelas berisiko tinggi bernilai `None`, artinya dipakai aturan argmax biasa.

## Untuk tim web
Tim web menerima:
- `ml/model_artifacts/mindcare_xgboost_pipeline.joblib`
- `ml/model_artifacts/metadata.json`
- `ml/model_artifacts/MODEL_CARD.md`
- `ml/model_artifacts/sample_inputs.json`
- `ml/model_artifacts/requirements_model.txt`

Contoh menjalankan satu prediksi sampel:

```bash
python -c "import joblib, json, pandas as pd; m=joblib.load('ml/model_artifacts/mindcare_xgboost_pipeline.joblib'); s=json.load(open('ml/model_artifacts/sample_inputs.json'))['samples'][0]; print(int(m.predict(pd.DataFrame([s['input']]))[0]))"
```
