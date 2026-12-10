# MindCare — Feature Decisions (Tahap 2)

> **MindCare is a screening tool, not a diagnosis tool.** Wording in the app must reflect
> that: it flags "needs attention", it does not diagnose depression or anxiety.

Scope of this document: target definition, leakage prevention, and the final feature
schema. Everything here is decided on **TRAIN rows only** (8,000 rows). The **test set
(2,000 rows) is locked** in [`ml/data/processed/split_indices.json`](../ml/data/processed/split_indices.json)
and has not been used for any decision; it is read exactly once at the very end.

Evidence notebook: [`ml/notebooks/02_leakage_and_features.ipynb`](../ml/notebooks/02_leakage_and_features.ipynb).
Code: [`ml/src/splits.py`](../ml/src/splits.py), [`ml/src/leakage.py`](../ml/src/leakage.py),
[`ml/src/ablation.py`](../ml/src/ablation.py), [`ml/src/features.py`](../ml/src/features.py).

---

## 1. Target definition

| item | decision |
|------|----------|
| column | `kategori_keparahan_depresi_kecemasan` |
| type | **ordinal**, 4 classes — kept exactly as `LABEL_MAP` (never collapsed/reordered) |
| mapping | `Minimal=0`, `Ringan=1`, `Sedang=2`, `Berat / Kritis=3` |
| primary metric | **macro-F1** |
| tracked safety metric | **recall for "Berat / Kritis"** (the class a screening tool must not miss) |

## 2. Locked split (Step 1)

`train_test_split(test_size=0.2, stratify=y, random_state=42)` on all 10,000 rows;
the row indices are persisted and every later stage reloads them through
`splits.load_split()`. `splits.assert_train_only()` raises if any test row reaches a
decision routine.

| part | n | Minimal | Ringan | Sedang | Berat / Kritis |
|------|---|---------|--------|--------|----------------|
| train | 8,000 | 775 (9.69 %) | 1,778 (22.22 %) | 4,297 (53.71 %) | 1,150 (14.37 %) |
| test (locked) | 2,000 | 194 (9.70 %) | 445 (22.25 %) | 1,074 (53.70 %) | 287 (14.35 %) |

Overlap between parts: **0**. Class proportions are preserved to within 0.05 pp.

## 3. Are the two "psychometric" columns derivable? (Step 2)

`GradientBoostingRegressor` (defaults), 5-fold CV R², on TRAIN only, regressing each
column on the legitimate form-answerable inputs (6 numeric + 5 scores + 7 categoricals one-hot):

| target | CV R² (mean ± sd) | reading |
|--------|-------------------|---------|
| `indeks_beban_stres_kumulatif` | **0.982 ± 0.002** | derived from legitimate inputs; dropping loses ~nothing |
| `skor_resiliensi_psikologis` | **0.946 ± 0.002** | derived from legitimate inputs; dropping loses ~nothing |

**Implication.** Both columns are effectively *functions of the inputs a student already
provides*. They carry no information a student cannot supply — but they are the
generator's psychometric evaluation, so using them reproduces the label (see S4).

## 4. Feature-set ablation (Step 3)

TRAIN only; `StratifiedKFold(5, shuffle=True, random_state=42)`, identical folds for
every set; `XGBClassifier(multi:softprob, tree_method="hist", defaults)`; balanced
`sample_weight` computed **inside each fold** on that fold's train part. Metric = 5-fold
mean ± sd.

| set | #feat | macro-F1 | recall "Berat / Kritis" | recall "Minimal" | QWK | accuracy | train−CV gap | note |
|-----|-------|----------|--------------------------|------------------|-----|----------|--------------|------|
| **S0** strict core | 11 | **0.8315 ± 0.0071** | 0.7965 | 0.8335 | 0.8969 | 0.8586 | 0.1660 | baseline |
| **S1** S0 + 6 low-card categoricals | 17 | **0.9293 ± 0.0126** | 0.9209 | 0.9368 | 0.9552 | 0.9385 | 0.0707 | **passes rule → final** |
| **S2** S1 + `provinsi_domisili_kampus` | 18 | 0.9292 ± 0.0158 | 0.9148 | 0.9342 | 0.9560 | 0.9397 | 0.0708 | no gain over S1 |
| **S3** S0 + `rasio_defisit_tidur_terhadap_layar` | 12 | 0.8335 ± 0.0045 | 0.8061 | 0.8310 | 0.8986 | 0.8605 | 0.1646 | redundant |
| **S4** S0 + psychometric block ⚠️ **LEAKAGE, experiment only** | 13 | **1.0000 ± 0.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | label reproduced |
| **S5** S0 − 5 score columns | 6 | 0.3630 ± 0.0141 | 0.3417 | 0.2645 | 0.3426 | 0.4289 | 0.4908 | scores are essential |
| **S0+ts** S0 + `timestamp_survei` (month index) | 12 | 0.8340 ± 0.0100 | 0.7965 | 0.8400 | 0.8973 | 0.8599 | 0.1644 | no signal |

![Ablation](figures/fig13_ablation.png)

### Decision rule applied (stated explicitly)

> A feature group enters the final set **only if** it improves CV macro-F1 over S0 by
> **at least 0.01** **and** by **more than one fold standard deviation** of S0 (0.0071).
> Otherwise it stays out — simpler and fairer.

| group | Δ macro-F1 vs S0 | ≥ 0.01 | > 1 SD (0.0071) | verdict |
|-------|------------------|--------|-----------------|---------|
| 6 low-card categoricals (S1) | **+0.0978** | yes | yes | **IN** |
| `provinsi_domisili_kampus` (S2 vs S1) | −0.0001 | no | no | OUT |
| `rasio_defisit_tidur_terhadap_layar` (S3) | +0.0020 | no | no | OUT |
| psychometric block (S4) | +0.1685 | yes | yes | **LEAKAGE — never production** |
| `timestamp_survei` month index | +0.0025 | no | no | OUT |
| 5 score columns (removing them, S5) | −0.4684 | — | — | kept (essential) |

The Step 3 ablation above selected **S1** (17 features) for the experiment. The final
production set is now **S1 minus `status_perguruan_tinggi` = 15 features**; the drop was
applied in Tahap 6 (see §7).

## 5. All 29 columns — final decision

| # | column | decision | reason | evidence |
|---|--------|----------|--------|----------|
| 1 | `responden_id` | **Drop** | Primary key; no signal, must not leak into features. | id field, 10,000 unique |
| 2 | `jenjang_dan_rumpun_studi` | **Feature** | Low-cardinality (9) context; group passes rule. | S1 +0.0978 macro-F1 |
| 3 | `status_perguruan_tinggi` | **Drop** | Removal costs only 0.0023 macro-F1 and it is a socio-economic proxy. | Tahap 6 drop check (Δ −0.0023) |
| 4 | `provinsi_domisili_kampus` | **Drop** | 38 levels; adding it gives no lift over S1. | S2 0.9292 vs S1 0.9293 (Δ −0.0001) |
| 5 | `semester_studi` | **Feature** | Student-answerable; part of strict core. | S0 core; S5 collapse shows core+cat matter |
| 6 | `golongan_ukt` | **Feature** | Ordinal socio-economic proxy; group passes rule. | S1 +0.0978 macro-F1 |
| 7 | `indeks_prestasi_kumulatif_ipk` | **Feature** | Student-answerable; in strict core. | S0 baseline 0.8315 |
| 8 | `beban_sks_semester_ini` | **Feature** | Student-answerable; in strict core. | S0 baseline 0.8315 |
| 9 | `durasi_layar_harian_jam` | **Feature** | Student-answerable; in strict core. | S0 baseline 0.8315 |
| 10 | `durasi_tidur_harian_jam` | **Feature** | Student-answerable; in strict core. | S0 baseline 0.8315 |
| 11 | `kondisi_tempat_tinggal` | **Feature** | Low-cardinality (5); group passes rule. | S1 +0.0978 macro-F1 |
| 12 | `pengeluaran_bulanan_total_idr` | **Feature** | Student-answerable; in strict core. | S0 baseline 0.8315 |
| 13 | `aktivitas_pekerjaan_sampingan` | **Feature** | Low-cardinality (5); group passes rule. | S1 +0.0978 macro-F1 |
| 14 | `skor_tekanan_finansial` | **Feature** | Ordinal 1–5 self-report; scores are essential. | S5 (no scores) 0.3630 |
| 15 | `skor_kecemasan_akademik` | **Feature** | Ordinal 1–5 self-report; scores are essential. | S5 (no scores) 0.3630 |
| 16 | `skor_tekanan_masa_depan_karir` | **Feature** | Ordinal 1–5 self-report; scores are essential. | S5 (no scores) 0.3630 |
| 17 | `skor_kesepian_dan_isolasi_sosial` | **Feature** | Ordinal 1–5 self-report; scores are essential. | S5 (no scores) 0.3630 |
| 18 | `frekuensi_keluhan_somatik_mingguan` | **Feature** | Ordinal 0–7 self-report; scores are essential. | S5 (no scores) 0.3630 |
| 19 | `akses_layanan_konseling` | **Feature** | Low-cardinality (5); group passes rule. | S1 +0.0978 macro-F1 |
| 20 | `teks_refleksi_kondisi_mental` | **Drop** | Templated/synthetic text; generator output, not a screening input; no text model in scope. | 1,834 unique of 10,000 |
| 21 | `panjang_karakter_refleksi` | **Drop** | Exactly `len(teks_refleksi_kondisi_mental)`; text is dropped. | max diff 0 on 10,000 rows |
| 22 | `jumlah_kata_refleksi` | **Drop** | Exactly the whitespace word count of the text. | max diff 0 on 10,000 rows |
| 23 | `timestamp_survei` | **Drop** | No signal as an ordinal; temporal-leakage risk. | S0+ts 0.8340 vs S0 0.8315 (Δ +0.0025) |
| 24 | `indeks_beban_stres_kumulatif` | **Experiment-only** | Leakage: derivable from legit inputs; reproduces the label. Never production. | CV R² 0.982; S4 macro-F1 1.000 |
| 25 | `skor_resiliensi_psikologis` | **Experiment-only** | Leakage: derivable from legit inputs; pairs with the stress index. Never production. | CV R² 0.946; S4 macro-F1 1.000 |
| 26 | `kategori_keparahan_depresi_kecemasan` | **Target** | Ordinal target (LABEL_MAP). | target |
| 27 | `rasio_defisit_tidur_terhadap_layar` | **Drop** | Exact derived ratio; redundant with sleep/screen time. | exact formula; S3 Δ +0.0020 |
| 28 | `penalaran_psikologis_cot` | **Drop** | Leakage: label quoted verbatim in every row. | label present in 100 % of rows |
| 29 | `posterior_confidence` | **Drop** | Generation artifact; a student cannot supply it. | 93 unique values 0.895–0.990 |

**Final features (15)** — see [`ml/src/features.py`](../ml/src/features.py):

- `NUM_COLS` (6): `semester_studi`, `indeks_prestasi_kumulatif_ipk`,
  `beban_sks_semester_ini`, `durasi_layar_harian_jam`, `durasi_tidur_harian_jam`,
  `pengeluaran_bulanan_total_idr`
- `ORD_COLS` (5): `skor_tekanan_finansial` (1–5), `skor_kecemasan_akademik` (1–5),
  `skor_tekanan_masa_depan_karir` (1–5), `skor_kesepian_dan_isolasi_sosial` (1–5),
  `frekuensi_keluhan_somatik_mingguan` (0–7)
- `CAT_COLS` (4): `jenjang_dan_rumpun_studi`, `golongan_ukt`,
  `kondisi_tempat_tinggal`, `aktivitas_pekerjaan_sampingan`

`status_perguruan_tinggi` is **dropped** (removal costs 0.0023 macro-F1; it is a
socio-economic proxy). `akses_layanan_konseling` and `provinsi_domisili_kampus` remain
experiment-only and are not part of the final schema.

Valid ranges for every feature are stored in `features.VALID_RANGES` and the allowed
category levels in `features.CATEGORY_VALUES`; `features.validate_record()` checks a
submitted form record against them.

## 6. Limitations to write in the report

1. **The label appears generated from the score block.** `indeks_beban_stres_kumulatif`
   and `skor_resiliensi_psikologis` are 98 % / 95 % derivable from the legitimate inputs,
   and adding them makes the model perfect (S4 macro-F1 = 1.000). The target is therefore
   most likely a deterministic function of the psychometric evaluation, not an independent
   clinical judgement.
2. **The reflection text is templated.** Only **1,834 unique strings out of 10,000**;
   `panjang_karakter_refleksi` and `jumlah_kata_refleksi` are exact functions of it.
3. **The data is likely synthetic.** Timestamps span a fixed 2025–2026 window, spending is
   on a 50,000-IDR grid, and every row carries a generator `posterior_confidence`.
4. **No clinical validation.** The 4-level severity labels are not tied to a validated
   instrument or clinician assessment. This is a **screening** aid, not a diagnosis, and
   model outputs must never be presented as a diagnosis.
5. **Headroom warning for Tahap 3.** The 0.9293 CV macro-F1 comes from *templated,
   likely-synthetic* data and will **not** transfer to real students. Treat the CV score as
   an upper-bound sanity check on pipeline correctness, not as an expected field accuracy.
6. **The train−CV gap is large for the core set** (0.1660 at S0) and shrinks with the
   categoricals (0.0707 at S1); Tahap 3 should monitor overfitting and keep the model
   interpretable rather than chase the last points.

## 7. Tahap 3 note (preprocessing only — no schema change at that stage)

Tahap 3 wrapped the then-current schema in a scikit-learn `Pipeline` and verified the
wrapper. The schema drop below was applied later, in Tahap 6.

* [`ml/src/preprocessing.py`](../ml/src/preprocessing.py) — `build_preprocessor()`
  (median-impute numeric/ordinal, most-frequent + one-hot the 6 nominal columns; the 1–5 /
  0–7 scores stay numeric), `build_xgb_pipeline()` / `build_rf_pipeline()` at plan §9.2
  defaults (**no tuning**), and `map_features_to_original()` for SHAP aggregation.
* Transformation output: **45 columns** (11 numeric/ordinal + 34 one-hot), no NaN.
* **Proxy check (TRAIN only, same 5 folds).** Dropping `golongan_ukt` costs **0.0946**
  macro-F1, so the ≥ 0.01 rule **keeps** it — recorded as a *socio-economic risk factor*,
  not a clinical signal. `status_perguruan_tinggi` adds only **0.0006** on top of it.
* **Applied drop (Tahap 6).** `status_perguruan_tinggi` is removed from `CAT_COLS` because
  removal costs only **0.0023** macro-F1 and it is a socio-economic proxy. The final schema
  is therefore **15 features**, and `features.py` now reflects that decision.
* **Column-order contract.** Columns are selected by name, so input column order is
  irrelevant and extra columns are ignored; a *missing* required column raises a clear
  `ValueError`. Documented in [`docs/final_features_table.md`](final_features_table.md).
* **Verification.** 13/13 pytest checks pass ([`ml/tests/test_preprocessing.py`](../ml/tests/test_preprocessing.py)),
  including a joblib round-trip in a fresh subprocess with no `ml/src` on the path.
  `cross_validate` (defaults): XGBoost 0.9282 ± 0.0138, RandomForest 0.8844 ± 0.0150.
  The **test set was never touched**.
