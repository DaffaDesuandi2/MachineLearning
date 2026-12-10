# MindCare — Data Dictionary (Tahap 0)

Dataset: `ml/data/raw/indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv`
Shape: **10,000 rows × 29 columns** (verified). Raw file is read-only and was not modified.

> **Scope note.** MindCare is a **screening** tool, not a diagnosis tool. Every column
> marked "Candidate feature" must also pass the Tahap 2 "can a student answer this in a
> web form?" test before it enters the model.
>
> **All decisions below are PRELIMINARY.** Tahap 0 does not finalise the feature schema.
> Column selection, feature engineering and the final feature schema belong to Tahap 2.
>
> Legend for "Student answerable?" — **Yes** = a student can type/pick it in a form;
> **No** = a system/admin field or unavailable at screening time; **Maybe** = only with
> a validated instrument or careful UI design.

## Column table (29 columns)

| # | column | meaning (Indonesian, short) | type | observed range / unique values | student answerable? | preliminary decision | reason |
|---|--------|-----------------------------|------|--------------------------------|---------------------|----------------------|--------|
| 1 | `responden_id` | ID unik responden | id | `GENZ_MHS_2026_00001` … `10000`, 10,000 unique, length 19 | No | Drop-id | Primary key, no predictive signal; must not leak into features. |
| 2 | `jenjang_dan_rumpun_studi` | Rumpun/jenjang studi | nominal | 9 values (Teknik & Rekayasa 1805 … Sastra & Seni Desain 484) | Yes | Candidate feature | Self-reportable; low Cramer's V (0.027) but plausible context. |
| 3 | `status_perguruan_tinggi` | Status PT (PTN/PTS/vokasi/keagamaan) | nominal | 5 values (PTN-BH 3649 … Keagamaan 532) | Yes | Candidate feature | Student knows their campus; very weak association (V=0.014). |
| 4 | `provinsi_domisili_kampus` | Provinsi lokasi kampus | nominal | **38 values** (220–304 per province) | Yes | Discuss in Tahap 2 | High cardinality (38); needs grouping/rare-category handling; V=0.065. |
| 5 | `semester_studi` | Semester tempuh | ordinal (count) | 1–13, mean 6.49 | Yes | Candidate feature | Ordinal-ish; monotone with nothing strong; MI 0.11. |
| 6 | `golongan_ukt` | Golongan UKT | ordinal | 5 values (KIP-Kuliah … UKT 7-8 >9jt) | Maybe | Candidate feature | Ordinal socio-economic proxy; **strongest categorical** (V=0.185). |
| 7 | `indeks_prestasi_kumulatif_ipk` | IPK | numeric | 1.80–4.00, mean 3.25 | Yes | Candidate feature | Valid range; very weak signal (MI 0.014). |
| 8 | `beban_sks_semester_ini` | Beban SKS semester ini | numeric (count) | 6–24, mean 17.6 | Yes | Candidate feature | MI ≈ 0.000 — essentially no univariate signal. |
| 9 | `durasi_layar_harian_jam` | Durasi layar harian (jam) | numeric | 3.0–16.0, mean 8.53 | Yes | Candidate feature | Plausible range; weak signal (MI 0.005). |
| 10 | `durasi_tidur_harian_jam` | Durasi tidur harian (jam) | numeric | 2.5–9.5, mean 6.00 | Yes | Candidate feature | Plausible range; weak signal (MI 0.039). |
| 11 | `kondisi_tempat_tinggal` | Kondisi tempat tinggal | nominal | 5 values (Kost Sendiri 4460 … Rumah Saudara 505) | Yes | Candidate feature | V=0.071; plausible context. |
| 12 | `pengeluaran_bulanan_total_idr` | Total pengeluaran bulanan (IDR) | numeric | 800,000–7,500,000, mean 3.85jt | Yes | Candidate feature | All multiples of 50,000 (synthetic grid); MI 0.004. |
| 13 | `aktivitas_pekerjaan_sampingan` | Aktivitas pekerjaan sampingan | nominal | 5 values (Tidak Bekerja 4680 … Usaha Online 865) | Yes | Candidate feature | V=0.019; weak. |
| 14 | `skor_tekanan_finansial` | Skor tekanan finansial | **ordinal 1–5** | {1,2,3,4,5}, mean 3.29 | Maybe | Candidate feature | Ordinal Likert; part of the label-generating block — see leakage note. |
| 15 | `skor_kecemasan_akademik` | Skor kecemasan akademik | **ordinal 1–5** | {1,2,3,4,5}, mean 3.29 | Maybe | Candidate feature | Ordinal Likert; MI 0.314, tree F1 0.328 — a leakage suspect. |
| 16 | `skor_tekanan_masa_depan_karir` | Skor tekanan masa depan/karir | **ordinal 1–5** | {1,2,3,4,5}, mean 3.42 | Maybe | Candidate feature | Ordinal Likert; weak univariate (MI 0.063). |
| 17 | `skor_kesepian_dan_isolasi_sosial` | Skor kesepian & isolasi sosial | **ordinal 1–5** | {1,2,3,4,5}, mean 2.69 | Maybe | Candidate feature | Ordinal Likert; weak univariate (MI 0.064). |
| 18 | `frekuensi_keluhan_somatik_mingguan` | Frekuensi keluhan somatik / minggu | ordinal (count) | 0–7, mean 2.55 | Maybe | Candidate feature | 0–7 days; **2nd strongest** (MI 0.401, tree F1 0.493) — leakage suspect. |
| 19 | `akses_layanan_konseling` | Akses/pengalaman layanan konseling | nominal | 5 values (Belum pernah-malu 3159 … Telemedisin 1156) | Yes | Candidate feature | V=0.041; weak but interpretable. |
| 20 | `teks_refleksi_kondisi_mental` | Teks refleksi kondisi mental | text | 1,834 unique; **8,166 duplicate strings**; length 222–410 chars | Yes | Discuss in Tahap 2 | Templated/synthetic; not usable as-is. No text model at Tahap 1. |
| 21 | `panjang_karakter_refleksi` | Panjang karakter refleksi | numeric (derived) | 222–410, mean 305 | No | Discuss in Tahap 2 | **Exactly** `len(teks_refleksi_kondisi_mental)` (max diff 0). |
| 22 | `jumlah_kata_refleksi` | Jumlah kata refleksi | numeric (derived) | 27–57, mean 41.9 | No | Discuss in Tahap 2 | **Exactly** whitespace word count of the reflection text (max diff 0). |
| 23 | `timestamp_survei` | Waktu pengisian survei | datetime | 2025-01-10 … 2026-10-20, 5,543 in 2025 / 4,457 in 2026 | No | Drop-id | Timestamp; no causal value and risks temporal leakage. |
| 24 | `indeks_beban_stres_kumulatif` | Indeks beban stres kumulatif | numeric (derived) | 0.20–0.98, mean 0.557, 2-dp | No | **Drop-leakage (suspect)** | CoT calls it the "evaluasi psikometrika" that yields the label; MI 0.669, single-feature F1 **0.607**. |
| 25 | `skor_resiliensi_psikologis` | Skor resiliensi psikologis | numeric (derived) | 0.50–0.98, mean 0.862 | No | **Drop-leakage (suspect)** | Pairs with `indeks_beban_stres_kumulatif` in the CoT; class-mean monotone (0.94 → 0.76). |
| 26 | `kategori_keparahan_depresi_kecemasan` | **Target** — kategori keparahan | **target** (ordinal) | Minimal 969 / Ringan 2223 / Sedang 5371 / Berat-Kritis 1437 | — | Target | Ordinal order confirmed against `LABEL_MAP`. |
| 27 | `rasio_defisit_tidur_terhadap_layar` | Rasio defisit tidur terhadap layar | numeric (derived) | 0.0–1.4667, 2,343 unique | No | **Drop-leakage / redundant** | **Exactly** `round(clip((8 − tidur)/layar, 0, None), 4)` on 10,000/10,000 rows. |
| 28 | `penalaran_psikologis_cot` | Teks chain-of-thought penalaran psikologis | text | 10,000 unique; contains the label string in **100%** of rows | No | **Drop-leakage (confirmed)** | Direct label leak: the final label is quoted verbatim in every row. |
| 29 | `posterior_confidence` | Keyakinan posterior generator | numeric (derived) | 0.895–0.990, 3-dp, 93 unique | No | **Drop-leakage (suspect)** | Generation artifact; MI 0.170, single-feature F1 0.407 — cannot be a student input. |

## Target column — written decision

- **Target:** `kategori_keparahan_depresi_kecemasan`
- **Type:** **ordinal**, 4 classes. The order below is confirmed to match
  `LABEL_MAP` in `ml/src/config.py` exactly (`{"Minimal": 0, "Ringan": 1,
  "Sedang": 2, "Berat / Kritis": 3}`), verified programmatically in
  `00_data_understanding.ipynb`.

| label | ordinal code | count | share |
|-------|--------------|-------|-------|
| Minimal | 0 | 969 | 9.69 % |
| Ringan | 1 | 2,223 | 22.23 % |
| Sedang | 2 | 5,371 | 53.71 % |
| Berat / Kritis | 3 | 1,437 | 14.37 % |

- **Decision:** keep the target **ordinal** (never reorder or collapse the classes).
  Primary metric stays **macro-F1**; also track **recall for "Berat / Kritis"**
  (the class a screening tool must not miss). Class imbalance is moderate
  (majority 53.7 % vs minority 9.7 %, ratio ≈ 5.5 : 1) — handled in Tahap 2/3, not here.
- **Leakage note (preliminary):** the CoT text states the label directly, and
  `indeks_beban_stres_kumulatif` + `skor_resiliensi_psikologis` look like the
  "evaluasi psikometrika" used to *produce* the label. These are flagged as
  leakage **suspects** here; the final drop/keep decision is Tahap 2.
