# MindCare — Ringkasan EDA (train only)

- Data training 8,000 baris; 2,000 baris test dikunci dalam manifest.
- Missing value training 0; profil kandidat duplikat 0.
- Kelas mayoritas Sedang (53.71%); minoritas Minimal (9.69%). Pertimbangkan class weighting.
- Asosiasi Spearman terkuat di fitur mentah numerik/ordinal: frekuensi_keluhan_somatik_mingguan (0.656).
- Rata-rata jam tidur kelas Minimal 6.55 jam vs Berat / Kritis 5.38 jam.
- Asosiasi kategorikal terbesar: golongan_ukt (Cramér’s V 0.186); perlu audit ketersediaan fitur dan bias.
- CoT mengandung teks label pada 8,000 dari 8,000 baris; keluarkan dari model utama.
- Indeks stres, resiliensi dan posterior confidence tidak dijadikan input; audit asal-usul/rumus label untuk kedua indeks, posterior confidence tetap dikeluarkan karena bukan input pengguna.
- Validitas klinis, instrumen pengukuran, asal label dan lisensi belum terverifikasi. EDA tidak membuktikan kausalitas atau kemampuan skrining nyata.
