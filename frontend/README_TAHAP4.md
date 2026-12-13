# MindCare — Tahap 4 (Halaman Hasil + API client)

## Pemasangan
Ekstrak ZIP patch ini ke root MachineLearning (folder yang berisi frontend/, backend/, ml/).
Setujui overwrite untuk frontend/src/App.tsx, frontend/src/index.css, dan frontend/src/pages/Result.tsx.
File lainnya baru. Jangan hapus file frontend lain. Tidak ada dependency baru.
Pastikan frontend/.env.local memuat VITE_API_URL=http://localhost:8000/api/v1
dan restart Vite jika mengubah env. API client ini tidak memakai VITE_USE_MOCK: request nyata selalu menuju VITE_API_URL.
Preview demo hanya tersedia saat Vite dev, menggunakan data ilustrasi dan tidak memanggil API.

## Uji lokal
cd frontend
npm run build
npm run dev
Buka http://localhost:5173/hasil/demo dan pilih empat kategori. Cek bantuan di atas untuk Berat / Kritis, empat bar, tiga faktor, cetak.
Buka /hasil tanpa sesi: redirect ke /skrining. Form asli belum diubah (Tahap 5).

## Integrasi berikutnya
Gunakan getFormSchema dan submitScreening dari src/lib/api.ts.
Dalam komponen Screening, panggil useResultSession() dan useNavigate() di level atas:
const result = await submitScreening(payload)
setResult(result)
navigate('/hasil')
Set result menjadi null ketika memulai sesi baru. State hasil hanya di memori React; tidak disimpan di localStorage, sessionStorage atau router history state.
getModelInfo disiapkan untuk Tahap 6.

## Verifikasi
Type-check aplikasi memakai TypeScript 5.8.3 dan type definitions dari ZIP: PASS.
14 pemeriksaan terhadap data demo dan mock fetch: PASS.
Build Vite dengan dependensi asli Windows, browser, dan integrasi API nyata belum diuji di sandbox.
Kontrak mengikuti PDF web dan metadata ML tim yang tersedia; source backend lengkap belum terbaca dari arsip sebelumnya.
