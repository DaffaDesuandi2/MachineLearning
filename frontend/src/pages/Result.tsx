import { Link } from 'react-router-dom'

export function Result() {
  return (
    <section className="py-8 sm:py-12">
      <div className="max-w-2xl rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-6 sm:p-8">
        <p className="text-sm font-semibold text-[var(--accent)]">
          Segera hadir (Tahap 4)
        </p>
        <h1 className="mc-h1 mt-2">Hasil skrining</h1>
        <p className="mt-3 text-base leading-relaxed text-[var(--text-body)]">
          Halaman ini sedang disiapkan untuk menampilkan tingkat risiko (Minimal, Ringan,
          Sedang, dan Berat / Kritis), grafik probabilitas, tiga faktor utama, saran
          praktis, serta tombol bantuan profesional.
        </p>
        <div className="mt-6">
          <Link to="/skrining" className="mc-btn-primary mc-focus">
            Isi Skrining Terlebih Dahulu
          </Link>
        </div>
      </div>
    </section>
  )
}
