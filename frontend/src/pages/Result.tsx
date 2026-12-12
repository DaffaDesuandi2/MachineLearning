import { Link } from 'react-router-dom'

/**
 * Halaman Hasil Skrining (/hasil) — akan dibangun lengkap di Tahap 4.
 */
export function Result() {
  return (
    <section className="rounded-2xl border border-teal-100 bg-white p-6 shadow-sm sm:p-8">
      <span className="inline-block rounded-full bg-teal-50 px-3 py-1 text-xs font-medium text-teal-800">
        Rencana Tahap 4
      </span>
      <h1 className="mt-3 text-2xl font-bold text-slate-900">Hasil Skrining</h1>
      <p className="mt-2 text-base leading-relaxed text-slate-600">
        Halaman ini akan menampilkan kartu tingkat risiko (Minimal / Ringan / Sedang /
        Berat / Kritis), grafik probabilitas, 3 faktor utama, saran praktis, dan tombol
        bantuan profesional.
      </p>
      <div className="mt-6">
        <Link
          to="/skrining"
          className="inline-flex items-center rounded-xl bg-teal-700 px-4 py-2.5 text-sm font-medium text-white hover:bg-teal-800"
        >
          Isi Skrining Terlebih Dahulu
        </Link>
      </div>
    </section>
  )
}
