import { Link } from 'react-router-dom'

/**
 * Halaman Tentang & Transparansi Model (/tentang) — akan dihubungkan ke /api/v1/model-info di Tahap 6.
 */
export function About() {
  return (
    <section className="rounded-2xl border border-teal-100 bg-white p-6 shadow-sm sm:p-8">
      <span className="inline-block rounded-full bg-teal-50 px-3 py-1 text-xs font-medium text-teal-800">
        Rencana Tahap 6
      </span>
      <h1 className="mt-3 text-2xl font-bold text-slate-900">
        Tentang &amp; Transparansi Model
      </h1>
      <p className="mt-2 text-base leading-relaxed text-slate-600">
        Halaman ini akan mengambil metadata model dari endpoint{' '}
        <code>GET /api/v1/model-info</code> untuk menampilkan versi model, label kelas,
        metrik evaluasi, 10 fitur terpenting, serta keterbatasan model secara jujur.
      </p>
      <div className="mt-6">
        <Link
          to="/"
          className="inline-flex items-center rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          Kembali ke Beranda
        </Link>
      </div>
    </section>
  )
}
