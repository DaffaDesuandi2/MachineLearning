import { Link } from 'react-router-dom'

export function About() {
  return (
    <section className="py-8 sm:py-12">
      <div className="max-w-2xl rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-6 sm:p-8">
        <p className="text-sm font-semibold text-[var(--accent)]">
          Segera hadir (Tahap 6)
        </p>
        <h1 className="mc-h1 mt-2">Tentang dan transparansi model</h1>
        <p className="mt-3 text-base leading-relaxed text-[var(--text-body)]">
          Halaman ini akan mengambil metadata model dari endpoint{' '}
          <code className="font-mono text-sm">GET /api/v1/model-info</code> untuk
          menampilkan versi model, label kelas, metrik evaluasi, sepuluh fitur terpenting,
          dan keterbatasan model secara jujur.
        </p>
        <div className="mt-6">
          <Link to="/" className="mc-btn-secondary mc-focus">
            Kembali ke Beranda
          </Link>
        </div>
      </div>
    </section>
  )
}
