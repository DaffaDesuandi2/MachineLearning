import { Link } from 'react-router-dom'

export function Screening() {
  return (
    <section className="py-8 sm:py-12">
      <div className="max-w-2xl rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-6 sm:p-8">
        <p className="text-sm font-semibold text-[var(--accent)]">
          Segera hadir (Tahap 5)
        </p>
        <h1 className="mc-h1 mt-2">Form skrining MindCare</h1>
        <p className="mt-3 text-base leading-relaxed text-[var(--text-body)]">
          Halaman ini sedang disiapkan untuk kuesioner bertahap 4 langkah berisi 15 fitur
          aktif yang sesuai dengan skema <code className="font-mono text-sm">ScreeningInput</code>{' '}
          pada backend.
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
