import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getFormSchema, getModelInfo } from '../lib/api'
import { formatMetric, METRICS, parseModelInfo } from '../lib/model-info'
import type { ModelInfo } from '../lib/model-info'

const panel = 'rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-5 sm:p-6'

export function About() {
  const [info, setInfo] = useState<ModelInfo | null>(null)
  const [featureCount, setFeatureCount] = useState<number | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let active = true
    // Tidak menyimpan data pengguna; hanya membaca metadata model.
    getModelInfo().then(parseModelInfo).then(data => {
      if (active) setInfo(data)
    }).catch(() => {
      if (active) setError('Informasi model belum dapat dimuat. Pastikan backend berjalan dan coba lagi.')
    }).finally(() => {
      if (active) setLoading(false)
    })
    getFormSchema().then(data => {
      if (active) setFeatureCount(data.features.length)
    }).catch(() => {
      if (active) setFeatureCount(null)
    })
    return () => { active = false }
  }, [attempt])

  function retry() {
    setInfo(null)
    setFeatureCount(null)
    setError('')
    setLoading(true)
    setAttempt(n => n + 1)
  }

  const scale = Math.max(0.00001, ...(info?.top10_features.map(f => Math.abs(f.importance)) ?? []))

  return (
    <article className="space-y-6 py-8 sm:py-12">
      <header className="max-w-3xl">
        <p className="text-sm font-semibold text-[var(--accent)]">Transparansi MindCare</p>
        <h1 className="mc-h1 mt-2">Tentang dan transparansi model</h1>
        <p className="mt-3 text-[var(--text-body)]">Kenali cara kerja model, hasil evaluasi, dan batas penggunaannya. MindCare adalah prototipe pembelajaran machine learning, bukan alat kesehatan yang tervalidasi.</p>
      </header>

      <aside className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm leading-relaxed text-amber-950">
        <strong>Hasil penelitian, bukan akurasi klinis.</strong> Angka evaluasi mengukur kesesuaian terhadap label dataset, bukan kemampuan mendiagnosis kondisi seseorang.
      </aside>

      {loading && <p role="status" className={panel}>Memuat informasi model dari backend…</p>}
      {error && <section role="alert" className={panel}>
        <h2 className="mc-h2">Informasi belum tersedia</h2>
        <p className="mt-2 text-[var(--text-body)]">{error}</p>
        <button type="button" className="mc-btn-secondary mc-focus mt-4" onClick={retry}>Coba lagi</button>
      </section>}

      {info && <>
        <section className={panel}>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="mc-h2">Ringkasan model</h2>
            <p className="rounded-md bg-[var(--accent-soft)] px-3 py-1 text-sm font-semibold text-[var(--accent)]">Versi {info.version}</p>
          </div>
          <dl className="mt-5 grid gap-4 sm:grid-cols-3">
            {[
              ['Model utama', 'XGBoost'],
              ['Model pembanding', 'Random Forest'],
              ['Jenis pembelajaran', 'Klasifikasi multikelas'],
              ['Fitur input aktif', featureCount === null ? 'Belum tersedia' : String(featureCount)],
              ['Jumlah kelas', String(info.labels.length)],
              ['Sumber metrik', 'Test set (metadata model)'],
            ].map(([label,value]) => <div key={label} className="rounded-md bg-[var(--bg-surface)] p-4">
              <dt className="text-sm text-[var(--text-muted)]">{label}</dt>
              <dd className="mt-1 font-semibold">{value}</dd>
            </div>)}
          </dl>
          <p className="mt-5 text-sm font-semibold">Kategori label dataset</p>
          <ul className="mt-2 flex flex-wrap gap-2">
            {info.labels.map(label => <li key={label} className="rounded-md border border-[var(--border-soft)] px-3 py-1 text-sm">{label}</li>)}
          </ul>
        </section>

        {info.version === '1.0.0' && <section className={panel}>
          <h2 className="mc-h2">Dataset dan metode penelitian</h2>
          <p className="mt-3 text-[var(--text-body)]">Menurut MODEL_CARD.md versi 1.0.0, data bersumber dari dataset Indonesia Kesehatan Mental Gen Z Akademik 2026 (Kaggle). Asal data dan proses pelabelan belum terverifikasi sepenuhnya.</p>
          <dl className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[['Total baris', '10.000'], ['Training', '8.000 (80%)'], ['Testing', '2.000 (20%)'], ['Validasi', '5-fold CV']].map(([k,v]) => <div className="rounded-md bg-[var(--bg-surface)] p-3" key={k}>
              <dt className="text-xs text-[var(--text-muted)]">{k}</dt><dd className="mt-1 font-semibold">{v}</dd>
            </div>)}
          </dl>
          <p className="mt-4 text-sm text-[var(--text-body)]">Model memakai preprocessing (imputasi dan one-hot encoding) bersama classifier. Pemilihan XGBoost dilakukan dari cross-validation; test set digunakan untuk evaluasi akhir. Kolom yang mengandung bocoran label tidak digunakan sebagai input utama.</p>
          <p className="mt-2 text-xs text-[var(--text-muted)]">Informasi metode ini adalah dokumentasi tetap versi 1.0.0; metrik di bawah dimuat langsung dari API.</p>
        </section>}

        <section className={panel}>
          <h2 className="mc-h2">Performa pada data pengujian</h2>
          <p className="mt-2 text-sm text-[var(--text-body)]">Perbandingan dua model pada test set yang sama. Macro-F1 dan recall kelas Berat / Kritis menjadi perhatian utama.</p>
          <div className="mt-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
            {METRICS.slice(0,4).map(m => <div key={m.key} className="rounded-lg border border-[var(--border-soft)] p-3 sm:p-4">
              <p className="text-sm text-[var(--text-muted)]">{m.label}</p>
              <p className="mt-2 text-xl font-bold tabular-nums text-[var(--accent)] sm:text-2xl">{formatMetric(info.metrics_test.xgboost[m.key], m.percent)}</p>
              <p className="mt-1 text-xs text-[var(--text-muted)]">XGBoost</p>
            </div>)}
          </div>
          <div className="mt-6 space-y-4">
            {METRICS.slice(0,4).map(m => <div key={m.key}>
              <p className="text-sm font-semibold">{m.label}</p>
              {(['xgboost','random_forest'] as const).map((name,i) => {
                const value = info.metrics_test[name][m.key] ?? 0
                return <div key={name} className="mt-2 grid grid-cols-[6.5rem_minmax(0,1fr)_4.5rem] items-center gap-2 text-xs sm:grid-cols-[8rem_minmax(0,1fr)_5rem] sm:text-sm">
                  <span>{i === 0 ? 'XGBoost' : 'Random Forest'}</span>
                  <div aria-hidden="true" className="h-3 overflow-hidden rounded-full bg-[var(--bg-surface)]">
                    <div className={i === 0 ? 'h-full rounded-full bg-[var(--accent)]' : 'h-full rounded-full bg-slate-500'} style={{width: `${value * 100}%`}} />
                  </div>
                  <span className="text-right tabular-nums">{formatMetric(value,m.percent)}</span>
                </div>
              })}
            </div>)}
          </div>
          <details className="mt-6 border-t border-[var(--border-soft)] pt-4">
            <summary className="mc-focus font-semibold text-[var(--accent)]">Lihat seluruh metrik dan penjelasan</summary>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[420px] text-left text-sm">
                <caption className="sr-only">Perbandingan metrik XGBoost dan Random Forest</caption>
                <thead className="border-b border-[var(--border-soft)]">
                  <tr><th scope="col" className="py-2 pr-3">Metrik</th><th scope="col" className="px-2 py-2 text-right">XGBoost</th><th scope="col" className="pl-2 py-2 text-right">Random Forest</th></tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-soft)]">
                  {METRICS.map(m => <tr key={m.key}>
                    <th scope="row" className="py-3 pr-3 font-medium">{m.label}<span className="mt-1 block text-xs font-normal text-[var(--text-muted)]">{m.desc}</span></th>
                    <td className="px-2 py-3 text-right tabular-nums">{formatMetric(info.metrics_test.xgboost[m.key],m.percent)}</td>
                    <td className="pl-2 py-3 text-right tabular-nums">{formatMetric(info.metrics_test.random_forest[m.key],m.percent)}</td>
                  </tr>)}
                </tbody>
              </table>
            </div>
          </details>
        </section>

        <section className={panel}>
          <h2 className="mc-h2">Sepuluh fitur terpenting</h2>
          <p className="mt-2 text-sm text-[var(--text-body)]">
            {info.version === '1.0.0' ? 'Permutation importance: penurunan Macro-F1 ketika nilai fitur diacak, dihitung out-of-fold pada data training sesuai metadata versi 1.0.0.' : 'Skor kepentingan fitur yang dilaporkan oleh API; metode pengukuran dapat berbeda antarversi.'}
            {' '}Panjang bar relatif terhadap magnitudo skor terbesar; angka bukan persentase kontribusi maupun bukti sebab-akibat.
          </p>
          {info.top10_features.length === 0 ? <p className="mt-4 text-sm">Informasi fitur belum tersedia.</p> :
            <ol className="mt-5 space-y-4">
              {info.top10_features.map((f,i) => <li key={f.feature}>
                <div className="flex items-baseline justify-between gap-3 text-sm">
                  <span className="min-w-0 break-words">{i+1}. {f.display}</span>
                  <span className="shrink-0 font-semibold tabular-nums">{formatMetric(f.importance,false)}</span>
                </div>
                <div aria-hidden="true" className="mt-2 h-3 overflow-hidden rounded-full bg-[var(--bg-surface)]">
                  <div className={f.importance < 0 ? 'h-full rounded-full bg-slate-500' : 'h-full rounded-full bg-[var(--accent)]'} style={{width: `${Math.abs(f.importance)/scale*100}%`}} />
                </div>
              </li>)}
            </ol>}
        </section>

        <section className={panel}>
          <h2 className="mc-h2">Keterbatasan model</h2>
          <ul className="mt-4 list-disc space-y-3 pl-5 text-[var(--text-body)]">
            {info.limitations.map((item,i) => <li key={i}>{item}</li>)}
          </ul>
          <p className="mt-4 text-sm font-medium">Jangan gunakan keluaran model untuk diagnosis, keputusan akademik, atau keputusan kesehatan. Informasi bantuan profesional tetap relevan terlepas dari kategori hasil.</p>
        </section>
        <p className="text-xs text-[var(--text-muted)]">Sumber metrik, label, versi, fitur terpenting dan batasan: GET /api/v1/model-info. Jumlah fitur: GET /api/v1/form-schema.</p>
      </>}

      <div className="flex flex-wrap gap-3">
        <Link to="/" className="mc-btn-secondary mc-focus">Kembali ke Beranda</Link>
        <Link to="/bantuan" className="mc-btn-secondary mc-focus">Sumber Bantuan</Link>
        <Link to="/privasi" className="mc-btn-secondary mc-focus">Kebijakan Privasi</Link>
      </div>
    </article>
  )
}
