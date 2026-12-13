import { useState } from 'react'
import { Link, Navigate } from 'react-router-dom'
import { RiskCard } from '../components/RiskCard'
import { ProbabilityBars } from '../components/ProbabilityBars'
import { FactorList } from '../components/FactorList'
import { HelpCard } from '../components/HelpCard'
import { Disclaimer } from '../components/Disclaimer'
import { RISK_LABELS } from '../lib/api'
import type { RiskLabel, ScreeningOutput } from '../lib/api'
import { useResultSession } from '../lib/result-session'
import { makeDemoResult } from '../lib/demo-result'

function ResultContent({ result, demo = false }: { result: ScreeningOutput; demo?: boolean }) {
  const { setResult } = useResultSession()
  const high = result.help_cta.show_prominent || result.risk_level === 'Berat / Kritis'
  return (
    <article className="mc-result-print space-y-6 py-8 sm:py-12">
      <header className="max-w-3xl">
        <p className="text-sm font-semibold text-[var(--accent)]">Ringkasan sesi MindCare</p>
        <h1 className="mc-h1 mt-2">Hasil skrining</h1>
        <p className="mt-3 text-[var(--text-body)]">
          Prototipe edukatif. Model belum divalidasi pada mahasiswa nyata dan tidak dapat
          digunakan untuk menentukan diagnosis maupun keputusan kesehatan.
        </p>
        {demo && <p className="mt-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm font-semibold text-amber-950">DEMO UI — seluruh angka dan faktor di halaman ini adalah ilustrasi, bukan hasil XGBoost.</p>}
      </header>
      <RiskCard level={result.risk_level} />
      {high && <HelpCard prominent />}
      <div className="grid gap-6 lg:grid-cols-2">
        <ProbabilityBars probabilities={result.probabilities} selected={result.risk_level} />
        <FactorList factors={result.top_factors} level={result.risk_level} />
      </div>
      <section className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-5 sm:p-6">
        <h2 className="mc-h2">Saran langkah berikutnya</h2>
        <p className="mt-2 text-sm text-[var(--text-body)]">Saran umum, bukan rekomendasi medis yang dipersonalisasi.</p>
        {result.recommendations.length > 0 ? (
          <ul className="mt-4 list-disc space-y-2 pl-5 text-[var(--text-body)]">
            {result.recommendations.map((r, i) => <li key={i}>{r}</li>)}
          </ul>
        ) : <p className="mt-3 text-sm">Saran tambahan belum tersedia. Sumber bantuan tetap dapat diakses.</p>}
      </section>
      {!high && <HelpCard />}
      <Disclaimer />
      <p className="text-sm text-[var(--text-muted)]">{result.disclaimer} · Versi model: {result.model_version}</p>
      <div className="mc-no-print flex flex-wrap gap-3">
        <Link to="/skrining" onClick={() => setResult(null)} className="mc-btn-primary mc-focus">Ulangi skrining</Link>
        <button type="button" onClick={() => window.print()} className="mc-btn-secondary mc-focus">Cetak / simpan ringkasan</button>
        <Link to="/" onClick={() => setResult(null)} className="mc-btn-secondary mc-focus">Kembali ke beranda</Link>
      </div>
      <p className="mc-no-print text-xs text-[var(--text-muted)]">Jika mencetak atau menyimpan ringkasan, pastikan perangkatmu aman. Hasil sesi tidak disimpan oleh frontend.</p>
    </article>
  )
}

export function Result() {
  const { result } = useResultSession()
  if (!result) return <Navigate to="/skrining" replace />
  return <ResultContent result={result} />
}

export function ResultDemo() {
  const [level, setLevel] = useState<RiskLabel>('Sedang')
  return (
    <>
      <div className="mc-no-print mt-6 rounded-lg border border-[var(--border-soft)] bg-[var(--bg-surface)] p-4">
        <label htmlFor="demo-level" className="block text-sm font-semibold">Pengujian UI lokal — pilih kategori contoh</label>
        <select id="demo-level" value={level} onChange={e => setLevel(e.target.value as RiskLabel)} className="mc-focus mt-2 min-h-[44px] w-full max-w-xs rounded-md border border-[var(--border-strong)] bg-white px-3">
          {RISK_LABELS.map(label => <option key={label}>{label}</option>)}
        </select>
      </div>
      <ResultContent result={makeDemoResult(level)} demo />
    </>
  )
}
