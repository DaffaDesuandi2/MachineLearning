import type { Factor, RiskLabel } from '../lib/api'

export function FactorList({ factors, level }: { factors: Factor[]; level: RiskLabel }) {
  return (
    <section aria-labelledby="factors-heading" className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-5 sm:p-6">
      <h2 id="factors-heading" className="mc-h2">Faktor utama</h2>
      <p className="mt-2 text-sm text-[var(--text-body)]">
        Kontribusi terhadap skor model untuk kelas {level}, bukan faktor penyebab kondisi kesehatan.
      </p>
      {factors.length === 0 ? (
        <p className="mt-4 rounded-md bg-[var(--bg-surface)] p-3 text-sm text-[var(--text-body)]">
          Penjelasan faktor belum tersedia untuk hasil ini.
        </p>
      ) : (
        <ol className="mt-4 divide-y divide-[var(--border-soft)]">
          {factors.slice(0, 3).map((factor, i) => (
            <li key={factor.feature} className="flex gap-3 py-3">
              <span aria-hidden="true" className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[var(--accent-soft)] text-sm font-semibold text-[var(--accent)]">{i+1}</span>
              <div className="min-w-0">
                <p className="font-semibold break-words">{factor.label}</p>
                <p className="text-sm text-[var(--text-body)]">
                  {factor.direction === 'meningkatkan' ? 'Meningkatkan' : 'Menurunkan'} skor kelas terpilih · Magnitudo {factor.impact.toLocaleString('id-ID', { maximumFractionDigits: 3 })}
                </p>
              </div>
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}
