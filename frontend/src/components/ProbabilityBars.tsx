import { RISK_LABELS } from '../lib/api'
import type { ScreeningOutput } from '../lib/api'

const percent = new Intl.NumberFormat('id-ID', { style: 'percent', maximumFractionDigits: 2 })

export function ProbabilityBars({ probabilities, selected }: {
  probabilities: ScreeningOutput['probabilities']
  selected: ScreeningOutput['risk_level']
}) {
  return (
    <section aria-labelledby="probability-heading" className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-5 sm:p-6">
      <h2 id="probability-heading" className="mc-h2">Distribusi skor model</h2>
      <p className="mt-2 text-sm text-[var(--text-body)]">
        Skor probabilitas keluaran model, bukan peluang medis yang terkalibrasi.
      </p>
      <div className="mt-5 space-y-4">
        {RISK_LABELS.map(label => (
          <div key={label}>
            <div className="flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
              <span className={label === selected ? 'font-semibold' : ''}>{label}{label === selected && ' (terpilih)'}</span>
              <span className="font-semibold tabular-nums">{percent.format(probabilities[label])}</span>
            </div>
            <div className="mt-2 h-3 overflow-hidden rounded-full bg-[var(--bg-surface)]" aria-hidden="true">
              <div className={`h-full rounded-full ${label === selected ? 'bg-[var(--accent)]' : 'bg-slate-400'}`}
                style={{ width: `${probabilities[label] * 100}%` }} />
            </div>
          </div>
        ))}
      </div>
    </section>
  )
}
