interface DisclaimerProps {
  compact?: boolean
}

export function Disclaimer({ compact = false }: DisclaimerProps) {
  if (compact) {
    return (
      <p className="text-sm leading-relaxed text-[var(--text-body)]">
        <strong className="font-semibold text-[var(--text-main)]">Catatan:</strong> MindCare
        adalah alat skrining awal, bukan diagnosis medis atau psikologis.
      </p>
    )
  }

  return (
    <aside
      aria-label="Penafian skrining"
      className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm leading-relaxed text-amber-950"
    >
      <p className="font-semibold">Skrining awal, bukan diagnosis klinis</p>
      <p className="mt-1">
        Hasil dari aplikasi ini hanya memberi gambaran awal tingkat risiko berdasarkan pola
        jawabanmu, bukan pengganti pemeriksaan psikolog, psikiater, atau konselor kampus.
      </p>
    </aside>
  )
}
