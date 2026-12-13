interface DisclaimerProps {
  compact?: boolean
}

export function Disclaimer({ compact = false }: DisclaimerProps) {
  if (compact) {
    return (
      <p className="text-sm leading-relaxed text-[var(--text-body)]">
        <strong className="font-semibold text-[var(--text-main)]">Catatan:</strong> MindCare
        adalah prototipe edukatif, belum tervalidasi secara klinis dan bukan alat diagnosis.
      </p>
    )
  }

  return (
    <aside
      aria-label="Penafian skrining"
      className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm leading-relaxed text-amber-950"
    >
      <p className="font-semibold">Prototipe edukatif, bukan diagnosis klinis</p>
      <p className="mt-1">
        Hasil merepresentasikan pola label dataset, bukan penilaian risiko pribadi yang tervalidasi. Gunakan profil fiktif untuk demo. Hubungi tenaga profesional untuk penilaian kesehatan.
      </p>
    </aside>
  )
}
