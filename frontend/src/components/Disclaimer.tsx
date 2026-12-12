import { AlertCircle } from 'lucide-react'

interface DisclaimerProps {
  compact?: boolean
}

/**
 * Menampilkan penafian bahwa MindCare adalah alat skrining awal, bukan diagnosis klinis.
 */
export function Disclaimer({ compact = false }: DisclaimerProps) {
  if (compact) {
    return (
      <p className="text-sm leading-relaxed text-slate-600">
        <strong>Penafian:</strong> MindCare adalah alat skrining awal berbasis machine
        learning, <strong>bukan diagnosis medis atau psikologis</strong>.
      </p>
    )
  }

  return (
    <aside
      aria-label="Penafian skrining"
      className="flex gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm leading-relaxed text-amber-950"
    >
      <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
      <div>
        <p className="font-semibold">Skrining Awal, Bukan Diagnosis</p>
        <p className="mt-1">
          Hasil dari aplikasi ini hanya merupakan gambaran awal tingkat risiko dan bukan
          pengganti evaluasi klinis. Untuk penilaian yang akurat, konsultasikan dengan
          psikolog, psikiater, atau konselor kampus.
        </p>
      </div>
    </aside>
  )
}
