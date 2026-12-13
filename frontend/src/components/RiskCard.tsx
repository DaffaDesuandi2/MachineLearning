import type { RiskLabel } from '../lib/api'

const styles: Record<RiskLabel, string> = {
  Minimal: 'border-teal-200 bg-teal-50 text-teal-950',
  Ringan: 'border-sky-200 bg-sky-50 text-sky-950',
  Sedang: 'border-amber-200 bg-amber-50 text-amber-950',
  'Berat / Kritis': 'border-orange-200 bg-orange-50 text-orange-950',
}

export function RiskCard({ level }: { level: RiskLabel }) {
  return (
    <section aria-label="Kategori keluaran model" className={`rounded-lg border p-5 sm:p-7 ${styles[level]}`}>
      <p className="text-sm font-semibold">Kategori keluaran model</p>
      <h2 className="mt-1 text-3xl font-bold tracking-tight">{level}</h2>
      <p className="mt-3 max-w-2xl text-sm leading-relaxed sm:text-base">
        Kategori ini menggambarkan pola yang dipelajari dari label dataset, bukan
        tingkat keparahan klinis atau penilaian risiko pribadi yang tervalidasi.
        Hasil rendah juga tidak menyingkirkan kemungkinan adanya masalah kesehatan mental.
      </p>
    </section>
  )
}
