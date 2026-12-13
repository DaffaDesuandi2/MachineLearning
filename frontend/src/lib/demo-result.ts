import { RISK_LABELS } from './api'
import type { RiskLabel, ScreeningOutput } from './api'

export function makeDemoResult(level: RiskLabel): ScreeningOutput {
  const idx = RISK_LABELS.indexOf(level)
  const probabilities = Object.fromEntries(RISK_LABELS.map((label, i) =>
    [label, i === idx ? 0.7 : 0.1])) as ScreeningOutput['probabilities']
  return {
    request_id: 'demo-ui',
    risk_level: level,
    risk_index: idx,
    probabilities,
    top_factors: [
      { feature: 'skor_kecemasan_akademik', label: 'Kecemasan akademik', direction: 'meningkatkan', impact: 0.83 },
      { feature: 'durasi_tidur_harian_jam', label: 'Durasi tidur', direction: 'menurunkan', impact: 0.42 },
      { feature: 'frekuensi_keluhan_somatik_mingguan', label: 'Keluhan fisik mingguan', direction: 'meningkatkan', impact: 0.25 },
    ],
    recommendations: ['Contoh saran umum: cari dukungan dari orang yang dipercaya bila diperlukan.'],
    help_cta: { show_prominent: idx === 3 },
    model_version: 'DEMO',
    disclaimer: 'Data ilustrasi untuk pengujian UI, bukan prediksi model atau hasil kesehatan.',
  }
}
