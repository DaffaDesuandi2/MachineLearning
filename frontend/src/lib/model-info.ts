export const METRICS = [
  { key: 'accuracy', label: 'Accuracy', desc: 'Proporsi prediksi yang sesuai label dataset.', percent: true },
  { key: 'macro_f1', label: 'Macro-F1', desc: 'Rata-rata F1 tiap kelas dengan bobot sama.', percent: false },
  { key: 'recall_high', label: 'Recall Berat / Kritis', desc: 'Proporsi label Berat / Kritis yang berhasil dikenali.', percent: true },
  { key: 'precision_high', label: 'Precision Berat / Kritis', desc: 'Proporsi prediksi Berat / Kritis yang sesuai label.', percent: true },
  { key: 'weighted_f1', label: 'Weighted-F1', desc: 'F1 berbobot jumlah data tiap kelas.', percent: false },
  { key: 'balanced_accuracy', label: 'Balanced accuracy', desc: 'Rata-rata recall seluruh kelas.', percent: true },
  { key: 'qwk', label: 'Quadratic weighted kappa', desc: 'Kesepakatan label ordinal dengan penalti untuk selisih kelas.', percent: false },
  { key: 'roc_auc_ovr', label: 'ROC-AUC (OvR)', desc: 'Kemampuan membedakan kelas berdasarkan skor.', percent: false },
  { key: 'log_loss', label: 'Log loss', desc: 'Kesalahan probabilitas; lebih kecil lebih baik.', percent: false },
  { key: 'brier', label: 'Brier score', desc: 'Kesalahan kuadrat skor probabilitas; lebih kecil lebih baik.', percent: false },
] as const

export type MetricKey = (typeof METRICS)[number]['key']
type MetricSet = Partial<Record<MetricKey, number>>
export interface ModelInfo {
  version: string
  labels: string[]
  metrics_test: { xgboost: MetricSet; random_forest: MetricSet }
  top10_features: { feature: string; display: string; importance: number }[]
  limitations: string[]
}

function obj(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown> : null
}
function strings(value: unknown): value is string[] {
  return Array.isArray(value) && value.length > 0 && value.every(v => typeof v === 'string' && v.trim().length > 0)
}
function parseMetrics(value: unknown): MetricSet {
  const source = obj(value)
  if (!source) throw new Error('Metrik model tidak tersedia.')
  const result: MetricSet = {}
  for (const {key} of METRICS) {
    const v = source[key]
    if (v === undefined) continue
    if (typeof v !== 'number' || !Number.isFinite(v)
      || (key === 'qwk' ? v < -1 || v > 1 : v < 0)
      || (!['log_loss', 'brier', 'qwk'].includes(key) && v > 1)) {
      throw new Error('Format metrik model tidak sesuai.')
    }
    result[key] = v
  }
  for (const key of ['accuracy', 'macro_f1', 'recall_high', 'precision_high'] as const) {
    if (result[key] === undefined) throw new Error('Metrik utama belum lengkap.')
  }
  return result
}

export function parseModelInfo(value: unknown): ModelInfo {
  const data = obj(value)
  const metrics = obj(data?.metrics_test)
  if (!data || !metrics || typeof data.version !== 'string' || !data.version.trim()
    || !strings(data.labels) || new Set(data.labels).size !== data.labels.length
    || !strings(data.limitations) || !Array.isArray(data.top10_features)) {
    throw new Error('Format informasi model tidak sesuai.')
  }
  const factors = data.top10_features.map((item: unknown) => {
    const f = obj(item)
    if (!f || typeof f.feature !== 'string' || !f.feature.trim()
      || typeof f.display !== 'string' || !f.display.trim()
      || typeof f.importance !== 'number' || !Number.isFinite(f.importance)) {
      throw new Error('Format kepentingan fitur tidak sesuai.')
    }
    return { feature: f.feature, display: f.display, importance: f.importance }
  })
  if (new Set(factors.map(f => f.feature)).size !== factors.length) throw new Error('Fitur ganda pada informasi model.')
  return {
    version: data.version, labels: data.labels,
    metrics_test: { xgboost: parseMetrics(metrics.xgboost), random_forest: parseMetrics(metrics.random_forest) },
    top10_features: factors.sort((a,b) => b.importance - a.importance).slice(0,10),
    limitations: data.limitations,
  }
}

export function formatMetric(value: number | undefined, percent: boolean): string {
  if (value === undefined) return '—'
  return percent
    ? new Intl.NumberFormat('id-ID', { style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
    : value.toLocaleString('id-ID', { minimumFractionDigits: 4, maximumFractionDigits: 4 })
}
