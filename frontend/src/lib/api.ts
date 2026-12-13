export const RISK_LABELS = ['Minimal', 'Ringan', 'Sedang', 'Berat / Kritis'] as const
export type RiskLabel = (typeof RISK_LABELS)[number]
export type ScreeningInput = Record<string, string | number>

export interface Factor {
  feature: string
  label: string
  direction: 'meningkatkan' | 'menurunkan'
  impact: number
}

export interface ScreeningOutput {
  request_id: string
  risk_level: RiskLabel
  risk_index: number
  probabilities: Record<RiskLabel, number>
  top_factors: Factor[]
  recommendations: string[]
  help_cta: { show_prominent: boolean }
  model_version: string
  disclaimer: string
}

export type FormFeature =
  | { name: string; display: string; type: 'numeric'; dtype?: 'int' | 'float'; min: number; max: number; unit?: string }
  | { name: string; display: string; type: 'categorical'; values: string[] }

export interface FormSchema { features: FormFeature[] }
export interface ValidationIssue { field: string; message: string }
export type ApiErrorKind = 'validation' | 'rate_limited' | 'unavailable' | 'network' | 'server'

export class ApiError extends Error {
  readonly kind: ApiErrorKind
  readonly fields: ValidationIssue[]
  constructor(kind: ApiErrorKind, message: string, fields: ValidationIssue[] = []) {
    super(message)
    this.name = 'ApiError'
    this.kind = kind
    this.fields = fields
  }
}

const BASE = (import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1').replace(/\/+$/, '')

function object(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown> : null
}

function isFactor(value: unknown): value is Factor {
  const v = object(value)
  return !!v && typeof v.feature === 'string' && typeof v.label === 'string'
    && (v.direction === 'meningkatkan' || v.direction === 'menurunkan')
    && typeof v.impact === 'number' && Number.isFinite(v.impact) && v.impact >= 0
}

export function isScreeningOutput(value: unknown): value is ScreeningOutput {
  const v = object(value)
  if (!v) return false
  const probabilities = object(v.probabilities)
  const help = object(v.help_cta)
  if (!probabilities || !help || typeof help.show_prominent !== 'boolean') return false
  if (typeof v.risk_index !== 'number' || !Number.isInteger(v.risk_index)
      || v.risk_index < 0 || v.risk_index >= RISK_LABELS.length
      || RISK_LABELS[v.risk_index] !== v.risk_level) return false
  if (Object.keys(probabilities).length !== RISK_LABELS.length
      || !RISK_LABELS.every(label => {
        const p = probabilities[label]
        return typeof p === 'number' && Number.isFinite(p) && p >= 0 && p <= 1
      })) return false
  const sum = RISK_LABELS.reduce((acc, label) => acc + (probabilities[label] as number), 0)
  return Math.abs(sum - 1) <= 0.002
    && typeof v.request_id === 'string' && typeof v.model_version === 'string'
    && typeof v.disclaimer === 'string'
    && Array.isArray(v.top_factors) && v.top_factors.every(isFactor)
    && Array.isArray(v.recommendations) && v.recommendations.every(r => typeof r === 'string')
}

function validationIssues(body: unknown): ValidationIssue[] {
  const v = object(body)
  if (!v) return []
  const list = Array.isArray(v.fields) ? v.fields : Array.isArray(v.detail) ? v.detail : []
  return list.flatMap(item => {
    const row = object(item)
    if (!row) return []
    const field = typeof row.field === 'string' ? row.field
      : Array.isArray(row.loc) ? row.loc.filter(x => x !== 'body').join('.') : ''
    return field ? [{ field, message: 'Periksa kembali nilai isian ini.' }] : []
  })
}

async function request(path: string, init?: RequestInit): Promise<unknown> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, { ...init, cache: 'no-store' })
  } catch {
    throw new ApiError('network', 'Tidak dapat menghubungi layanan. Periksa koneksi dan coba lagi.')
  }
  if (res.status === 422) {
    const body: unknown = await res.json().catch(() => null)
    throw new ApiError('validation', 'Beberapa isian perlu diperiksa kembali.', validationIssues(body))
  }
  if (res.status === 429) throw new ApiError('rate_limited', 'Terlalu banyak permintaan. Coba lagi nanti.')
  if (res.status === 503) throw new ApiError('unavailable', 'Layanan sedang tidak tersedia. Coba lagi nanti.')
  if (!res.ok) throw new ApiError('server', 'Terjadi kendala pada layanan. Coba lagi nanti.')
  try {
    return await res.json()
  } catch {
    throw new ApiError('server', 'Respons layanan tidak dapat dibaca.')
  }
}

export async function submitScreening(payload: ScreeningInput): Promise<ScreeningOutput> {
  const data = await request('/screening', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!isScreeningOutput(data)) throw new ApiError('server', 'Format hasil tidak sesuai dengan kontrak model.')
  return data
}

export async function getFormSchema(): Promise<FormSchema> {
  const data = object(await request('/form-schema'))
  if (!data || !Array.isArray(data.features)) throw new ApiError('server', 'Skema formulir tidak tersedia.')
  const features = data.features
  const valid = features.length > 0 && features.every(item => {
    const f = object(item)
    if (!f || typeof f.name !== 'string' || typeof f.display !== 'string') return false
    if (f.type === 'numeric') return typeof f.min === 'number' && typeof f.max === 'number' && Number.isFinite(f.min) && Number.isFinite(f.max) && f.min <= f.max
    return f.type === 'categorical' && Array.isArray(f.values) && f.values.length > 0 && f.values.every(x => typeof x === 'string')
  })
  if (!valid) throw new ApiError('server', 'Format skema formulir tidak sesuai.')
  return { features: features as FormFeature[] }
}

export function getModelInfo(): Promise<unknown> {
  return request('/model-info')
}
