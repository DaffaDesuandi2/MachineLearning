import type { FormFeature, ScreeningInput } from './api'

export const STEPS = [
  { title: 'Data umum', description: 'Konteks studi dan keseharian.', names: [
    'jenjang_dan_rumpun_studi', 'semester_studi', 'kondisi_tempat_tinggal', 'aktivitas_pekerjaan_sampingan',
  ] },
  { title: 'Akademik dan finansial', description: 'Beban studi dan pengeluaran.', names: [
    'indeks_prestasi_kumulatif_ipk', 'beban_sks_semester_ini', 'golongan_ukt', 'pengeluaran_bulanan_total_idr', 'skor_tekanan_finansial',
  ] },
  { title: 'Gaya hidup digital', description: 'Durasi layar dan tidur.', names: [
    'durasi_layar_harian_jam', 'durasi_tidur_harian_jam',
  ] },
  { title: 'Persepsi dan keluhan fisik', description: 'Isian skala contoh dan frekuensi mingguan.', names: [
    'skor_kecemasan_akademik', 'skor_tekanan_masa_depan_karir', 'skor_kesepian_dan_isolasi_sosial', 'frekuensi_keluhan_somatik_mingguan',
  ] },
]

const questions: Record<string, string> = {
  jenjang_dan_rumpun_studi: 'Apa rumpun program studi pada profil contoh?',
  semester_studi: 'Semester berapa?',
  kondisi_tempat_tinggal: 'Bagaimana kondisi tempat tinggal?',
  aktivitas_pekerjaan_sampingan: 'Apa aktivitas pekerjaan sampingan?',
  indeks_prestasi_kumulatif_ipk: 'Berapa IPK terakhir?',
  beban_sks_semester_ini: 'Berapa SKS yang diambil semester ini?',
  golongan_ukt: 'Apa golongan UKT?',
  pengeluaran_bulanan_total_idr: 'Berapa total pengeluaran per bulan (rupiah)?',
  skor_tekanan_finansial: 'Seberapa besar tekanan finansial (1–5)?',
  durasi_layar_harian_jam: 'Berapa jam durasi layar per hari?',
  durasi_tidur_harian_jam: 'Berapa jam durasi tidur per hari?',
  skor_kecemasan_akademik: 'Seberapa besar kecemasan akademik (1–5)?',
  skor_tekanan_masa_depan_karir: 'Seberapa besar tekanan mengenai masa depan dan karier (1–5)?',
  skor_kesepian_dan_isolasi_sosial: 'Seberapa besar kesepian dan isolasi sosial (1–5)?',
  frekuensi_keluhan_somatik_mingguan: 'Dalam seminggu, berapa hari terdapat keluhan fisik?',
}
export const questionFor = (feature: FormFeature) => questions[feature.name] ?? feature.display
export const isScale = (f: FormFeature) => f.type === 'numeric' && f.dtype === 'int' && f.min === 1 && f.max === 5 && f.name.startsWith('skor_')
export type Answers = Record<string, string>
export type Errors = Record<string, string>

export function groupFeatures(features: FormFeature[]): FormFeature[][] {
  const names = STEPS.flatMap(s => s.names)
  const byName = new Map(features.map(f => [f.name, f]))
  if (byName.size !== features.length || features.length !== names.length || names.some(n => !byName.has(n))) {
    throw new Error('Skema model berubah. Tim perlu menyelaraskan formulir dengan metadata.')
  }
  return STEPS.map(s => s.names.map(n => byName.get(n)!))
}

export function fieldError(feature: FormFeature, raw: string | undefined): string | undefined {
  if (raw === undefined || raw.trim() === '') return 'Isian ini wajib diisi.'
  if (feature.type === 'categorical') return feature.values.includes(raw) ? undefined : 'Pilih salah satu pilihan yang tersedia.'
  const value = Number(raw)
  if (!Number.isFinite(value)) return 'Masukkan angka yang valid.'
  if (feature.dtype === 'int' && !Number.isInteger(value)) return 'Masukkan bilangan bulat.'
  if (value < feature.min || value > feature.max) return `Nilai harus antara ${feature.min.toLocaleString('id-ID')} dan ${feature.max.toLocaleString('id-ID')}.`
}

export function validateFields(features: FormFeature[], answers: Answers): Errors {
  const errors: Errors = {}
  for (const f of features) {
    const message = fieldError(f, answers[f.name])
    if (message) errors[f.name] = message
  }
  return errors
}

export function buildPayload(features: FormFeature[], answers: Answers): ScreeningInput {
  if (Object.keys(validateFields(features, answers)).length) throw new Error('Isian tidak lengkap atau tidak valid.')
  return Object.fromEntries(features.map(f => [f.name, f.type === 'numeric' ? Number(answers[f.name]) : answers[f.name]]))
}
