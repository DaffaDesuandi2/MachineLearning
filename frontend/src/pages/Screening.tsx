import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ApiError, getFormSchema, submitScreening } from '../lib/api'
import type { FormFeature } from '../lib/api'
import { useResultSession } from '../lib/result-session'
import { STEPS, buildPayload, fieldError, groupFeatures, isScale, questionFor, validateFields } from '../lib/screening-form'
import type { Answers, Errors } from '../lib/screening-form'

const inputClass = 'mc-focus min-h-[44px] w-full rounded-md border border-[var(--border-strong)] bg-white px-3 py-2 text-[var(--text-main)]'

function Field({ feature, value, error, onChange }: {
  feature: FormFeature; value: string; error?: string; onChange: (value: string) => void
}) {
  const id = `field-${feature.name}`
  const hint = `${id}-hint`
  const err = `${id}-error`
  const description = error ? `${hint} ${err}` : hint
  const scale = isScale(feature)
  return (
    <div className="min-w-0 space-y-2">
      <label htmlFor={id} className="block font-semibold text-[var(--text-main)]">{questionFor(feature)}</label>
      <p id={hint} className="text-sm text-[var(--text-muted)]">
        {feature.type === 'categorical' ? 'Pilih satu jawaban.' : scale
          ? 'Skala ilustrasi: 1 = sangat rendah, 5 = sangat tinggi. Bukan instrumen klinis tervalidasi.'
          : `Rentang data model: ${feature.min.toLocaleString('id-ID')}–${feature.max.toLocaleString('id-ID')}.`}
      </p>
      {feature.type === 'categorical' ? (
        <select id={id} required value={value} onChange={e => onChange(e.target.value)}
          aria-invalid={!!error} aria-describedby={description} className={inputClass}>
          <option value="">Pilih jawaban</option>
          {feature.values.map(v => <option key={v} value={v}>{v}</option>)}
        </select>
      ) : scale ? (
        <select id={id} required value={value} onChange={e => onChange(e.target.value)}
          aria-invalid={!!error} aria-describedby={description} className={inputClass}>
          <option value="">Pilih skor</option>
          {[1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n}</option>)}
        </select>
      ) : (
        <input id={id} required type="number" inputMode={feature.dtype === 'int' ? 'numeric' : 'decimal'}
          step={feature.dtype === 'int' ? 1 : 'any'} min={feature.min} max={feature.max}
          value={value} onChange={e => onChange(e.target.value)} aria-invalid={!!error}
          aria-describedby={description} className={inputClass} />
      )}
      {error && <p id={err} className="text-sm font-medium text-amber-950">{error}</p>}
    </div>
  )
}

export function Screening() {
  const navigate = useNavigate()
  const { setResult } = useResultSession()
  const [groups, setGroups] = useState<FormFeature[][] | null>(null)
  const [schemaError, setSchemaError] = useState('')
  const [reload, setReload] = useState(0)
  const [consent, setConsent] = useState(false)
  const [started, setStarted] = useState(false)
  const [step, setStep] = useState(0)
  const [answers, setAnswers] = useState<Answers>({})
  const [errors, setErrors] = useState<Errors>({})
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const lock = useRef(false)
  const active = useRef(false)
  const heading = useRef<HTMLHeadingElement>(null)
  const errorField = useRef<string | null>(null)

  useEffect(() => {
    active.current = true
    setResult(null)
    return () => { active.current = false }
  }, [setResult])

  useEffect(() => {
    let current = true
    getFormSchema().then(schema => {
      const grouped = groupFeatures(schema.features)
      if (current) setGroups(grouped)
    }).catch((e: unknown) => {
      if (current) setSchemaError(e instanceof Error ? e.message : 'Gagal memuat formulir.')
    })
    return () => { current = false }
  }, [reload])

  useEffect(() => {
    if (started) heading.current?.focus()
  }, [step, started])
  useEffect(() => {
    if (errorField.current) {
      document.getElementById(`field-${errorField.current}`)?.focus()
      errorField.current = null
    }
  }, [errors, step])

  function change(feature: FormFeature, value: string) {
    setAnswers(old => ({ ...old, [feature.name]: value }))
    setErrors(old => {
      if (!(feature.name in old)) return old
      const next = { ...old }
      const problem = fieldError(feature, value)
      if (problem) next[feature.name] = problem
      else delete next[feature.name]
      return next
    })
    setMessage('')
  }

  function reset() {
    setAnswers({}); setErrors({}); setStep(0); setMessage(''); setStarted(false); setConsent(false); setResult(null)
  }

  async function advance(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!groups || !consent || !started || lock.current) return
    const last = step === STEPS.length - 1
    const all = groups.flat()
    const invalid = validateFields(last ? all : groups[step], answers)
    const first = Object.keys(invalid)[0]
    if (first) {
      errorField.current = first
      setErrors(invalid)
      setMessage('Lengkapi atau perbaiki isian yang ditandai.')
      const index = groups.findIndex(group => group.some(f => f.name === first))
      if (index >= 0) setStep(index)
      return
    }
    setErrors({}); setMessage('')
    if (!last) { setStep(n => n + 1); return }
    lock.current = true
    setBusy(true)
    try {
      const result = await submitScreening(buildPayload(all, answers))
      if (!active.current) return
      setAnswers({})
      setResult(result)
      navigate('/hasil', { replace: true })
    } catch (e: unknown) {
      if (!active.current) return
      setMessage(e instanceof ApiError ? e.message : 'Pengiriman gagal. Silakan coba lagi.')
      if (e instanceof ApiError && e.kind === 'validation') {
        const known = Object.fromEntries(e.fields.filter(f => all.some(x => x.name === f.field)).map(f => [f.field, f.message]))
        setErrors(known)
        const first = Object.keys(known)[0]
        if (first) {
          errorField.current = first
          const index = groups.findIndex(g => g.some(f => f.name === first))
          if (index >= 0) setStep(index)
        }
      }
    } finally {
      lock.current = false
      if (active.current) setBusy(false)
    }
  }

  return (
    <section className="mx-auto max-w-3xl space-y-6 py-8 sm:py-12">
      <header>
        <p className="text-sm font-semibold text-[var(--accent)]">MindCare · Prototipe edukatif</p>
        <h1 className="mc-h1 mt-2">Form skrining MindCare</h1>
        <p className="mt-3 text-[var(--text-body)]">Empat langkah, 15 isian. Gunakan profil fiktif untuk mendemonstrasikan model.</p>
      </header>
      <aside className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm leading-relaxed text-amber-950">
        <strong>Bukan diagnosis atau penilaian risiko pribadi.</strong> Model belum tervalidasi secara klinis.
        Jangan gunakan hasil untuk keputusan kesehatan. Jika membutuhkan bantuan, hubungi tenaga profesional.
        Definisi skala psikologis dataset belum terverifikasi.
      </aside>
      {schemaError ? (
        <div role="alert" className="space-y-3 rounded-lg border border-[var(--border-soft)] bg-white p-5">
          <p>{schemaError}</p>
          <button className="mc-btn-secondary mc-focus" type="button" onClick={() => { setSchemaError(''); setGroups(null); setReload(n => n + 1) }}>Coba lagi</button>
        </div>
      ) : !groups ? <p role="status">Memuat formulir dari backend…</p> : !started ? (
        <div className="space-y-4 rounded-lg border border-[var(--border-soft)] bg-white p-5 sm:p-6">
          <h2 className="mc-h2">Sebelum memulai</h2>
          <p className="text-[var(--text-body)]">Jawaban dikirim ke backend untuk prediksi. Form tidak menyimpan jawaban ke localStorage atau sessionStorage. Jangan masukkan identitas maupun data kesehatan pribadi.</p>
          <label className="flex items-start gap-3">
            <input type="checkbox" checked={consent} onChange={e => setConsent(e.target.checked)} className="mc-focus mt-1 h-5 w-5 accent-[var(--accent)]" />
            <span>Saya memahami keterbatasan model dan akan menggunakan data contoh.</span>
          </label>
          <button type="button" disabled={!consent} onClick={() => setStarted(true)} className="mc-btn-primary mc-focus disabled:opacity-50">Mulai mengisi</button>
          <Link to="/privasi" className="mc-focus block text-sm text-[var(--accent)] underline">Baca informasi privasi</Link>
        </div>
      ) : (
        <>
          <div className="space-y-2">
            <div className="flex justify-between gap-2 text-sm"><span>Langkah {step + 1} dari {STEPS.length}</span><span>{Object.keys(answers).filter(k => answers[k]?.trim()).length}/15 terisi</span></div>
            <progress aria-label="Kemajuan langkah" value={step + 1} max={STEPS.length} className="h-3 w-full accent-[var(--accent)]" />
            <ol className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
              {STEPS.map((s, i) => <li key={s.title} aria-current={step === i ? 'step' : undefined} className={`rounded-md p-2 ${step === i ? 'bg-[var(--accent-soft)] font-semibold text-[var(--accent)]' : 'bg-[var(--bg-surface)]'}`}>{i + 1}. {s.title}</li>)}
            </ol>
          </div>
          <form noValidate onSubmit={advance} className="space-y-6 rounded-lg border border-[var(--border-soft)] bg-white p-5 sm:p-6">
            <div>
              <h2 ref={heading} tabIndex={-1} className="mc-h2">{STEPS[step].title}</h2>
              <p className="mt-1 text-sm text-[var(--text-muted)]">{STEPS[step].description}</p>
            </div>
            <fieldset disabled={busy} className="space-y-5">
              {groups[step].map(f => <Field key={f.name} feature={f} value={answers[f.name] ?? ''} error={errors[f.name]} onChange={v => change(f, v)} />)}
            </fieldset>
            {message && <p role="alert" className="rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-950">{message}</p>}
            {busy && <p role="status">Memproses prediksi model…</p>}
            <div className="flex flex-wrap justify-between gap-3">
              <button type="button" disabled={busy} onClick={() => { if (step === 0) setStarted(false); else setStep(n => n - 1); setMessage(''); setErrors({}) }} className="mc-btn-secondary mc-focus disabled:opacity-50">Kembali</button>
              <button type="submit" disabled={busy} className="mc-btn-primary mc-focus disabled:opacity-50">{busy ? 'Memproses…' : step === STEPS.length - 1 ? 'Kirim & lihat hasil' : 'Selanjutnya'}</button>
            </div>
            <button type="button" disabled={busy} onClick={reset} className="mc-focus text-sm text-[var(--accent)] underline disabled:opacity-50">Hapus semua jawaban</button>
          </form>
        </>
      )}
      <Link to="/bantuan" className="mc-focus text-sm text-[var(--accent)] underline">Lihat sumber bantuan profesional</Link>
    </section>
  )
}
