import { DatabaseZap, Lock, ServerOff } from 'lucide-react'
import { Link } from 'react-router-dom'

/**
 * Halaman Privasi (/privasi) menjelaskan kebijakan nol penyimpanan data (stateless).
 */
export function Privacy() {
  return (
    <div className="space-y-6">
      <section className="rounded-2xl border border-teal-100 bg-white p-6 shadow-sm sm:p-8">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Kebijakan Privasi MindCare
        </h1>
        <p className="mt-2 text-base leading-relaxed text-slate-600">
          Data kondisi kesehatan mental termasuk kategori informasi sensitif. Oleh karena
          itu, MindCare dirancang dengan prinsip <strong>zero data retention</strong>.
        </p>

        <div className="mt-6 grid gap-4 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <Lock className="h-5 w-5 text-teal-700" aria-hidden="true" />
            <h2 className="mt-2.5 text-base font-semibold text-slate-900">Tanpa Identitas</h2>
            <p className="mt-1 text-sm text-slate-600">
              Aplikasi tidak memerlukan akun dan tidak meminta nama, NIM, email, atau asal
              kampus.
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <ServerOff className="h-5 w-5 text-teal-700" aria-hidden="true" />
            <h2 className="mt-2.5 text-base font-semibold text-slate-900">
              Tidak Disimpan di Server
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              Jawaban kuesioner hanya diproses sesaat di memori server untuk menghitung hasil
              prediksi dan tidak ditulis ke database ataupun file log.
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <DatabaseZap className="h-5 w-5 text-teal-700" aria-hidden="true" />
            <h2 className="mt-2.5 text-base font-semibold text-slate-900">
              Tidak Disimpan di Browser
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              Isian form hanya berada sementara di state React selama sesi berlangsung dan
              tidak disimpan ke localStorage.
            </p>
          </div>
        </div>

        <div className="mt-6 rounded-xl border border-teal-100 bg-teal-50/70 p-4 text-sm leading-relaxed text-slate-700">
          <p className="font-semibold text-teal-950">Catatan Teknis Log Server</p>
          <p className="mt-1">
            Untuk pemantauan keandalan sistem, server hanya mencatat informasi teknis
            minimal berupa waktu permintaan, kode status HTTP, indeks kelas hasil, dan{' '}
            <code>request_id</code> acak—tanpa menyertakan isi jawaban kamu.
          </p>
        </div>

        <div className="mt-6">
          <Link
            to="/skrining"
            className="inline-flex items-center rounded-xl bg-teal-700 px-5 py-2.5 text-sm font-medium text-white hover:bg-teal-800"
          >
            Mulai Skrining Anonim
          </Link>
        </div>
      </section>
    </div>
  )
}
