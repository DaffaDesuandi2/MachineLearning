import { Link } from 'react-router-dom'
import { ArrowRight, HeartHandshake, ShieldCheck, Sparkles } from 'lucide-react'
import { Disclaimer } from '../components/Disclaimer'

/**
 * Halaman Beranda (/) yang memperkenalkan MindCare secara ramah dan non-klinis.
 */
export function Home() {
  return (
    <div className="space-y-6">
      <section className="rounded-2xl border border-teal-100 bg-white p-6 shadow-sm sm:p-8">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-teal-50 px-3 py-1 text-xs font-medium text-teal-800">
          <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
          Anonim &amp; Tanpa Login
        </span>

        <h1 className="mt-4 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
          Kenali Kondisi Kesehatan Mental Akademikmu Lebih Awal
        </h1>

        <p className="mt-3 text-base leading-relaxed text-slate-600">
          MindCare membantu mahasiswa melakukan refleksi dan skrining awal terhadap beban
          akademik, kebiasaan sehari-hari, serta tingkat risiko masalah kesehatan mental
          dalam waktu kurang dari 3 menit.
        </p>

        <div className="mt-6">
          <Disclaimer />
        </div>

        <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:items-center">
          <Link
            to="/skrining"
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-teal-700 px-6 py-3.5 text-base font-semibold text-white transition-colors hover:bg-teal-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700"
          >
            Mulai Skrining
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </Link>

          <Link
            to="/bantuan"
            className="inline-flex items-center justify-center rounded-xl border border-slate-300 bg-white px-5 py-3.5 text-base font-medium text-slate-700 transition-colors hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700"
          >
            Lihat Sumber Bantuan
          </Link>
        </div>
      </section>

      <section aria-label="Keunggulan dan privasi" className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-white p-5">
          <ShieldCheck className="h-6 w-6 text-teal-700" aria-hidden="true" />
          <h2 className="mt-3 text-base font-semibold text-slate-900">Privasi Terjaga</h2>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
            Tidak perlu nama, NIM, atau email. Jawaban hanya diproses sesaat di memori
            untuk menghitung hasil.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5">
          <Sparkles className="h-6 w-6 text-teal-700" aria-hidden="true" />
          <h2 className="mt-3 text-base font-semibold text-slate-900">Faktor Pendukung</h2>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
            Menampilkan tingkat keyakinan model serta 3 faktor utama yang paling berkaitan
            dengan hasil skriningmu.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5">
          <HeartHandshake className="h-6 w-6 text-teal-700" aria-hidden="true" />
          <h2 className="mt-3 text-base font-semibold text-slate-900">Langkah Lanjut</h2>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
            Dilengkapi saran praktis serta informasi kontak layanan konseling dan bantuan
            profesional.
          </p>
        </div>
      </section>
    </div>
  )
}
