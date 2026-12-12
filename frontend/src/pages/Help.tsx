import { AlertTriangle, Building2, PhoneCall } from 'lucide-react'
import { Link } from 'react-router-dom'

/**
 * Halaman Bantuan (/bantuan) berisi layanan konseling, darurat, dan tanda perlu segera mencari bantuan.
 */
export function Help() {
  return (
    <div className="space-y-6">
      <section className="rounded-2xl border border-teal-100 bg-white p-6 shadow-sm sm:p-8">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Sumber Bantuan &amp; Layanan Konseling
        </h1>
        <p className="mt-2 text-base leading-relaxed text-slate-600">
          Kamu tidak harus menghadapi tekanan akademik atau emosional sendirian. Berbicara
          dengan tenaga profesional atau konselor adalah langkah yang bijak dan aman.
        </p>

        <div className="mt-6 rounded-xl border border-rose-200 bg-rose-50 p-5 text-rose-950">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
            <div>
              <h2 className="text-base font-semibold">Situasi Darurat</h2>
              <p className="mt-1 text-sm leading-relaxed">
                Jika kamu sedang merasa ingin menyakiti diri sendiri, kehilangan kendali,
                atau berada dalam bahaya, segera hubungi layanan darurat nasional{' '}
                <strong>112</strong> atau <strong>119</strong>, datangi IGD rumah sakit
                terdekat, atau hubungi orang terpercaya sekarang.
              </p>
            </div>
          </div>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6">
          <div className="flex items-center gap-2 text-teal-800">
            <Building2 className="h-5 w-5" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-slate-900">
              Layanan Konseling Kampus
            </h2>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            Banyak perguruan tinggi menyediakan unit konseling mahasiswa gratis atau
            terjangkau melalui bagian kemahasiswaan maupun klinik kampus.
          </p>
          <div className="mt-4 rounded-xl bg-slate-50 p-3.5 text-sm text-slate-700">
            <p className="font-medium">Kontak Unit Konseling Kampus:</p>
            <p className="mt-1 text-slate-600">
              Lengkapi dengan nama unit, nomor resmi, dan jam layanan kampus timmu sebelum
              rilis.
            </p>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6">
          <div className="flex items-center gap-2 text-teal-800">
            <PhoneCall className="h-5 w-5" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-slate-900">
              Layanan Kesehatan Jiwa Resmi
            </h2>
          </div>
          <ul className="mt-3 space-y-2.5 text-sm leading-relaxed text-slate-600">
            <li>
              <strong>Puskesmas / RSUD / RSJ Terdekat:</strong> Menyediakan layanan poli
              psikologi atau psikiatri (dapat diakses dengan BPJS Kesehatan).
            </li>
            <li>
              <strong>Kementerian Kesehatan RI:</strong> Cek kanal layanan kesehatan jiwa
              resmi Kemenkes sebelum rilis untuk memastikan nomor &amp; jam operasional
              terbaru.
            </li>
            <li>
              <strong>Darurat Nasional:</strong> Hubungi <strong>112</strong> atau{' '}
              <strong>119</strong> untuk kondisi gawat darurat.
            </li>
          </ul>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6">
        <h2 className="text-lg font-semibold text-slate-900">
          Kapan Sebaiknya Mencari Bantuan Profesional?
        </h2>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-relaxed text-slate-600">
          <li>Keluhan sedih, cemas, atau hampa berlangsung terus-menerus lebih dari 2 minggu.</li>
          <li>Pola tidur dan makan terganggu parah hingga menghambat kuliah atau aktivitas harian.</li>
          <li>Muncul keluhan fisik berulang tanpa sebab medis yang jelas akibat stres berat.</li>
          <li>Merasa kewalahan, putus asa, atau menarik diri dari teman dan keluarga.</li>
        </ul>
        <div className="mt-5">
          <Link
            to="/skrining"
            className="inline-flex items-center rounded-xl bg-teal-700 px-5 py-2.5 text-sm font-medium text-white hover:bg-teal-800"
          >
            Kembali ke Skrining
          </Link>
        </div>
      </section>
    </div>
  )
}
