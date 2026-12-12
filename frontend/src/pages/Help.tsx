import { Link } from 'react-router-dom'

export function Help() {
  return (
    <div className="divide-y divide-[var(--border-soft)]">
      <section className="py-8 sm:py-12">
        <h1 className="mc-h1">Sumber bantuan dan layanan konseling</h1>
        <p className="mt-3 max-w-2xl text-base leading-relaxed text-[var(--text-body)]">
          Kamu tidak harus menghadapi tekanan akademik atau emosional sendirian. Menghubungi
          konselor kampus atau tenaga kesehatan profesional adalah langkah yang aman.
        </p>

        <aside
          aria-label="Informasi situasi darurat"
          className="mt-6 rounded-lg border border-rose-300 bg-rose-50 p-5 text-rose-950"
        >
          <h2 className="text-base font-semibold">Jika sedang berada dalam situasi darurat</h2>
          <p className="mt-1.5 text-sm leading-relaxed">
            Bila kamu merasa ingin menyakiti diri sendiri, kehilangan kendali, atau berada
            dalam bahaya, segera hubungi layanan darurat nasional <strong>112</strong> atau{' '}
            <strong>119</strong>, datangi IGD rumah sakit terdekat, atau hubungi orang
            terpercaya sekarang.
          </p>
        </aside>
      </section>

      <section className="grid gap-6 py-8 sm:py-10 md:grid-cols-2">
        <div className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-6">
          <h2 className="text-lg font-semibold text-[var(--text-main)]">
            Layanan konseling kampus
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-[var(--text-body)]">
            Banyak perguruan tinggi menyediakan layanan konseling mahasiswa gratis atau
            terjangkau melalui unit kemahasiswaan atau klinik kampus.
          </p>
          <div className="mt-4 rounded-md border border-[var(--border-soft)] bg-[var(--bg-surface)] p-4 text-sm text-[var(--text-body)]">
            <p className="font-semibold text-[var(--text-main)]">
              Kontak resmi kampus (lengkapi sebelum rilis)
            </p>
            <p className="mt-1">
              Masukkan nama unit konseling, nomor kontak resmi, dan jam layanan kampusmu di
              bagian ini sebelum aplikasi dipakai pengguna.
            </p>
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-6">
          <h2 className="text-lg font-semibold text-[var(--text-main)]">
            Layanan kesehatan jiwa umum
          </h2>
          <dl className="mt-3 space-y-3 text-sm leading-relaxed text-[var(--text-body)]">
            <div>
              <dt className="font-semibold text-[var(--text-main)]">
                Puskesmas, RSUD, atau RSJ terdekat
              </dt>
              <dd className="mt-0.5">
                Menyediakan poli psikologi atau psikiatri dan dapat diakses menggunakan BPJS
                Kesehatan.
              </dd>
            </div>
            <div>
              <dt className="font-semibold text-[var(--text-main)]">
                Kanal resmi Kementerian Kesehatan RI
              </dt>
              <dd className="mt-0.5">
                Verifikasi nomor layanan kesehatan jiwa resmi Kemenkes dan jam operasionalnya
                langsung dari situs resmi sebelum rilis.
              </dd>
            </div>
            <div>
              <dt className="font-semibold text-[var(--text-main)]">
                Layanan darurat nasional
              </dt>
              <dd className="mt-0.5">Hubungi 112 atau 119 untuk kondisi gawat darurat.</dd>
            </div>
          </dl>
        </div>
      </section>

      <section className="py-8 sm:py-10">
        <h2 className="mc-h2">Tanda sebaiknya segera mencari bantuan profesional</h2>
        <ul className="mt-4 list-disc space-y-2 pl-5 text-sm leading-relaxed text-[var(--text-body)] sm:text-base">
          <li>Perasaan sedih, cemas, atau hampa berlangsung terus-menerus lebih dari dua minggu.</li>
          <li>Pola tidur atau makan terganggu parah hingga menghambat kuliah dan aktivitas harian.</li>
          <li>Muncul keluhan fisik berulang akibat tekanan berat tanpa sebab medis yang jelas.</li>
          <li>Merasa kewalahan, putus asa, atau mulai menarik diri dari lingkungan sekitar.</li>
        </ul>

        <div className="mt-6">
          <Link to="/skrining" className="mc-btn-primary mc-focus">
            Kembali ke Skrining
          </Link>
        </div>
      </section>
    </div>
  )
}
