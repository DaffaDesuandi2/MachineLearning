import { Link } from 'react-router-dom'

export function Help() {
  return (
    <div className="divide-y divide-[var(--border-soft)]">
      <section className="py-8 sm:py-12">
        <h1 className="mc-h1">Sumber bantuan dan layanan konseling</h1>
        <p className="mt-3 max-w-2xl text-base leading-relaxed text-[var(--text-body)]">
          Dukungan profesional dapat dicari kapan saja, tanpa bergantung pada hasil model MindCare.
        </p>

        <aside
          aria-label="Informasi situasi darurat"
          className="mt-6 rounded-lg border border-rose-300 bg-rose-50 p-5 text-rose-950"
        >
          <h2 className="text-base font-semibold">Jika sedang berada dalam situasi darurat</h2>
          <p className="mt-1.5 text-sm leading-relaxed">
            Bila kamu merasa ingin menyakiti diri sendiri, kehilangan kendali, atau berada
            dalam bahaya, segera hubungi layanan darurat medis <strong>119</strong> atau <strong>112</strong> jika tersedia di daerahmu. Datangi IGD rumah sakit terdekat dan mintalah orang yang dipercaya untuk menemani.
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
              Cara menghubungi konseling kampus
            </p>
            <p className="mt-1">
              Periksa situs resmi kampus atau hubungi bagian kemahasiswaan untuk mengetahui kontak, jadwal, dan cara membuat janji.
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
                Tanyakan ketersediaan layanan kesehatan jiwa, jadwal, biaya, dan ketentuan rujukan BPJS pada fasilitas tersebut.
              </dd>
            </div>
            <div>
              <dt className="font-semibold text-[var(--text-main)]">
                Healing119.id — Kementerian Kesehatan RI
              </dt>
              <dd className="mt-0.5">
                Hubungi 119 ekstensi 8 untuk dukungan kesehatan jiwa, atau buka{' '}
                <a className="mc-focus font-semibold underline text-[var(--accent)]" href="https://healing119.id/" target="_blank" rel="noopener noreferrer">Healing119.id</a> untuk pilihan layanan dan informasi ketersediaannya. Layanan ini bukan pengganti IGD.
              </dd>
            </div>
            <div>
              <dt className="font-semibold text-[var(--text-main)]">
                Layanan darurat nasional
              </dt>
              <dd className="mt-0.5">Hubungi 119 untuk darurat medis atau 112 jika tersedia di wilayahmu. Jika tidak tersambung, segera cari bantuan di IGD terdekat.</dd>
            </div>
          </dl>
        </div>
      </section>

      <section className="py-8 sm:py-10">
        <h2 className="mc-h2">Kapan sebaiknya mencari bantuan profesional</h2>
        <ul className="mt-4 list-disc space-y-2 pl-5 text-sm leading-relaxed text-[var(--text-body)] sm:text-base">
          <li>Perasaan sedih, cemas, atau hampa berlangsung terus-menerus lebih dari dua minggu.</li>
          <li>Pola tidur atau makan terganggu parah hingga menghambat kuliah dan aktivitas harian.</li>
          <li>Muncul keluhan fisik berulang yang mengganggu aktivitas; konsultasikan juga kemungkinan penyebab medis.</li>
          <li>Merasa kewalahan, putus asa, atau mulai menarik diri dari lingkungan sekitar.</li>
        </ul>

        <p className="mt-4 text-sm leading-relaxed text-[var(--text-body)]">Tidak perlu menunggu gejala berlangsung dua minggu atau memperoleh kategori tertentu untuk mencari dukungan.</p>
        <p className="mt-4 text-xs text-[var(--text-muted)]">Sumber resmi, diperiksa 13 Desember 2026: <a className="mc-focus underline" href="https://www.kemkes.go.id/id/agenda-kegiatan/media-briefing-kesehatan-jiwa-di-rs-soeharto-heerdjan-" target="_blank" rel="noopener noreferrer">Kemenkes RI</a> dan <a className="mc-focus underline" href="https://layanan112.komdigi.go.id/tentang" target="_blank" rel="noopener noreferrer">Komdigi (112)</a>.</p>
        <div className="mt-6">
          <Link to="/skrining" className="mc-btn-primary mc-focus">
            Kembali ke Skrining
          </Link>
        </div>
      </section>
    </div>
  )
}
