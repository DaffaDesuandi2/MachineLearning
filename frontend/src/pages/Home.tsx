import { Link } from 'react-router-dom'
import { Disclaimer } from '../components/Disclaimer'

export function Home() {
  return (
    <div className="divide-y divide-[var(--border-soft)]">
      {/* Bagian pembuka asimetris: fokus utama pada ajakan skrining dan ringkasan cakupan */}
      <section className="grid gap-8 py-8 sm:py-12 lg:grid-cols-[7fr_5fr] lg:items-start lg:gap-12">
        <div>
          <h1 className="mc-h1">
            Eksplorasi model ML untuk beban akademik dan kesehatan mental
          </h1>

          <p className="mt-4 max-w-xl text-base leading-relaxed text-[var(--text-body)] sm:text-[17px]">
            MindCare adalah prototipe edukatif yang mendemonstrasikan klasifikasi label dataset melalui 15 pertanyaan tentang studi, tidur, pengeluaran, dan keluhan fisik. Gunakan profil fiktif; model belum tervalidasi secara klinis.
          </p>

          <div className="mt-6 flex flex-wrap items-center gap-3">
            <Link to="/skrining" className="mc-btn-primary mc-focus">
              Mulai Skrining
            </Link>
            <Link to="/bantuan" className="mc-btn-secondary mc-focus">
              Lihat Sumber Bantuan
            </Link>
          </div>

          <div className="mt-6">
            <Disclaimer />
          </div>
        </div>

        <aside
          aria-label="Ringkasan sesi skrining"
          className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-surface)] p-5 sm:p-6"
        >
          <h2 className="text-base font-semibold text-[var(--text-main)]">
            Ringkasan satu sesi
          </h2>
          <dl className="mt-4 divide-y divide-[var(--border-soft)] text-sm">
            <div className="pb-3">
              <dt className="font-medium text-[var(--text-muted)]">Jumlah pertanyaan</dt>
              <dd className="mt-1 font-semibold text-[var(--text-main)]">
                15 isian pilihan dan angka
              </dd>
            </div>
            <div className="py-3">
              <dt className="font-medium text-[var(--text-muted)]">Kategori hasil</dt>
              <dd className="mt-1 font-semibold text-[var(--text-main)]">
                Minimal, Ringan, Sedang, dan Berat / Kritis
              </dd>
            </div>
            <div className="pt-3">
              <dt className="font-medium text-[var(--text-muted)]">Penyimpanan data</dt>
              <dd className="mt-1 font-semibold text-[var(--text-main)]">
                Tanpa akun dan database jawaban; lihat kebijakan privasi untuk log teknis.
              </dd>
            </div>
          </dl>
        </aside>
      </section>

      {/* Penjelasan isi hasil skrining dalam daftar terstruktur tanpa kartu seragam */}
      <section className="grid gap-8 py-8 sm:py-12 md:grid-cols-[5fr_7fr] md:gap-10">
        <div>
          <h2 className="mc-h2">Apa yang ditampilkan setelah mengirim jawaban</h2>
          <p className="mt-3 text-base leading-relaxed text-[var(--text-body)]">
            Hasil disusun dengan bahasa yang tenang dan tidak menghakimi agar mudah dibaca
            sebagai bahan refleksi awal.
          </p>
        </div>

        <dl className="divide-y divide-[var(--border-soft)] border-t border-[var(--border-soft)] md:border-t-0">
          <div className="py-4 md:pt-0">
            <dt className="text-base font-semibold text-[var(--text-main)]">
              Kategori keluaran dan distribusi skor model
            </dt>
            <dd className="mt-1 text-sm leading-relaxed text-[var(--text-body)]">
              Menampilkan satu dari empat label dataset beserta skor model pada tiap kelas, bukan probabilitas medis yang terkalibrasi.
            </dd>
          </div>
          <div className="py-4">
            <dt className="text-base font-semibold text-[var(--text-main)]">
              Tiga faktor utama yang paling berkaitan
            </dt>
            <dd className="mt-1 text-sm leading-relaxed text-[var(--text-body)]">
              Menjelaskan variabel input yang paling berkontribusi terhadap hasilmu di dalam
              model sebagai asosiasi statistik, bukan hubungan sebab-akibat langsung.
            </dd>
          </div>
          <div className="py-4 md:pb-0">
            <dt className="text-base font-semibold text-[var(--text-main)]">
              Saran langkah dan akses bantuan profesional
            </dt>
            <dd className="mt-1 text-sm leading-relaxed text-[var(--text-body)]">
              Memberikan saran praktis sesuai kategori hasil. Jika hasil masuk kategori Berat /
              Kritis, kontak bantuan dan catatan darurat ditampilkan paling atas.
            </dd>
          </div>
        </dl>
      </section>

      {/* Pita informasi privasi dan keterbatasan model */}
      <section className="py-8 sm:py-12">
        <div className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-card)] p-6 sm:p-8">
          <div className="grid gap-6 md:grid-cols-2 md:items-center">
            <div>
              <h2 className="text-lg font-semibold text-[var(--text-main)]">
                Privasi dan batasan model dijelaskan terbuka
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-[var(--text-body)]">
                Kamu bisa memeriksa cara data diproses dan batasan privasi serta melihat metrik
                dan keterbatasan model sebelum menggunakan aplikasi.
              </p>
            </div>
            <div className="flex flex-wrap gap-3 md:justify-end">
              <Link to="/privasi" className="mc-btn-secondary mc-focus">
                Kebijakan Privasi
              </Link>
              <Link to="/tentang" className="mc-btn-secondary mc-focus">
                Transparansi Model
              </Link>
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}
