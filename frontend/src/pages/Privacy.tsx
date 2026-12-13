import { Link } from 'react-router-dom'

export function Privacy() {
  return (
    <div className="divide-y divide-[var(--border-soft)]">
      <section className="py-8 sm:py-12">
        <h1 className="mc-h1">Kebijakan privasi MindCare</h1>
        <p className="mt-3 max-w-2xl text-base leading-relaxed text-[var(--text-body)]">
          Informasi terkait kesehatan mental termasuk kategori data sensitif. MindCare
          dirancang tanpa akun atau database jawaban. Namun, log teknis dan infrastruktur dapat menyimpan informasi terkait permintaan. Gunakan profil fiktif untuk demo; jangan memasukkan data kesehatan pribadi.
        </p>
      </section>

      <section className="grid gap-8 py-8 sm:py-10 md:grid-cols-3">
        <div>
          <h2 className="text-base font-semibold text-[var(--text-main)]">
            Tanpa akun dan identitas
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-[var(--text-body)]">
            Aplikasi tidak menyediakan fitur login dan tidak meminta nama, NIM, email, maupun
            asal perguruan tinggi.
          </p>
        </div>

        <div>
          <h2 className="text-base font-semibold text-[var(--text-main)]">
            Diproses sesaat di memori server
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-[var(--text-body)]">
            Jawaban dikirim ke backend untuk menghitung keluaran model. Aplikasi dirancang tidak menyimpan jawaban mentah dalam database. Kebijakan log dan retensi infrastruktur perlu diperiksa sebelum rilis.
          </p>
        </div>

        <div>
          <h2 className="text-base font-semibold text-[var(--text-main)]">
            Penyimpanan sementara di browser
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-[var(--text-body)]">
            Isian dan hasil dikelola sementara dalam state React, bukan localStorage. File hasil yang dicetak atau diunduh dapat tetap tersimpan pada perangkat pengguna.
          </p>
        </div>
      </section>

      <section className="py-8 sm:py-10">
        <div className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-surface)] p-5 text-sm leading-relaxed text-[var(--text-body)]">
          <p className="font-semibold text-[var(--text-main)]">Catatan log teknis server</p>
          <p className="mt-1.5">
            Versi backend sebelumnya mendokumentasikan pencatatan waktu, status HTTP, indeks kategori hasil, dan request_id. Server atau hosting juga dapat mencatat alamat IP dan metadata koneksi. Karena itu, kami tidak menjamin anonimitas penuh atau zero data retention. Retensi dan akses log harus dikonfirmasi sebelum penggunaan publik.
          </p>
        </div>

        <div className="mt-6">
          <Link to="/skrining" className="mc-btn-primary mc-focus">
            Coba demo skrining
          </Link>
        </div>
      </section>
    </div>
  )
}
