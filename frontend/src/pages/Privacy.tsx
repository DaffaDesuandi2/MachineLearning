import { Link } from 'react-router-dom'

export function Privacy() {
  return (
    <div className="divide-y divide-[var(--border-soft)]">
      <section className="py-8 sm:py-12">
        <h1 className="mc-h1">Kebijakan privasi MindCare</h1>
        <p className="mt-3 max-w-2xl text-base leading-relaxed text-[var(--text-body)]">
          Informasi terkait kesehatan mental termasuk kategori data sensitif. MindCare
          dirancang tanpa penyimpanan jawaban pengguna (zero data retention).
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
            Jawaban kuesioner hanya dipakai di memori saat menghitung hasil prediksi dan
            tidak ditulis ke database atau file log.
          </p>
        </div>

        <div>
          <h2 className="text-base font-semibold text-[var(--text-main)]">
            Tidak disimpan di browser
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-[var(--text-body)]">
            Isian form hanya berada sementara di state React selama sesi berjalan dan tidak
            disimpan ke localStorage.
          </p>
        </div>
      </section>

      <section className="py-8 sm:py-10">
        <div className="rounded-lg border border-[var(--border-soft)] bg-[var(--bg-surface)] p-5 text-sm leading-relaxed text-[var(--text-body)]">
          <p className="font-semibold text-[var(--text-main)]">Catatan log teknis server</p>
          <p className="mt-1.5">
            Untuk pemantauan keandalan sistem, backend hanya mencatat waktu permintaan, kode
            status HTTP, indeks kategori hasil, dan <code className="font-mono">request_id</code>{' '}
            acak tanpa menyertakan isi jawaban pengguna.
          </p>
        </div>

        <div className="mt-6">
          <Link to="/skrining" className="mc-btn-primary mc-focus">
            Mulai Skrining Anonim
          </Link>
        </div>
      </section>
    </div>
  )
}
