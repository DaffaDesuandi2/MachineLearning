import { Link } from 'react-router-dom'

export function HelpCard({ prominent = false }: { prominent?: boolean }) {
  return (
    <section aria-label="Sumber bantuan" className={`rounded-lg border p-5 sm:p-6 ${prominent ? 'border-orange-200 bg-orange-50' : 'border-[var(--border-soft)] bg-[var(--bg-surface)]'}`}>
      <h2 className="mc-h2">Bantuan tersedia untukmu</h2>
      <p className="mt-2 text-sm leading-relaxed text-[var(--text-body)]">
        Apa pun kategori hasilmu, kamu dapat berbicara dengan orang yang dipercaya,
        konselor kampus, psikolog, atau psikiater jika membutuhkan dukungan.
        Jika kamu merasa ingin menyakiti diri atau berada dalam bahaya, hubungi
        layanan darurat atau orang terdekat sekarang.
      </p>
      <Link to="/bantuan" className="mc-btn-primary mc-focus mt-4">Lihat sumber bantuan</Link>
    </section>
  )
}
