import { useEffect, useRef, useState } from 'react'
import { Link, NavLink, Outlet } from 'react-router-dom'
import { Disclaimer } from './Disclaimer'

const NAV_ITEMS = [
  { to: '/', label: 'Beranda' },
  { to: '/skrining', label: 'Skrining' },
  { to: '/bantuan', label: 'Bantuan' },
  { to: '/tentang', label: 'Tentang' },
  { to: '/privasi', label: 'Privasi' },
]

export function Layout() {
  const [menuOpen, setMenuOpen] = useState(false)
  const sheetRef = useRef<HTMLDivElement | null>(null)
  const menuButtonRef = useRef<HTMLButtonElement | null>(null)

  useEffect(() => {
    if (!menuOpen) return

    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    const triggerEl = menuButtonRef.current

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMenuOpen(false)
        return
      }
      if (event.key !== 'Tab' || !sheetRef.current) return
      const focusables = Array.from(
        sheetRef.current.querySelectorAll<HTMLElement>('a[href], button:not(:disabled)')
      )
      if (!focusables.length) return
      const first = focusables[0]
      const last = focusables[focusables.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    const firstFocusable = sheetRef.current?.querySelector<HTMLElement>('button, a')
    firstFocusable?.focus()

    return () => {
      document.body.style.overflow = previousOverflow
      document.removeEventListener('keydown', handleKeyDown)
      triggerEl?.focus()
    }
  }, [menuOpen])

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    `mc-focus inline-flex min-h-[44px] items-center rounded-md px-3 text-sm font-medium transition-colors ${
      isActive
        ? 'bg-[var(--accent-soft)] font-semibold text-[var(--accent)]'
        : 'text-[var(--text-body)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-main)]'
    }`

  return (
    <div className="min-h-screen flex flex-col overflow-x-clip bg-[var(--bg-page)] text-[var(--text-main)]">
      <a href="#main-content" className="mc-skip">
        Langsung ke konten utama
      </a>

      <header className="border-b border-[var(--border-soft)] bg-[var(--bg-page)]">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-4 py-3 sm:px-6 lg:px-8">
          <Link
            to="/"
            onClick={() => setMenuOpen(false)}
            className="mc-focus inline-flex min-h-[44px] items-center text-xl font-bold tracking-tight text-[var(--text-main)]"
          >
            MindCare
          </Link>

          <nav aria-label="Navigasi utama" className="hidden items-center gap-1 md:flex">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                className={navLinkClass}
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="flex items-center gap-3">
            <Link to="/skrining" className="mc-btn-primary mc-focus hidden sm:inline-flex">
              Mulai Skrining
            </Link>

            <button
              ref={menuButtonRef}
              type="button"
              onClick={() => setMenuOpen(true)}
              aria-expanded={menuOpen}
              aria-controls="mobile-menu-dialog"
              className="mc-focus inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-lg border border-[var(--border-strong)] bg-[var(--bg-card)] px-3.5 text-sm font-semibold text-[var(--text-main)] hover:bg-[var(--bg-surface)] md:hidden"
            >
              Menu
            </button>
          </div>
        </div>
      </header>

      {menuOpen && (
        <div
          id="mobile-menu-dialog"
          ref={sheetRef}
          role="dialog"
          aria-modal="true"
          aria-label="Menu navigasi"
          className="fixed inset-0 z-50 flex flex-col overflow-y-auto bg-[var(--bg-page)] px-4 py-4 sm:px-6"
        >
          <div className="flex min-h-[44px] items-center justify-between border-b border-[var(--border-soft)] pb-3">
            <Link
              to="/"
              onClick={() => setMenuOpen(false)}
              className="mc-focus text-xl font-bold tracking-tight text-[var(--text-main)]"
            >
              MindCare
            </Link>
            <button
              type="button"
              onClick={() => setMenuOpen(false)}
              className="mc-focus inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-lg border border-[var(--border-strong)] bg-[var(--bg-card)] px-3.5 text-sm font-semibold text-[var(--text-main)]"
            >
              Tutup
            </button>
          </div>

          <nav aria-label="Navigasi seluler" className="mt-4">
            <ul className="divide-y divide-[var(--border-soft)]">
              {NAV_ITEMS.map((item) => (
                <li key={item.to}>
                  <NavLink
                    to={item.to}
                    end={item.to === '/'}
                    onClick={() => setMenuOpen(false)}
                    className={({ isActive }) =>
                      `mc-focus flex min-h-[52px] items-center justify-between px-2 text-lg font-medium ${
                        isActive ? 'font-semibold text-[var(--accent)]' : 'text-[var(--text-main)]'
                      }`
                    }
                  >
                    <span>{item.label}</span>
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>

          <div className="mt-auto pt-6">
            <Link
              to="/skrining"
              onClick={() => setMenuOpen(false)}
              className="mc-btn-primary mc-focus w-full"
            >
              Mulai Skrining
            </Link>
          </div>
        </div>
      )}

      <main id="main-content" className="mx-auto w-full max-w-5xl flex-1 px-4 sm:px-6 lg:px-8">
        <Outlet />
      </main>

      <footer className="border-t border-[var(--border-soft)] bg-[var(--bg-surface)]">
        <div className="mx-auto flex max-w-5xl flex-col gap-6 px-4 py-8 sm:px-6 md:flex-row md:items-start md:justify-between lg:px-8">
          <div className="max-w-md space-y-2">
            <p className="text-base font-bold text-[var(--text-main)]">MindCare</p>
            <Disclaimer compact />
            <p className="text-xs text-[var(--text-muted)]">
              Prototipe edukatif tanpa akun; lihat halaman Privasi untuk batasan penyimpanan dan log.
            </p>
          </div>

          <nav aria-label="Tautan halaman" className="flex flex-wrap gap-x-6 gap-y-2">
            {NAV_ITEMS.map((item) => (
              <Link
                key={item.to}
                to={item.to}
                className="mc-focus inline-flex min-h-[44px] items-center text-sm font-medium text-[var(--text-body)] underline-offset-4 hover:text-[var(--text-main)] hover:underline"
              >
                {item.label}
              </Link>
            ))}
          </nav>
        </div>
      </footer>
    </div>
  )
}
