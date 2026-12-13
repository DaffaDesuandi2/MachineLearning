import { createContext, useContext, useState } from 'react'
import type { ReactNode } from 'react'
import type { ScreeningOutput } from './api'

interface ResultSession {
  result: ScreeningOutput | null
  setResult: (result: ScreeningOutput | null) => void
}

const Context = createContext<ResultSession | null>(null)

export function ResultSessionProvider({ children }: { children: ReactNode }) {
  const [result, setResult] = useState<ScreeningOutput | null>(null)
  return <Context.Provider value={{ result, setResult }}>{children}</Context.Provider>
}

export function useResultSession(): ResultSession {
  const session = useContext(Context)
  if (!session) throw new Error('ResultSessionProvider belum dipasang.')
  return session
}
