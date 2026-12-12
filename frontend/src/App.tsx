import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { About } from './pages/About'
import { Help } from './pages/Help'
import { Home } from './pages/Home'
import { Privacy } from './pages/Privacy'
import { Result } from './pages/Result'
import { Screening } from './pages/Screening'

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<Home />} />
          <Route path="/skrining" element={<Screening />} />
          <Route path="/hasil" element={<Result />} />
          <Route path="/bantuan" element={<Help />} />
          <Route path="/tentang" element={<About />} />
          <Route path="/privasi" element={<Privacy />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}

export default App
