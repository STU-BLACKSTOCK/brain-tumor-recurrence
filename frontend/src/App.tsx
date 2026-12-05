import { Suspense, lazy } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { Spinner } from './components/ui/misc'
import AppLayout from './layouts/AppLayout'
import Docs from './pages/Docs'
import History from './pages/History'
import NewPrediction from './pages/NewPrediction'
import Overview from './pages/Overview'
import PatientDetail from './pages/PatientDetail'
import Patients from './pages/Patients'
import Processing from './pages/Processing'
import Results from './pages/Results'
import Settings from './pages/Settings'

// Heavy libraries (Niivue, Recharts) are loaded only when these pages are opened.
const Viewer = lazy(() => import('./pages/Viewer'))
const Insights = lazy(() => import('./pages/Insights'))
const Lazy = ({ children }: { children: React.ReactNode }) => (
  <Suspense fallback={<div className="flex justify-center py-16"><Spinner className="h-5 w-5" /></div>}>{children}</Suspense>
)

export default function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route index element={<Overview />} />
        <Route path="new-prediction" element={<NewPrediction />} />
        <Route path="predictions/:id/processing" element={<Processing />} />
        <Route path="predictions/:id" element={<Results />} />
        <Route path="patients" element={<Patients />} />
        <Route path="patients/:id" element={<PatientDetail />} />
        <Route path="viewer" element={<Lazy><Viewer /></Lazy>} />
        <Route path="insights" element={<Lazy><Insights /></Lazy>} />
        <Route path="history" element={<History />} />
        <Route path="docs" element={<Docs />} />
        <Route path="settings" element={<Settings />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
