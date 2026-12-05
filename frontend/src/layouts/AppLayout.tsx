import {
  Activity, BookOpen, Brain, ClipboardList, FileClock, LayoutDashboard, LineChart, Scan, Settings, UserRound, Users,
} from 'lucide-react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import Badge from '../components/ui/Badge'
import { useBackendStatus } from '../hooks/useBackendStatus'
import { cn } from '../utils/format'

export const NAV = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/new-prediction', label: 'New Prediction', icon: ClipboardList },
  { to: '/patients', label: 'Patient Records', icon: Users },
  { to: '/viewer', label: 'MRI Viewer', icon: Scan },
  { to: '/insights', label: 'Model Insights', icon: LineChart },
  { to: '/history', label: 'Prediction History', icon: FileClock },
  { to: '/docs', label: 'Documentation', icon: BookOpen },
  { to: '/settings', label: 'Settings', icon: Settings },
]

function sectionTitle(path: string): string {
  if (path.startsWith('/predictions/')) return path.endsWith('/processing') ? 'Processing' : 'Prediction Result'
  return NAV.find((n) => (n.end ? path === n.to : path.startsWith(n.to)))?.label ?? ''
}

function Sidebar() {
  return (
    <aside className="hidden w-60 shrink-0 flex-col border-r border-line bg-white md:flex">
      <div className="flex h-14 items-center gap-2.5 border-b border-line px-5">
        <span className="flex h-7 w-7 items-center justify-center rounded-md bg-navy-700 text-white"><Brain className="h-4 w-4" /></span>
        <div className="leading-tight">
          <p className="text-sm font-semibold">NeuroRecur</p>
          <p className="text-[11px] text-ink-muted">Research prototype</p>
        </div>
      </div>
      <nav className="flex-1 space-y-0.5 p-3" aria-label="Primary">
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end}
            className={({ isActive }) => cn(
              'flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors',
              isActive ? 'bg-navy-50 font-medium text-navy-700' : 'text-ink-soft hover:bg-black/[0.04] hover:text-ink')}>
            <Icon className="h-4 w-4" />{label}
          </NavLink>
        ))}
      </nav>
      <p className="border-t border-line p-4 text-[11px] leading-snug text-ink-muted">
        Not clinically validated. For research use only.
      </p>
    </aside>
  )
}

function TopBar() {
  const { pathname } = useLocation()
  const { models, online } = useBackendStatus()
  const modelOk = models?.real.model_loaded
  return (
    <header className="flex h-14 shrink-0 items-center justify-between border-b border-line bg-white px-6">
      <div className="flex items-baseline gap-3">
        <span className="hidden text-sm font-semibold sm:inline">Brain Tumor Recurrence Prediction</span>
        <span className="hidden text-ink-muted sm:inline">/</span>
        <span className="text-sm text-ink-soft">{sectionTitle(pathname)}</span>
      </div>
      <div className="flex items-center gap-2">
        <Badge tone={online === null ? 'neutral' : online ? 'teal' : 'rose'}>
          <Activity className="h-3 w-3" />{online === null ? 'Connecting…' : online ? 'API online' : 'API offline'}
        </Badge>
        {online && <Badge tone={modelOk ? 'teal' : 'amber'}>{modelOk ? 'Model loaded' : 'No trained model'}</Badge>}
        <span className="ml-2 flex h-8 w-8 items-center justify-center rounded-full bg-navy-50 text-navy-700" title="User profile (placeholder)">
          <UserRound className="h-4 w-4" />
        </span>
      </div>
    </header>
  )
}

export default function AppLayout() {
  return (
    <div className="flex h-full">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-6xl px-6 py-8"><Outlet /></div>
        </main>
      </div>
    </div>
  )
}
