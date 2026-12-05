import { Loader2 } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '../../utils/format'
import Alert from './Alert'
import { ApiError } from '../../services/api'

export const Spinner = ({ className }: { className?: string }) => (
  <Loader2 className={cn('h-4 w-4 animate-spin text-ink-muted motion-reduce:animate-none', className)} aria-label="Loading" />
)

export function ProgressBar({ value, className }: { value: number; className?: string }) {
  return (
    <div className={cn('h-1.5 w-full overflow-hidden rounded-full bg-black/5', className)} role="progressbar"
      aria-valuenow={Math.round(value)} aria-valuemin={0} aria-valuemax={100}>
      <div className="h-full rounded-full bg-navy-600 transition-[width] duration-500 ease-out" style={{ width: `${value}%` }} />
    </div>
  )
}

export function EmptyState({ icon, title, children, action }:
  { icon?: ReactNode; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-line px-6 py-12 text-center">
      {icon && <div className="mb-3 text-ink-muted">{icon}</div>}
      <p className="text-sm font-medium text-ink">{title}</p>
      {children && <p className="mt-1 max-w-md text-sm text-ink-muted">{children}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function PageHeader({ title, description, actions }: { title: string; description?: string; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-ink">{title}</h1>
        {description && <p className="mt-1 max-w-2xl text-sm text-ink-soft">{description}</p>}
      </div>
      {actions}
    </div>
  )
}

export const ErrorAlert = ({ error, title = 'Something went wrong' }: { error: ApiError | Error; title?: string }) => (
  <Alert kind="error" title={title}>{error.message}</Alert>
)

export function KeyValue({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="divide-y divide-line">
      {rows.map(([k, v]) => (
        <div key={k} className="flex justify-between gap-6 py-2 text-sm">
          <dt className="text-ink-muted">{k}</dt>
          <dd className="text-right font-medium text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  )
}

export const Disclaimer = () => (
  <p className="text-xs leading-relaxed text-ink-muted">
    Research prototype. Outputs are not clinically validated and must not be used for diagnosis, treatment
    planning or any clinical decision.
  </p>
)
