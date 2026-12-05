import { AlertTriangle, Info, XCircle } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '../../utils/format'

const kinds = {
  info: { box: 'border-navy-100 bg-navy-50 text-navy-800', Icon: Info },
  warning: { box: 'border-amber-100 bg-amber-50 text-amber-700', Icon: AlertTriangle },
  error: { box: 'border-rose-100 bg-rose-50 text-rose-700', Icon: XCircle },
}

export default function Alert({ kind = 'info', title, children, className }:
  { kind?: keyof typeof kinds; title?: string; children?: ReactNode; className?: string }) {
  const { box, Icon } = kinds[kind]
  return (
    <div role={kind === 'error' ? 'alert' : 'status'} className={cn('flex gap-3 rounded-md border px-4 py-3 text-sm', box, className)}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="min-w-0">
        {title && <p className="font-medium">{title}</p>}
        {children && <div className={cn(title && 'mt-0.5', 'break-words')}>{children}</div>}
      </div>
    </div>
  )
}
