import type { ReactNode } from 'react'
import { cn } from '../../utils/format'

export type Tone = 'neutral' | 'navy' | 'teal' | 'amber' | 'rose'
const tones: Record<Tone, string> = {
  neutral: 'bg-black/5 text-ink-soft',
  navy: 'bg-navy-50 text-navy-700',
  teal: 'bg-teal-50 text-teal-700',
  amber: 'bg-amber-50 text-amber-700',
  rose: 'bg-rose-50 text-rose-700',
}
export default function Badge({ tone = 'neutral', children, className }: { tone?: Tone; children: ReactNode; className?: string }) {
  return <span className={cn('inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs font-medium', tones[tone], className)}>{children}</span>
}

export const DemoBadge = () => <Badge tone="amber">Demo</Badge>

export function StatusBadge({ status }: { status: string }) {
  const tone: Tone = status === 'completed' ? 'teal' : status === 'failed' ? 'rose' : status === 'running' ? 'navy' : 'neutral'
  return <Badge tone={tone}>{status}</Badge>
}
