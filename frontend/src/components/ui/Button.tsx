import type { ButtonHTMLAttributes } from 'react'
import { cn } from '../../utils/format'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'
const styles: Record<Variant, string> = {
  primary: 'bg-navy-700 text-white hover:bg-navy-800 disabled:bg-navy-700/40',
  secondary: 'border border-line bg-white text-ink hover:bg-paper disabled:text-ink-muted',
  ghost: 'text-ink-soft hover:bg-black/5 disabled:text-ink-muted',
  danger: 'border border-rose-100 bg-white text-rose-700 hover:bg-rose-50',
}

export default function Button({ variant = 'secondary', className, ...p }:
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button {...p} className={cn(
      'inline-flex items-center justify-center gap-2 rounded-md px-3.5 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed',
      styles[variant], className)} />
  )
}
