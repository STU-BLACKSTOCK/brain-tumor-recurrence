import type { InputHTMLAttributes, ReactNode, SelectHTMLAttributes } from 'react'

export function Field({ label, hint, optional, children, className }:
  { label: string; hint?: string; optional?: boolean; children: ReactNode; className?: string }) {
  return (
    <label className={`block ${className ?? ''}`}>
      <span className="mb-1 flex items-baseline gap-2 text-xs font-medium text-ink-soft">
        {label}{optional && <span className="font-normal text-ink-muted">optional</span>}
      </span>
      {children}
      {hint && <span className="mt-1 block text-xs text-ink-muted">{hint}</span>}
    </label>
  )
}

export const TextInput = (p: InputHTMLAttributes<HTMLInputElement>) => <input {...p} className={`input ${p.className ?? ''}`} />

export function Select({ options, unknownLabel = 'Not available', ...p }:
  SelectHTMLAttributes<HTMLSelectElement> & { options: [string, string][]; unknownLabel?: string | null }) {
  return (
    <select {...p} className={`input ${p.className ?? ''}`}>
      {unknownLabel !== null && <option value="">{unknownLabel}</option>}
      {options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
    </select>
  )
}
