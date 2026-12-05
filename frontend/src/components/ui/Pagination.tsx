import { ChevronLeft, ChevronRight } from 'lucide-react'
import Button from './Button'

export default function Pagination({ skip, limit, total, onChange }:
  { skip: number; limit: number; total: number; onChange: (skip: number) => void }) {
  if (total <= limit) return total > 0 ? <p className="px-5 py-3 text-xs text-ink-muted">{total} record{total > 1 ? 's' : ''}</p> : null
  const from = skip + 1, to = Math.min(skip + limit, total)
  return (
    <div className="flex items-center justify-between border-t border-line px-5 py-3 text-xs text-ink-muted">
      <span>{from}–{to} of {total}</span>
      <div className="flex gap-1">
        <Button variant="ghost" aria-label="Previous page" disabled={skip === 0} onClick={() => onChange(Math.max(0, skip - limit))}><ChevronLeft className="h-4 w-4" /></Button>
        <Button variant="ghost" aria-label="Next page" disabled={to >= total} onClick={() => onChange(skip + limit)}><ChevronRight className="h-4 w-4" /></Button>
      </div>
    </div>
  )
}
