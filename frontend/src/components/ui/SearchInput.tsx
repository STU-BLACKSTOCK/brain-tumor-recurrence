import { Search } from 'lucide-react'
import type { InputHTMLAttributes } from 'react'

export default function SearchInput(p: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <div className="relative">
      <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
      <input {...p} type="search" className={`input pl-9 ${p.className ?? ''}`} />
    </div>
  )
}
