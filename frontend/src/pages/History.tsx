import { Download, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { DemoBadge, StatusBadge } from '../components/ui/Badge'
import { Card } from '../components/ui/Card'
import { Select } from '../components/ui/Field'
import Pagination from '../components/ui/Pagination'
import SearchInput from '../components/ui/SearchInput'
import { EmptyState, ErrorAlert, PageHeader, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { useDebounce } from '../hooks/useDebounce'
import { api } from '../services/api'
import type { Prediction } from '../types/api'
import { formatDateTime } from '../utils/format'

const LIMIT = 20

function Result({ p }: { p: Prediction }) {
  if (p.status === 'failed') return <span className="text-xs text-rose-700" title="Prediction did not complete">{p.error_code ?? 'Failed'}</span>
  if (p.status !== 'completed') return <span className="text-ink-muted">—</span>
  if (p.probability == null) return <span className="text-ink-muted">Not available</span>
  return (
    <span className="flex items-center gap-2">
      <span className={`tabular-nums ${p.probability_is_synthetic ? 'text-ink-muted' : 'font-medium'}`}>{(p.probability * 100).toFixed(1)}%</span>
      {p.probability_is_synthetic && <span className="text-xs text-amber-700">placeholder</span>}
    </span>
  )
}

export default function History() {
  const nav = useNavigate()
  const [q, setQ] = useState('')
  const [status, setStatus] = useState('')
  const [mode, setMode] = useState('')
  const [skip, setSkip] = useState(0)
  const dq = useDebounce(q)
  useEffect(() => setSkip(0), [dq, status, mode])
  const [delError, setDelError] = useState<Error | null>(null)
  const { data, error, loading, reload } = useAsync(() => api.listPredictions({ q: dq, status, mode, skip, limit: LIMIT }), [dq, status, mode, skip])
  const open = (p: Prediction) => nav(p.status === 'completed' ? `/predictions/${p.id}` : `/predictions/${p.id}/processing`)

  async function removePrediction(e: React.MouseEvent, id: string) {
    e.stopPropagation()
    if (!window.confirm('Delete this prediction run and its generated report/artifacts? Patient scans are kept.')) return
    setDelError(null)
    try {
      await api.deletePrediction(id)
      reload()
    } catch (err) {
      setDelError(err as Error)
    }
  }

  return (
    <>
      <PageHeader title="Prediction history" description="All prediction requests, newest first. Demo simulations are labelled and their values are placeholders." />
      <Card>
        <div className="grid gap-3 border-b border-line p-4 sm:grid-cols-3">
          <SearchInput aria-label="Search by patient identifier" placeholder="Search by patient identifier" value={q} onChange={(e) => setQ(e.target.value)} />
          <Select aria-label="Status" unknownLabel="Status: any" value={status} onChange={(e) => setStatus(e.target.value)}
            options={[['completed', 'Completed'], ['failed', 'Failed'], ['running', 'Running'], ['queued', 'Queued']]} />
          <Select aria-label="Mode" unknownLabel="Mode: any" value={mode} onChange={(e) => setMode(e.target.value)} options={[['real', 'Real pipeline'], ['demo', 'Demo simulation']]} />
        </div>
        {error && <div className="p-4"><ErrorAlert error={error} /></div>}
        {delError && <div className="p-4"><ErrorAlert error={delError} title="Could not delete prediction" /></div>}
        {loading && !data && <div className="flex justify-center py-12"><Spinner className="h-5 w-5" /></div>}
        {data && data.items.length === 0 && (
          <div className="p-5"><EmptyState title={dq || status || mode ? 'No predictions match these filters' : 'No predictions yet'}>
            {dq || status || mode ? 'Try clearing the filters.' : <>Submit one from <Link className="text-navy-700 underline" to="/new-prediction">New Prediction</Link>.</>}
          </EmptyState></div>
        )}
        {data && data.items.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px]">
              <thead><tr><th className="th">Patient</th><th className="th">Date</th><th className="th">Model version</th><th className="th">Mode</th><th className="th">Status</th><th className="th">Result</th><th className="th" /></tr></thead>
              <tbody className="divide-y divide-line">
                {data.items.map((p) => (
                  <tr key={p.id} tabIndex={0} role="link" onClick={() => open(p)} onKeyDown={(e) => e.key === 'Enter' && open(p)} className="cursor-pointer hover:bg-paper">
                    <td className="td font-medium">{p.patient_code}</td>
                    <td className="td text-ink-soft">{formatDateTime(p.finished_at ?? p.created_at)}</td>
                    <td className="td text-ink-muted">{p.model_version ?? '—'}</td>
                    <td className="td">{p.is_demo ? <DemoBadge /> : <span className="text-ink-soft">Real</span>}</td>
                    <td className="td"><StatusBadge status={p.status} /></td>
                    <td className="td"><Result p={p} /></td>
                    <td className="td text-right">
                      <span className="inline-flex items-center justify-end gap-1">
                        {p.status === 'completed' && (
                          <a href={api.reportUrl(p.id)} download onClick={(e) => e.stopPropagation()} aria-label="Download report" title="Download report"
                            className="inline-flex rounded p-1.5 text-ink-soft hover:bg-black/5"><Download className="h-4 w-4" /></a>
                        )}
                        <button type="button" onClick={(e) => removePrediction(e, p.id)} aria-label={`Delete prediction ${p.id}`} title="Delete prediction"
                          className="inline-flex rounded p-1.5 text-ink-muted hover:bg-black/5 hover:text-rose-700"><Trash2 className="h-4 w-4" /></button>
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && <Pagination skip={skip} limit={LIMIT} total={data.total} onChange={setSkip} />}
      </Card>
    </>
  )
}
