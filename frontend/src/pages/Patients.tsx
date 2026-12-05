import { Plus } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { DemoBadge } from '../components/ui/Badge'
import Button from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Select } from '../components/ui/Field'
import Pagination from '../components/ui/Pagination'
import SearchInput from '../components/ui/SearchInput'
import { EmptyState, ErrorAlert, PageHeader, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { useDebounce } from '../hooks/useDebounce'
import { api } from '../services/api'
import { formatDateTime, humanize } from '../utils/format'

const LIMIT = 20

export default function Patients() {
  const nav = useNavigate()
  const [q, setQ] = useState('')
  const [mgmt, setMgmt] = useState('')
  const [idh, setIdh] = useState('')
  const [source, setSource] = useState('')
  const [preds, setPreds] = useState('')
  const [skip, setSkip] = useState(0)
  const dq = useDebounce(q)
  useEffect(() => setSkip(0), [dq, mgmt, idh, source, preds])

  const { data, error, loading } = useAsync(() => api.listPatients({
    q: dq, mgmt_status: mgmt, idh_status: idh, skip, limit: LIMIT,
    is_demo: source === '' ? undefined : source === 'demo',
    has_predictions: preds === '' ? undefined : preds === 'with',
  }), [dq, mgmt, idh, source, preds, skip])

  const filtered = !!(dq || mgmt || idh || source || preds)

  return (
    <>
      <PageHeader title="Patient records" description="Pseudonymised research records. Synthetic demo patients are marked."
        actions={<Button variant="primary" onClick={() => nav('/new-prediction')}><Plus className="h-4 w-4" />New prediction</Button>} />
      <Card>
        <div className="grid gap-3 border-b border-line p-4 sm:grid-cols-2 lg:grid-cols-5">
          <div className="lg:col-span-2"><SearchInput aria-label="Search by patient identifier" placeholder="Search by patient identifier" value={q} onChange={(e) => setQ(e.target.value)} /></div>
          <Select aria-label="MGMT status" unknownLabel="MGMT: any" value={mgmt} onChange={(e) => setMgmt(e.target.value)} options={[['methylated', 'Methylated'], ['unmethylated', 'Unmethylated'], ['unknown', 'Unknown']]} />
          <Select aria-label="IDH status" unknownLabel="IDH: any" value={idh} onChange={(e) => setIdh(e.target.value)} options={[['mutant', 'Mutant'], ['wildtype', 'Wildtype'], ['unknown', 'Unknown']]} />
          <Select aria-label="Data source" unknownLabel="Source: all" value={source} onChange={(e) => setSource(e.target.value)} options={[['demo', 'Synthetic demo'], ['real', 'Non-demo']]} />
          <Select aria-label="Predictions" unknownLabel="Predictions: any" value={preds} onChange={(e) => setPreds(e.target.value)} options={[['with', 'With predictions'], ['without', 'Without predictions']]} />
        </div>
        {error && <div className="p-4"><ErrorAlert error={error} /></div>}
        {loading && !data && <div className="flex justify-center py-12"><Spinner className="h-5 w-5" /></div>}
        {data && data.items.length === 0 && (
          <div className="p-5"><EmptyState title={filtered ? 'No patients match these filters' : 'No patient records yet'}>
            {filtered ? 'Try clearing the search or filters.' : 'Create a patient through New Prediction, or load synthetic demo data from the Overview page.'}
          </EmptyState></div>
        )}
        {data && data.items.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[720px]">
              <thead><tr><th className="th">Identifier</th><th className="th">Age</th><th className="th">Sex</th><th className="th">MGMT</th><th className="th">IDH</th>
                <th className="th">Scans</th><th className="th">Predictions</th><th className="th">Added</th></tr></thead>
              <tbody className="divide-y divide-line">
                {data.items.map((p) => (
                  <tr key={p.id} tabIndex={0} role="link" onClick={() => nav(`/patients/${p.id}`)}
                    onKeyDown={(e) => e.key === 'Enter' && nav(`/patients/${p.id}`)} className="cursor-pointer hover:bg-paper">
                    <td className="td font-medium"><span className="flex items-center gap-2">{p.patient_code}{p.is_demo && <DemoBadge />}</span></td>
                    <td className="td tabular-nums">{p.age ?? '—'}</td><td className="td">{humanize(p.sex)}</td>
                    <td className="td">{humanize(p.mgmt_status)}</td><td className="td">{humanize(p.idh_status)}</td>
                    <td className="td tabular-nums">{p.scan_count}</td><td className="td tabular-nums">{p.prediction_count}</td>
                    <td className="td text-ink-muted">{formatDateTime(p.created_at)}</td>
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
