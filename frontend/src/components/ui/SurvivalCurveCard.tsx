import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useAsync } from '../../hooks/useAsync'
import { api } from '../../services/api'
import { Card, CardHeader } from './Card'
import { Spinner } from './misc'

export default function SurvivalCurveCard({ patientId }: { patientId: number }) {
  const surv = useAsync(() => api.patientSurvival(patientId), [patientId])
  if (surv.loading) {
    return (
      <Card>
        <CardHeader title="Model 6 — Survival Curve (Cox PH)" subtitle="Progression-free survival probability from T0" />
        <div className="flex justify-center p-8"><Spinner /></div>
      </Card>
    )
  }
  if (!surv.data?.available || !surv.data.curve?.length) return null
  const d = surv.data
  return (
    <Card>
      <CardHeader
        title="Model 6 — Progression-Free Survival Estimate (Cox PH)"
        subtitle={`Model OOF C-index ${d.oof_c_index?.toFixed(3) ?? '—'} · estimated curve from baseline clinical profile`}
      />
      <div className="space-y-4 p-5">
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          <div>
            <p className="text-xs text-ink-muted">6-month PFS</p>
            <p className="text-xl font-semibold tabular-nums">{d.pfs_6m != null ? `${(d.pfs_6m * 100).toFixed(1)}%` : '—'}</p>
          </div>
          <div>
            <p className="text-xs text-ink-muted">12-month PFS</p>
            <p className="text-xl font-semibold tabular-nums">{d.pfs_12m != null ? `${(d.pfs_12m * 100).toFixed(1)}%` : '—'}</p>
          </div>
          <div>
            <p className="text-xs text-ink-muted">6-month Progression Risk</p>
            <p className="text-xl font-semibold tabular-nums">{d.prog_6m != null ? `${(d.prog_6m * 100).toFixed(1)}%` : '—'}</p>
          </div>
          <div>
            <p className="text-xs text-ink-muted">Cox Risk Score (log-hazard)</p>
            <p className="text-xl font-semibold tabular-nums">{d.risk_score?.toFixed(3) ?? '—'}</p>
          </div>
        </div>
        <div className="h-52">
          <ResponsiveContainer>
            <LineChart data={d.curve} margin={{ top: 8, right: 16, bottom: 16, left: 4 }}>
              <CartesianGrid stroke="#e6e2db" strokeDasharray="3 3" />
              <XAxis dataKey="days" tick={{ fontSize: 11, fill: '#7a8494' }}
                label={{ value: 'Days since T0', position: 'insideBottom', offset: -8, style: { fontSize: 11, fill: '#7a8494' } }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#7a8494' }}
                tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`} />
              <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} labelFormatter={(l) => `Day ${l}`} />
              <Line type="monotone" dataKey="survival_prob" name="PFS probability" stroke="#27456b" strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </Card>
  )
}
