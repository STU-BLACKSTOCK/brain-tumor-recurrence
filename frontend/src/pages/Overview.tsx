import { ArrowRight, Database, FlaskConical, Plus } from 'lucide-react'
import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import Alert from '../components/ui/Alert'
import Badge, { DemoBadge, StatusBadge } from '../components/ui/Badge'
import Button from '../components/ui/Button'
import { Card, CardHeader } from '../components/ui/Card'
import { EmptyState, ErrorAlert, PageHeader, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { api } from '../services/api'
import { formatDateTime } from '../utils/format'

function Stat({ label, value, note }: { label: string; value: number | string; note?: string }) {
  return (
    <Card className="px-5 py-4">
      <p className="text-xs text-ink-muted">{label}</p>
      <p className="mt-1 text-2xl font-semibold tabular-nums">{value}</p>
      {note && <p className="mt-0.5 text-xs text-ink-muted">{note}</p>}
    </Card>
  )
}

export default function Overview() {
  const nav = useNavigate()
  const { data, error, loading, reload } = useAsync(api.overview)
  const [seeding, setSeeding] = useState(false)
  const [seedError, setSeedError] = useState<Error | null>(null)

  async function seed() {
    setSeeding(true); setSeedError(null)
    try { await api.seedDemo(); reload() } catch (e) { setSeedError(e as Error) } finally { setSeeding(false) }
  }

  return (
    <>
      <PageHeader
        title="Overview"
        description="Research platform for predicting 6-month post-treatment brain tumor recurrence from clinical and multimodal MRI features."
        actions={<Button variant="primary" onClick={() => nav('/new-prediction')}><Plus className="h-4 w-4" />New prediction</Button>}
      />
      {loading && !data && <div className="flex justify-center py-16"><Spinner className="h-5 w-5" /></div>}
      {error && <ErrorAlert error={error} title="Could not load overview" />}
      {data && (
        <div className="fade-in space-y-6">
          {data.patients_demo > 0 && (
            <Alert kind="warning" title="Demonstration data">
              {data.patients_demo} of {data.patients_total} patient records are synthetic demo data (DEMO-xxx). They are not real patients.
            </Alert>
          )}

          <div className="grid gap-4 sm:grid-cols-3">
            <Stat label="Registered patients" value={data.patients_total} note={data.patients_demo ? `${data.patients_demo} synthetic demo` : undefined} />
            <Stat label="Prediction requests" value={data.predictions_total}
              note={Object.entries(data.predictions_by_status).map(([k, v]) => `${v} ${k}`).join(' · ') || undefined} />
            <Stat label="Completed predictions" value={data.predictions_by_status.completed ?? 0} note="Includes demo simulations" />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader title="Model integration" subtitle="Trained-model service" />
              <div className="flex items-start gap-3 px-5 py-4">
                <FlaskConical className="mt-0.5 h-4 w-4 text-ink-muted" />
                <div>
                  <Badge tone={data.model.model_loaded ? 'teal' : 'amber'}>{data.model.model_loaded ? 'Loaded' : 'No trained model'}</Badge>
                  <p className="mt-2 text-sm text-ink-soft">{data.model.message}</p>
                  {data.model.model_loaded ? (
                    <Link to="/insights" className="mt-2 inline-block text-xs text-navy-700 hover:underline">View evaluation metrics in Model Insights →</Link>
                  ) : (
                    <p className="mt-2 text-xs text-ink-muted">No performance metrics are shown: none exist until a model is trained and validated.</p>
                  )}
                </div>
              </div>
            </Card>
            <Card>
              <CardHeader title="Dataset readiness" />
              <div className="flex items-start gap-3 px-5 py-4">
                <Database className="mt-0.5 h-4 w-4 text-ink-muted" />
                <div>
                  <Badge tone={data.dataset.status === 'ready' ? 'teal' : 'amber'}>{data.dataset.status === 'ready' ? 'Ready' : 'Not configured'}</Badge>
                  <p className="mt-2 text-sm text-ink-soft">{data.dataset.message}</p>
                  <p className="mt-2 text-xs text-ink-muted">Candidates: {data.dataset.candidates.join(', ')}</p>
                </div>
              </div>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader title="Recent prediction activity" />
              {data.recent_predictions.length === 0 ? (
                <div className="p-5"><EmptyState title="No predictions yet">Submit a prediction to see activity here.</EmptyState></div>
              ) : (
                <ul className="divide-y divide-line">
                  {data.recent_predictions.map((p) => (
                    <li key={p.id}>
                      <Link to={p.status === 'completed' ? `/predictions/${p.id}` : `/predictions/${p.id}/processing`}
                        className="flex items-center justify-between px-5 py-3 text-sm hover:bg-paper">
                        <span className="flex items-center gap-2 font-medium">{p.patient_code}{p.mode === 'demo' && <DemoBadge />}</span>
                        <span className="flex items-center gap-3 text-xs text-ink-muted">{formatDateTime(p.created_at)}<StatusBadge status={p.status} /></span>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
            <Card>
              <CardHeader title="Recent patient records" />
              {data.recent_patients.length === 0 ? (
                <div className="space-y-3 p-5">
                  <EmptyState title="No patient records">
                    Create a patient in a new prediction{data.demo_mode_enabled ? ', or load synthetic demo patients to explore the interface.' : '.'}
                  </EmptyState>
                  {data.demo_mode_enabled && (
                    <div className="flex flex-col items-center gap-2">
                      <Button onClick={seed} disabled={seeding}>{seeding ? <Spinner /> : null}Load synthetic demo data</Button>
                      {seedError && <ErrorAlert error={seedError} />}
                    </div>
                  )}
                </div>
              ) : (
                <ul className="divide-y divide-line">
                  {data.recent_patients.map((p) => (
                    <li key={p.id} className="flex items-center justify-between px-5 py-3 text-sm">
                      <span className="flex items-center gap-2 font-medium">{p.patient_code}{p.is_demo && <DemoBadge />}</span>
                      <span className="text-xs text-ink-muted">{formatDateTime(p.created_at)}</span>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>

          <Card className="flex flex-wrap items-center justify-between gap-4 px-5 py-4">
            <div>
              <p className="text-sm font-medium">Start a new prediction</p>
              <p className="text-xs text-ink-muted">Enter clinical information, upload MRI sequences and run the pipeline.</p>
            </div>
            <Button variant="primary" onClick={() => nav('/new-prediction')}>Begin <ArrowRight className="h-4 w-4" /></Button>
          </Card>
        </div>
      )}
    </>
  )
}
