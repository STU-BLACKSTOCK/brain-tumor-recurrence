import { AlertCircle, Check, CircleDashed, Loader2, MinusCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import Alert from '../components/ui/Alert'
import Badge from '../components/ui/Badge'
import Button from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { ErrorAlert, PageHeader, ProgressBar, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { usePredictionStatus } from '../hooks/usePredictionStatus'
import { api } from '../services/api'
import type { StageStatus } from '../types/api'
import { cn, formatDuration } from '../utils/format'

function StageIcon({ s }: { s: StageStatus['status'] }) {
  const base = 'h-5 w-5'
  if (s === 'completed') return <span className="flex h-6 w-6 items-center justify-center rounded-full bg-teal-600 text-white"><Check className="h-3.5 w-3.5" /></span>
  if (s === 'running') return <Loader2 className={cn(base, 'animate-spin text-navy-600 motion-reduce:animate-none')} />
  if (s === 'failed') return <AlertCircle className={cn(base, 'text-rose-700')} />
  if (s === 'skipped') return <MinusCircle className={cn(base, 'text-ink-muted/60')} />
  return <CircleDashed className={cn(base, 'text-ink-muted/60')} />
}

export default function Processing() {
  const { id } = useParams()
  const nav = useNavigate()
  const { status, error, connectionLost, receivedAt } = usePredictionStatus(id)
  const { data: info } = useAsync(api.pipelineStages)
  const [now, setNow] = useState(Date.now())

  const running = status?.status === 'running' || status?.status === 'queued'
  useEffect(() => {
    if (!running) return
    const t = window.setInterval(() => setNow(Date.now()), 500)
    return () => window.clearInterval(t)
  }, [running])

  if (error) return <ErrorAlert error={error} title="Prediction not found" />
  if (!status) return <div className="flex justify-center py-16"><Spinner className="h-5 w-5" /></div>

  const elapsed = running && status.started_at
    ? status.elapsed_seconds + (now - receivedAt.current) / 1000 : status.elapsed_seconds
  const active = status.stages.find((s) => s.status === 'running')
  const failed = status.status === 'failed'
  const done = status.status === 'completed'
  const substeps = (key: string) => info?.find((i) => i.key === key)?.substeps ?? []

  return (
    <>
      <PageHeader title="Processing prediction"
        description="Each stage below is reported by the backend pipeline. A stage is marked complete only after the backend confirms it." />
      <div className="fade-in space-y-5">
        {status.is_demo && (
          <Alert kind="warning" title="Demo simulation">
            This is a simulated run to demonstrate the interface. No images are processed and no model is run.
          </Alert>
        )}
        {connectionLost && <Alert kind="error" title="Connection to the backend lost">Retrying… The pipeline may still be running on the server.</Alert>}
        {failed && status.error && (
          <Alert kind="error" title={`Processing stopped${status.error.stage ? ` at “${status.stages.find((s) => s.key === status.error!.stage)?.title}”` : ''}`}>
            <p>{status.error.message}</p>
            <p className="mt-1 text-xs opacity-80">Error code: {status.error.code}</p>
          </Alert>
        )}

        <Card className="px-6 py-5">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0">
              <p className="text-xs uppercase tracking-wide text-ink-muted">
                {done ? 'Finished' : failed ? 'Stopped' : active ? 'Current stage' : 'Queued'}
              </p>
              <h2 className="mt-1 text-lg font-semibold">
                {done ? 'Prediction complete' : failed ? 'Prediction failed' : active?.title ?? 'Waiting to start…'}
              </h2>
              {active && <p className="mt-1 max-w-xl text-sm text-ink-soft">{active.description}</p>}
              {active?.message && <p className="mt-2 text-sm text-navy-700" aria-live="polite">{active.message}</p>}
            </div>
            <div className="text-right">
              <p className="font-mono text-2xl tabular-nums">{formatDuration(elapsed)}</p>
              <p className="text-xs text-ink-muted">elapsed</p>
            </div>
          </div>
          <div className="mt-5 flex items-center gap-3">
            <ProgressBar value={status.progress_pct} className="flex-1" />
            <span className="w-12 text-right text-xs tabular-nums text-ink-muted">{Math.round(status.progress_pct)}%</span>
          </div>
          {(done || failed) && (
            <div className="mt-5 flex gap-2">
              {done && <Button variant="primary" onClick={() => nav(`/predictions/${status.id}`)}>View results</Button>}
              <Link to="/new-prediction"><Button>{failed ? 'Back to new prediction' : 'New prediction'}</Button></Link>
            </div>
          )}
        </Card>

        <Card>
          <ol className="divide-y divide-line">
            {status.stages.map((s, i) => (
              <li key={s.key} className={cn('flex gap-4 px-6 py-4', s.status === 'running' && 'bg-navy-50/50')}>
                <div className="flex w-6 justify-center pt-0.5"><StageIcon s={s.status} /></div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-3">
                    <p className={cn('text-sm font-medium', s.status === 'pending' || s.status === 'skipped' ? 'text-ink-muted' : 'text-ink')}>
                      {i + 1}. {s.title}
                    </p>
                    <span className="flex items-center gap-2 text-xs text-ink-muted">
                      {s.status === 'skipped' && <Badge>skipped</Badge>}
                      {s.status === 'failed' && <Badge tone="rose">failed</Badge>}
                      {s.elapsed_seconds != null && s.status !== 'pending' && <span className="tabular-nums">{formatDuration(s.elapsed_seconds)}</span>}
                    </span>
                  </div>
                  {(s.status === 'running' || s.status === 'failed') && (
                    <div className="mt-1.5 space-y-1.5">
                      <p className="text-xs text-ink-soft">{s.description}</p>
                      {s.status === 'running' && substeps(s.key).length > 0 && (
                        <ul className="space-y-0.5 text-xs text-ink-muted">
                          {substeps(s.key).map((t) => <li key={t} className={s.message?.endsWith(t) ? 'font-medium text-navy-700' : ''}>· {t}</li>)}
                        </ul>
                      )}
                      {s.status === 'running' && <ProgressBar value={s.progress * 100} className="max-w-xs" />}
                    </div>
                  )}
                  {s.status === 'completed' && s.message && <p className="mt-0.5 truncate text-xs text-ink-muted">{s.message}</p>}
                </div>
              </li>
            ))}
          </ol>
        </Card>
      </div>
    </>
  )
}
