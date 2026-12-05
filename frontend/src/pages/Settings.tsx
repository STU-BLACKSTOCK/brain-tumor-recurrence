import { useState } from 'react'
import Alert from '../components/ui/Alert'
import Badge from '../components/ui/Badge'
import Button from '../components/ui/Button'
import { Card, CardHeader } from '../components/ui/Card'
import ModelSwitcher from '../components/ui/ModelSwitcher'
import { Disclaimer, ErrorAlert, KeyValue, PageHeader, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { API_BASE, api } from '../services/api'

export default function Settings() {
  const health = useAsync(api.health)
  const models = useAsync(api.modelsStatus)
  const [busy, setBusy] = useState<'seed' | 'clear' | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [err, setErr] = useState<Error | null>(null)
  const demo = health.data?.demo_mode_enabled

  async function run(kind: 'seed' | 'clear') {
    if (kind === 'clear' && !window.confirm('Delete all synthetic demo patients and their demo predictions? Real records are not affected.')) return
    setBusy(kind); setMsg(null); setErr(null)
    try {
      if (kind === 'seed') { const r = await api.seedDemo(); setMsg(r.created ? `Created ${r.created} synthetic demo patient(s).` : 'Demo patients already exist.') }
      else { const r = await api.clearDemo(); setMsg(`Removed ${r.deleted} demo patient(s).`) }
    } catch (e) { setErr(e as Error) } finally { setBusy(null) }
  }

  return (
    <>
      <PageHeader title="Settings" description="Connection and environment information. Backend options are configured through environment variables (.env), not from this page." />
      <div className="space-y-5">
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <CardHeader title="Backend connection" />
            <div className="px-5 py-2">
              {health.loading ? <div className="py-4"><Spinner /></div> : health.error ? <div className="py-3"><ErrorAlert error={health.error} title="Backend unreachable" /></div> : (
                <KeyValue rows={[['Status', <Badge tone="teal">{health.data!.status}</Badge>], ['API base URL', <code className="text-xs">{API_BASE}</code>],
                  ['Environment', health.data!.env], ['Demo mode', <Badge tone={demo ? 'amber' : 'neutral'}>{demo ? 'Enabled' : 'Disabled'}</Badge>]]} />
              )}
            </div>
          </Card>
          <Card>
            <CardHeader title="Model services" subtitle="Switch active model without editing .env" />
            <div className="px-5 py-2">
              {models.loading ? <div className="py-4"><Spinner /></div> : models.error ? <div className="py-3"><ErrorAlert error={models.error} /></div> : (
                <KeyValue rows={[
                  ['Trained model', <Badge tone={models.data!.real.model_loaded ? 'teal' : 'amber'}>{models.data!.real.model_loaded ? 'Loaded' : 'Not loaded'}</Badge>],
                  ['Version', models.data!.real.model_version ?? '—'],
                  ['Demo mock service', models.data!.demo ? 'Available' : 'Disabled'],
                ]} />
              )}
              <div className="border-t border-line py-3">
                <ModelSwitcher onSwitched={() => { models.reload() }} />
              </div>
              {models.data && <p className="border-t border-line py-3 text-xs text-ink-muted">{models.data.real.message}</p>}
            </div>
          </Card>
        </div>

        <Card>
          <CardHeader title="Demo data" subtitle="Synthetic patients (DEMO-xxx) for exploring the interface" />
          <div className="space-y-3 p-5">
            {!demo && !health.loading && <Alert>Demo mode is disabled on this server (DEMO_MODE_ENABLED=false).</Alert>}
            <div className="flex flex-wrap gap-2">
              <Button disabled={!demo || busy !== null} onClick={() => run('seed')}>{busy === 'seed' && <Spinner />}Load synthetic demo data</Button>
              <Button variant="danger" disabled={!demo || busy !== null} onClick={() => run('clear')}>{busy === 'clear' && <Spinner />}Remove demo data</Button>
            </div>
            {msg && <Alert>{msg}</Alert>}
            {err && <ErrorAlert error={err} />}
          </div>
        </Card>

        <Card>
          <CardHeader title="About" />
          <div className="space-y-2 px-5 py-4 text-sm text-ink-soft">
            <p>NeuroRecur — predictive modeling of post-treatment brain tumor recurrence using multimodal imaging.</p>
            <p>Frontend foundation v0.3 (research prototype).</p>
            <Disclaimer />
          </div>
        </Card>
      </div>
    </>
  )
}
