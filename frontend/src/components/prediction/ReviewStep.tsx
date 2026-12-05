import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import Alert from '../ui/Alert'
import Badge from '../ui/Badge'
import Button from '../ui/Button'
import { Card, CardHeader } from '../ui/Card'
import ModelSwitcher from '../ui/ModelSwitcher'
import { Disclaimer, ErrorAlert, Spinner } from '../ui/misc'
import { PatientSummary } from './PatientStep'
import { useAsync } from '../../hooks/useAsync'
import { api } from '../../services/api'
import type { Patient, PredictionMode, Scan } from '../../types/api'
import { cn } from '../../utils/format'

export default function ReviewStep({ patient, scans, selected, onBack }:
  { patient: Patient; scans: Scan[]; selected: Set<number>; onBack: () => void }) {
  const nav = useNavigate()
  const models = useAsync(api.modelsStatus, [])
  const [mode, setMode] = useState<PredictionMode | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Error | null>(null)

  const chosen = scans.filter((s) => selected.has(s.id))
  const mods = [...new Set(chosen.map((s) => s.modality))]
  const tps = new Set(chosen.map((s) => s.timepoint_index)).size
  const demoAvailable = !!models.data?.demo
  const effective: PredictionMode = mode ?? (demoAvailable ? 'demo' : 'real')
  const realReady = !!models.data?.real.model_loaded

  async function submit() {
    setBusy(true); setError(null)
    try {
      const p = await api.createPrediction({ patient_id: patient.id, scan_ids: chosen.map((s) => s.id), mode: effective, horizon_months: 6 })
      nav(`/predictions/${p.id}/processing`)
    } catch (e) { setError(e as Error); setBusy(false) }
  }

  const modeCard = (m: PredictionMode, title: string, text: string, disabled?: boolean) => (
    <button type="button" disabled={disabled} onClick={() => setMode(m)} aria-pressed={effective === m}
      className={cn('rounded-lg border p-4 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-50',
        effective === m ? 'border-navy-600 bg-navy-50/60' : 'border-line bg-white hover:bg-paper')}>
      <p className="flex items-center gap-2 text-sm font-medium">{title}{m === 'demo' && <Badge tone="amber">Demo</Badge>}</p>
      <p className="mt-1 text-xs text-ink-soft">{text}</p>
    </button>
  )

  return (
    <div className="space-y-5">
      <div className="grid gap-5 lg:grid-cols-2">
        <Card><CardHeader title="Patient" /><div className="px-5 py-2"><PatientSummary p={patient} /></div></Card>
        <Card>
          <CardHeader title="MRI input" subtitle={`${chosen.length} volume(s) selected`} />
          <div className="space-y-3 px-5 py-4 text-sm">
            <p><span className="text-ink-muted">Sequences:</span> {mods.join(', ') || '—'}</p>
            <p><span className="text-ink-muted">Timepoints:</span> {tps}{tps < 2 && <span className="text-amber-700"> — longitudinal features unavailable</span>}</p>
            <p><span className="text-ink-muted">Prediction window:</span> 6 months after the prediction timepoint</p>
          </div>
        </Card>
      </div>

      <Card>
        <CardHeader title="Processing mode" subtitle="Demo and real runs are kept completely separate." />
        <div className="space-y-4 p-5">
          {models.loading ? <Spinner /> : models.error ? <ErrorAlert error={models.error} /> : (
            <>
              <div className="grid gap-3 sm:grid-cols-2">
                {modeCard('demo', 'Demo simulation', 'Simulates each pipeline stage to demonstrate the interface. No images are processed; the result is a synthetic placeholder.', !demoAvailable)}
                {modeCard('real', 'Real pipeline', 'Runs the actual pipeline and trained model.')}
              </div>
              {effective === 'real' && (
                <div className="rounded-md border border-line bg-paper p-3">
                  <ModelSwitcher onSwitched={() => { models.reload() }} />
                </div>
              )}
              {effective === 'real' && !realReady && (
                <Alert kind="warning" title="Real pipeline is not ready">
                  Input validation will run, but the run will stop at the first unimplemented stage because preprocessing and the trained model are not integrated yet. No result will be fabricated.
                </Alert>
              )}
              {effective === 'real' && realReady && models.data?.real.details?.requires_imaging === false && (
                <Alert kind="info" title="Clinical-only baseline active">
                  The active model ({models.data.real.model_version}) uses clinical features only; MRI voxel preprocessing and segmentation stages will be skipped during this run.
                </Alert>
              )}
              {effective === 'real' && realReady && models.data?.real.details?.requires_imaging === true && models.data?.real.details?.architecture !== 'resnet3d' && (
                <Alert kind="info" title="Tumor mask required for radiomics / fusion">
                  Remember to include the patient's tumor segmentation mask uploaded under modality <code>OTHER</code> with <code>mask</code> in the filename (for example <code>tumorMask.nii.gz</code>).
                </Alert>
              )}
              {!demoAvailable && <Alert>Demo mode is disabled on this server.</Alert>}
            </>
          )}
        </div>
      </Card>

      {error && <ErrorAlert error={error} title="Could not submit prediction" />}
      <Card className="px-5 py-4"><Disclaimer /></Card>
      <div className="flex justify-between">
        <Button variant="ghost" onClick={onBack} disabled={busy}>Back</Button>
        <Button variant="primary" onClick={submit} disabled={busy || models.loading || chosen.length === 0}>
          {busy && <Spinner className="text-white" />}Submit prediction
        </Button>
      </div>
    </div>
  )
}
