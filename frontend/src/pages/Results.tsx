import { Download, FileQuestion, Trash2 } from 'lucide-react'
import { Suspense, lazy, useState } from 'react'
import { Link, Navigate, useNavigate, useParams } from 'react-router-dom'
import Alert from '../components/ui/Alert'
import Badge, { DemoBadge } from '../components/ui/Badge'
import Button from '../components/ui/Button'
import { Card, CardHeader } from '../components/ui/Card'
import SurvivalCurveCard from '../components/ui/SurvivalCurveCard'
import { Disclaimer, EmptyState, ErrorAlert, KeyValue, PageHeader, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { api } from '../services/api'
import { FORMAT_LABEL, formatDateTime, humanize } from '../utils/format'

const NiivueViewer = lazy(() => import('../components/viewer/NiivueViewer'))

export default function Results() {
  const { id = '' } = useParams()
  const nav = useNavigate()
  const pred = useAsync(() => api.getPrediction(id), [id])
  const res = useAsync(() => api.getResult(id), [id])
  const [overlayOpacity, setOverlayOpacity] = useState(0.55)
  const [delError, setDelError] = useState<Error | null>(null)
  const [deleting, setDeleting] = useState(false)

  async function removePrediction() {
    if (!window.confirm('Delete this prediction run and its generated report/artifacts? Patient scans are kept.')) return
    setDeleting(true); setDelError(null)
    try {
      await api.deletePrediction(id)
      nav('/history')
    } catch (e) {
      setDelError(e as Error); setDeleting(false)
    }
  }

  if (pred.loading || res.loading) return <div className="flex justify-center py-16"><Spinner className="h-5 w-5" /></div>
  if (res.error?.code === 'RESULT_NOT_READY') return <Navigate to={`/predictions/${id}/processing`} replace />
  if (res.error || pred.error) return <ErrorAlert error={(res.error ?? pred.error)!} title="Could not load result" />
  const p = pred.data!, r = res.data!.result
  const prob = r.probability

  return (
    <>
      <PageHeader
        title={`Prediction result · ${r.patient_code}`}
        description={`Recurrence/progression within ${r.horizon_months} months of the prediction timepoint.`}
        actions={
          <div className="flex items-center gap-2">
            <a href={api.reportUrl(id)} download><Button variant="primary"><Download className="h-4 w-4" />Download report</Button></a>
            <Button variant="danger" onClick={removePrediction} disabled={deleting}>{deleting ? <Spinner /> : <Trash2 className="h-4 w-4" />}Delete</Button>
          </div>
        }
      />
      {delError && <div className="mb-4"><ErrorAlert error={delError} title="Could not delete prediction" /></div>}
      <div className="fade-in space-y-5">
        {r.is_demo && (
          <Alert kind="warning" title="Demo output">
            Produced by the simulated pipeline. The value below is a synthetic placeholder, not a model prediction.
          </Alert>
        )}

        <div className="grid gap-5 lg:grid-cols-3">
          <Card className={`lg:col-span-2 ${r.probability_is_synthetic ? 'border-dashed' : ''}`}>
            <CardHeader title="Predicted recurrence risk" subtitle={`Prediction window: ${r.horizon_months} months`} />
            <div className="grid gap-6 px-5 py-6 sm:grid-cols-2">
              <div>
                <p className="text-xs text-ink-muted">Recurrence probability</p>
                {prob == null ? (
                  <p className="mt-1 text-lg font-medium text-ink-muted">Not available</p>
                ) : (
                  <>
                    <p className={`mt-1 text-4xl font-semibold tabular-nums ${r.probability_is_synthetic ? 'text-ink-muted/70' : 'text-ink'}`}>
                      {(prob * 100).toFixed(1)}%
                    </p>
                    {r.probability_is_synthetic && <Badge tone="amber" className="mt-2">Synthetic placeholder</Badge>}
                  </>
                )}
              </div>
              <div>
                <p className="text-xs text-ink-muted">Risk category</p>
                <p className="mt-1 text-lg font-medium text-ink-muted">{r.risk_category ?? 'Not defined'}</p>
                {!r.risk_category && <p className="mt-1 text-xs text-ink-muted">Shown only when a validated threshold exists.</p>}
              </div>
            </div>
          </Card>
          <Card>
            <CardHeader title="Prediction details" />
            <div className="px-5 py-2">
              <KeyValue rows={[
                ['Patient', <span className="flex items-center justify-end gap-2">{r.patient_code}{r.is_demo && <DemoBadge />}</span>],
                ['Date', formatDateTime(p.finished_at)],
                ['Window', `${r.horizon_months} months`],
                ['Model version', r.model_version],
                ['Mode', humanize(p.mode)],
              ]} />
            </div>
          </Card>
        </div>

        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <CardHeader title="Input data summary" />
            <div className="px-5 py-2">
              <KeyValue rows={['age', 'sex', 'mgmt_status', 'idh_status', 'extent_of_resection', 'radiotherapy', 'radiotherapy_dose_gy',
                'chemotherapy', 'chemotherapy_regimen', 'kps'].map((k): [string, string] => [k.replace(/_/g, ' '), humanize(r.input_summary[k])])} />
            </div>
            {!!r.input_summary.warnings?.length && (
              <div className="border-t border-line px-5 py-3">
                <p className="mb-1 text-xs font-medium text-ink-soft">Input notes</p>
                <ul className="space-y-0.5 text-xs text-ink-muted">{r.input_summary.warnings.map((w) => <li key={w}>· {w}</li>)}</ul>
              </div>
            )}
          </Card>
          <Card>
            <CardHeader title="MRI scan summary" subtitle={`${r.scan_summary.length} volume(s) · ${r.input_summary.timepoints?.length ?? 0} timepoint(s)`} />
            <table className="w-full">
              <thead><tr><th className="th">Modality</th><th className="th">Timepoint</th><th className="th">Format</th><th className="th">Shape</th></tr></thead>
              <tbody className="divide-y divide-line">
                {r.scan_summary.map((s) => (
                  <tr key={s.id}>
                    <td className="td font-medium">{s.modality}</td><td className="td">{s.timepoint_label}</td>
                    <td className="td text-ink-soft">{FORMAT_LABEL[s.file_format] ?? s.file_format}</td>
                    <td className="td text-ink-muted tabular-nums">{s.shape?.join('×') ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        </div>

        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <CardHeader title="Contributing features" subtitle={r.top_features.some((f) => f.synthetic) ? 'Synthetic demo values' : 'Signed contribution to predicted risk'} />
            {r.top_features.length === 0 ? (
              <div className="p-5"><EmptyState title="No feature attribution available" /></div>
            ) : (
              <ul className="space-y-3 px-5 py-4">
                {r.top_features.map((f) => (
                  <li key={f.name} className="text-sm">
                    <div className="mb-1 flex justify-between text-xs"><span className="capitalize">{f.name.replace(/_/g, ' ')}</span>
                      <span className="tabular-nums text-ink-muted">{f.contribution > 0 ? '+' : ''}{f.contribution.toFixed(3)}</span></div>
                    <div className="relative h-1.5 rounded-full bg-black/5">
                      <div className="absolute inset-y-0 left-1/2 w-px bg-line" />
                      <div className={`absolute inset-y-0 rounded-full ${f.contribution >= 0 ? 'bg-navy-600/70' : 'bg-teal-600/70'}`}
                        style={f.contribution >= 0 ? { left: '50%', width: `${Math.min(Math.abs(f.contribution), 0.5) * 100}%` }
                          : { right: '50%', width: `${Math.min(Math.abs(f.contribution), 0.5) * 100}%` }} />
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </Card>
          <Card>
            <CardHeader title="Explainability visualizations" subtitle="Grad-CAM / SHAP" />
            <div className="p-5">
              {(() => {
                const cam = r.explainability?.find((e) => e.url && (e.kind === 'gradcam' || e.kind === 'mask'))
                const refScan = cam ? (r.scan_summary.find((s) => s.id === cam.ref_scan_id) ?? r.scan_summary[0]) : undefined
                if (!cam || !refScan) {
                  return (
                    <EmptyState icon={<FileQuestion className="h-6 w-6" />} title="Not available">
                      Grad-CAM and SHAP visualizations will appear here once an imaging model produces them.
                    </EmptyState>
                  )
                }
                const volName = `scan_${refScan.id}${refScan.file_format === 'nifti_gz' ? '.nii.gz' : '.nii'}`
                return (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between text-xs text-ink-muted">
                      <span>{cam.label}</span>
                      <label className="flex items-center gap-2">
                        Opacity
                        <input type="range" min={0.1} max={0.9} step={0.05} value={overlayOpacity}
                          onChange={(e) => setOverlayOpacity(Number(e.target.value))} className="w-24 accent-[#27456b]" />
                      </label>
                    </div>
                    <div style={{ height: 320 }}>
                      <Suspense fallback={<div className="flex h-full items-center justify-center"><Spinner /></div>}>
                        <NiivueViewer volumeUrl={api.scanFileUrl(p.patient_id, refScan.id)} volumeName={volName}
                          overlayUrl={cam.url} overlayName={cam.filename} overlayOpacity={overlayOpacity}
                          layout="multiplanar" mouseMode="crosshair" zoom={1} />
                      </Suspense>
                    </div>
                    <Link className="inline-block text-xs text-navy-700 hover:underline"
                      to={`/viewer?patient=${p.patient_id}&scan=${refScan.id}&overlay=${encodeURIComponent(cam.url)}`}>
                      Open overlay in MRI Viewer →
                    </Link>
                  </div>
                )
              })()}
            </div>
          </Card>
        </div>

        {!r.is_demo && <SurvivalCurveCard patientId={p.patient_id} />}

        <Card className="px-5 py-4"><Disclaimer /></Card>
        <Link to="/new-prediction" className="inline-block text-sm text-navy-700 hover:underline">← Start another prediction</Link>
      </div>
    </>
  )
}
