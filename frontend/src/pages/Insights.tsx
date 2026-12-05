import { useState, type ReactNode } from 'react'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import Alert from '../components/ui/Alert'
import Badge from '../components/ui/Badge'
import { Card, CardHeader } from '../components/ui/Card'
import { ErrorAlert, PageHeader, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { api } from '../services/api'
import type { EvaluationMetrics, SurvivalSummary } from '../types/api'

const EMPTY = 'Model evaluation data will appear after training and validation.'
const AXIS = { fontSize: 11, fill: '#7a8494' }
const fmt = (v: number | undefined) => (v == null ? '—' : v.toFixed(3))

function Panel({ title, subtitle, children, empty, emptyText = EMPTY }:
  { title: string; subtitle?: string; children?: ReactNode; empty: boolean; emptyText?: string }) {
  return (
    <Card>
      <CardHeader title={title} subtitle={subtitle} />
      <div className="p-5">
        {empty
          ? <div className="flex h-48 items-center justify-center rounded-md border border-dashed border-line px-6 text-center text-sm text-ink-muted">{emptyText}</div>
          : children}
      </div>
    </Card>
  )
}

function Curve({ points, x, y, xLabel, yLabel, diagonal }:
  { points: Record<string, number>[]; x: string; y: string; xLabel: string; yLabel: string; diagonal?: boolean }) {
  return (
    <div className="h-56">
      <ResponsiveContainer>
        <LineChart data={points} margin={{ top: 4, right: 12, bottom: 16, left: 4 }}>
          <CartesianGrid stroke="#e6e2db" strokeDasharray="3 3" />
          <XAxis dataKey={x} type="number" domain={[0, 1]} tick={AXIS} label={{ value: xLabel, position: 'insideBottom', offset: -8, style: AXIS }} />
          <YAxis type="number" domain={[0, 1]} tick={AXIS} label={{ value: yLabel, angle: -90, position: 'insideLeft', style: AXIS }} />
          <Tooltip formatter={(v) => (typeof v === 'number' ? v.toFixed(3) : String(v))} />
          {diagonal && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#b9b4aa" strokeDasharray="4 4" />}
          <Line dataKey={y} dot={false} stroke="#27456b" strokeWidth={2} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

function Dashboard({ m }: { m: EvaluationMetrics }) {
  const zip = (a: number[] = [], b: number[] = [], ka: string, kb: string) => a.map((v, i) => ({ [ka]: v, [kb]: b[i] }))
  const s = m.scalars ?? {}
  const cm = m.confusion_matrix
  const scalarRows: [string, number | undefined][] = [['ROC-AUC', s.roc_auc], ['PR-AUC', s.pr_auc], ['Accuracy', s.accuracy], ['Precision', s.precision],
    ['Recall', s.recall], ['Sensitivity', s.sensitivity], ['Specificity', s.specificity], ['F1-score', s.f1], ['Brier score', s.brier]]
  const hasScalars = Object.keys(s).length > 0
  return (
    <div className="space-y-5">
      <Alert title="Evaluation data loaded">
        Read from the model's <code>metrics.json</code>
        {m.model_version ? <> · model {m.model_version}</> : null}{m.split ? <> · {m.split} split</> : null}{m.n_samples ? <> · n = {m.n_samples}</> : null}.
        These figures are exactly what the training code wrote; the application does not compute or alter them.
      </Alert>
      <Panel title="Summary metrics" subtitle="Sensitivity, specificity, F1 and others" empty={!hasScalars}>
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
          {scalarRows.map(([k, v]) => (<div key={k}><p className="text-xs text-ink-muted">{k}</p><p className="text-xl font-semibold tabular-nums">{fmt(v)}</p></div>))}
        </div>
      </Panel>
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title="ROC curve" empty={!m.roc}>{m.roc && <Curve points={zip(m.roc.fpr, m.roc.tpr, 'fpr', 'tpr')} x="fpr" y="tpr" xLabel="False positive rate" yLabel="True positive rate" diagonal />}</Panel>
        <Panel title="Precision–recall curve" empty={!m.pr}>{m.pr && <Curve points={zip(m.pr.recall, m.pr.precision, 'recall', 'precision')} x="recall" y="precision" xLabel="Recall" yLabel="Precision" />}</Panel>
        <Panel title="Calibration curve" empty={!m.calibration}>{m.calibration && <Curve points={zip(m.calibration.mean_predicted, m.calibration.fraction_positive, 'p', 'f')} x="p" y="f" xLabel="Mean predicted probability" yLabel="Fraction of positives" diagonal />}</Panel>
        <Panel title="Confusion matrix" empty={!cm}>
          {cm && (
            <table className="mx-auto text-center text-sm">
              <thead><tr><th /><th className="th text-center">Predicted no recurrence</th><th className="th text-center">Predicted recurrence</th></tr></thead>
              <tbody>
                {([['Actual no recurrence', cm[0]], ['Actual recurrence', cm[1]]] as const).map(([l, row]) => (
                  <tr key={l}><th className="th pr-4 text-right">{l}</th>{row.map((v, i) => <td key={i} className="border border-line px-6 py-4 text-lg font-semibold tabular-nums">{v}</td>)}</tr>
                ))}
              </tbody>
            </table>
          )}
        </Panel>
        <Panel title="SHAP feature importance" subtitle="Mean |SHAP value|" empty={!m.shap_importance?.length}>
          {m.shap_importance && (
            <div style={{ height: Math.max(180, m.shap_importance.length * 28) }}>
              <ResponsiveContainer>
                <BarChart data={m.shap_importance} layout="vertical" margin={{ left: 40, right: 12 }}>
                  <CartesianGrid stroke="#e6e2db" strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" tick={AXIS} /><YAxis type="category" dataKey="feature" tick={AXIS} width={120} />
                  <Tooltip /><Bar dataKey="mean_abs_shap" fill="#3b7a80" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Panel>
        <Panel title="Grad-CAM visualizations" empty={!(m.model_version?.includes('resnet3d') || m.model_version?.includes('fusion'))}
          emptyText="Grad-CAM applies to imaging/CNN models (`resnet3d_mu-0.3.0` and `fusion_mu-0.5.0`); switch to one to generate 3D MRI heatmaps per prediction.">
          <p className="text-sm text-ink-soft">
            This model supports live <b>3D Grad-CAM</b> heatmap generation during real predictions. Submit a prediction using this model,
            then open the result in <b>MRI Viewer</b> and toggle the Grad-CAM overlay to inspect 3D spatial activations.
          </p>
        </Panel>
      </div>
      <Panel title="Model comparison" subtitle="Clinical-only, radiomics+clinical, MRI-only, longitudinal, fusion" empty={!m.model_comparison?.length}>
        <table className="w-full"><thead><tr><th className="th">Model</th><th className="th">ROC-AUC</th><th className="th">PR-AUC</th><th className="th">F1</th></tr></thead>
          <tbody className="divide-y divide-line">{m.model_comparison?.map((r) => (
            <tr key={r.model}><td className="td font-medium">{r.model}</td><td className="td tabular-nums">{fmt(r.roc_auc)}</td><td className="td tabular-nums">{fmt(r.pr_auc)}</td><td className="td tabular-nums">{fmt(r.f1)}</td></tr>))}</tbody></table>
      </Panel>
    </div>
  )
}

function SurvivalPanel({ s }: { s: SurvivalSummary }) {
  return (
    <Card>
      <CardHeader title="Model 6 — Penalized Cox PH Survival (survival_mu-0.1.0)" subtitle="Right-censored progression-free survival from T0 on MU-Glioma-Post" />
      <div className="grid grid-cols-2 gap-4 p-5 sm:grid-cols-4">
        <div><p className="text-xs text-ink-muted">OOF Concordance Index</p><p className="text-xl font-semibold tabular-nums">{s.oof_c_index.toFixed(3)}</p></div>
        <div><p className="text-xs text-ink-muted">Total Patients</p><p className="text-xl font-semibold tabular-nums">{s.n_patients}</p></div>
        <div><p className="text-xs text-ink-muted">Observed Events</p><p className="text-xl font-semibold tabular-nums">{s.n_events}</p></div>
        <div><p className="text-xs text-ink-muted">Censored</p><p className="text-xl font-semibold tabular-nums">{s.n_censored}</p></div>
      </div>
    </Card>
  )
}

export default function Insights() {
  const [selectedId, setSelectedId] = useState<string>('')
  const models = useAsync(api.availableModels)
  const { data, error, loading } = useAsync(() => api.evaluation(selectedId || undefined), [selectedId])
  const withMetrics = models.data?.filter((m) => m.has_metrics) ?? []
  const currentId = selectedId || models.data?.find((m) => m.active)?.id || ''

  return (
    <>
      <PageHeader title="Model insights" description="Evaluation metrics, curves, SHAP attributions, and survival concordance read directly from trained checkpoints." />
      {withMetrics.length > 0 && (
        <Card className="mb-5 px-5 py-3">
          <div className="flex flex-wrap items-center gap-3">
            <label htmlFor="insights-model-select" className="text-xs font-medium text-ink">Inspect checkpoint metrics:</label>
            <select
              id="insights-model-select"
              value={currentId}
              onChange={(e) => setSelectedId(e.target.value)}
              className="rounded-md border border-line bg-white px-3 py-1.5 text-sm text-ink focus:border-navy-600 focus:outline-none"
            >
              {withMetrics.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id}{m.active ? ' (Active)' : ''}{!m.servable ? ' (Benchmark)' : ''}
                </option>
              ))}
            </select>
            {models.data?.find((m) => m.id === currentId)?.active && <Badge tone="teal">Active model</Badge>}
          </div>
        </Card>
      )}
      {loading && <div className="flex justify-center py-16"><Spinner className="h-5 w-5" /></div>}
      {error && <ErrorAlert error={error} />}
      {data && !data.available && (
        <div className="fade-in space-y-5">
          <Alert title="No evaluation data">{data.message}</Alert>
          <div className="grid gap-5 lg:grid-cols-2">
            {['ROC curve', 'Precision–recall curve', 'Confusion matrix', 'Calibration curve', 'SHAP feature importance', 'Grad-CAM visualizations'].map((t) => <Panel key={t} title={t} empty />)}
            <Panel title="Sensitivity, specificity & F1-score" empty />
            <Panel title="Model comparison" subtitle="Clinical-only, radiomics+clinical, MRI-only, longitudinal, fusion" empty />
          </div>
        </div>
      )}
      {data?.available && data.metrics && (
        <div className="fade-in space-y-5">
          <Dashboard m={data.metrics} />
          {data.survival && <SurvivalPanel s={data.survival} />}
        </div>
      )}
    </>
  )
}
