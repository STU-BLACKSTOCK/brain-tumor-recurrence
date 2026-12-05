import { ArrowLeft, Eye, Pencil, Plus, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import Badge, { DemoBadge, StatusBadge } from '../components/ui/Badge'
import Button from '../components/ui/Button'
import { Card, CardHeader } from '../components/ui/Card'
import { Field, Select, TextInput } from '../components/ui/Field'
import SurvivalCurveCard from '../components/ui/SurvivalCurveCard'
import { EmptyState, ErrorAlert, KeyValue, PageHeader, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { api } from '../services/api'
import type { PatientUpdate } from '../types/api'
import { FORMAT_LABEL, formatBytes, formatDateTime, humanize } from '../utils/format'

export default function PatientDetail() {
  const { id } = useParams()
  const pid = Number(id)
  const nav = useNavigate()
  const patient = useAsync(() => api.getPatient(pid), [pid])
  const scans = useAsync(() => api.listScans(pid), [pid])
  const preds = useAsync(() => api.listPredictions({ patient_id: pid, limit: 100 }), [pid])
  const [deleting, setDeleting] = useState(false)
  const [delError, setDelError] = useState<Error | null>(null)
  const [editing, setEditing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [form, setForm] = useState({
    age: '', sex: '', diagnosis: '', mgmt_status: '', idh_status: '',
    extent_of_resection: '', kps: '', radiotherapy: '', radiotherapy_dose_gy: '',
    chemotherapy: '', notes: '',
  })

  if (patient.loading) return <div className="flex justify-center py-16"><Spinner className="h-5 w-5" /></div>
  if (patient.error) return <ErrorAlert error={patient.error} title="Patient not found" />
  const p = patient.data!

  function startEdit() {
    setForm({
      age: p.age != null ? String(p.age) : '',
      sex: p.sex ?? '',
      diagnosis: p.diagnosis ?? '',
      mgmt_status: p.mgmt_status ?? '',
      idh_status: p.idh_status ?? '',
      extent_of_resection: p.extent_of_resection ?? '',
      kps: p.kps != null ? String(p.kps) : '',
      radiotherapy: p.radiotherapy === true ? 'yes' : p.radiotherapy === false ? 'no' : '',
      radiotherapy_dose_gy: p.radiotherapy_dose_gy != null ? String(p.radiotherapy_dose_gy) : '',
      chemotherapy: p.chemotherapy === true ? 'yes' : p.chemotherapy === false ? 'no' : '',
      notes: p.notes ?? '',
    })
    setEditing(true)
  }

  async function saveEdit() {
    setSaving(true); setDelError(null)
    const strOrNull = (v: string) => (v.trim() ? v.trim() : null)
    const numOrNull = (v: string) => (v.trim() !== '' ? Number(v) : null)
    const boolOrNull = (v: string) => (v === '' ? null : v === 'yes')
    const payload: PatientUpdate = {
      age: numOrNull(form.age),
      sex: strOrNull(form.sex),
      diagnosis: strOrNull(form.diagnosis),
      mgmt_status: strOrNull(form.mgmt_status),
      idh_status: strOrNull(form.idh_status),
      extent_of_resection: strOrNull(form.extent_of_resection),
      kps: numOrNull(form.kps),
      radiotherapy: boolOrNull(form.radiotherapy),
      radiotherapy_dose_gy: numOrNull(form.radiotherapy_dose_gy),
      chemotherapy: boolOrNull(form.chemotherapy),
      notes: strOrNull(form.notes),
    } as PatientUpdate
    try {
      await api.updatePatient(p.id, payload)
      setEditing(false)
      patient.reload()
    } catch (e) {
      setDelError(e as Error)
    } finally {
      setSaving(false)
    }
  }

  async function removeScan(scanId: number) {
    if (!window.confirm('Delete this scan and its uploaded file?')) return
    setDelError(null)
    try { await api.deleteScan(p.id, scanId); scans.reload(); patient.reload() } catch (e) { setDelError(e as Error) }
  }

  async function remove() {
    if (!window.confirm(`Delete ${p.patient_code} and all of its scans, predictions and uploaded files? This cannot be undone.`)) return
    setDeleting(true); setDelError(null)
    try { await api.deletePatient(p.id); nav('/patients') } catch (e) { setDelError(e as Error); setDeleting(false) }
  }

  return (
    <>
      <Link to="/patients" className="mb-3 inline-flex items-center gap-1 text-sm text-ink-soft hover:text-ink"><ArrowLeft className="h-3.5 w-3.5" />Patient records</Link>
      <PageHeader title={p.patient_code} description={`Added ${formatDateTime(p.created_at)}`}
        actions={
          <div className="flex gap-2">
            <Button onClick={() => nav(`/viewer?patient=${p.id}`)}><Eye className="h-4 w-4" />MRI viewer</Button>
            <Button variant="primary" onClick={() => nav(`/new-prediction?patient=${p.id}`)}><Plus className="h-4 w-4" />New prediction</Button>
          </div>} />
      {p.is_demo && <div className="mb-5"><Badge tone="amber">Synthetic demo patient — not a real person</Badge></div>}
      {delError && <div className="mb-4"><ErrorAlert error={delError} title="Could not delete" /></div>}

      <div className="space-y-5">
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <CardHeader
              title="Patient & clinical information"
              action={!editing ? <Button onClick={startEdit}><Pencil className="h-3.5 w-3.5" />Edit</Button> : undefined}
            />
            {editing ? (
              <div className="space-y-3 p-5">
                <div className="grid gap-3 sm:grid-cols-2">
                  <Field label="Age"><TextInput type="number" min={0} max={120} value={form.age} onChange={(e) => setForm({ ...form, age: e.target.value })} /></Field>
                  <Field label="Sex"><Select unknownLabel="Unknown" value={form.sex} onChange={(e) => setForm({ ...form, sex: e.target.value })} options={[['female', 'Female'], ['male', 'Male'], ['other', 'Other']]} /></Field>
                  <Field label="Diagnosis"><TextInput value={form.diagnosis} onChange={(e) => setForm({ ...form, diagnosis: e.target.value })} /></Field>
                  <Field label="KPS (0–100)"><TextInput type="number" min={0} max={100} value={form.kps} onChange={(e) => setForm({ ...form, kps: e.target.value })} /></Field>
                  <Field label="MGMT status"><Select unknownLabel="Unknown" value={form.mgmt_status} onChange={(e) => setForm({ ...form, mgmt_status: e.target.value })} options={[['methylated', 'Methylated'], ['unmethylated', 'Unmethylated'], ['unknown', 'Unknown']]} /></Field>
                  <Field label="IDH status"><Select unknownLabel="Unknown" value={form.idh_status} onChange={(e) => setForm({ ...form, idh_status: e.target.value })} options={[['mutant', 'Mutant'], ['wildtype', 'Wildtype'], ['unknown', 'Unknown']]} /></Field>
                  <Field label="Extent of resection"><Select unknownLabel="Unknown" value={form.extent_of_resection} onChange={(e) => setForm({ ...form, extent_of_resection: e.target.value })} options={[['gross_total', 'Gross total'], ['subtotal', 'Subtotal'], ['biopsy', 'Biopsy only'], ['unknown', 'Unknown']]} /></Field>
                  <Field label="Radiotherapy"><Select unknownLabel="Unknown" value={form.radiotherapy} onChange={(e) => setForm({ ...form, radiotherapy: e.target.value })} options={[['yes', 'Yes'], ['no', 'No']]} /></Field>
                  <Field label="Radiotherapy dose (Gy)"><TextInput type="number" min={0} max={100} step="0.5" value={form.radiotherapy_dose_gy} onChange={(e) => setForm({ ...form, radiotherapy_dose_gy: e.target.value })} /></Field>
                  <Field label="Chemotherapy"><Select unknownLabel="Unknown" value={form.chemotherapy} onChange={(e) => setForm({ ...form, chemotherapy: e.target.value })} options={[['yes', 'Yes'], ['no', 'No']]} /></Field>
                </div>
                <Field label="Clinical notes"><TextInput value={form.notes} onChange={(e) => setForm({ ...form, notes: e.target.value })} /></Field>
                <div className="flex justify-end gap-2 pt-2">
                  <Button variant="ghost" onClick={() => setEditing(false)} disabled={saving}>Cancel</Button>
                  <Button variant="primary" onClick={saveEdit} disabled={saving}>{saving && <Spinner />}Save changes</Button>
                </div>
              </div>
            ) : (
              <div className="px-5 py-2">
                <KeyValue rows={[
                  ['Age', humanize(p.age)], ['Sex', humanize(p.sex)], ['Diagnosis', humanize(p.diagnosis)],
                  ['MGMT status', humanize(p.mgmt_status)], ['IDH status', humanize(p.idh_status)], ['KPS', humanize(p.kps)],
                  ['Surgery type', humanize(p.surgery_type)], ['Extent of resection', humanize(p.extent_of_resection)],
                  ['Surgery date', humanize(p.surgery_date)], ['Radiotherapy', humanize(p.radiotherapy)],
                  ['Radiotherapy dose', p.radiotherapy_dose_gy != null ? `${p.radiotherapy_dose_gy} Gy` : '—'],
                  ['Chemotherapy', humanize(p.chemotherapy)], ['Regimen', humanize(p.chemotherapy_regimen)],
                ]} />
                {p.notes && <p className="border-t border-line py-3 text-sm text-ink-soft">{p.notes}</p>}
              </div>
            )}
          </Card>

          <Card>
            <CardHeader title="Prediction records" subtitle={`${preds.data?.total ?? 0} request(s)`} />
            {preds.loading ? <div className="flex justify-center p-8"><Spinner /></div> : preds.error ? <div className="p-5"><ErrorAlert error={preds.error} /></div> :
              preds.data!.items.length === 0 ? <div className="p-5"><EmptyState title="No predictions yet" /></div> : (
                <ul className="divide-y divide-line">
                  {preds.data!.items.map((x) => (
                    <li key={x.id} className="flex items-center justify-between gap-2 px-5 py-3 text-sm hover:bg-paper">
                      <Link to={x.status === 'completed' ? `/predictions/${x.id}` : `/predictions/${x.id}/processing`} className="flex min-w-0 flex-1 items-center justify-between gap-2">
                        <span className="flex items-center gap-2 text-ink-soft">{formatDateTime(x.created_at)}{x.is_demo && <DemoBadge />}</span>
                        <StatusBadge status={x.status} />
                      </Link>
                      <button type="button" onClick={async () => {
                        if (!window.confirm('Delete this prediction run? Patient scans are kept.')) return
                        setDelError(null)
                        try { await api.deletePrediction(x.id); preds.reload() } catch (e) { setDelError(e as Error) }
                      }} aria-label={`Delete prediction ${x.id}`} title="Delete prediction"
                        className="rounded p-1 text-ink-muted hover:bg-black/5 hover:text-rose-700"><Trash2 className="h-3.5 w-3.5" /></button>
                    </li>
                  ))}
                </ul>
              )}
          </Card>
        </div>

        <SurvivalCurveCard patientId={p.id} />

        <Card>
          <CardHeader title="MRI scans" subtitle="Imaging volumes associated with this patient" />
          {scans.loading ? <div className="flex justify-center p-8"><Spinner /></div> : scans.error ? <div className="p-5"><ErrorAlert error={scans.error} /></div> :
            scans.data!.length === 0 ? <div className="p-5"><EmptyState title="No scans uploaded" /></div> : (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[640px]">
                  <thead><tr><th className="th">Modality</th><th className="th">Timepoint</th><th className="th">Acquired</th><th className="th">Format</th><th className="th">Shape</th><th className="th">Size</th><th className="th" /></tr></thead>
                  <tbody className="divide-y divide-line">
                    {scans.data!.map((s) => {
                      const viewable = !s.is_demo && s.file_format !== 'dicom_zip'
                      return (
                        <tr key={s.id}>
                          <td className="td font-medium">{s.modality}</td>
                          <td className="td">{s.timepoint_label} <span className="text-ink-muted">· #{s.timepoint_index}</span></td>
                          <td className="td text-ink-muted">{s.acquisition_date ?? '—'}</td>
                          <td className="td text-ink-soft">{FORMAT_LABEL[s.file_format]}</td>
                          <td className="td tabular-nums text-ink-muted">{s.header_info?.shape?.join('×') ?? '—'}</td>
                          <td className="td text-ink-muted">{s.is_demo ? <DemoBadge /> : formatBytes(s.size_bytes)}</td>
                          <td className="td text-right">
                            <span className="inline-flex items-center gap-3">
                              {viewable ? <Link className="text-sm text-navy-700 hover:underline" to={`/viewer?patient=${p.id}&scan=${s.id}`}>Open in viewer</Link>
                                : <span className="text-xs text-ink-muted">{s.is_demo ? 'No image file' : 'Not viewable'}</span>}
                              <button type="button" onClick={() => removeScan(s.id)} aria-label={`Delete scan ${s.id}`} title="Delete scan"
                                className="rounded p-1 text-ink-muted hover:bg-black/5 hover:text-rose-700"><Trash2 className="h-3.5 w-3.5" /></button>
                            </span>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
        </Card>

        <div className="flex justify-end">
          <Button variant="danger" onClick={remove} disabled={deleting}>{deleting ? <Spinner /> : <Trash2 className="h-4 w-4" />}Delete patient record</Button>
        </div>
      </div>
    </>
  )
}
