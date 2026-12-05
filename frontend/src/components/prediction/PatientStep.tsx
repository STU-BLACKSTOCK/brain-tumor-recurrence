import { useState } from 'react'
import Alert from '../ui/Alert'
import { DemoBadge } from '../ui/Badge'
import Button from '../ui/Button'
import { Card, CardHeader } from '../ui/Card'
import { Field, Select, TextInput } from '../ui/Field'
import { ErrorAlert, KeyValue, Spinner } from '../ui/misc'
import { useAsync } from '../../hooks/useAsync'
import { api } from '../../services/api'
import type { Patient, PatientCreate } from '../../types/api'
import { cn, humanize } from '../../utils/format'

interface Form {
  patient_code: string; age: string; sex: string; diagnosis: string
  mgmt_status: string; idh_status: string
  surgery_type: string; extent_of_resection: string; surgery_date: string
  radiotherapy: string; radiotherapy_dose_gy: string; chemotherapy: string; chemotherapy_regimen: string
  kps: string; notes: string
}
const EMPTY: Form = {
  patient_code: '', age: '', sex: '', diagnosis: '', mgmt_status: '', idh_status: '', surgery_type: '',
  extent_of_resection: '', surgery_date: '', radiotherapy: '', radiotherapy_dose_gy: '', chemotherapy: '',
  chemotherapy_regimen: '', kps: '', notes: '',
}
const CODE_RE = /^[A-Za-z0-9_-]{2,64}$/

/** Empty fields are omitted so unavailable information stays optional (null on the server). */
function toPayload(f: Form): PatientCreate {
  const str = (v: string) => (v.trim() ? v.trim() : undefined)
  const num = (v: string) => (v.trim() !== '' ? Number(v) : undefined)
  const bool = (v: string) => (v === '' ? undefined : v === 'yes')
  return {
    patient_code: f.patient_code.trim(), age: num(f.age), sex: str(f.sex), diagnosis: str(f.diagnosis),
    mgmt_status: str(f.mgmt_status), idh_status: str(f.idh_status), surgery_type: str(f.surgery_type),
    extent_of_resection: str(f.extent_of_resection), surgery_date: str(f.surgery_date),
    radiotherapy: bool(f.radiotherapy), radiotherapy_dose_gy: num(f.radiotherapy_dose_gy),
    chemotherapy: bool(f.chemotherapy), chemotherapy_regimen: str(f.chemotherapy_regimen),
    kps: num(f.kps), notes: str(f.notes),
  } as PatientCreate
}

const YESNO: [string, string][] = [['yes', 'Yes'], ['no', 'No']]

export function PatientSummary({ p }: { p: Patient }) {
  return (
    <KeyValue rows={[
      ['Identifier', <span className="flex items-center justify-end gap-2">{p.patient_code}{p.is_demo && <DemoBadge />}</span>],
      ['Age', humanize(p.age)], ['Sex', humanize(p.sex)], ['MGMT', humanize(p.mgmt_status)], ['IDH', humanize(p.idh_status)],
      ['Extent of resection', humanize(p.extent_of_resection)], ['Radiotherapy', humanize(p.radiotherapy)],
      ['Chemotherapy', humanize(p.chemotherapy)],
    ]} />
  )
}

export default function PatientStep({ patient, onReady, onReset }:
  { patient: Patient | null; onReady: (p: Patient) => void; onReset: () => void }) {
  const [tab, setTab] = useState<'new' | 'existing'>('new')
  const [form, setForm] = useState<Form>(EMPTY)
  const [existingId, setExistingId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Error | null>(null)
  const [codeTouched, setCodeTouched] = useState(false)
  const patients = useAsync(() => api.listPatients({ limit: 200 }), [])

  const set = (k: keyof Form) => (e: { target: { value: string } }) => setForm((f) => ({ ...f, [k]: e.target.value }))
  const codeOk = CODE_RE.test(form.patient_code.trim())

  async function submitNew() {
    setCodeTouched(true)
    if (!codeOk) return
    setBusy(true); setError(null)
    try { onReady(await api.createPatient(toPayload(form))) } catch (e) { setError(e as Error) } finally { setBusy(false) }
  }
  async function submitExisting() {
    const p = patients.data?.items.find((x) => String(x.id) === existingId)
    if (p) onReady(p)
  }

  if (patient) {
    return (
      <Card>
        <CardHeader title="Patient selected" subtitle="Clinical information on this record will be used for the prediction." />
        <div className="px-5 py-2"><PatientSummary p={patient} /></div>
        <div className="flex justify-between border-t border-line px-5 py-4">
          <Button variant="ghost" onClick={onReset}>Choose a different patient</Button>
          <Button variant="primary" onClick={() => onReady(patient)}>Continue to MRI upload</Button>
        </div>
      </Card>
    )
  }

  return (
    <div className="space-y-5">
      <div className="inline-flex rounded-md border border-line bg-white p-0.5 text-sm" role="tablist">
        {(['new', 'existing'] as const).map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}
            className={cn('rounded px-3.5 py-1.5 transition-colors', tab === t ? 'bg-navy-50 font-medium text-navy-700' : 'text-ink-soft hover:text-ink')}>
            {t === 'new' ? 'New patient' : 'Existing patient'}
          </button>
        ))}
      </div>

      {tab === 'existing' ? (
        <Card>
          <CardHeader title="Select an existing patient" />
          <div className="space-y-4 px-5 py-5">
            {patients.loading && <Spinner />}
            {patients.error && <ErrorAlert error={patients.error} />}
            {patients.data && patients.data.items.length === 0 && (
              <Alert>No patients yet. Create a new patient, or load synthetic demo data from the Overview page.</Alert>
            )}
            {patients.data && patients.data.items.length > 0 && (
              <Field label="Patient">
                <Select value={existingId} onChange={(e) => setExistingId(e.target.value)} unknownLabel="Select…"
                  options={patients.data.items.map((p): [string, string] => [String(p.id), `${p.patient_code}${p.is_demo ? ' (synthetic demo)' : ''} · ${p.scan_count} scans`])} />
              </Field>
            )}
          </div>
          <div className="flex justify-end border-t border-line px-5 py-4">
            <Button variant="primary" disabled={!existingId} onClick={submitExisting}>Continue to MRI upload</Button>
          </div>
        </Card>
      ) : (
        <>
          <Card>
            <CardHeader title="1. Patient information" subtitle="Use a pseudonymised identifier. Do not enter names or other direct identifiers." />
            <div className="grid gap-4 px-5 py-5 sm:grid-cols-3">
              <Field label="Patient identifier" hint={codeTouched && !codeOk ? undefined : 'Letters, digits, - and _ (2–64)'}>
                <TextInput value={form.patient_code} onChange={set('patient_code')} onBlur={() => setCodeTouched(true)}
                  aria-invalid={codeTouched && !codeOk} placeholder="e.g. PT-0042" />
                {codeTouched && !codeOk && <span className="mt-1 block text-xs text-rose-700">Enter 2–64 letters, digits, - or _.</span>}
              </Field>
              <Field label="Age (years)" optional><TextInput type="number" min={0} max={120} value={form.age} onChange={set('age')} /></Field>
              <Field label="Sex" optional>
                <Select value={form.sex} onChange={set('sex')} options={[['female', 'Female'], ['male', 'Male'], ['other', 'Other']]} />
              </Field>
              <Field label="Diagnosis" optional className="sm:col-span-3"><TextInput value={form.diagnosis} onChange={set('diagnosis')} placeholder="e.g. Glioblastoma, IDH-wildtype" /></Field>
            </div>
          </Card>

          <Card>
            <CardHeader title="2. Clinical information" subtitle="All fields are optional. Leave as “Not available” if unknown." />
            <div className="grid gap-4 px-5 py-5 sm:grid-cols-3">
              <Field label="MGMT status"><Select value={form.mgmt_status} onChange={set('mgmt_status')} options={[['methylated', 'Methylated'], ['unmethylated', 'Unmethylated']]} /></Field>
              <Field label="IDH status"><Select value={form.idh_status} onChange={set('idh_status')} options={[['mutant', 'Mutant'], ['wildtype', 'Wildtype']]} /></Field>
              <Field label="Karnofsky (KPS)"><TextInput type="number" min={0} max={100} step={10} value={form.kps} onChange={set('kps')} /></Field>
              <Field label="Surgery type"><TextInput value={form.surgery_type} onChange={set('surgery_type')} placeholder="e.g. Craniotomy" /></Field>
              <Field label="Extent of resection">
                <Select value={form.extent_of_resection} onChange={set('extent_of_resection')}
                  options={[['gross_total', 'Gross total'], ['subtotal', 'Subtotal'], ['biopsy', 'Biopsy only']]} />
              </Field>
              <Field label="Surgery date"><TextInput type="date" value={form.surgery_date} onChange={set('surgery_date')} /></Field>
              <Field label="Radiotherapy"><Select value={form.radiotherapy} onChange={set('radiotherapy')} options={YESNO} /></Field>
              <Field label="Radiotherapy dose (Gy)"><TextInput type="number" min={0} max={100} step={0.1} value={form.radiotherapy_dose_gy} onChange={set('radiotherapy_dose_gy')} disabled={form.radiotherapy === 'no'} /></Field>
              <span className="hidden sm:block" />
              <Field label="Chemotherapy"><Select value={form.chemotherapy} onChange={set('chemotherapy')} options={YESNO} /></Field>
              <Field label="Chemotherapy regimen" className="sm:col-span-2"><TextInput value={form.chemotherapy_regimen} onChange={set('chemotherapy_regimen')} placeholder="e.g. Temozolomide" disabled={form.chemotherapy === 'no'} /></Field>
              <Field label="Notes" className="sm:col-span-3"><textarea className="input min-h-[72px]" maxLength={2000} value={form.notes} onChange={set('notes')} /></Field>
            </div>
          </Card>
          {error && <ErrorAlert error={error} title="Could not create patient" />}
          <div className="flex justify-end">
            <Button variant="primary" onClick={submitNew} disabled={busy}>{busy && <Spinner className="text-white" />}Save patient and continue</Button>
          </div>
        </>
      )}
    </div>
  )
}
