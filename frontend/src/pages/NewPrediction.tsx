import { Check } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import PatientStep from '../components/prediction/PatientStep'
import ReviewStep from '../components/prediction/ReviewStep'
import ScansStep from '../components/prediction/ScansStep'
import { PageHeader } from '../components/ui/misc'
import { api } from '../services/api'
import type { Patient, Scan } from '../types/api'
import { cn } from '../utils/format'

const STEPS = ['Patient & clinical', 'MRI upload', 'Review & submit']

export default function NewPrediction() {
  const [step, setStep] = useState(0)
  const [patient, setPatient] = useState<Patient | null>(null)
  const [scans, setScans] = useState<Scan[]>([])
  const [selected, setSelected] = useState<Set<number>>(new Set())
  const [params] = useSearchParams()
  const preselect = params.get('patient')

  // deep link from a patient record: /new-prediction?patient=ID
  useEffect(() => {
    if (!preselect) return
    api.getPatient(Number(preselect)).then((p) => { setPatient(p); setStep(1) }).catch(() => { /* fall back to manual selection */ })
  }, [preselect])

  return (
    <>
      <PageHeader title="New prediction"
        description="Provide clinical information and MRI sequences. Unavailable information can be left blank." />
      <ol className="mb-6 flex items-center gap-2 text-sm" aria-label="Progress">
        {STEPS.map((label, i) => (
          <li key={label} className="flex items-center gap-2">
            <span className={cn('flex h-6 w-6 items-center justify-center rounded-full text-xs font-medium',
              i < step ? 'bg-teal-600 text-white' : i === step ? 'bg-navy-700 text-white' : 'bg-black/5 text-ink-muted')}>
              {i < step ? <Check className="h-3.5 w-3.5" /> : i + 1}
            </span>
            <span className={cn(i === step ? 'font-medium text-ink' : 'text-ink-muted')}>{label}</span>
            {i < STEPS.length - 1 && <span className="mx-2 h-px w-8 bg-line" />}
          </li>
        ))}
      </ol>
      <div className="fade-in" key={step}>
        {step === 0 && (
          <PatientStep patient={patient} onReady={(p) => { setPatient(p); setStep(1) }}
            onReset={() => { setPatient(null); setScans([]); setSelected(new Set()) }} />
        )}
        {step === 1 && patient && (
          <ScansStep patient={patient} scans={scans} setScans={setScans} selected={selected} setSelected={setSelected}
            onBack={() => setStep(0)} onNext={() => setStep(2)} />
        )}
        {step === 2 && patient && <ReviewStep patient={patient} scans={scans} selected={selected} onBack={() => setStep(1)} />}
      </div>
    </>
  )
}
