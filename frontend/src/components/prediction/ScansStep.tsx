import { CheckCircle2, FileUp, Trash2, UploadCloud } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import Alert from '../ui/Alert'
import Badge, { DemoBadge } from '../ui/Badge'
import Button from '../ui/Button'
import { Card, CardHeader } from '../ui/Card'
import { Select, TextInput } from '../ui/Field'
import { ErrorAlert, ProgressBar, Spinner } from '../ui/misc'
import { api } from '../../services/api'
import type { Patient, Scan } from '../../types/api'
import { FORMAT_LABEL, formatBytes, guessModality } from '../../utils/format'

const MAX_MB = 2048
const MODALITIES: [string, string][] = [['T1', 'T1'], ['T1ce', 'T1ce'], ['T2', 'T2'], ['FLAIR', 'FLAIR'],
  ['ADC', 'ADC'], ['PERFUSION', 'Perfusion'], ['OTHER', 'Other']]

interface Item {
  key: string; file: File; modality: string; label: string; index: string; date: string
  progress: number; state: 'ready' | 'uploading' | 'error'; error?: string
}

function checkFile(f: File): string | null {
  const n = f.name.toLowerCase()
  if (!(n.endsWith('.nii') || n.endsWith('.nii.gz') || n.endsWith('.zip')))
    return 'Unsupported type. Use .nii, .nii.gz, or a .zip containing a DICOM series.'
  if (f.size === 0) return 'File is empty.'
  if (f.size > MAX_MB * 1024 * 1024) return `File exceeds the ${MAX_MB} MB limit.`
  return null
}

export default function ScansStep({ patient, scans, setScans, selected, setSelected, onBack, onNext }: {
  patient: Patient; scans: Scan[]; setScans: (s: Scan[]) => void
  selected: Set<number>; setSelected: (s: Set<number>) => void; onBack: () => void; onNext: () => void
}) {
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<Error | null>(null)
  const [queue, setQueue] = useState<Item[]>([])
  const [rejected, setRejected] = useState<string[]>([])
  const [uploading, setUploading] = useState(false)
  const [drag, setDrag] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const scansRef = useRef(scans); scansRef.current = scans
  const selRef = useRef(selected); selRef.current = selected

  useEffect(() => {
    let off = false
    api.listScans(patient.id).then((s) => {
      if (off) return
      setScans(s); setSelected(new Set(s.filter((x) => x.validation_status === 'valid').map((x) => x.id)))
    }).catch((e) => !off && setLoadError(e)).finally(() => !off && setLoading(false))
    return () => { off = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [patient.id])

  function addFiles(files: FileList | File[]) {
    const bad: string[] = []
    const items: Item[] = []
    Array.from(files).forEach((f) => {
      const err = checkFile(f)
      if (err) return bad.push(`${f.name}: ${err}`)
      items.push({ key: `${f.name}-${f.size}-${Math.random()}`, file: f, modality: guessModality(f.name),
        label: 'Baseline', index: '0', date: '', progress: 0, state: 'ready' })
    })
    setRejected(bad); setQueue((q) => [...q, ...items])
  }
  const patch = (key: string, p: Partial<Item>) => setQueue((q) => q.map((i) => (i.key === key ? { ...i, ...p } : i)))

  async function uploadAll() {
    setUploading(true)
    for (const it of queue.filter((i) => i.state !== 'uploading')) {
      patch(it.key, { state: 'uploading', progress: 0, error: undefined })
      try {
        const scan = await api.uploadScan(patient.id, it.file, {
          modality: it.modality, timepoint_label: it.label.trim() || 'Baseline',
          timepoint_index: Math.max(0, parseInt(it.index || '0', 10) || 0), acquisition_date: it.date || undefined,
        }, (pct) => patch(it.key, { progress: pct }))
        setScans([...scansRef.current, scan]); scansRef.current = [...scansRef.current, scan]
        setSelected(new Set([...selRef.current, scan.id]))
        setQueue((q) => q.filter((i) => i.key !== it.key))
      } catch (e) {
        patch(it.key, { state: 'error', error: (e as Error).message })
      }
    }
    setUploading(false)
  }

  const toggle = (id: number) => { const n = new Set(selected); n.has(id) ? n.delete(id) : n.add(id); setSelected(n) }
  async function removeScan(scanId: number) {
    try {
      await api.deleteScan(patient.id, scanId)
      setScans(scansRef.current.filter((s) => s.id !== scanId))
      const n = new Set(selRef.current); n.delete(scanId); setSelected(n)
    } catch (e) {
      setLoadError(e as Error)
    }
  }
  const pending = queue.length

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader title="3. MRI upload" subtitle="NIfTI (.nii, .nii.gz) or a DICOM series as a .zip. Files are sent to the server; nothing is processed in the browser." />
        <div className="space-y-4 p-5">
          <div onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); addFiles(e.dataTransfer.files) }}
            className={`flex flex-col items-center rounded-lg border border-dashed px-6 py-8 text-center transition-colors ${drag ? 'border-navy-600 bg-navy-50' : 'border-line bg-paper'}`}>
            <UploadCloud className="mb-2 h-6 w-6 text-ink-muted" />
            <p className="text-sm">Drag MRI files here, or</p>
            <Button className="mt-2" onClick={() => input.current?.click()}><FileUp className="h-4 w-4" />Choose files</Button>
            <input ref={input} type="file" multiple hidden accept=".nii,.gz,.zip"
              onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = '' }} />
            <p className="mt-3 text-xs text-ink-muted">Modality is guessed from the file name — please verify. Add several timepoints for longitudinal analysis.</p>
          </div>

          {rejected.length > 0 && <Alert kind="error" title="Some files were not added">{rejected.map((r) => <p key={r}>{r}</p>)}</Alert>}

          {queue.length > 0 && (
            <div className="space-y-2">
              {queue.map((it) => (
                <div key={it.key} className="rounded-md border border-line p-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <div className="min-w-[160px] flex-1"><p className="truncate text-sm font-medium">{it.file.name}</p>
                      <p className="text-xs text-ink-muted">{formatBytes(it.file.size)}</p></div>
                    <div className="w-28"><Select aria-label="Modality" unknownLabel={null} value={it.modality} options={MODALITIES} disabled={it.state === 'uploading'} onChange={(e) => patch(it.key, { modality: e.target.value })} /></div>
                    <div className="w-36"><TextInput aria-label="Timepoint label" value={it.label} placeholder="Timepoint label" disabled={it.state === 'uploading'} onChange={(e) => patch(it.key, { label: e.target.value })} /></div>
                    <div className="w-20"><TextInput aria-label="Timepoint order" type="number" min={0} value={it.index} title="Timepoint order (0 = earliest)" disabled={it.state === 'uploading'} onChange={(e) => patch(it.key, { index: e.target.value })} /></div>
                    <div className="w-36"><TextInput aria-label="Acquisition date" type="date" value={it.date} disabled={it.state === 'uploading'} onChange={(e) => patch(it.key, { date: e.target.value })} /></div>
                    <Button variant="ghost" aria-label="Remove file" disabled={it.state === 'uploading'} onClick={() => setQueue((q) => q.filter((i) => i.key !== it.key))}><Trash2 className="h-4 w-4" /></Button>
                  </div>
                  {it.state === 'uploading' && <div className="mt-2 flex items-center gap-3"><ProgressBar value={it.progress} className="flex-1" /><span className="text-xs tabular-nums text-ink-muted">{it.progress}%</span></div>}
                  {it.state === 'error' && <p className="mt-2 text-xs text-rose-700">{it.error}</p>}
                </div>
              ))}
              <div className="flex items-center justify-between">
                <p className="text-xs text-ink-muted">Timepoint order: 0 = earliest scan, 1 = next follow-up, …</p>
                <Button variant="primary" onClick={uploadAll} disabled={uploading}>{uploading && <Spinner className="text-white" />}Upload {queue.length} file{queue.length > 1 ? 's' : ''}</Button>
              </div>
            </div>
          )}
        </div>
      </Card>

      <Card>
        <CardHeader title="Scans for this patient" subtitle="Select the volumes to include in this prediction." />
        {loading ? <div className="flex justify-center p-8"><Spinner /></div> : loadError ? <div className="p-5"><ErrorAlert error={loadError} /></div> : scans.length === 0 ? (
          <p className="px-5 py-8 text-center text-sm text-ink-muted">No scans yet. Upload at least one MRI volume.</p>
        ) : (
          <table className="w-full">
            <thead><tr><th className="th w-10" /><th className="th">Modality</th><th className="th">Timepoint</th><th className="th">Format</th><th className="th">Size</th><th className="th">Validation</th><th className="th" /></tr></thead>
            <tbody className="divide-y divide-line">
              {scans.map((s) => (
                <tr key={s.id} className="hover:bg-paper">
                  <td className="td"><input type="checkbox" aria-label={`Include scan ${s.id}`} checked={selected.has(s.id)} disabled={s.validation_status !== 'valid'} onChange={() => toggle(s.id)} /></td>
                  <td className="td font-medium">{s.modality}</td>
                  <td className="td">{s.timepoint_label} <span className="text-ink-muted">· #{s.timepoint_index}</span></td>
                  <td className="td text-ink-soft">{FORMAT_LABEL[s.file_format]}</td>
                  <td className="td text-ink-muted">{s.is_demo ? <DemoBadge /> : formatBytes(s.size_bytes)}</td>
                  <td className="td">{s.validation_status === 'valid' ? <span className="inline-flex items-center gap-1 text-xs text-teal-700"><CheckCircle2 className="h-3.5 w-3.5" />{s.header_info?.shape ? s.header_info.shape.join('×') : 'Valid'}</span> : <Badge tone="rose">invalid</Badge>}</td>
                  <td className="td text-right">
                    <Button variant="ghost" aria-label={`Delete scan ${s.id}`} title="Delete scan" onClick={() => removeScan(s.id)}><Trash2 className="h-4 w-4" /></Button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>

      {pending > 0 && <Alert kind="warning">{pending} file{pending > 1 ? 's are' : ' is'} waiting to be uploaded. Upload or remove {pending > 1 ? 'them' : 'it'} to continue.</Alert>}
      <div className="flex justify-between">
        <Button variant="ghost" onClick={onBack}>Back</Button>
        <Button variant="primary" onClick={onNext} disabled={selected.size === 0 || pending > 0 || uploading}>Continue to review</Button>
      </div>
    </div>
  )
}
