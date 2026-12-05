import type { Niivue } from '@niivue/niivue'
import { Minus, Plus, RotateCcw, ScanLine } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import Alert from '../components/ui/Alert'
import Button from '../components/ui/Button'
import { Card, CardHeader } from '../components/ui/Card'
import { Field, Select } from '../components/ui/Field'
import { EmptyState, ErrorAlert, PageHeader, Spinner } from '../components/ui/misc'
import NiivueViewer, { type Layout, type MouseMode } from '../components/viewer/NiivueViewer'
import { useAsync } from '../hooks/useAsync'
import { api } from '../services/api'
import type { Scan } from '../types/api'
import { cn } from '../utils/format'

const LAYOUTS: [Layout, string][] = [['multiplanar', 'Multiplanar'], ['axial', 'Axial'], ['coronal', 'Coronal'], ['sagittal', 'Sagittal'], ['render', '3D']]
const MODES: [MouseMode, string, string][] = [['crosshair', 'Navigate', 'Click/drag to move the crosshair; scroll to change slice'],
  ['contrast', 'Contrast', 'Drag to adjust window/level'], ['pan', 'Pan', 'Drag to pan the image']]
const viewable = (s: Scan) => !s.is_demo && s.file_format !== 'dicom_zip' && s.validation_status === 'valid'
const isMaskScan = (s: Scan) => viewable(s) && (s.modality === 'OTHER' || /mask|seg/i.test(s.original_filename ?? ''))
const scanLabel = (s: Scan) => `${s.modality} · ${s.timepoint_label} (#${s.timepoint_index})${s.original_filename ? ` (${s.original_filename})` : ''}`
const volName = (s: Scan) => `scan_${s.id}${s.file_format === 'nifti_gz' ? '.nii.gz' : '.nii'}`

function Segmented<T extends string>({ items, value, onChange }: { items: [T, string, string?][]; value: T; onChange: (v: T) => void }) {
  return (
    <div className="flex flex-wrap gap-1 rounded-md border border-line bg-white p-0.5">
      {items.map(([v, label, title]) => (
        <button key={v} title={title} aria-pressed={value === v} onClick={() => onChange(v)}
          className={cn('rounded px-2.5 py-1 text-xs transition-colors', value === v ? 'bg-navy-50 font-medium text-navy-700' : 'text-ink-soft hover:text-ink')}>{label}</button>
      ))}
    </div>
  )
}

export default function Viewer() {
  const [params, setParams] = useSearchParams()
  const patients = useAsync(() => api.listPatients({ limit: 200 }), [])
  const patientId = params.get('patient') ?? ''
  const overlayUrl = params.get('overlay') ?? undefined
  const scansState = useAsync(() => (patientId ? api.listScans(Number(patientId)) : Promise.resolve([] as Scan[])), [patientId])
  const scans = scansState.data ?? []
  const maskScans = useMemo(() => scans.filter(isMaskScan), [scans])
  const usable = useMemo(() => scans.filter((s) => viewable(s) && !isMaskScan(s)), [scans])
  const [maskOverlayId, setMaskOverlayId] = useState('')

  const [aId, setAId] = useState('')
  const [bId, setBId] = useState('')
  const [compare, setCompare] = useState(false)
  const [layout, setLayout] = useState<Layout>('multiplanar')
  const [mode, setMode] = useState<MouseMode>('crosshair')
  const [zoom, setZoom] = useState(1)
  const [overlayOpacity, setOverlayOpacity] = useState(0.55)
  const [frac, setFrac] = useState<[number, number, number]>([0.5, 0.5, 0.5])
  const nvA = useRef<Niivue | null>(null)
  const nvB = useRef<Niivue | null>(null)
  const [ready, setReady] = useState({ a: false, b: false })

  // default selection when scans load (or deep-link ?scan=)
  useEffect(() => {
    if (!usable.length) { setAId(''); setBId(''); return }
    const want = params.get('scan')
    const first = usable.find((s) => String(s.id) === want) ?? usable[0]
    setAId(String(first.id))
    const other = usable.find((s) => s.id !== first.id && s.timepoint_index !== first.timepoint_index && s.modality === first.modality)
      ?? usable.find((s) => s.id !== first.id)
    setBId(other ? String(other.id) : '')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [usable])

  const a = usable.find((s) => String(s.id) === aId)
  const b = usable.find((s) => String(s.id) === bId)
  const chosenMask = maskScans.find((m) => String(m.id) === maskOverlayId)
  const activeOverlayUrl = overlayUrl ?? (chosenMask ? api.scanFileUrl(chosenMask.patient_id, chosenMask.id) : undefined)
  const activeOverlayKind = overlayUrl ? 'gradcam' : (chosenMask ? 'mask' : undefined)
  const activeOverlayName = overlayUrl ? 'gradcam.nii.gz' : (chosenMask ? volName(chosenMask) : undefined)
  const showB = compare && !!b

  // keep two canvases in sync (crosshair, slice, pan/zoom)
  useEffect(() => {
    if (!showB || !ready.a || !ready.b || !nvA.current || !nvB.current) return
    nvA.current.broadcastTo(nvB.current, { '2d': true, '3d': true })
    nvB.current.broadcastTo(nvA.current, { '2d': true, '3d': true })
  }, [showB, ready])

  useEffect(() => { setReady({ a: false, b: false }) }, [aId, bId, showB])

  const onA = useCallback((nv: Niivue) => { nvA.current = nv; setReady((r) => ({ ...r, a: true })) }, [])
  const onB = useCallback((nv: Niivue) => { nvB.current = nv; setReady((r) => ({ ...r, b: true })) }, [])

  function setSlice(axis: 0 | 1 | 2, v: number) {
    const nv = nvA.current
    if (!nv) return
    const c = [...nv.scene.crosshairPos] as [number, number, number]
    c[axis] = v
    nv.scene.crosshairPos = c
    nv.updateGLVolume()
    setFrac(c)
  }
  const changePatient = (v: string) => { const n = new URLSearchParams(); if (v) n.set('patient', v); setParams(n); setCompare(false) }
  const zoomBy = (f: number) => setZoom((z) => Math.min(8, Math.max(1, +(z * f).toFixed(2))))

  return (
    <>
      <PageHeader title="MRI viewer" description="Browser-based viewing with Niivue. Volumes are rendered with WebGL; nothing is processed in the browser." />
      <div className="grid gap-5 lg:grid-cols-[300px_1fr]">
        <div className="space-y-4">
          <Card>
            <CardHeader title="Study" />
            <div className="space-y-3 p-4">
              <Field label="Patient">
                {patients.loading ? <Spinner /> : (
                  <Select value={patientId} unknownLabel="Select patient…" onChange={(e) => changePatient(e.target.value)}
                    options={(patients.data?.items ?? []).map((p): [string, string] => [String(p.id), `${p.patient_code}${p.is_demo ? ' (demo)' : ''}`])} />
                )}
              </Field>
              {usable.length > 0 && (
                <>
                  <Field label={compare ? 'Left scan' : 'Sequence / timepoint'}>
                    <Select unknownLabel={null} value={aId} onChange={(e) => setAId(e.target.value)} options={usable.map((s): [string, string] => [String(s.id), scanLabel(s)])} />
                  </Field>
                  <label className="flex items-center gap-2 text-sm">
                    <input type="checkbox" checked={compare} disabled={usable.length < 2} onChange={(e) => setCompare(e.target.checked)} />
                    Compare two scans side by side
                  </label>
                  {compare && (
                    <Field label="Right scan">
                      <Select unknownLabel={null} value={bId} onChange={(e) => setBId(e.target.value)} options={usable.map((s): [string, string] => [String(s.id), scanLabel(s)])} />
                    </Field>
                  )}
                </>
              )}
            </div>
          </Card>

          {a && (
            <Card>
              <CardHeader title="View" />
              <div className="space-y-4 p-4">
                <div><p className="mb-1.5 text-xs font-medium text-ink-soft">Layout</p><Segmented items={LAYOUTS} value={layout} onChange={setLayout} /></div>
                <div><p className="mb-1.5 text-xs font-medium text-ink-soft">Mouse</p><Segmented items={MODES} value={mode} onChange={setMode} /></div>
                <div>
                  <p className="mb-1.5 text-xs font-medium text-ink-soft">Zoom ({zoom.toFixed(1)}×)</p>
                  <div className="flex gap-1">
                    <Button aria-label="Zoom out" onClick={() => zoomBy(1 / 1.25)} disabled={zoom <= 1}><Minus className="h-4 w-4" /></Button>
                    <Button aria-label="Zoom in" onClick={() => zoomBy(1.25)}><Plus className="h-4 w-4" /></Button>
                    <Button aria-label="Reset zoom" onClick={() => setZoom(1)}><RotateCcw className="h-4 w-4" /></Button>
                  </div>
                </div>
                <div>
                  <p className="mb-1 text-xs font-medium text-ink-soft">Slice position</p>
                  {([['Sagittal', 0], ['Coronal', 1], ['Axial', 2]] as const).map(([name, axis]) => (
                    <label key={name} className="mb-1 flex items-center gap-2 text-xs text-ink-muted">
                      <span className="w-14">{name}</span>
                      <input type="range" min={0} max={1} step={0.005} value={frac[axis]} className="flex-1 accent-[#27456b]"
                        aria-label={`${name} slice`} onChange={(e) => setSlice(axis, Number(e.target.value))} />
                    </label>
                  ))}
                </div>
                <div className="rounded-md border border-dashed border-line p-3 space-y-2">
                  <p className="text-xs font-medium text-ink-soft">Overlay (Mask / Grad-CAM)</p>
                  {maskScans.length > 0 && !overlayUrl && (
                    <Select aria-label="Mask overlay" unknownLabel="No mask overlay" value={maskOverlayId} onChange={(e) => setMaskOverlayId(e.target.value)}
                      options={maskScans.map((m): [string, string] => [String(m.id), m.original_filename ?? `Mask #${m.id}`])} />
                  )}
                  {activeOverlayUrl ? (
                    <div className="mt-1 space-y-2">
                      <label className="flex items-center gap-2 text-xs text-ink-muted">
                        <span className="w-14">Opacity</span>
                        <input type="range" min={0.1} max={0.95} step={0.05} value={overlayOpacity}
                          onChange={(e) => setOverlayOpacity(Number(e.target.value))} className="flex-1 accent-[#27456b]" />
                      </label>
                      <button type="button" onClick={() => {
                        setMaskOverlayId('')
                        const n = new URLSearchParams(params); n.delete('overlay'); setParams(n)
                      }} className="text-xs text-navy-700 hover:underline">Clear overlay</button>
                    </div>
                  ) : (
                    <p className="text-xs text-ink-muted">Select an uploaded tumor mask above or open a Grad-CAM prediction result to display an overlay.</p>
                  )}
                </div>
              </div>
            </Card>
          )}
        </div>

        <div className="min-w-0">
          {!patientId && <EmptyState icon={<ScanLine className="h-6 w-6" />} title="Select a patient">Choose a patient to browse their MRI volumes.</EmptyState>}
          {patientId && scansState.loading && <div className="flex justify-center py-16"><Spinner className="h-5 w-5" /></div>}
          {scansState.error && <ErrorAlert error={scansState.error} />}
          {patientId && !scansState.loading && !scansState.error && usable.length === 0 && (
            <EmptyState icon={<ScanLine className="h-6 w-6" />} title="No viewable scans">
              {scans.length === 0 ? 'This patient has no scans.' : 'Only uploaded NIfTI volumes can be viewed. Synthetic demo scans have no image file and DICOM archives must be converted to NIfTI first.'}
            </EmptyState>
          )}
          {a && (
            <div className="space-y-3">
              {compare && !b && <Alert>Select a second scan to compare.</Alert>}
              <div className={cn('grid gap-3', showB && 'xl:grid-cols-2')} style={{ height: showB ? undefined : 560 }}>
                <div style={{ height: 560 }}>
                  <NiivueViewer key="a" volumeUrl={api.scanFileUrl(a.patient_id, a.id)} volumeName={volName(a)}
                    overlayUrl={activeOverlayUrl} overlayName={activeOverlayName} overlayKind={activeOverlayKind} overlayOpacity={overlayOpacity} layout={layout}
                    mouseMode={mode} zoom={zoom} onReady={onA} onLocationChange={setFrac} label={compare ? scanLabel(a) : undefined} />
                </div>
                {showB && b && (
                  <div style={{ height: 560 }}>
                    <NiivueViewer key="b" volumeUrl={api.scanFileUrl(b.patient_id, b.id)} volumeName={volName(b)} layout={layout}
                      mouseMode={mode} zoom={zoom} onReady={onB} label={scanLabel(b)} />
                  </div>
                )}
              </div>
              <p className="text-xs text-ink-muted">{MODES.find((m) => m[0] === mode)![2]}. Orientation labels follow the image header; verify orientation before interpreting any view. Research use only.</p>
            </div>
          )}
        </div>
      </div>
    </>
  )
}
