import type { Niivue } from '@niivue/niivue'
import { useEffect, useRef, useState } from 'react'
import { Spinner } from '../ui/misc'

export type Layout = 'multiplanar' | 'axial' | 'coronal' | 'sagittal' | 'render'
export type MouseMode = 'crosshair' | 'contrast' | 'pan'

export interface NiivueViewerProps {
  /** URL of a NIfTI volume. `name` must end in .nii or .nii.gz so Niivue picks the right reader. */
  volumeUrl: string
  volumeName: string
  /**
   * Segmentation overlay (e.g. a tumor mask NIfTI in the same space). Fully wired but unused until the
   * backend can serve masks - see ML_IMPLEMENTATION_GUIDE.md (Stage 3) and DEVELOPMENT_ROADMAP.md.
   */
  overlayUrl?: string
  overlayName?: string
  overlayOpacity?: number
  overlayKind?: 'gradcam' | 'mask'
  layout: Layout
  mouseMode: MouseMode
  zoom: number
  onReady?: (nv: Niivue) => void
  onLocationChange?: (frac: [number, number, number]) => void
  label?: string
}

/**
 * Thin wrapper around Niivue. The library is loaded lazily (dynamic import) and the volume is fetched
 * and decoded by Niivue/WebGL - the app never parses MRI data itself.
 * One Niivue instance per mount; volumes are swapped in place to avoid recreating the WebGL context.
 */
export default function NiivueViewer(p: NiivueViewerProps) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const nvRef = useRef<Niivue | null>(null)
  const [ready, setReady] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const cb = useRef(p); cb.current = p

  // create the instance once
  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const { Niivue } = await import('@niivue/niivue')
        if (cancelled || !canvas.current) return
        const nv = new Niivue({
          backColor: [0.07, 0.08, 0.1, 1], crosshairColor: [0.23, 0.6, 0.62, 1], isColorbar: false,
          loadingText: '', show3Dcrosshair: false, isResizeCanvas: true,
        })
        await nv.attachToCanvas(canvas.current)
        nv.onLocationChange = () => {
          const c = nv.scene.crosshairPos
          cb.current.onLocationChange?.([c[0], c[1], c[2]])
        }
        nvRef.current = nv
        setReady(true)
      } catch (e) {
        if (!cancelled) { setError('Your browser could not start the WebGL2 viewer.'); setLoading(false); console.error(e) }
      }
    })()
    return () => {
      cancelled = true
      const nv = nvRef.current
      nvRef.current = null
      try { nv?._gl?.getExtension('WEBGL_lose_context')?.loseContext() } catch { /* ignore */ }
    }
  }, [])

  // (re)load volumes when the URLs change
  useEffect(() => {
    const nv = nvRef.current
    if (!ready || !nv) return
    let cancelled = false
    setLoading(true); setError(null)
    const list: { url: string; name: string; colormap: string; cal_min?: number; cal_max?: number }[] = [
      { url: p.volumeUrl, name: p.volumeName, colormap: 'gray' },
    ]
    const isMask = p.overlayKind === 'mask'
    const cMin = isMask ? 0.5 : 0.25
    const cMax = isMask ? 4.0 : 1.0
    const cmap = isMask ? 'red' : 'hot'
    if (p.overlayUrl) {
      list.push({ url: p.overlayUrl, name: p.overlayName ?? 'overlay.nii.gz', colormap: cmap, cal_min: cMin, cal_max: cMax })
    }
    nv.loadVolumes(list).then(() => {
      if (cancelled) return
      if (p.overlayUrl && nv.volumes[1]) {
        nv.volumes[1].cal_min = cMin
        nv.volumes[1].cal_max = cMax
        nv.setOpacity(1, cb.current.overlayOpacity ?? 0.55)
        nv.updateGLVolume()
      }
      cb.current.onReady?.(nv)
      setLoading(false)
    }).catch((e) => {
      if (cancelled) return
      console.error(e)
      setError('Could not load this volume. The file may be missing or unreadable.')
      setLoading(false)
    })
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, p.volumeUrl, p.volumeName, p.overlayUrl])

  useEffect(() => {
    const nv = nvRef.current
    if (!ready || !nv || !p.overlayUrl || !nv.volumes[1]) return
    nv.setOpacity(1, p.overlayOpacity ?? 0.5)
  }, [ready, p.overlayOpacity, p.overlayUrl])

  useEffect(() => {
    const nv = nvRef.current
    if (!ready || !nv) return
    const t = { multiplanar: nv.sliceTypeMultiplanar, axial: nv.sliceTypeAxial, coronal: nv.sliceTypeCoronal,
      sagittal: nv.sliceTypeSagittal, render: nv.sliceTypeRender }[p.layout]
    nv.setSliceType(t)
  }, [ready, p.layout])

  useEffect(() => {
    const nv = nvRef.current
    if (!ready || !nv) return
    nv.opts.dragMode = p.mouseMode === 'pan' ? nv.dragModes.pan : p.mouseMode === 'contrast' ? nv.dragModes.contrast : nv.dragModes.none
  }, [ready, p.mouseMode])

  useEffect(() => {
    const nv = nvRef.current
    if (!ready || !nv) return
    nv.setPan2Dxyzmm([0, 0, 0, p.zoom])
  }, [ready, p.zoom])

  return (
    <div className="relative h-full min-h-[320px] overflow-hidden rounded-md bg-[#121419]">
      <canvas ref={canvas} className="block h-full w-full" aria-label={p.label ?? 'MRI viewer'} />
      {p.label && <span className="pointer-events-none absolute left-3 top-2 rounded bg-black/50 px-2 py-0.5 text-xs text-white/90">{p.label}</span>}
      {loading && !error && <div className="absolute inset-0 flex items-center justify-center bg-[#121419]/80"><Spinner className="h-5 w-5 text-white/70" /></div>}
      {error && <div className="absolute inset-0 flex items-center justify-center p-6 text-center text-sm text-white/80">{error}</div>}
    </div>
  )
}
