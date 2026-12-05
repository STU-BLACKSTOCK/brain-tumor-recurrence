export const cn = (...c: (string | false | null | undefined)[]) => c.filter(Boolean).join(' ')

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—'
  return new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export function formatBytes(n: number | null | undefined): string {
  if (n == null) return '—'
  if (n < 1024) return `${n} B`
  const u = ['KB', 'MB', 'GB']
  let i = -1
  do { n /= 1024; i++ } while (n >= 1024 && i < u.length - 1)
  return `${n.toFixed(n >= 100 ? 0 : 1)} ${u[i]}`
}

export function formatDuration(sec: number): string {
  const s = Math.max(0, Math.floor(sec))
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
}

export const humanize = (v: unknown): string => {
  if (v == null || v === '') return '—'
  if (typeof v === 'boolean') return v ? 'Yes' : 'No'
  const s = String(v).replace(/_/g, ' ')
  return s.charAt(0).toUpperCase() + s.slice(1)
}

export const FORMAT_LABEL: Record<string, string> = { nifti: 'NIfTI', nifti_gz: 'NIfTI (.gz)', dicom_zip: 'DICOM series' }

export function guessModality(filename: string): string {
  const n = filename.toLowerCase()
  if (/mask|seg/.test(n)) return 'OTHER'
  if (/t1c|t1ce|t1gd|t1_c|post/.test(n)) return 'T1ce'
  if (/flair|t2f|t2_f/.test(n)) return 'FLAIR'
  if (/t2/.test(n)) return 'T2'
  if (/t1/.test(n)) return 'T1'
  if (/adc|dwi/.test(n)) return 'ADC'
  if (/perf|dsc|cbv/.test(n)) return 'PERFUSION'
  return 'OTHER'
}
