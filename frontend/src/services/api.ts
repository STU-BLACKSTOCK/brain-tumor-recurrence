import type {
  AvailableModel, Evaluation, Health, ModelsStatus, Overview, Page, Patient, PatientCreate, PatientSurvival, PatientUpdate,
  PipelineStageInfo, Prediction, PredictionMode, PredictionStatus, ResultPayload, Scan,
} from '../types/api'

export const API_BASE: string = import.meta.env.VITE_API_URL ?? '/api/v1'

export class ApiError extends Error {
  constructor(public code: string, message: string, public status: number, public details?: unknown) {
    super(message)
  }
}

async function toError(res: Response): Promise<ApiError> {
  try {
    const body = await res.json()
    const e = body?.error
    if (e) {
      const extra = Array.isArray(e.details) && e.details.length
        ? ' ' + e.details.map((d: { field: string; message: string }) => `${d.field}: ${d.message}`).join('; ') : ''
      return new ApiError(e.code, e.message + extra, res.status, e.details)
    }
  } catch { /* fall through */ }
  return new ApiError('HTTP_ERROR', `Request failed (${res.status})`, res.status)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(API_BASE + path, init)
  } catch {
    throw new ApiError('NETWORK_ERROR', 'Cannot reach the backend. Is the API server running?', 0)
  }
  if (!res.ok) throw await toError(res)
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T)
}

const json = (method: string, body: unknown): RequestInit => ({
  method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})

export interface UploadMeta { modality: string; timepoint_label: string; timepoint_index: number; acquisition_date?: string }

/** Multipart upload via XHR so we can report real upload progress. The browser never parses the MRI. */
function uploadScan(patientId: number, file: File, meta: UploadMeta, onProgress: (pct: number) => void): Promise<Scan> {
  return new Promise((resolve, reject) => {
    const form = new FormData()
    form.append('modality', meta.modality)
    form.append('timepoint_label', meta.timepoint_label)
    form.append('timepoint_index', String(meta.timepoint_index))
    if (meta.acquisition_date) form.append('acquisition_date', meta.acquisition_date)
    form.append('file', file)
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}/patients/${patientId}/scans`)
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100))
    xhr.onerror = () => reject(new ApiError('NETWORK_ERROR', 'Upload failed: cannot reach the backend.', 0))
    xhr.onload = () => {
      let body: any = null
      try { body = JSON.parse(xhr.responseText) } catch { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body as Scan)
      const e = body?.error
      reject(new ApiError(e?.code ?? 'HTTP_ERROR', e?.message ?? `Upload failed (${xhr.status})`, xhr.status))
    }
    xhr.send(form)
  })
}

export const api = {
  health: () => request<Health>('/health'),
  overview: () => request<Overview>('/overview'),
  modelsStatus: () => request<ModelsStatus>('/models/status'),
  pipelineStages: () => request<PipelineStageInfo[]>('/pipeline/stages'),
  seedDemo: () => request<{ created: number }>('/demo/seed', { method: 'POST' }),
  clearDemo: () => request<{ deleted: number }>('/demo/data', { method: 'DELETE' }),
  availableModels: () => request<AvailableModel[]>('/models/available'),
  selectModel: (model_id: string) => request<ModelsStatus>('/models/select', json('POST', { model_id })),
  evaluation: (modelId?: string) => request<Evaluation>(modelId ? `/models/evaluation?model_id=${encodeURIComponent(modelId)}` : '/models/evaluation'),

  listPatients: (params: Record<string, string | number | boolean | undefined> = {}) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== '' && qs.set(k, String(v)))
    return request<Page<Patient>>(`/patients?${qs}`)
  },
  deletePatient: (id: number) => request<void>(`/patients/${id}`, { method: 'DELETE' }),
  getPatient: (id: number) => request<Patient>(`/patients/${id}`),
  createPatient: (p: PatientCreate) => request<Patient>('/patients', json('POST', p)),
  updatePatient: (id: number, p: PatientUpdate) => request<Patient>(`/patients/${id}`, json('PATCH', p)),
  patientSurvival: (id: number) => request<PatientSurvival>(`/patients/${id}/survival`),
  listScans: (patientId: number) => request<Scan[]>(`/patients/${patientId}/scans`),
  deleteScan: (patientId: number, scanId: number) => request<void>(`/patients/${patientId}/scans/${scanId}`, { method: 'DELETE' }),
  uploadScan,

  createPrediction: (b: { patient_id: number; scan_ids: number[]; mode: PredictionMode; horizon_months: number }) =>
    request<Prediction>('/predictions', json('POST', b)),
  listPredictions: (params: Record<string, string | number | undefined> = {}) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== '' && qs.set(k, String(v)))
    return request<Page<Prediction>>(`/predictions?${qs}`)
  },
  scanFileUrl: (patientId: number, scanId: number) => `${API_BASE}/patients/${patientId}/scans/${scanId}/file`,
  getPrediction: (id: string) => request<Prediction>(`/predictions/${id}`),
  deletePrediction: (id: string) => request<void>(`/predictions/${id}`, { method: 'DELETE' }),
  getStatus: (id: string) => request<PredictionStatus>(`/predictions/${id}/status`),
  getResult: (id: string) => request<{ id: string; result: ResultPayload }>(`/predictions/${id}/result`),
  reportUrl: (id: string) => `${API_BASE}/predictions/${id}/report`,
}
