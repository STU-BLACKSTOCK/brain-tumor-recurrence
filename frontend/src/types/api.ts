export type Modality = 'T1' | 'T1ce' | 'T2' | 'FLAIR' | 'ADC' | 'PERFUSION' | 'OTHER'
export type PredictionMode = 'demo' | 'real'
export type PredictionState = 'queued' | 'running' | 'completed' | 'failed'
export type StageState = 'pending' | 'running' | 'completed' | 'failed' | 'skipped'

export interface Page<T> { items: T[]; total: number; skip: number; limit: number }

export interface Patient {
  id: number
  patient_code: string
  age: number | null
  sex: string | null
  diagnosis: string | null
  mgmt_status: string | null
  idh_status: string | null
  surgery_type: string | null
  extent_of_resection: string | null
  surgery_date: string | null
  radiotherapy: boolean | null
  radiotherapy_dose_gy: number | null
  chemotherapy: boolean | null
  chemotherapy_regimen: string | null
  kps: number | null
  notes: string | null
  is_demo: boolean
  created_at: string
  scan_count: number
  prediction_count: number
}
export type PatientCreate = Partial<Omit<Patient, 'id' | 'created_at' | 'scan_count' | 'prediction_count'>> & {
  patient_code: string
}
export type PatientUpdate = Partial<Omit<PatientCreate, 'patient_code' | 'is_demo'>>

export interface PatientSurvival {
  available: boolean
  message?: string
  oof_c_index?: number
  risk_score?: number
  pfs_6m?: number
  pfs_12m?: number
  prog_6m?: number
  curve?: { days: number; survival_prob: number }[]
}

export interface Scan {
  id: number
  patient_id: number
  modality: Modality
  timepoint_label: string
  timepoint_index: number
  acquisition_date: string | null
  file_format: 'nifti' | 'nifti_gz' | 'dicom_zip'
  original_filename: string | null
  size_bytes: number | null
  validation_status: string
  validation_message: string | null
  header_info: { shape?: number[]; voxel_spacing_mm?: number[]; warnings?: string[] } | null
  is_demo: boolean
  created_at: string
}

export interface Prediction {
  id: string
  patient_id: number
  patient_code: string
  mode: PredictionMode
  is_demo: boolean
  status: PredictionState
  horizon_months: number
  model_version: string | null
  probability: number | null
  probability_is_synthetic: boolean
  risk_category: string | null
  error_code: string | null
  error_stage: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface StageStatus {
  key: string
  title: string
  description: string
  status: StageState
  progress: number
  message: string | null
  started_at: string | null
  finished_at: string | null
  elapsed_seconds: number | null
}
export interface PredictionStatus {
  id: string
  status: PredictionState
  mode: PredictionMode
  is_demo: boolean
  current_stage: string | null
  progress_pct: number
  started_at: string | null
  finished_at: string | null
  elapsed_seconds: number
  error: { code: string; message: string; stage: string | null } | null
  stages: StageStatus[]
}
export interface PipelineStageInfo { key: string; title: string; description: string; substeps: string[] }

export interface ExplainabilityArtifact {
  kind: string
  label: string
  filename: string
  url: string
  ref_scan_id?: number
}

export interface ResultPayload {
  patient_code: string
  is_demo: boolean
  probability: number | null
  probability_is_synthetic: boolean
  risk_category: string | null
  horizon_months: number
  model_version: string
  input_summary: Record<string, unknown> & { modalities?: string[]; timepoints?: number[]; warnings?: string[] }
  scan_summary: { id: number; modality: string; timepoint_label: string; timepoint_index: number; file_format: string; shape: number[] | null }[]
  top_features: { name: string; contribution: number; synthetic: boolean }[]
  explainability: ExplainabilityArtifact[]
  notes: string
  disclaimer: string
}

export interface ModelStatus { name: string; is_mock: boolean; model_loaded: boolean; model_version: string | null; message: string; details: Record<string, unknown> }
export interface ModelsStatus { real: ModelStatus; demo: ModelStatus | null; note: string }
export interface Health { status: string; app: string; env: string; demo_mode_enabled: boolean; disclaimer: string }

export interface Overview {
  patients_total: number
  patients_demo: number
  predictions_total: number
  predictions_by_status: Record<string, number>
  recent_predictions: { id: string; patient_code: string; status: PredictionState; mode: PredictionMode; created_at: string }[]
  recent_patients: { id: number; patient_code: string; is_demo: boolean; created_at: string }[]
  model: { model_loaded: boolean; message: string; model_version: string | null }
  dataset: { status: 'ready' | 'not_configured'; message: string; candidates: string[] }
  demo_mode_enabled: boolean
}

export interface AvailableModel {
  id: string
  name: string
  version: string | null
  architecture: string | null
  architecture_type: string | null
  requires_imaging: boolean
  servable: boolean
  active: boolean
  has_metrics: boolean
  trained_on: string | null
  summary: Partial<Record<'roc_auc' | 'pr_auc' | 'f1' | 'brier', number | null>>
}

export interface SurvivalSummary {
  n_patients: number
  n_events: number
  n_censored: number
  oof_c_index: number
}

export interface Evaluation {
  available: boolean
  message: string
  metrics: EvaluationMetrics | null
  survival?: SurvivalSummary | null
}
/** Schema of <MODEL_DIR>/<ACTIVE_MODEL>/metrics.json (written by the training code; see docs). All keys optional. */
export interface EvaluationMetrics {
  model_version?: string
  split?: string
  n_samples?: number
  scalars?: Partial<Record<'roc_auc' | 'pr_auc' | 'accuracy' | 'precision' | 'recall' | 'sensitivity' | 'specificity' | 'f1' | 'brier', number>>
  roc?: { fpr: number[]; tpr: number[] }
  pr?: { precision: number[]; recall: number[] }
  calibration?: { mean_predicted: number[]; fraction_positive: number[] }
  confusion_matrix?: [[number, number], [number, number]]
  shap_importance?: { feature: string; mean_abs_shap: number }[]
  model_comparison?: { model: string; roc_auc?: number; pr_auc?: number; f1?: number }[]
}
