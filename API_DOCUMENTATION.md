# API Documentation

Base URL (development): `http://localhost:8000/api/v1` · Interactive OpenAPI docs: `http://localhost:8000/docs`.
All request/response bodies are JSON except MRI upload (`multipart/form-data`), scan download (binary) and report
download (HTML). Timestamps are UTC ISO-8601 with a `Z` suffix. There is **no authentication** (single-user prototype).

> Research prototype. In demo mode, probabilities are synthetic placeholders and are flagged as such.

## 1. Endpoint index (23 operations)

| Method | Path | Purpose | Success |
|---|---|---|---|
| GET | `/health` | Liveness + demo-mode flag | 200 |
| GET | `/overview` | Dashboard summary | 200 |
| GET | `/pipeline/stages` | Stage definitions (titles, descriptions, substeps) | 200 |
| GET | `/models/status` | Trained-model and demo-mock status | 200 |
| GET | `/models/evaluation` | Contents of the active model's `metrics.json` | 200 |
| POST | `/demo/seed` | Create synthetic `DEMO-xxx` patients (idempotent) | 200 |
| DELETE | `/demo/data` | Remove all demo patients | 200 |
| POST | `/patients` | Create a patient | 201 |
| GET | `/patients` | List/search/filter patients | 200 |
| GET | `/patients/{patient_id}` | Get one patient | 200 |
| DELETE | `/patients/{patient_id}` | Delete patient, scans, predictions, files | 204 |
| GET | `/patients/{patient_id}/predictions` | A patient's predictions | 200 |
| POST | `/patients/{patient_id}/scans` | Upload one MRI volume | 201 |
| GET | `/patients/{patient_id}/scans` | List scans | 200 |
| GET | `/patients/{patient_id}/scans/{scan_id}` | Get one scan's metadata | 200 |
| GET | `/patients/{patient_id}/scans/{scan_id}/file` | Download volume (viewer; NIfTI only) | 200 |
| DELETE | `/patients/{patient_id}/scans/{scan_id}` | Delete scan and file | 204 |
| POST | `/predictions` | Submit a prediction (async) | 202 |
| GET | `/predictions` | Prediction history | 200 |
| GET | `/predictions/{prediction_id}` | Prediction summary | 200 |
| GET | `/predictions/{prediction_id}/status` | **Pipeline progress (poll this)** | 200 |
| GET | `/predictions/{prediction_id}/result` | Full result (completed only) | 200 |
| GET | `/predictions/{prediction_id}/report` | Downloadable HTML report (completed only) | 200 |

Pagination: list endpoints accept `skip` (default 0) and `limit` (default 50, max 200) and return
`{ "items": [...], "total": n, "skip": 0, "limit": 50 }`.

## 2. Error responses

Every error produced by the application uses one envelope:

```json
{ "error": { "code": "INVALID_MRI_FILE", "message": "Invalid NIfTI header (unexpected header size).", "details": null } }
```

Request-validation errors (`422`, `VALIDATION_ERROR`) list the field and message only — **submitted values are never echoed**:

```json
{ "error": { "code": "VALIDATION_ERROR", "message": "Request validation failed.",
  "details": [ { "field": "age", "message": "Input should be less than or equal to 120" },
               { "field": "patient_code", "message": "String should match pattern '^[A-Za-z0-9_\\-]{2,64}$'" } ] } }
```

> Requests to a path that does not exist return FastAPI's default `{"detail": "Not Found"}` (not the envelope).

| HTTP | Code | When |
|---|---|---|
| 404 | `NOT_FOUND` | Patient, scan or prediction does not exist (or scan belongs to another patient) |
| 404 | `NO_FILE` | Scan has no stored file (e.g. synthetic demo scan) — `/file` endpoint |
| 409 | `PATIENT_EXISTS` | `patient_code` already used |
| 409 | `RESULT_NOT_READY` | `/result` or `/report` requested before the prediction completed |
| 403 | `DEMO_DISABLED` | Demo mode is off (`DEMO_MODE_ENABLED=false`) |
| 413 | `FILE_TOO_LARGE` | Upload exceeds `MAX_UPLOAD_MB` |
| 415 | `VIEWER_UNSUPPORTED_FORMAT` | `/file` requested for a DICOM archive |
| 422 | `VALIDATION_ERROR` | Body/query/form validation failed |
| 422 | `UNSUPPORTED_FILE_TYPE` | Upload is not `.nii`, `.nii.gz` or `.zip` |
| 422 | `EMPTY_FILE` | Upload is zero bytes |
| 422 | `INVALID_MRI_FILE` | Header/archive validation failed (message says why) |
| 422 | `INVALID_SCANS` | `scan_ids` contain unknown scans or scans of another patient |

Pipeline failures are **not** HTTP errors: the prediction is accepted (`202`) and later reports
`status: "failed"` with an `error` object (section 6).

## 3. Patients

### `POST /patients`

Pseudonymised identifier required; **every clinical field is optional** (omit or send `null`).

| Field | Type | Constraints |
|---|---|---|
| `patient_code` | string | **required**, `^[A-Za-z0-9_-]{2,64}$`, unique |
| `age` | int | 0–120 |
| `sex` | enum | `male`, `female`, `other`, `unknown` |
| `diagnosis` | string | ≤ 200 chars |
| `mgmt_status` | enum | `methylated`, `unmethylated`, `unknown` |
| `idh_status` | enum | `mutant`, `wildtype`, `unknown` |
| `surgery_type` | string | ≤ 100 |
| `extent_of_resection` | enum | `gross_total`, `subtotal`, `biopsy`, `unknown` |
| `surgery_date` | date | `YYYY-MM-DD` |
| `radiotherapy` / `chemotherapy` | bool | |
| `radiotherapy_dose_gy` | float | 0–100 |
| `chemotherapy_regimen` | string | ≤ 200 |
| `kps` | int | 0–100 (Karnofsky) |
| `notes` | string | ≤ 2000; do not enter identifiers |
| `is_demo` | bool | default `false` |

Response `201` (`PatientRead`): the fields above plus `id`, `created_at`, `scan_count`, `prediction_count`.

```json
{ "id": 1, "patient_code": "PT-0042", "age": 58, "sex": "male", "mgmt_status": "methylated", "idh_status": "wildtype",
  "radiotherapy": true, "radiotherapy_dose_gy": 60.0, "chemotherapy": null, "is_demo": false,
  "created_at": "2026-12-03T15:46:20.001288Z", "scan_count": 0, "prediction_count": 0 }
```

### `GET /patients`

Query: `q` (case-insensitive substring of `patient_code`), `mgmt_status`, `idh_status`, `is_demo` (bool),
`has_predictions` (bool), `skip`, `limit`. Newest first.

### `DELETE /patients/{patient_id}`

Removes the patient and, by cascade, scans, predictions and stages, and deletes the patient's upload folder.

## 4. MRI upload handling

### `POST /patients/{patient_id}/scans` — `multipart/form-data`

| Form field | Type | Notes |
|---|---|---|
| `file` | file | `.nii`, `.nii.gz`, or `.zip` containing **one** DICOM series |
| `modality` | enum | `T1`, `T1ce`, `T2`, `FLAIR`, `ADC`, `PERFUSION`, `OTHER` |
| `timepoint_label` | string | 1–64 chars, e.g. `Baseline`, `Follow-up 1` |
| `timepoint_index` | int | ≥ 0; **0 = earliest** scan, ordering is what the pipeline uses |
| `acquisition_date` | date | optional (omit the field when unknown; an empty string is invalid) |

```bash
curl -F modality=T1ce -F timepoint_label=Baseline -F timepoint_index=0 \
     -F file=@t1ce.nii.gz http://localhost:8000/api/v1/patients/1/scans
```

Processing steps (all server-side, nothing is parsed in the browser):

1. Format is detected from the filename (`.nii.gz` → `nifti_gz`, `.nii` → `nifti`, `.zip` → `dicom_zip`); otherwise `UNSUPPORTED_FILE_TYPE`.
2. The body is **streamed to disk in 1 MB chunks** under `uploads/<patient_code>/<uuid><ext>` while a SHA-256 is computed. Exceeding `MAX_UPLOAD_MB` aborts with `FILE_TOO_LARGE`.
3. Validation (no heavy libraries):
   - NIfTI-1: header size and magic, 3D (or 4D) shape, voxel spacing; `.nii.gz` is checked by decompressing the first 348 bytes. NIfTI-2 is rejected with a clear message.
   - DICOM zip: valid archive, no unsafe paths, contains `.dcm` files, DICM preamble present on a sample file.
4. On any failure the partial file is deleted. On success a `Scan` row (metadata only) is created.

Response `201` (`ScanRead`; the stored path is never exposed):

```json
{ "id": 1, "patient_id": 1, "modality": "T1ce", "timepoint_label": "Baseline", "timepoint_index": 0,
  "acquisition_date": null, "file_format": "nifti_gz", "original_filename": "a.nii.gz", "size_bytes": 45,
  "sha256": "85f4388d…", "validation_status": "valid", "validation_message": "Valid NIfTI-1 header.",
  "header_info": { "shape": [4,4,4], "voxel_spacing_mm": [1.0,1.0,1.0], "ndim": 3, "warnings": [] },
  "is_demo": false, "created_at": "2026-12-03T15:46:20.013908Z" }
```

Validation here is structural only. Orientation, registration quality, spacing sanity and mask alignment are checked in the ML preprocessing stage (see `ML_IMPLEMENTATION_GUIDE.md`, Stage 2).

### `GET /patients/{pid}/scans/{sid}/file`

Streams the raw volume (`application/octet-stream`, filename `scan_<id>.nii[.gz]`) for the Niivue viewer.
`404 NO_FILE` for synthetic demo scans, `415 VIEWER_UNSUPPORTED_FORMAT` for DICOM zips.

## 5. Predictions

### `POST /predictions` → `202 Accepted`

```json
{ "patient_id": 1, "scan_ids": [1, 2, 3], "mode": "demo", "horizon_months": 6 }
```

| Field | Notes |
|---|---|
| `patient_id` | must exist |
| `scan_ids` | 1–50 scan ids, all belonging to the patient (`INVALID_SCANS` otherwise) |
| `mode` | **required**: `demo` (simulated pipeline + mock) or `real` (actual pipeline + trained model). Never defaulted. |
| `horizon_months` | 1–60, default 6 (the intended model target is 6) |

Returns `PredictionRead` with `status: "queued"`; a background task begins immediately.

```json
{ "id": "682793dc84c847bb898793bc6a3f20f7", "patient_id": 1, "patient_code": "PT-0042", "mode": "demo",
  "is_demo": true, "status": "queued", "horizon_months": 6, "model_version": null, "probability": null,
  "probability_is_synthetic": false, "risk_category": null, "error_code": null, "error_stage": null,
  "created_at": "…Z", "started_at": null, "finished_at": null }
```

### `GET /predictions`

History, newest first. Query: `q` (patient identifier substring), `patient_id`, `status`
(`queued|running|completed|failed`), `mode` (`demo|real`), `skip`, `limit`.

### `GET /predictions/{prediction_id}/result` and `/report`

Return `409 RESULT_NOT_READY` until `status == "completed"`. `/report` returns a self-contained, printable HTML file
(save as PDF from the browser); it is generated on demand if missing.

Result shape (`GET /predictions/{prediction_id}/result` → `{ "id": …, "result": { … } }`):

| Field | Meaning |
|---|---|
| `patient_code`, `horizon_months`, `model_version` | identification |
| `is_demo` | produced by the demo pipeline |
| `probability` | number or `null` |
| `probability_is_synthetic` | `true` for mock output — **not a prediction** |
| `risk_category` | `null` unless the model's manifest defines a validated threshold (never set in demo) |
| `input_summary` | clinical fields + `modalities`, `timepoints`, `warnings` (e.g. missing fields, single timepoint) |
| `scan_summary` | per volume: `modality`, `timepoint_label`, `timepoint_index`, `file_format`, `shape` |
| `top_features` | `[{ name, contribution, synthetic }]` |
| `explainability` | list of artefact references (empty until implemented) |
| `notes`, `disclaimer` | free text; the disclaimer is always present |

## 6. Progress reporting

`GET /predictions/{prediction_id}/status` is the single source of truth for the processing screen. The pipeline writes each
transition to the database; this endpoint only reads it. **Poll every ~1 s until `status` is `completed` or `failed`.**

```json
{ "id": "6827…", "status": "running", "mode": "demo", "is_demo": true,
  "current_stage": "tumor_segmentation", "progress_pct": 33.3,
  "started_at": "…Z", "finished_at": null, "elapsed_seconds": 4.2, "error": null,
  "stages": [
    { "key": "input_validation", "title": "Input Validation", "description": "…", "status": "completed",
      "progress": 1.0, "message": "Inputs validated", "started_at": "…Z", "finished_at": "…Z", "elapsed_seconds": 0.0 },
    { "key": "tumor_segmentation", "title": "Tumor Segmentation", "description": "…", "status": "running",
      "progress": 0.66, "message": "[DEMO] Simulated: Calculating tumor measurements",
      "started_at": "…Z", "finished_at": null, "elapsed_seconds": 1.1 }
  ] }
```

| Field | Notes |
|---|---|
| `status` | `queued`, `running`, `completed`, `failed` |
| stage `status` | `pending`, `running`, `completed`, `failed`, `skipped` (later stages after a failure) |
| `progress_pct` | completed stages + the running stage's fraction, over 8 stages; `100` when completed |
| stage `progress` | 0–1 within the stage, set by `ctx.report(message, fraction)` |
| `elapsed_seconds` | since `started_at`; frozen once finished |
| `error` | present only when failed: `{ code, message, stage }` |

The eight stage keys, in order: `input_validation`, `mri_preprocessing`, `tumor_segmentation`, `feature_extraction`,
`multimodal_fusion`, `recurrence_prediction`, `explainability`, `result_generation`.
`GET /pipeline/stages` returns their titles, descriptions and `substeps` (used by the UI).

Pipeline error codes (`error.code`):

| Code | Meaning |
|---|---|
| `INPUT_VALIDATION_FAILED` | A scan failed validation, its file is missing, or its size changed since upload |
| `STAGE_NOT_IMPLEMENTED` | Real mode reached a stage with no implementation yet (message names the `ml/` folder to implement it in) |
| `MISSING_FEATURES` | Real prediction stage found no fused features |
| `MODEL_NOT_AVAILABLE` | No trained model is loaded |
| `NO_INFERENCE_OUTPUT` | Result generation found no inference output |
| `INTERRUPTED` | The server restarted before the run finished |
| `INTERNAL_ERROR` | Unexpected exception; details are logged server-side only, never returned |

**For future pipeline code:** call `ctx.report("Registering T1ce to baseline", 0.4)` inside a stage to publish live
sub-progress; the next poll will show it. Do not set stage state yourself — the orchestrator does that.

## 7. Models and evaluation

`GET /models/status`

```json
{ "real": { "name": "trained", "is_mock": false, "model_loaded": false, "model_version": null,
            "message": "No model configured. Train a model and set ACTIVE_MODEL.", "details": { "manifest_found": false } },
  "demo": { "name": "mock", "is_mock": true, "model_loaded": true, "model_version": "mock-demo-0.0", "message": "…", "details": {} },
  "note": "…" }
```

`demo` is `null` when demo mode is disabled.

`GET /models/evaluation` returns `{ "available": bool, "message": str, "metrics": object|null }`. It never computes
anything: it reads `<MODEL_DIR>/<ACTIVE_MODEL>/metrics.json`, written by your evaluation code. When that file is
absent the Model Insights page shows its empty states. Expected shape (every key optional; the page renders what exists):

```json
{ "model_version": "…", "split": "test", "n_samples": 0,
  "scalars": { "roc_auc": 0, "pr_auc": 0, "accuracy": 0, "precision": 0, "recall": 0,
               "sensitivity": 0, "specificity": 0, "f1": 0, "brier": 0 },
  "roc": { "fpr": [], "tpr": [] },
  "pr": { "precision": [], "recall": [] },
  "calibration": { "mean_predicted": [], "fraction_positive": [] },
  "confusion_matrix": [[0, 0], [0, 0]],
  "shap_importance": [ { "feature": "…", "mean_abs_shap": 0 } ],
  "model_comparison": [ { "model": "…", "roc_auc": 0, "pr_auc": 0, "f1": 0 } ] }
```

(The zeros are a schema illustration, not results. `confusion_matrix` is `[[TN, FP], [FN, TP]]`.)

## 8. Other endpoints

- `GET /health` → `{ "status": "ok", "app", "env", "demo_mode_enabled", "disclaimer" }`.
- `GET /overview` → counts (`patients_total`, `patients_demo`, `predictions_total`, `predictions_by_status`), `recent_predictions`, `recent_patients`, `model`, `dataset` (`ready` only if `ml/data/processed/dataset_manifest.json` exists), `demo_mode_enabled`.
- `POST /demo/seed` → `{ "created": n }`; creates `DEMO-001…005` with synthetic clinical values and 8 synthetic scan *records* each (no image files).
- `DELETE /demo/data` → `{ "deleted": n }`.

## 9. Frontend usage

`frontend/src/services/api.ts` wraps every call, converts the error envelope into an `ApiError(code, message, status)`,
and uploads files with `XMLHttpRequest` for progress events. Types mirror these schemas in `frontend/src/types/api.ts`.
