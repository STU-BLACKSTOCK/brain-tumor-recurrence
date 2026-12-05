# System Architecture

> Research prototype. Legend used throughout: **[Implemented]**, **[Demo only]**, **[Planned]**.

## 1. Overview

NeuroRecur is a three-part system: a browser UI, a Python API that owns data and orchestrates processing, and an
`ml/` research workspace whose outputs (a trained model + preprocessing code) plug into the API through narrow,
already-defined interfaces.

```mermaid
flowchart LR
  subgraph Browser
    UI[React + Vite UI]
    NV[Niivue viewer - WebGL]
  end
  subgraph API[FastAPI backend]
    R[Routes /api/v1]
    S[Services: patients, uploads, predictions, reports]
    O[Pipeline orchestrator - background task]
    INF[InferenceService interface]
  end
  DB[(SQLite)]
  FS[(uploads/ and reports/)]
  ML[ml/ workspace: preprocessing, features, training]
  CK[(ml/checkpoints: manifest + weights)]

  UI -- REST + polling --> R
  NV -- GET scan file --> R
  R --> S
  S --> DB
  S --> FS
  R --> O
  O --> DB
  O --> INF
  INF -. Planned: loads .-> CK
  ML -. Planned: writes .-> CK
  O -. Planned: calls .-> ML
```

Key properties:

- **Separation.** UI, API, ML research code, datasets and model weights live in separate folders; weights and data are git-ignored.
- **Replaceable inference.** The API depends only on `InferenceService`. The demo mock and the future trained model are separate implementations; mode selection can never mix them.
- **Honest progress.** Stage state is written to the database by the pipeline and read by the polling endpoint. The UI never infers completion.
- **Lightweight by default.** No ML library is imported by the API today.

## 2. Frontend ↔ backend communication

All calls are JSON over REST under `/api/v1` (details in `API_DOCUMENTATION.md`). In development Vite proxies `/api`
to `127.0.0.1:8000`, so no CORS configuration is needed. MRI uploads use `multipart/form-data` via `XMLHttpRequest`
so the browser can show real upload progress. Long-running work is **never** done in a request: `POST /predictions`
returns `202 Accepted` immediately and the UI polls `GET /predictions/{id}/status` once per second.

```mermaid
sequenceDiagram
  participant U as User
  participant FE as React UI
  participant API as FastAPI
  participant DB as SQLite
  participant FS as uploads/

  U->>FE: Fill patient + clinical form
  FE->>API: POST /patients
  API->>DB: insert Patient
  API-->>FE: 201 PatientRead
  loop each MRI volume
    FE->>API: POST /patients/{id}/scans (multipart)
    API->>FS: stream chunks to disk, hash, size limit
    API->>API: validate header (NIfTI / DICOM zip)
    alt invalid
      API->>FS: delete partial file
      API-->>FE: 422 {error: INVALID_MRI_FILE}
    else valid
      API->>DB: insert Scan (metadata only)
      API-->>FE: 201 ScanRead
    end
  end
  FE->>API: POST /predictions {patient, scans, mode}
  API->>DB: insert Prediction (queued) + 8 stage rows (pending)
  API-->>FE: 202 PredictionRead
  Note over API: background task starts
  loop until completed or failed
    FE->>API: GET /predictions/{id}/status
    API->>DB: read stage rows
    API-->>FE: stages, current stage, progress, elapsed, error
  end
  FE->>API: GET /predictions/{id}/result
  API-->>FE: result JSON
  FE->>API: GET /predictions/{id}/report
  API-->>FE: HTML report
```

## 3. Prediction lifecycle

```mermaid
stateDiagram-v2
  [*] --> queued: POST /predictions
  queued --> running: orchestrator picks up
  running --> completed: all 8 stages completed
  running --> failed: a stage raises
  queued --> failed: server restarted (INTERRUPTED)
  running --> failed: server restarted (INTERRUPTED)
  completed --> [*]
  failed --> [*]
```

Each stage row moves `pending → running → completed`. On failure the failing stage becomes `failed` and later stages
become `skipped`; the prediction stores `error_code`, `error_message` and `error_stage`.

## 4. Processing pipeline

The orchestrator (`services/pipeline/orchestrator.py`) iterates the eight stage definitions in
`services/pipeline/stages.py` and calls a **backend** chosen by the prediction's mode.

```mermaid
flowchart TB
  A[1 Input validation<br/>Implemented - shared] --> B[2 MRI preprocessing]
  B --> C[3 Tumor segmentation]
  C --> D[4 Feature extraction]
  D --> E[5 Multimodal fusion]
  E --> F[6 Recurrence prediction]
  F --> G[7 Explainability]
  G --> H[8 Result generation<br/>Implemented - shared]

  subgraph demo[Demo backend]
    B1[Stages 2-7: simulated with delays<br/>messages prefixed DEMO<br/>MockInferenceService]
  end
  subgraph real[Real backend]
    B2[Stages 2-5, 7: raise STAGE_NOT_IMPLEMENTED<br/>Planned: ml/ code<br/>Stage 6: TrainedModelService]
  end
  B -.-> B1
  B -.-> B2
```

| Stage | Demo mode | Real mode today | Real mode target |
|---|---|---|---|
| 1 Input validation | real checks on metadata | real checks incl. file existence/size | same |
| 2 Preprocessing | simulated | fails: `STAGE_NOT_IMPLEMENTED` | ml/preprocessing (orientation, registration, resampling, normalisation, optional skull stripping) |
| 3 Segmentation | simulated | fails | load expert masks, or nnU-Net; tumor volumes |
| 4 Feature extraction | simulated | fails | PyRadiomics, 3D CNN features, temporal deltas, clinical encoding |
| 5 Fusion | simulated | fails | build the fused feature input |
| 6 Prediction | mock (hash-derived, flagged synthetic) | fails with `MODEL_NOT_AVAILABLE` if reached | trained model inference |
| 7 Explainability | simulated | n/a | SHAP / Grad-CAM artefacts |
| 8 Result generation | real | real (needs real inference output) | same |

Stages communicate through `PipelineContext.artifacts` (an in-memory dict) and report live progress with
`ctx.report(message, fraction)`, which commits to the database so polling clients see it immediately. Heavy
artefacts (preprocessed volumes, masks) should be written under `ctx.workdir` (`uploads/_work/<prediction_id>/`) and
referenced by path.

**Task queue.** `services/task_queue.py` currently uses FastAPI `BackgroundTasks` (an in-process thread). To move to
Celery + Redis, replace the body of `enqueue_prediction` with a `.delay()` call to a Celery task that invokes
`run_prediction(prediction_id)`. Each run opens its own database session, so no other code changes. On startup,
predictions left `queued`/`running` by a previous process are marked failed (`INTERRUPTED`).

## 5. Model integration architecture

```mermaid
classDiagram
  class InferenceService {
    <<interface>>
    +status() ModelStatus
    +predict(InferenceInput) InferenceOutput
  }
  class MockInferenceService {
    demo mode only
    hash-derived placeholder
    is_mock = true
    never sets risk_category
  }
  class TrainedModelService {
    Planned
    reads manifest.json
    _load() not implemented
    predict() raises ModelNotAvailableError
  }
  class PipelineBackend {
    <<abstract>>
    +run_stage(key, ctx)
    +stage_input_validation()
    +stage_result_generation()
  }
  class DemoPipeline
  class RealPipeline
  InferenceService <|.. MockInferenceService
  InferenceService <|.. TrainedModelService
  PipelineBackend <|-- DemoPipeline
  PipelineBackend <|-- RealPipeline
  DemoPipeline ..> MockInferenceService : mode demo
  RealPipeline ..> TrainedModelService : mode real
```

`inference/registry.py` returns the mock **only** for `mode="demo"` and the trained-model service **only** for
`mode="real"`. A trained model is described by `ml/checkpoints/<ACTIVE_MODEL>/manifest.json`
(format in `backend/app/inference/real.py`) and may ship a `metrics.json` that the Model Insights page renders
(format in `API_DOCUMENTATION.md`, `GET /models/evaluation`).

Risk categories are produced **only** when the manifest defines a validated threshold; the demo path never does.

## 6. Data model

```mermaid
erDiagram
  PATIENT ||--o{ SCAN : has
  PATIENT ||--o{ PREDICTION : has
  PREDICTION ||--|{ PREDICTION_STAGE : tracks
  PATIENT {
    int id PK
    string patient_code UK
    int age
    string mgmt_status
    string idh_status
    bool is_demo
  }
  SCAN {
    int id PK
    int patient_id FK
    string modality
    string timepoint_label
    int timepoint_index
    string file_format
    string sha256
    json header_info
    bool is_demo
  }
  PREDICTION {
    string id PK
    int patient_id FK
    string mode
    string status
    int horizon_months
    json scan_ids
    float probability
    bool probability_is_synthetic
    string risk_category
    json result
    string error_code
  }
  PREDICTION_STAGE {
    int id PK
    string prediction_id FK
    string key
    int order
    string status
    float progress
    string message
  }
```

Only metadata is stored in the database; images live on disk under `uploads/<patient_code>/<uuid>.<ext>`.
Clinical fields are individual nullable columns (all optional). The database layer uses SQLAlchemy, so moving to
PostgreSQL means changing `DATABASE_URL` and adding migrations (Alembic is not set up yet).

## 7. ML pipeline (target architecture)

```mermaid
flowchart LR
  subgraph Offline[Offline research in ml/ - Colab or cloud GPU]
    D[(TCIA datasets)] --> M[Manifest + patient/timepoint table]
    M --> P[Preprocess + QC]
    P --> S[Segmentation masks]
    S --> F1[Radiomics]
    P --> F2[3D CNN features]
    S --> F3[Temporal deltas]
    M --> F4[Clinical encoding]
    F1 & F2 & F3 & F4 --> FU[Fusion + classifier]
    FU --> EV[Patient-level CV + held-out test]
    EV --> CK[(checkpoint + manifest + metrics.json)]
  end
  subgraph Online[Application]
    UP[Uploaded MRI + clinical form] --> PP[Same preprocessing code]
    PP --> FE[Same feature code]
    FE --> INFR[TrainedModelService]
    CK -.-> INFR
    INFR --> RES[Result + report]
  end
```

**Training/serving parity is the main design risk.** The online path must call the *same* preprocessing and feature
code (and the same fitted scalers/feature lists) as training. Put shared code in an importable package under `ml/`
and import it from both the training scripts and `pipeline/real.py`; record versions in `manifest.json`.

## 8. Cross-cutting concerns

| Concern | Approach |
|---|---|
| Error handling | One envelope `{"error": {"code", "message", "details"}}`; validation errors report field + message only, never submitted values |
| Large uploads | Streamed to disk in 1 MB chunks, hard limit `MAX_UPLOAD_MB`, partial files deleted on any failure; never loaded fully in memory; never processed in the browser |
| Privacy | Pseudonymised IDs only; neutral download filenames; logs hold ids/counts only |
| Demo vs real | Separate pipeline backends and inference services; `is_demo`/`probability_is_synthetic` flags travel with data to the UI and report |
| Security (prototype limits) | No authentication, authorization or audit log; CORS limited to configured origins |
| Concurrency | SQLite in WAL mode; each background run has its own session. Suitable for one user and a few concurrent runs |
