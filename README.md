# NeuroRecur — Predictive Modeling of Post-Treatment Brain Tumor Recurrence Using Multimodal Imaging

A research-prototype application foundation: a React web interface, a FastAPI backend, and an `ml/` workspace
prepared for training a multimodal model that estimates the risk of tumor **recurrence/progression within six
months** of a defined prediction timepoint.

> **Research prototype. Not clinically validated.** Models 1–6 have been trained and evaluated on public TCIA cohorts
> (`MU-Glioma-Post`, `CFB-GBM`, `RHUH-GBM`) for research and educational verification. Demo mode outputs remain synthetic
> placeholders. Nothing in this repository may be used for diagnosis, treatment planning or any clinical decision.

## Current implementation status

| Area | Status |
|---|---|
| FastAPI backend, SQLite storage, patient and scan management | **Implemented** |
| MRI upload (NIfTI, DICOM `.zip`) with streaming, size limit, hashing, header validation | **Implemented** |
| Background pipeline with persisted, pollable per-stage progress | **Implemented** |
| Real ML pipeline stages 1–8 (`ml/` shared preprocessing, mask volumes, `SimpleITK` radiomics, SHAP, Grad-CAM) | **Implemented** |
| Models 1–6 trained (`clinical_mu-0.1.0`, `radiomics_mu-0.2.0`, `radiomics_cfb-0.2.0`, `resnet3d_mu-0.3.0`, `siamese3d_mu-0.4.0`, `fusion_mu-0.5.0`, `survival_mu-0.1.0`) | **Implemented** |
| In-app active model switcher (`Settings`, `New Prediction`, `Model Insights`) | **Implemented** |
| Frontend: Overview, New Prediction, Processing, Results, Patient Records, Prediction History, MRI Viewer, Model Insights, Documentation, Settings | **Implemented** |
| Automated nnU-Net / SegResNet segmentation, DICOM viewing, authentication, PostgreSQL | **Planned / future** |
| Pretrained 3D transfer learning, external multi-site validation | **Future research** |

## Technology stack

| Layer | Used now | Prepared for later (optional, not installed) |
|---|---|---|
| Frontend | React 18, Vite, TypeScript, Tailwind CSS, React Router, Recharts, Niivue, lucide-react | — |
| Backend | Python 3.10+, FastAPI, Pydantic v2, Uvicorn, SQLAlchemy 2 | Celery + Redis for the task queue |
| Database | SQLite (`database/app.db`) | PostgreSQL (change `DATABASE_URL`) |
| ML / imaging | — | PyTorch, MONAI, NiBabel, SimpleITK, ANTsPy, TorchIO, HD-BET, nnU-Net v2, PyRadiomics, scikit-learn, XGBoost, SHAP, scikit-survival (see `backend/requirements-ml.txt`) |

The default install is deliberately lightweight (runs on a 16 GB Windows laptop with integrated graphics). Heavy
dependencies are documented but **not** installed; training is intended for Google Colab or another cloud GPU.

## Folder structure

```
brain-tumor-recurrence/
├── frontend/                 React + Vite + TypeScript app
│   └── src/ {components, layouts, pages, services, hooks, types, utils, assets}
├── backend/
│   ├── app/
│   │   ├── api/              routes (health, patients, predictions, meta) + router
│   │   ├── core/             settings, errors, logging
│   │   ├── database/         engine/session (SQLite now, PostgreSQL-ready)
│   │   ├── models/           SQLAlchemy tables (Patient, Scan, Prediction, PredictionStage)
│   │   ├── schemas/          Pydantic request/response models
│   │   ├── services/         patients, uploads, predictions, reports, demo data, pipeline/
│   │   ├── preprocessing/    lightweight upload validation (deep preprocessing lives in ml/)
│   │   ├── inference/        InferenceService interface, mock (demo), trained-model placeholder
│   │   └── utils/
│   ├── scripts/              make_phantom_nifti.py (synthetic test volumes)
│   ├── tests/                pytest suite
│   └── requirements*.txt
├── ml/                       research workspace (empty scaffold; one folder per ML stage)
│   └── {configs, data, preprocessing, segmentation, feature_extraction, models, fusion,
│        training, evaluation, explainability, checkpoints}
├── database/  uploads/  reports/  docs/      local, git-ignored runtime folders
├── README.md  SYSTEM_ARCHITECTURE.md  API_DOCUMENTATION.md  DATASET_GUIDE.md
├── MODEL_ARCHITECTURE.md  DEVELOPMENT_ROADMAP.md  ML_IMPLEMENTATION_GUIDE.md
└── .env.example
```

## Setup

Requirements: **Python 3.10+** and **Node.js 18+**.

### Backend (Windows PowerShell)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy ..\.env.example ..\.env          # optional - defaults work without a .env
uvicorn app.main:app --reload --port 8000
```

Linux/macOS: `source .venv/bin/activate` and `cp ../.env.example ../.env`.
Interactive API docs: <http://localhost:8000/docs>. Run tests with `pytest` (from `backend/`).

### Frontend

```bash
cd frontend
npm install
npm run dev            # http://localhost:5173 - proxies /api to http://127.0.0.1:8000
npm run build          # type-check + production build
```

Start the backend first. If your API runs elsewhere set `VITE_PROXY_TARGET` (dev proxy) or `VITE_API_URL`.

## Trying the application

1. Open <http://localhost:5173>, click **Load synthetic demo data** on the Overview page (five `DEMO-xxx` patients).
2. **New Prediction → Existing patient → DEMO-001 → Continue → Submit** with *Demo simulation*. Watch the processing
   screen advance as the backend reports each stage, then open the result and download the report.
   The probability shown is a **synthetic placeholder**, flagged as such everywhere.
3. Choose *Real pipeline* instead to see the honest behaviour today: input validation runs, then the run stops at
   preprocessing with a clear error. Nothing is fabricated.
4. To try uploads and the MRI viewer without patient data, generate synthetic volumes:
   ```bash
   python backend/scripts/make_phantom_nifti.py phantom0.nii.gz
   python backend/scripts/make_phantom_nifti.py phantom1.nii.gz --shift 1.0
   ```
   Upload them for one new patient as two timepoints, then open **MRI Viewer → Compare**. These are blobs, not MRI.

## Configuration

All settings come from environment variables / `.env` (see `.env.example`):
`DATABASE_URL`, `UPLOAD_DIR`, `REPORT_DIR`, `MAX_UPLOAD_MB`, `MODEL_DIR`, `ACTIVE_MODEL`, `ML_DATA_DIR`,
`DEMO_MODE_ENABLED`, `DEMO_STAGE_DELAY_SECONDS`, `CORS_ORIGINS`, `LOG_LEVEL`. Relative paths resolve against the
project root.

## Data protection rules

- Never commit patient data, MRI files, model weights or `.env` (all git-ignored).
- Use pseudonymised identifiers only; the application does not collect names.
- Logs contain identifiers and counts only — never filenames, clinical values or request bodies. Validation errors
  never echo submitted values.
- This is a single-user local prototype with **no authentication or audit trail**; do not host it with identifiable data.

## Documentation map

| File | Purpose |
|---|---|
| `SYSTEM_ARCHITECTURE.md` | Components, data flow, pipeline orchestration, model-integration design (Mermaid) |
| `API_DOCUMENTATION.md` | Every endpoint, schemas, upload handling, progress reporting, errors |
| `DATASET_GUIDE.md` | Candidate TCIA datasets, access, labelling, patient selection, storage layout |
| `MODEL_ARCHITECTURE.md` | Proposed model branches, fusion, prediction head, survival option, evaluation |
| `ML_IMPLEMENTATION_GUIDE.md` | 13-stage technical guide for building and integrating the real pipeline |
| `DEVELOPMENT_ROADMAP.md` | Completed foundation work, pending ML work, integration milestones |

## Connecting a trained model (summary)

1. Train and validate in `ml/` (see the guide), writing `checkpoints/<name>/{manifest.json, weights, metrics.json}`.
2. Set `ACTIVE_MODEL=<name>`.
3. Implement `TrainedModelService._load()/predict()` in `backend/app/inference/real.py` and the real pipeline stages in
   `backend/app/services/pipeline/real.py`. Routes, database and frontend need no changes.
