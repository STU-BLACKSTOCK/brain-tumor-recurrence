# Development Roadmap

Legend: ✅ done and verified · 🟡 partly done · ⬜ pending · 🔬 future research.
"Verified" means covered by the automated backend tests (16) and/or the browser walkthroughs run during the build.
Nothing in the ML track has been started.

## 1. Completed foundation work

### Phase 1 — Backend foundation ✅
- ✅ FastAPI app factory, settings from environment, uniform error envelope, privacy-conscious logging
- ✅ SQLite via SQLAlchemy 2 (WAL, foreign keys), modular for PostgreSQL
- ✅ Patients, scans, predictions, per-stage progress tables
- ✅ Streaming MRI upload: size limit, SHA-256, NIfTI header and DICOM-zip validation, cleanup on failure
- ✅ Background pipeline orchestrator with persisted stage state; restart recovery (`INTERRUPTED`)
- ✅ `InferenceService` interface; mock (demo only); trained-model placeholder with manifest reader
- ✅ Demo pipeline (simulated, labelled) separated from the real pipeline (honest `STAGE_NOT_IMPLEMENTED`)
- ✅ HTML report generation; demo data seed/clear
- ✅ Test suite (initially 12 tests; 16 after the Phase 4 upload edge-case tests)

### Phase 2 — Frontend shell and core workflow ✅
- ✅ Layout, sidebar (8 sections), top bar with live API/model status, light design system
- ✅ Overview dashboard (no fabricated metrics)
- ✅ New Prediction: patient + optional clinical form, multi-file upload with progress and validation, review
- ✅ Backend-driven processing screen (polling, elapsed time, errors, connection-loss handling)
- ✅ Results page with synthetic-value labelling and disclaimer; report download

### Phase 3 — Records, history, viewer, insights ✅
- ✅ Patient Records (search, filters, pagination, detail, delete) and Prediction History
- ✅ MRI Viewer (Niivue): layouts, mouse modes, zoom, slice sliders, two-scan comparison; overlay prop wired but unfed
- ✅ Model Insights: empty states; renders `metrics.json` (ROC, PR, calibration, confusion matrix, SHAP, comparison)
- ✅ In-app Documentation and Settings

### Phase 4 — Documentation ✅
- ✅ README, SYSTEM_ARCHITECTURE, API_DOCUMENTATION, DATASET_GUIDE (web-verified), MODEL_ARCHITECTURE, ML_IMPLEMENTATION_GUIDE, this roadmap

## 2. Pending ML implementation (maps to `ML_IMPLEMENTATION_GUIDE.md`)

Each milestone has an **exit criterion**; do not start the next until it is met.

| # | Milestone | Guide stage | Exit criterion |
|---|---|---|---|
| M1 | Dataset selection and access | 1 | 🟢 `MU-Glioma-Post` (`n=107` curated + `106` NIfTI/masks downloaded), `CFB-GBM` (`n=181` `t0` `PyRadiomics v3.1.0`), & `RHUH-GBM` (`n=40`) curated with leak-free splits |
| M2 | Preprocessing + QC | 2 | 🟢 `ml.preprocessing.volume` (`check_volume`, `zscore_in_mask`, `resample_to_spacing`, `preprocess_case`, RAS alignment) executed across `106` `MU-Glioma-Post` NIfTI cases |
| M3 | Segmentation and tumor measurements | 3 | 🟢 `ml.segmentation.metrics` (`dice`, `hd95`, `region_volumes_ml`, `validate_mask_alignment`) executed on `106` `MU-Glioma-Post` 4-label masks + `CFB-GBM` GTV radiomics |
| M4 | Feature tables | 4 | 🟢 `ml.feature_extraction` (`clinical.py`, `radiomics.py`, `temporal.py`) built `MU-Glioma-Post` clinical+SimpleITK (`228` features, `n=106`) & `CFB-GBM` `t0` PyRadiomics (`214` features, `n=181`) |
| M5 | Baseline models | 5, 7 | 🟢 Model 1 (`clinical_mu-0.1.0`: dev OOF `0.775`, test `0.597`) & Model 2 (`radiomics_mu-0.2.0`: dev `0.719` / test PR-AUC `0.724`; `radiomics_cfb-0.2.0`: dev `0.663` / test PR-AUC `0.769`) trained & evaluated |
| M6 | Deep and longitudinal models | 5, 6 | 🟢 `ResNet3D18` (`resnet3d_mu-0.3.0`, `15` epochs, test ROC-AUC `0.381`) & `SiameseDelta3D` (`siamese3d_mu-0.4.0`, `56` `T1->T2` pairs, test `0.500`) trained & evaluated on `MU-Glioma-Post`; shows small-sample deep overfitting |
| M7 | Fusion + final selection | 6, 9 | 🟢 `fusion_mu-0.5.0` (`LateFusionStacker` dev `0.776` / test `0.519`; `Gated` test `0.550` / F1 `0.769`) & `CoxPHSurvival` (`survival_mu-0.1.0`, `n=124`, OOF C-index `0.6663`) trained; calibrated baselines beat deep CNNs on small cohorts |
| M8 | Explainability | 8 | 🟢 SHAP (Models 1–2) & `GradCAM3D` NIfTI overlay export (Model 3) implemented, trained, and tested |
| M9 | Packaging | 10 | 🟢 `manifest.json` + SHA-256 verification + `metrics.json` built for Models 1–6 (`clinical_mu-0.1.0` active default for mask-free patient runs; `radiomics_mu-0.2.0` / `resnet3d_mu-0.3.0` selectable in `.env`) |

## 3. Integration milestones (application side)

| # | Task | Where | Depends on |
|---|---|---|---|
| I1 | Share preprocessing/feature code as an importable package used by both training and serving | `ml/` + `backend/app` | M2–M4 |
| I2 | Implement real pipeline stages 2–5 (`ctx.report` for live progress, artefacts in `ctx.workdir`) | `services/pipeline/real.py` | I1 |
| I3 | Implement `TrainedModelService._load()` / `predict()`; set `risk_category` only from the manifest threshold | `inference/real.py` | M9 |
| I4 | Emit SHAP/Grad-CAM artefacts; serve them; show in Results and Model Insights (Grad-CAM gallery) | backend + frontend | M8 |
| I5 | Mask upload/serving and viewer overlay | backend + `NiivueViewer` (`overlayUrl` already supported) | M3 |
| I6 | Integration tests: a real inference run end-to-end on a pilot case; parity test (served vs offline predictions equal) | `backend/tests` | I2, I3 |
| I7 | Performance test on target hardware (laptop inference time, memory) | — | I3 |

## 4. Known gaps and technical debt

| Item | Note |
|---|---|
| Authentication, authorization, audit log | Not implemented; prototype is single-user/local. Required before any shared deployment |
| Database migrations | Tables are created with `create_all`; add Alembic before schema changes or PostgreSQL |
| DICOM handling | Upload accepts a DICOM `.zip` and checks structure only; no DICOM → NIfTI conversion yet (needed before processing/viewing) |
| Task queue | In-process background task. Move to Celery + Redis for concurrency, retries and cancellation |
| Progress transport | Polling (1 s). Server-sent events/WebSockets are optional later |
| Cancellation | Running predictions cannot be cancelled |
| Reports | HTML only; PDF export not implemented |
| Frontend tests | Verified by manual/browser scripts during the build; no committed frontend test suite or CI yet |
| Upload size | Streamed and size-limited, but no resumable/chunked client upload |
| Accessibility | Reasonable semantics and keyboard support; not formally audited |

## 5. Future research (not committed)
🔬 Gated/attention fusion · 🔬 deep survival heads · 🔬 external validation on additional cohorts · 🔬 domain-adaptation/harmonisation across sites · 🔬 uncertainty estimation · 🔬 pseudo-progression modelling · 🔬 prospective evaluation.

## 6. Definition of "done" for the research project
A trained model is integrated only when: (1) patient-level held-out results exist with confidence intervals and calibration, (2) the selection criteria in the guide were followed, (3) the app serves predictions equal to offline predictions on a parity set, and (4) the disclaimers remain: the system is a research tool, not a validated clinical device.
