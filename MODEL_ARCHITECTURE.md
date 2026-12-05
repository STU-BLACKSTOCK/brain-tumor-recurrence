# Model Architecture

> **Status: design only. Nothing in this document is trained, implemented or validated.** It specifies what to build
> in `ml/` and how it plugs into the application. Where a choice is a hypothesis rather than a known best practice,
> it is labelled as such. Implementation steps: `ML_IMPLEMENTATION_GUIDE.md`.

## 1. Task definition

| Item | Definition |
|---|---|
| Prediction timepoint `T0` | A post-treatment scan at which the patient is progression-free (see `DATASET_GUIDE.md` §4) |
| Inputs | Only information available at or before `T0`: MRI at `T0` (and earlier scans if present), tumor masks, treatment so far, clinical/molecular data |
| Output | Probability `p` that recurrence/progression occurs within 6 months after `T0` |
| Optional output | Time-to-progression risk score (survival formulation) |
| Risk category | Only if a threshold is chosen on validation data and documented in `manifest.json` |

The honest expectation for public post-treatment cohorts is a **small number of events and strong site effects**.
The architecture therefore starts with simple, strongly regularised models and treats deep fusion as an experiment
that must beat those baselines on patient-level held-out data to be selected.

## 2. Model branches

```mermaid
flowchart TB
  subgraph Inputs
    MRI0[MRI at T0: T1, T1ce, T2, FLAIR]
    MRIp[Earlier MRI at T-1 optional]
    MSK[Tumor masks]
    CLN[Clinical + treatment]
  end
  MRI0 --> PRE[Shared preprocessing]
  MRIp --> PRE
  PRE --> RAD[Radiomics extraction - PyRadiomics]
  MSK --> RAD
  PRE --> CNN[3D ResNet-18 encoder]
  PRE --> SIA[Siamese 3D CNN - shared encoder on T0 and T-1]
  MSK --> VOL[Tumor volume and change features]
  CLN --> ENC[Clinical encoding]
  RAD --> SEL[Scaling + feature selection - fitted in CV]
  CNN --> PCNN[Projection to 128-d]
  SIA --> TEMP[Temporal embedding: f0, f0-f1, abs diff -> 128-d]
  VOL --> TEMP
  ENC --> PCLN[MLP to 32-d]
  SEL --> PRAD[MLP to 64-d]
  PCNN --> FUS[Fusion: concatenation baseline / gated / attention]
  TEMP --> FUS
  PCLN --> FUS
  PRAD --> FUS
  FUS --> HEAD[MLP head -> logit -> sigmoid]
  HEAD --> P[p recurrence within 6 months]
  HEAD --> CAL[Calibration fitted on validation data]
```

### 2.1 Clinical and radiomics tabular models (XGBoost) — baseline

- **Purpose:** strongest realistic baseline for small, tabular, heterogeneous data; interpretable with SHAP; cheap to train on a laptop.
- **Inputs:** clinical features (age, MGMT, IDH, extent of resection, RT dose, chemo, KPS, days since surgery/RT) with missing-value indicators; radiomics from PyRadiomics (per modality, per tumor region) after selection; tumor volumes and volume changes.
- **Variants:** (a) clinical-only, (b) radiomics + clinical.
- **Why suitable:** handles missing values and mixed types, works with hundreds of samples, hard to overfit when depth and learning rate are constrained.
- **Risks:** radiomics is sensitive to acquisition, resampling and normalisation; feature selection done outside cross-validation leaks (see guide Stage 4/7).
- **Regularisation (starting point, tune by nested CV):** `max_depth` 2–4, `min_child_weight` ≥ 3, `subsample`/`colsample_bytree` 0.6–0.9, strong `reg_lambda`, early stopping on a validation fold, `scale_pos_weight` for imbalance.

### 2.2 3D ResNet-18 — MRI feature extractor

- **Purpose:** learn image features not captured by hand-crafted radiomics.
- **Input:** a **tumor-centred crop** (e.g. 96³ voxels at 1 mm, bounding box of the mask plus margin) with the four sequences as channels `[B, 4, 96, 96, 96]`; optionally a 5th channel with the tumor mask. A whole-brain input at coarser resolution is an alternative if masks are unavailable at inference.
- **Backbone:** MONAI 3D ResNet-18 with the classifier removed → 512-d global-pooled embedding → linear projection to 128-d.
- **Initialisation (hypothesis to test):** random vs pre-trained 3D medical weights (e.g. MedicalNet). With so few patients, freezing the backbone and training only the projection/head first is advisable.
- **Training modes:** (1) end-to-end binary classification, (2) frozen feature extractor whose embeddings feed the tabular/fusion model.
- **Compute:** 3D ResNet-18 at 96³ with batch 4–8 and mixed precision fits a 16 GB cloud GPU; it is **not** practical on integrated graphics (inference of one case is fine; training is not).
- **Risks:** high variance and shortcut learning (scanner, site, cavity shape). Mitigate with augmentation (TorchIO), small embedding size, weight decay, patient-level CV, and ablations against radiomics.

### 2.3 Siamese 3D CNN — longitudinal comparison

- **Purpose:** represent *change* between two timepoints (`T-1` → `T0`), which is clinically how progression is read.
- **Design:** one encoder (shared weights) applied to both timepoints after registering `T-1` to `T0`; embeddings `f0`, `f1`; temporal vector `[f0, f0 − f1, |f0 − f1|]` plus scalars (days between scans, relative volume change of enhancing and FLAIR regions). Optionally feed the registered difference image as an additional channel.
- **Missing earlier scan:** a zero vector plus a binary `has_prior` flag; the model must still work when only `T0` exists (the app allows a single timepoint).
- **Data caveat:** only cohorts with ≥ 2 usable timepoints contribute (CFB-GBM, MU-Glioma-Post, some UCSD/RHUH); expect a small effective n.

### 2.4 MLP — multimodal processing

- Per-branch projection MLPs (Linear → LayerNorm → GELU → Dropout) to fixed sizes (suggested: MRI 128, temporal 128, radiomics 64, clinical 32).
- A fusion MLP head: `[concat → 256 → 64 → 1]` with dropout 0.3–0.5.

### 2.5 Survival models (optional)

- **Cox proportional hazards** (elastic-net penalised) on clinical + selected radiomics + volume features.
- **Random Survival Forest** for non-linear effects.
- **Purpose:** use all follow-up including censored patients rather than discarding those with < 6 months follow-up, and compare against the binary model by converting predicted risk at 6 months.
- **Metric:** concordance index (C-index), time-dependent AUC, Brier score at 6 months.
- Deep survival heads (discrete-time, DeepHit-style) are **future research**.

## 3. Multimodal fusion

| Strategy | Description | Role |
|---|---|---|
| **Concatenation** | Concatenate branch embeddings → MLP head | **Baseline**; try first |
| **Gated fusion** | Learn a gate per branch, `g_k = σ(W_k [z_1…z_K])`, fused = `Σ g_k ⊙ z_k` | Advanced experiment; lets the model down-weight unreliable branches |
| **Attention fusion** | Branch embeddings as tokens; small transformer/attention layer with a learnable query | Advanced experiment; more parameters — high overfitting risk at this sample size |
| **Late fusion** | Average/stack calibrated probabilities of separate models | Strong low-risk alternative; evaluate it |

Handling missing branches (essential — the app permits missing modalities, clinical fields and prior scans):
branch-level availability masks, **modality dropout** during training, and a documented fallback to the best model
that needs only available inputs.

## 4. Prediction head and calibration

- Single logit → sigmoid; loss = binary cross-entropy with `pos_weight` (or focal loss as an experiment).
- Probabilities from small, imbalanced data are usually poorly calibrated. Calibrate (Platt scaling or isotonic regression) **using validation-fold predictions only**, report Brier score and calibration curves, and ship the calibrator with the model.
- A **risk category** (e.g. higher/lower) is derived from a threshold chosen on validation data by a stated criterion (e.g. a sensitivity target) and stored in `manifest.json`. Without it the app displays "Not defined".

## 5. Training/serving contract with the application

`ml/checkpoints/<ACTIVE_MODEL>/` must contain:

| File | Content |
|---|---|
| `manifest.json` | `name`, `version`, `horizon_months` (6), `threshold` (number or null), `architecture`, `weights`, `feature_schema`, `trained_on`, `metrics_file` |
| weights (`model.pt` / `model.joblib` / …) | Trained parameters, including calibrator and scalers |
| `features.json` | Ordered feature names, selected radiomics features, preprocessing parameters (spacing, normalisation, crop size), clinical encodings and imputation values |
| `metrics.json` | Held-out evaluation in the schema documented in `API_DOCUMENTATION.md` §7 |

The backend loads these in `TrainedModelService._load()` and calls `predict()` with fused features. **The online
preprocessing and feature code must be the same code used for training** (import it from a shared package in `ml/`).

## 6. Evaluation strategy

- **Splits:** patient-level; grouped, stratified cross-validation for development; a final held-out test set touched once; external cohort(s) if compatible.
- **Primary metrics:** PR-AUC and ROC-AUC with **patient-level bootstrap 95% CIs**; Brier score and calibration curve.
- **Threshold metrics at the chosen operating point:** sensitivity, specificity, precision, recall, F1, accuracy, confusion matrix.
- **Survival:** C-index (and time-dependent AUC where appropriate).
- **Ablations (mandatory):** clinical-only → + radiomics → MRI-only CNN → longitudinal → full fusion. A more complex model is selected **only** if it improves on the simpler one beyond the confidence interval and calibrates acceptably.
- **Robustness:** leave-one-dataset-out when ≥ 2 cohorts are used; subgroup performance (age, MGMT/IDH, scanner/site, extent of resection); sensitivity to missing modalities.
- **Explainability checks:** SHAP for tabular features; Grad-CAM for CNN branches, inspected for plausibility (does attention fall on the resection margin/tumor, or on skull and artefacts?).
- **Reporting:** event counts per split, class balance, all exclusions, negative results.

## 7. Implementation status

| Component | Status |
|---|---|
| Inference interface, mock (demo), trained-model placeholder, manifest reader | **Implemented** (interface only) |
| Model Insights page that renders `metrics.json` | **Implemented** |
| XGBoost baselines, radiomics, 3D ResNet-18, Siamese network, MLP/fusion, calibration | **Planned** |
| Cox / Random Survival Forest | **Planned (optional)** |
| Gated/attention fusion, deep survival heads, external validation | **Future research** |
