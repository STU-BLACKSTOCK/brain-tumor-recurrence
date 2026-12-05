# Dataset Guide

> **Status: planning document. No dataset has been downloaded, inspected or processed.** Facts below were checked
> against primary publications and TCIA-related pages in December 2026. Items marked **⚠ verify** could not be
> confirmed from a primary source and must be checked on the TCIA collection page before you rely on them. TCIA
> pages, versions and download procedures change — always re-check the current collection page.

## 1. Candidate datasets at a glance

| | UCSD-PTGBM | CFB-GBM (v2.0) | RHUH-GBM | MU-Glioma-Post |
|---|---|---|---|---|
| Origin | UC San Diego (single site), USA | Centre François Baclesse, Caen, France | Río Hortega Univ. Hospital, Valladolid, Spain | Univ. of Missouri, USA |
| Tumor / setting | Post-treatment glioblastoma | Newly diagnosed GBM, Stupp protocol | GBM after gross/near-total resection | Post-operative diffuse glioma |
| Subjects / timepoints | 178 patients, 243 timepoints | 264 patients; t0, t1, t2 | 40 patients, 3 timepoints each (120 studies) | ≈203 patients, ≈594 timepoints ⚠ |
| Longitudinal design | Mostly single or few post-treatment scans per patient ⚠ | t0 ≈ 1 week before radio-chemotherapy; t1 ≈ 4 months and t2 ≈ 6 months after t0 | pre-op, early post-op (≤ 72 h), follow-up when progression was diagnosed | multiple post-treatment timepoints per patient |
| Structural MRI | T1, T1ce, T2, FLAIR (3 T) | T1-Gd, T1, T1-GE, T2, T2-FLAIR, T2* (1.5/3 T); availability varies by timepoint | T1, T1ce, T2, FLAIR (1.5 T) | T1n, T1c, T2w, FLAIR |
| Advanced MRI | multishell diffusion (RSI), ASL and DSC perfusion | ADC map | ADC map (from DWI, b = 0/1000) | — |
| Segmentation | Neuroradiologist-approved voxelwise tumor masks (+ cellular tumor masks) | GTV at all timepoints (t0 manual; most t1/t2 by nnU-Net, partly expert-validated); brain masks (HD-BET) | Tumor sub-regions (necrosis, peritumoral signal, enhancing), expert-corrected | 4-label post-treatment masks (nnU-Net output reviewed by experts) |
| Outcome data | IDH, MGMT; OS and PFS for a subset | OS; RANO 2.0 response labels from GTV volumes; no IDH/MGMT | IDH, OS, PFS, volumes, treatment details | 74 clinical features reported; an independent 2026 study analysed progression-free survival in 194 MU-Glioma-Post patients with complete survival data ⚠ |
| Other | — | planning CT, RT dose maps, PyRadiomics features | — | — |
| Format | ⚠ verify | NIfTI (`.nii.gz`) | DICOM (≈16 GB) + NIfTI (≈2.9 GB) | NIfTI |
| Data size (images) | ⚠ verify on TCIA page | ⚠ verify on TCIA page | ≈16 GB DICOM; ≈2.9 GB NIfTI + segmentations | ⚠ verify on TCIA page |
| License / access | CC BY 4.0 (per TCIA release notes) ⚠ | CC BY 4.0 | Article CC BY; **TCIA Restricted License Agreement required** for raw DICOM (face reconstruction risk) | ⚠ verify |

### Sources and links

| Dataset | Official TCIA / persistent link | Primary publication |
|---|---|---|
| **UCSD-PTGBM** | TCIA DOI `10.7937/fwv2-dt74` (from TCIA release notes ⚠ verify) → <https://doi.org/10.7937/fwv2-dt74>. Collection page expected at <https://www.cancerimagingarchive.net/collection/ucsd-ptgbm/> (URL pattern ⚠ verify) | Gagnon et al., *Scientific Data* 13:183 (2026), <https://doi.org/10.1038/s41597-025-06499-z> |
| **CFB-GBM** | <https://www.cancerimagingarchive.net/collection/cfb-gbm/> · DOI <https://doi.org/10.7937/v9pn-2f200> (from the v2.0 paper's data-availability statement) | Original CFB-GBM release on TCIA (Nov 2024); Leclercq et al., *CFB-GBM v2.0*, arXiv:2608.17884 (preprint, Aug 2026 — not confirmed as peer-reviewed). Scripts: <https://github.com/AurelienCD/CFB-GBM>; segmentation model on Hugging Face (`AlexLECLERCQ/SegCFB-GBM`) |
| **RHUH-GBM** | <https://doi.org/10.7937/4545-c905> · TCIA wiki page <https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=145755234> (both from the data paper) | Cepeda et al., *Data in Brief* 50:109617 (2023), <https://doi.org/10.1016/j.dib.2023.109617>. Preprocessing code: <https://github.com/smcch/RHUH-GBM-dataset-MRI-preprocessing> |
| **MU-Glioma-Post** | <https://www.cancerimagingarchive.net/collection/mu-glioma-post/> · TCIA DOI `10.7937/7K9K-3C83` (both from a secondary source ⚠ verify) | Mahmoud et al., *MU-Glioma Post: a comprehensive dataset of automated MR multi-sequence segmentation and clinical features*, *Scientific Data* 12:1847 (2025), <https://doi.org/10.1038/s41597-025-06011-7> (the article is CC BY-NC-ND 4.0; the **data** licence on TCIA ⚠ verify). TCIA citation title: *University of Missouri Post-operative Glioma Dataset (MU-Glioma-Post)* |

> **Do not confuse MU-Glioma-Post with the BraTS 2024 post-treatment glioma challenge dataset** (≈2,200 cases from
> seven institutions, distributed via Synapse). Some web summaries conflate them. MU-Glioma-Post is the University
> of Missouri cohort; cohort counts differ slightly between secondary sources (e.g. 594 vs 617 timepoints, depending on
> quality screening), so take the authoritative numbers from the TCIA page/paper.

### Known limitations (per dataset)

**UCSD-PTGBM**
- Single institution: limited protocol/population diversity (stated by the authors).
- Cases were enriched for pathology-proven progression and treatment effect; inclusion required a multishell diffusion (RSI) sequence — this selects a particular clinical pathway and is not a random sample of post-treatment GBM.
- Per-timepoint labels describe the **current** state (residual/recurrent tumor vs post-treatment change: 192 vs 51 timepoints). That is a *diagnostic* label, not future recurrence — see section 4.
- OS/PFS are available only for a subset (PFS for 94 patients with an RSI scan within 90 days after surgery); IDH is available for 168 timepoints; MGMT is partial.
- Advanced sequences (RSI, ASL, DSC) will not exist in typical clinical uploads; a model dependent on them will not transfer to routine T1/T1ce/T2/FLAIR.

**CFB-GBM**
- Inclusion criteria required patients to be **deceased**: the cohort contains no long-term survivors, which biases any recurrence/survival model and limits generalisation to living patients.
- No IDH or MGMT data; WHO 2016 (n = 185) and 2021 (n = 79) diagnoses coexist.
- Modality availability is uneven across patients and timepoints (e.g. T1-Gd at t0/t1/t2: 264/163/118; ADC: 129/132/91). Plan for missing-modality handling.
- Most t1/t2 GTVs were generated by a segmentation model (fine-tuned nnU-Net) with expert validation on a subset (44 cases); RANO labels derived from them inherit that noise.
- GTV is a single-label contrast-enhancing volume, not the multi-region BraTS convention. 1.5 T and 3 T Siemens scanners, single center.
- Images are already rigidly registered to the baseline T1-Gd and skull-stripped (no further intensity normalisation was applied).

**RHUH-GBM**
- Only 40 patients, all with gross/near-total resection, all treated with the Stupp protocol, single center, 1.5 T.
- Inclusion required a follow-up scan **at which progression was diagnosed** — by design every patient progressed. There are no "never progressed" negatives; a binary 6-month label can only come from *time to progression*.
- Raw DICOM requires signing the TCIA Restricted License Agreement.
- Already co-registered to the SRI24 atlas at 1 mm isotropic, skull-stripped (SynthStrip) and z-scored (structural sequences) — do not repeat these steps.
- Too small to train a deep model; best used as an external/sanity cohort or for survival-style analyses.

**MU-Glioma-Post**
- Segmentations were produced automatically (nnU-Net) and then reviewed/corrected by experts — they are not purely manual.
- Post-treatment appearance is heterogeneous (resection cavities, treatment effect, true recurrence); scanner mix is dominated by one vendor ⚠ verify.
- Clinical/outcome availability per patient must be verified in the clinical file before use as labels.

## 2. Accessing the data

General TCIA workflow (confirm the current procedure on the collection page):

1. Open the collection page. Read **Citations & Data Usage Policy** and the license. Some collections need a signed agreement (RHUH-GBM raw DICOM).
2. Under *Data Access*, download the **clinical/metadata file(s)** (CSV/XLSX) *first* — they are small.
3. Download imaging by building a manifest (a `.tcia` file) from the collection page and opening it with TCIA's NBIA Data Retriever (or via the TCIA API/CLI). Choose the NIfTI download when the collection offers one.
4. Keep a record of the **collection version/DOI and download date** in `ml/data/raw/<dataset>/PROVENANCE.md`. Cite each dataset as its page requests.

Respect the usage policies: do not attempt to re-identify subjects, and do not redistribute restricted data.

### Download clinical metadata first, then decide

```text
1. Metadata only (MB)        → inspect patients, timepoints, outcomes
2. Pilot images (a few pts)  → test loaders, QC, preprocessing
3. Selected cohort images    → only patients/modalities that pass selection
```

## 3. Inspecting patient IDs, timepoints and outcomes

Do this on the metadata alone. Skeleton (adapt column names after reading each file's data dictionary):

```python
import pandas as pd
clin = pd.read_csv("ml/data/raw/rhuh_gbm/clinical.csv")      # or read_excel
print(clin.shape); print(clin.columns.tolist())
print(clin.isna().mean().sort_values(ascending=False).head(20))   # missingness per column
# One row per patient? Confirm IDs are unique and consistent with image folder names.
assert clin["PatientID"].is_unique
```

For image folders, build an index **without opening images** (cheap) and compare it with the clinical table:

```python
from pathlib import Path
rows = []
for f in Path("ml/data/raw/cfb_gbm").rglob("*.nii.gz"):
    patient, timepoint, modality = f.stem.replace(".nii", "").split("_", 2)   # CFB-GBM: patient_temporality_modality.nii.gz
    rows.append(dict(patient=patient, timepoint=timepoint, modality=modality, path=str(f)))
index = pd.DataFrame(rows)
print(index.pivot_table(index="patient", columns=["timepoint", "modality"], values="path", aggfunc="count").notna().mean())
```

Naming conventions: CFB-GBM documents `CFB-GBM/<patient>/<temporality>/<patient>_<temporality>_<modality>.nii.gz`.
MU-Glioma-Post is reported (secondary source ⚠ verify) as `PatientID_XXXX/Timepoint_X/brain_t1n*.nii.gz`,
`brain_t1c*`, `brain_t2w*`, `brain_t2f*` and `tumorMask.nii`. Verify actual layouts after download.

Questions to answer before any modelling (write the answers in `ml/data/processed/DATASET_NOTES.md`):

- How many patients have ≥ 2 timepoints? Which modalities exist at each timepoint?
- What do timepoint IDs mean in time (days since surgery? since radiotherapy?) and are **real dates** available? (TCIA often shifts dates; intervals must be preserved even if absolute dates are not.)
- What outcome fields exist (progression date, recurrence date, PFS days, OS days, censoring flags, RANO/response)? Which clinician-defined criteria were used (RANO, modified RANO, pathology)?
- Which patients were already progressing/recurrent at each candidate prediction timepoint?

## 4. Labels: distinguishing visible tumor from future recurrence

This is the most important scientific decision in the project.

**Definitions**

- **Prediction timepoint `T0`**: the scan at which the model is asked to predict. Everything the model sees must be available at or before `T0` (images, masks, clinical data, treatment given so far).
- **Event**: first documented recurrence/progression (use the dataset's own criterion; record which).
- **Target (6-month)**: `y = 1` if the event occurs in `(T0, T0 + 6 months]`; `y = 0` if the patient is documented progression-free for at least `T0 + 6 months`.
- **Population**: patients who are progression-free **at `T0`**. A patient already progressing at `T0` is a different (diagnostic) problem and must be excluded or handled separately.

**Traps to avoid**

| Trap | Why it breaks the task | Fix |
|---|---|---|
| Using "tumor present on MRI at this timepoint" as the label | Answers *what is visible now*, not *what happens next* (e.g. UCSD-PTGBM per-timepoint labels) | Use dated progression/PFS information relative to `T0` |
| Residual tumor counted as recurrence | Post-operative residual enhancement ≠ recurrence | Define baseline state at `T0` explicitly (e.g. gross-total vs residual) and keep it as a feature |
| Features from scans after `T0` | Future leakage (e.g. using the follow-up scan that diagnosed progression) | Build features only from scans with date ≤ `T0` |
| Label noise from pseudo-progression | Treatment effect mimics progression, especially in the first months after chemoradiation | Use adjudicated criteria (RANO/pathology) and document it; consider excluding early ambiguous scans |
| Censoring ignored | Patients lost to follow-up before 6 months with no event are *unknown*, not negative | Exclude them from the binary task or use survival models (Stage 5) |
| Multiple timepoints per patient treated as independent | Inflates sample size and leaks identity across splits | Split by **patient**; state whether you use one `T0` per patient or several |
| Whole-cohort preprocessing statistics | Leaks test information | Fit scalers/selectors on training folds only |

**Per-dataset feasibility** (design intent — confirm with the clinical files):

| Dataset | Natural `T0` | Label source | Suitability for a binary 6-month model |
|---|---|---|---|
| CFB-GBM | t0 or t1 | RANO-derived response between timepoint pairs; OS; scan dates relative to each other | Best fit for longitudinal modelling and 6-month horizon (t2 ≈ 6 months after t0). Caveat: all patients deceased; derived-GTV label noise. Using t1 features to predict t1→t2 change is legitimate because the label is about change *after* t1. |
| UCSD-PTGBM | an early post-treatment scan with PFS data | PFS dates (subset of 94 pts) | Usable only on the PFS subset; per-timepoint residual/recurrent flags are not future labels. |
| RHUH-GBM | early post-op scan (≤ 72 h, no residual enhancement by design) | PFS days (median 198 d), measured **from diagnosis** — convert to time since `T0` | Every patient progressed → compute the binary label from time-to-progression vs 6 months; tiny n. Better as external check or survival analysis. |
| MU-Glioma-Post | a post-treatment timepoint with later follow-up | PFS/recurrence fields if present ⚠ verify | Potentially the largest longitudinal cohort; first confirm outcome fields and dates. |

Expect the number of positive events to be small. Report event counts per split and prefer metrics robust to imbalance (PR-AUC, calibration, confidence intervals).

## 5. Metadata requirements

For a patient to enter the modelling table you need, at minimum:

| Needed | Used for |
|---|---|
| Stable patient ID (+ mapping to image folders) | grouping, splits |
| Scan identifier and **time ordering** (ideally days between scans) | longitudinal features, `T0` choice |
| Modalities per timepoint (T1, T1ce, T2, FLAIR minimum) | inputs, missing-modality policy |
| Progression/recurrence date or time-to-event + censoring | label |
| Progression criterion used | label provenance |
| Treatment so far (surgery extent, RT dose, chemo) | clinical features (must be known at `T0`) |
| Molecular markers (IDH, MGMT) if present | clinical features (nullable) |
| Segmentation mask availability + label convention | tumor measurements, radiomics |

Fields that are unavailable in a dataset (e.g. IDH/MGMT in CFB-GBM) must stay `null` and be handled by the model
(indicator + imputation fitted on training data), consistent with the optional clinical form in the app.

## 6. Patient selection strategy

1. **Start from metadata**, build the patient × timepoint × modality table (`ml/data/processed/patients.csv`).
2. **Eligibility at `T0`**: progression-free at `T0`; ≥ the minimum modality set (suggest T1ce + FLAIR minimum, T1/T2 preferred); a segmentation mask or a way to obtain one.
3. **Label availability**: either an event within 6 months, or documented follow-up ≥ 6 months without an event.
4. **Quality**: exclude failed QC (motion, truncation, failed registration) *after* running QC (Stage 2), logging every exclusion with a reason.
5. **One consistent definition across datasets**; if harmonising several cohorts, keep a `dataset` column and plan site/domain-shift analysis.
6. **Write a flow diagram** (patients screened → excluded with reasons → analysed) — you will need it in the report.

## 7. Avoiding unnecessary downloads

- Read the clinical/metadata files before any imaging.
- Select patients from the table; download only those patients and only the modalities you need.
- Prefer provided NIfTI over raw DICOM (RHUH-GBM: ≈ 2.9 GB vs ≈ 16 GB); prefer already-preprocessed data when it fits your pipeline.
- Skip planning CT/RT-dose objects unless you intend to use them.
- Pilot first: 3–5 patients end-to-end (load → QC → mask check → features) before scaling.
- Download straight to cloud storage (a Colab VM or cloud bucket) rather than your laptop; keep derived artefacts small (feature tables, not copies of images).
- Never commit data (`ml/data/` and `*.nii*`, `*.dcm` are git-ignored).

## 8. Organising data in cloud storage

```text
<bucket-or-drive>/neurorecur/
├── raw/                          # read-only after download
│   ├── ucsd_ptgbm/   {PROVENANCE.md, clinical/, images/}
│   ├── cfb_gbm/      {...}
│   ├── rhuh_gbm/     {...}
│   └── mu_glioma_post/ {...}
├── interim/                      # re-creatable intermediates
│   └── <dataset>/<patient>/<timepoint>/ {t1.nii.gz, t1ce.nii.gz, t2.nii.gz, flair.nii.gz, mask.nii.gz}
├── processed/
│   ├── patients.csv              # patient × timepoint table (one row per candidate sample)
│   ├── labels.csv                # sample_id, patient_id, T0, event_time_days, event, y_6m, label_source
│   ├── splits.json               # patient-level folds, fixed seed, never regenerated casually
│   ├── features/                 # radiomics.parquet, clinical.parquet, deep_features.parquet
│   ├── qc/                       # qc_report.csv, montage PNGs
│   └── dataset_manifest.json     # presence of this file marks "dataset ready" in the app Overview
└── experiments/<run_id>/         # configs, logs, metrics.json, checkpoints
```

Locally, mirror the same names under `ml/data/` (git-ignored). Use a **single naming scheme**
(`<dataset>/<patient>/<timepoint>/<modality>.nii.gz`) via a conversion step, so downstream code never branches on
dataset-specific file names.

`dataset_manifest.json` (minimal suggestion; the app only checks that the file exists):

```json
{ "created": "YYYY-MM-DD", "datasets": [{"name": "…", "version_or_doi": "…", "patients": 0}],
  "label_definition": "…", "horizon_months": 6, "splits_file": "splits.json", "code_commit": "…" }
```

## 9. Readiness checklist

- [ ] License/agreements accepted and recorded for each dataset
- [ ] Clinical files downloaded; data dictionary read; outcome definitions written down
- [ ] Patient × timepoint × modality index built and reconciled with clinical IDs
- [ ] `T0` and label definition fixed in writing; leakage review done
- [ ] Event counts per dataset and per split reported
- [ ] Pilot of 3–5 patients processed end-to-end
- [ ] Folder layout and `dataset_manifest.json` created
