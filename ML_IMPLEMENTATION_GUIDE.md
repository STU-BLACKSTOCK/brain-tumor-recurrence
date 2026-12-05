# ML Implementation Guide

Technical guide for building, validating and integrating the real machine-learning pipeline behind NeuroRecur,
intended to be followed in Antigravity (code) and Google Colab / a cloud GPU (training).

> **Research prototype. No part of this pipeline has been run on real data.** No dataset has been downloaded, no
> model trained, and no performance figure exists. This guide describes how to produce them correctly.

## 0. How to use this guide

### 0.1 Status legend (used in every stage)

| Tag | Meaning |
|---|---|
| **[Implemented]** | Exists in this repository and is covered by tests/browser checks |
| **[Planned]** | Specified here and expected as part of this project; not started |
| **[Future research]** | Optional extension, not committed |

### 0.2 Reliability of the code in this guide

- Blocks tagged **✔ tested** were executed during documentation on *synthetic* data (including a leakage sanity check: the grouped-CV pipeline scores ≈ chance on pure-noise features and detects a planted signal). Their source is the exact code that ran.
- Blocks tagged **⚠ sketch (untested)** use heavy libraries (PyTorch, MONAI, ANTsPy, SimpleITK, PyRadiomics, nnU-Net, XGBoost, SHAP, scikit-survival) that were not installed here. Treat them as starting points and **check them against your installed versions** — APIs and CLI flags change between releases.
- Commands and library behaviour were written from knowledge of those tools; confirm with `--help`/documentation before long runs.

### 0.3 Rules that apply to every stage

1. **Split by patient, always.** Several timepoints from one patient never appear in both train and test.
2. **`T0` discipline.** Features may use only information dated at or before the prediction timepoint `T0` (`DATASET_GUIDE.md` §4).
3. **Fit on training data only**: scalers, imputers, feature selectors, calibrators, thresholds.
4. **Touch the final test set once**, after all decisions are frozen.
5. **Fix seeds and write down configs** (`ml/configs/*.yaml`); save fold predictions, not just metrics.
6. **Serving parity.** Code used at training must be the code used by the backend (Stage 10).
7. **Never report a number you cannot regenerate**, and never put invented numbers in `metrics.json`.

### 0.4 Where things go (`ml/` folders ↔ stages)

| Folder | Stage(s) | Content |
|---|---|---|
| `ml/data/` | 1 | raw/interim/processed data, manifests, splits (git-ignored) |
| `ml/preprocessing/` | 2 | loading, QC, skull stripping, registration, resampling, normalisation |
| `ml/segmentation/` | 3 | mask validation, tumor measurements, optional nnU-Net |
| `ml/feature_extraction/` | 4 | radiomics, deep features, temporal and clinical features |
| `ml/models/` | 5 | XGBoost, CNN, Siamese, MLP, survival definitions |
| `ml/fusion/` | 6 | fusion modules, missing-branch handling |
| `ml/training/` | 7 | CV, tuning, training loops |
| `ml/evaluation/` | 7, 9, 13 | metrics, bootstrap, calibration, comparison, `metrics.json` writer |
| `ml/explainability/` | 8 | SHAP, Grad-CAM |
| `ml/checkpoints/` | 10 | one folder per released model (git-ignored) |
| `ml/configs/` | all | YAML configs |

Make `ml/` importable (e.g. add `ml/pyproject.toml` and `pip install -e ml/`) so the same modules are used by
training scripts, notebooks and the backend.

### 0.5 Environment

Keep the application environment light; use a **separate** environment for ML.

```bash
# Colab / cloud GPU (one cell per block; pin versions in ml/requirements-ml-lock.txt once it works)
pip install torch torchvision monai nibabel SimpleITK torchio
pip install antspyx pyradiomics scikit-learn xgboost shap scikit-survival pandas pyarrow pyyaml
pip install hd-bet nnunetv2          # only if you actually need them (Stage 2 / Stage 3)
```

Notes: install PyTorch with the CUDA build matching the runtime (see pytorch.org); `pyradiomics` and `antspyx` may
need specific Python versions or build tools — if installation fails, pin an older Python or use the project's
documented wheels. Mount cloud storage (Drive/bucket) for `ml/data` and write outputs there, as Colab disks are ephemeral.
The laptop (16 GB RAM, integrated graphics) is suitable for metadata work, QC, tabular models and single-case inference —
not for 3D CNN training.

---

## Stage 1 — Dataset acquisition and selection

**Status: [Planned].** Full details, links, verified facts and caveats are in **`DATASET_GUIDE.md`**; read it first.

### 1.1 What to do, in order

1. Choose the cohort(s) and record licences (`DATASET_GUIDE.md` §1–2). Candidates: UCSD-PTGBM, CFB-GBM, RHUH-GBM, MU-Glioma-Post (TCIA).
2. Download **clinical/metadata files only**; read the data dictionaries.
3. Build the patient × timepoint × modality index from metadata and folder names, without opening images.
4. Decide `T0` and the label definition **in writing** before looking at any model result.
5. Select patients with the rules in `DATASET_GUIDE.md` §6; log every exclusion.
6. Pilot 3–5 patients end-to-end; only then download the selected cohort (NIfTI, needed modalities only).
7. Lay out cloud storage as in `DATASET_GUIDE.md` §8 and write `processed/dataset_manifest.json`
   (the app's Overview page reports "dataset ready" when this file exists).

### 1.2 Distinguishing visible tumor from future recurrence

Tumor already visible at `T0` (residual disease, treatment effect, early recurrence) is **not** the label. The label
is a *future* event relative to `T0`. Encode this rule once and reuse it everywhere (**✔ tested**):

```python
from __future__ import annotations

import pandas as pd

HORIZON_DAYS = 183  # 6 months (6 x 30.44 d); keep one definition for the whole project


def make_label(t0: pd.Timestamp, event_date: pd.Timestamp | None, last_followup: pd.Timestamp,
               horizon_days: int = HORIZON_DAYS) -> tuple[int | None, str]:
    """Return (label, reason). label is None when the sample must be EXCLUDED from the binary task.

    event_date    : first documented recurrence/progression (NaT/None if none documented)
    last_followup : last date the patient is known to be alive and progression-free-or-not
    """
    if pd.notna(event_date) and event_date <= t0:
        return None, "already_progressed_at_T0"          # diagnostic problem, not prediction
    end = t0 + pd.Timedelta(days=horizon_days)
    if pd.notna(event_date) and event_date <= end:
        return 1, "event_within_horizon"
    if pd.notna(event_date) or last_followup >= end:
        return 0, "event_free_through_horizon"           # event later than horizon, or follow-up covers it
    return None, "censored_before_horizon"               # unknown outcome: exclude (or use survival models)
```

Per-dataset sources of `event_date`/`last_followup` are discussed in `DATASET_GUIDE.md` §4 (note: some datasets
provide durations from diagnosis, so convert to time since `T0`; TCIA date shifting preserves intervals, not absolute dates).

### 1.3 Deliverables of Stage 1

`patients.csv`, `labels.csv` (with `label_source`), `splits.json` (patient-level, fixed seed), an exclusion log, event
counts per dataset/split, `DATASET_NOTES.md`. **Exit criterion:** event counts known and leakage review signed off.

---

## Stage 2 — MRI preprocessing

**Status: [Planned].** Backend stage 2 (`pipeline/real.py::stage_mri_preprocessing`) is the integration point.

### 2.0 Do not repeat what the dataset already did

Repeating registration/skull stripping/normalisation can *degrade* data and silently change intensity statistics.
For each dataset, read the paper and **verify on a few volumes** before deciding which steps to run.

| Dataset | Already done by the providers (per their publication) | Still your job |
|---|---|---|
| CFB-GBM | DICOM→NIfTI; all modalities rigidly registered to baseline T1-Gd (SimpleITK); brain extraction (ANTsPyNet); HD-BET brain masks provided; **no intensity normalisation** | intensity normalisation; resampling policy; QC; registration of later timepoints if not already aligned (verify) |
| RHUH-GBM | DICOM→NIfTI (dcm2niix); T1ce registered to the SRI24 atlas (FLIRT), other sequences to T1ce, **1 mm isotropic**; skull stripping (SynthStrip); **z-score normalisation of T1ce/T2/T1/FLAIR** (not ADC) | QC only; do **not** re-normalise or re-register |
| MU-Glioma-Post | ⚠ verify against the paper/TCIA page (secondary sources describe dcm2niix conversion and automated skull stripping) | everything not confirmed |
| UCSD-PTGBM | ⚠ verify against the paper (multi-sequence 3 T data with segmentation; confirm registration/skull-stripping/resolution) | everything not confirmed |

Mixing cohorts requires a **common target space**: same orientation, spacing and normalisation policy, applied
consistently — so even "already processed" volumes may need a harmonisation step. Write down the policy.

### 2.1 Loading and checking volumes — **✔ tested**

```python
import nibabel as nib
import numpy as np


def check_volume(path: str) -> dict:
    """Cheap per-volume checks to run on EVERY file before any processing."""
    img = nib.load(path)
    data = np.asanyarray(img.dataobj)                     # lazy; only decoded here
    zooms = img.header.get_zooms()[:3]
    finite = np.isfinite(data)
    return {
        "shape": tuple(int(s) for s in img.shape),
        "spacing_mm": tuple(round(float(z), 3) for z in zooms),
        "orientation": "".join(nib.aff2axcodes(img.affine)),   # e.g. RAS, LPS, LAS
        "dtype": str(data.dtype),
        "n_nan_or_inf": int((~finite).sum()),
        "intensity_min": float(np.nanmin(data)),
        "intensity_max": float(np.nanmax(data)),
        "nonzero_fraction": float((data != 0).mean()),
        "is_constant": bool(np.nanmax(data) == np.nanmin(data)),
        "qform_or_sform_set": bool(img.header["qform_code"] > 0 or img.header["sform_code"] > 0),
    }
```

Run on every file; flag non-RAS/LPS surprises, non-1 mm spacing, NaNs, constant volumes, missing affine codes.
NiBabel loads NIfTI; use `dcm2niix` (CLI) to convert DICOM series to NIfTI — conversion is not implemented in the app yet.

### 2.2 Skull stripping (only if the data are not already stripped)

- **HD-BET** (CLI, ⚠ flags vary by version — run `hd-bet --help`): typically `hd-bet -i in.nii.gz -o out.nii.gz` plus a device option. Run it on one structural sequence (usually T1ce or T1), keep the brain **mask**, and apply that mask to all co-registered sequences so every sequence shares one mask.
- **SynthStrip** (FreeSurfer) is an alternative used by RHUH-GBM.
- Post-surgical anatomy (cavities, air, hardware artefacts) can cause failures: inspect the mask montage in QC; never trust it blindly.
- If a masked image is a dataset's provided product, do not strip again.

### 2.3 Registration

Goals: (a) align sequences within a timepoint, (b) align earlier timepoints to `T0`'s space for longitudinal features,
(c) optionally map everything to a common atlas.

- **Intra-patient** alignment should be **rigid** (or affine). Use a mutual-information metric for multi-contrast pairs. **Avoid deformable registration across resection**: it can "heal" or distort the very changes you want to measure.
- ⚠ sketch (ANTsPy):

```python
import ants

def register_rigid(fixed_path: str, moving_path: str, out_path: str, is_mask: bool = False) -> dict:
    fixed, moving = ants.image_read(fixed_path), ants.image_read(moving_path)
    tx = ants.registration(fixed=fixed, moving=moving, type_of_transform="Rigid")
    warped = ants.apply_transforms(fixed=fixed, moving=moving, transformlist=tx["fwdtransforms"],
                                   interpolator="nearestNeighbor" if is_mask else "linear")
    ants.image_write(warped, out_path)
    return {"transforms": tx["fwdtransforms"]}      # keep them: apply the SAME transform to the masks of that scan
```

- Register to the *reference sequence* (e.g. `T1ce` at `T0`); apply the stored transform to masks with **nearest-neighbour** interpolation.
- Check every registration quantitatively (Stage 2.6) and visually.

### 2.4 Resampling

Choose one target spacing (1 mm isotropic is common) and orientation (RAS) for the whole project. Linear (or B-spline)
interpolation for images, **nearest neighbour for masks**. ⚠ sketch (SimpleITK):

```python
import SimpleITK as sitk

def resample(img: sitk.Image, spacing=(1.0, 1.0, 1.0), is_mask: bool = False) -> sitk.Image:
    size = [int(round(osz * ospc / nspc)) for osz, ospc, nspc in zip(img.GetSize(), img.GetSpacing(), spacing)]
    return sitk.Resample(img, size, sitk.Transform(), sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear,
                         img.GetOrigin(), spacing, img.GetDirection(), 0, img.GetPixelID())
```

Resampling thick-slice 2D acquisitions (e.g. 4–5 mm) to 1 mm isotropic does not add resolution; radiomics from such
data are sensitive to this — keep the policy identical for all patients.

### 2.5 Intensity normalisation — **✔ tested**

```python
import numpy as np


def zscore_in_mask(volume: np.ndarray, brain_mask: np.ndarray, clip_percentiles=(0.5, 99.5)) -> np.ndarray:
    """Per-volume z-score using brain voxels only; background stays 0. No cross-patient statistics are used.
    Do NOT apply to quantitative maps such as ADC (their values already have physical meaning)."""
    out = np.zeros_like(volume, dtype=np.float32)
    inside = brain_mask.astype(bool)
    vals = volume[inside].astype(np.float32)
    lo, hi = np.percentile(vals, clip_percentiles)
    vals = np.clip(vals, lo, hi)
    std = vals.std()
    if std < 1e-6:
        raise ValueError("Constant image inside the brain mask - failed acquisition or mask")
    out[inside] = (vals - vals.mean()) / std
    return out
```

Per-volume z-score inside the brain mask with percentile clipping is a reasonable default for structural sequences.
Do not normalise ADC/quantitative maps. Never compute normalisation statistics across patients unless they are fitted on training data only.

### 2.6 Quality control

Automated (write one row per volume to `processed/qc/qc_report.csv`):

| Check | Flag when |
|---|---|
| shape/spacing/orientation | differs from policy after resampling |
| NaN/Inf, constant image | any / true |
| brain-mask volume | outside a plausible range (e.g. empty or implausibly small/large) |
| mask inside brain | > a few % of tumor voxels fall outside the brain mask |
| registration quality | low similarity (e.g. normalised mutual information or correlation between T1ce and FLAIR inside the mask) vs. cohort distribution |
| intensity | extreme percentiles outside the cohort range |

Visual: save a 3-plane montage (with mask contours) per timepoint; review **all flagged cases plus a random sample**
of the rest. Log every exclusion with a reason. QC is part of the dataset definition — report counts in the paper.

### 2.7 Missing-modality handling

Decide *before* modelling, and apply the same rule in the app (the backend stage-1 check already reports missing core sequences as warnings):

| Strategy | Use when | Notes |
|---|---|---|
| **Complete-case cohort** | enough patients have T1, T1ce, T2, FLAIR | cleanest; reduces n |
| **Minimum set** (e.g. T1ce + FLAIR) | those two are almost always present | model never needs more |
| **Availability mask + modality dropout** | CNN branches, uneven availability (e.g. CFB-GBM) | zero-fill the channel **and** pass a binary availability flag; train with random modality dropout |
| **NaN + indicator** | tabular radiomics | tree models handle NaN; add `*_missing` flags |
| **Image synthesis** | — | **[Future research]**; never impute images silently |

### 2.8 Serving parity

Wrap Stage 2 in one function, `preprocess_case(paths, cfg) -> artefacts`, configured by `ml/configs/preprocess.yaml`
(target spacing, orientation, normalisation, crop size, which steps to skip per source). Both the training scripts
and `pipeline/real.py` call it. Store the config in the model's `features.json`.

---

## Stage 3 — Tumor segmentation

**Status: [Planned].** Integration point: `stage_tumor_segmentation`.

### 3.1 Use existing expert masks first

All four candidate datasets ship segmentations (see `DATASET_GUIDE.md`). Do not train a segmenter unless you must.

> **Design decision you must make early.** Uploaded patients in the app have **no expert mask**. Either (a) require a
> mask upload alongside the MRI (simplest; needs mask upload support — roadmap I5), or (b) include a segmentation model
> in the serving path (nnU-Net, §3.5), or (c) use a model that needs no mask (whole-brain CNN, no radiomics). Radiomics
> and volume features depend on masks, so (a) or (b) is required for those branches.

### 3.2 Label conventions differ — read each dataset's protocol

| Dataset | Labels (per publication; ⚠ confirm numeric values in the files) |
|---|---|
| CFB-GBM | single **GTV** (contrast-enhancing tumor volume) label; t0 manual, most t1/t2 model-generated |
| RHUH-GBM | 1 = necrosis, 2 = peritumoral signal alteration (edema + non-enhancing tumor), 3 = enhancing tumor |
| MU-Glioma-Post | four post-treatment regions, reported as labels 1–4 (⚠ verify mapping; the BraTS-2024 post-treatment convention is 1 = non-enhancing tumor core, 2 = surrounding non-enhancing FLAIR hyperintensity, 3 = enhancing tissue, 4 = resection cavity) |
| UCSD-PTGBM | neuroradiologist-approved voxelwise tumor segmentations incl. cellular-tumor masks (⚠ read the data descriptor for label values) |

Map each dataset's raw values into **one internal convention** (e.g. `ET`, `NCR_NET`, `EDEMA_SNFH`, `CAVITY`, with
`GTV = ET (+NCR)` where defined) in a single `label_map` config; features must be computed per *named* region, never per raw integer.

### 3.3 Validate mask ↔ image alignment

Programmatic checks (every case) plus visual checks (flagged + random sample):

- Same shape and affine as the reference image (`np.allclose(mask_affine, image_affine, atol=1e-3)`); otherwise resample the **mask** (nearest neighbour) into image space.
- Mask is non-empty where expected (an empty enhancing mask is legitimate after gross-total resection — record it as such, don't drop silently).
- Label set ⊆ expected labels; values are integers (no interpolation artefacts like 0.5).
- Most mask voxels lie inside the brain mask.
- Overlay montage looks right (a flipped or shifted mask is the classic silent error).

### 3.4 Tumor volumes and longitudinal change — **✔ tested**

```python
import numpy as np
from scipy import ndimage as ndi


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    pred, ref = pred.astype(bool), ref.astype(bool)
    denom = pred.sum() + ref.sum()
    return 1.0 if denom == 0 else float(2.0 * (pred & ref).sum() / denom)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask)


def hd95(pred: np.ndarray, ref: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    """95th percentile symmetric Hausdorff distance in mm (inf if exactly one mask is empty)."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    if not pred.any() and not ref.any():
        return 0.0
    if not pred.any() or not ref.any():
        return float("inf")
    sp, sr = _surface(pred), _surface(ref)
    d_to_ref = ndi.distance_transform_edt(~sr, sampling=spacing)   # distance of every voxel to ref surface
    d_to_pred = ndi.distance_transform_edt(~sp, sampling=spacing)
    return float(np.percentile(np.concatenate([d_to_ref[sp], d_to_pred[sr]]), 95))


def region_volumes_ml(mask: np.ndarray, spacing, labels: dict[str, int]) -> dict[str, float]:
    """Volume per label in millilitres. `labels` maps a name to its integer value (dataset-specific!)."""
    voxel_ml = float(np.prod(spacing)) / 1000.0
    return {name: float((mask == v).sum()) * voxel_ml for name, v in labels.items()}
```

Longitudinal tumor-volume features between an earlier scan and `T0` (**✔ tested**):

```python
import numpy as np


def temporal_features(prev: dict[str, float], curr: dict[str, float], days_between: float, eps_ml: float = 0.05) -> dict:
    """prev/curr: region volumes in ml at the earlier scan and at T0 (only scans dated <= T0 may be used).
    Missing prior scan -> pass prev=None to get NaNs plus has_prior=0 (the model/imputer must handle it)."""
    names = list(curr)
    if prev is None:
        return {"tmp_has_prior": 0, "tmp_days_between": np.nan,
                **{f"tmp_{n}_abs_change_ml": np.nan for n in names},
                **{f"tmp_{n}_log_ratio": np.nan for n in names},
                **{f"tmp_{n}_rate_ml_per_30d": np.nan for n in names}}
    out = {"tmp_has_prior": 1, "tmp_days_between": float(days_between)}
    for n in names:
        a, b = prev[n], curr[n]
        out[f"tmp_{n}_abs_change_ml"] = b - a
        out[f"tmp_{n}_log_ratio"] = float(np.log((b + eps_ml) / (a + eps_ml)))   # eps avoids log(0) for tiny/absent regions
        out[f"tmp_{n}_rate_ml_per_30d"] = (b - a) / days_between * 30.0 if days_between > 0 else np.nan
    return out
```

Pre-defined response thresholds (for example the RANO 2.0-style rules CFB-GBM applied: ≥ 40 % increase = progression, ≥ 65 % decrease = partial response) are **labels or analysis conventions of a dataset — do not invent your own and do not use a label-defining rule as a feature for the same event**.

### 3.5 Segmentation model evaluation (Dice, HD95)

`dice` and `hd95` above implement the Dice similarity coefficient and the 95th-percentile symmetric Hausdorff
distance (mm, using voxel spacing). Compute them **per region**, per case, on held-out *patients*, and report mean ± SD
and the empty-mask conventions you used. Dice is overlap-based and punishes boundary shifts on small lesions; HD95
reflects worst-case boundary error — report both.

### 3.6 nnU-Net v2 — only if a segmentation model must be trained or served

⚠ sketch (verify against the nnU-Net v2 documentation for your version; GPU required):

```bash
export nnUNet_raw=/content/nnUNet_raw nnUNet_preprocessed=/content/nnUNet_preprocessed nnUNet_results=/content/nnUNet_results
# 1) arrange data: nnUNet_raw/Dataset501_PostTx/{imagesTr,labelsTr,imagesTs}, files case_0000.nii.gz (channel 0=T1, 1=T1ce, ...), dataset.json
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
nnUNetv2_train 501 3d_fullres 0              # fold 0; train all 5 folds for an ensemble
nnUNetv2_predict -i IN_DIR -o OUT_DIR -d 501 -c 3d_fullres -f 0
```

Split by **patient**, keep the same folds as the recurrence model's outer split where possible (otherwise the
segmenter has seen the recurrence model's test patients — a leak if its masks feed the classifier), and evaluate with
Dice/HD95. A BraTS-pretrained model fine-tuned on one center is the approach CFB-GBM used for its generated GTVs.
Segmentation errors propagate into every mask-based feature; include them in your error analysis.

---

## Stage 4 — Feature extraction

**Status: [Planned].** Integration point: `stage_feature_extraction`. Output: one **patient-level feature table** (one row per `(patient, T0)` sample).

### 4.1 Radiomics (PyRadiomics)

Extract per **modality × region** (e.g. `T1ce/ET`, `FLAIR/EDEMA`), after the Stage 2 policy has been applied. Start
with the *original* image type only (shape, first-order, GLCM, GLRLM, GLSZM, NGTDM, GLDM); add filtered types only if
you can justify the feature count for your sample size. ⚠ sketch:

```yaml
# ml/configs/radiomics.yaml  (pick ONE binWidth policy and keep it fixed; values below are placeholders to tune)
imageType:
  Original: {}
featureClass:
  shape: []
  firstorder: []
  glcm: []
  glrlm: []
  glszm: []
  ngtdm: []
  gldm: []
setting:
  binWidth: 25
  resampledPixelSpacing: null      # you already resampled in Stage 2
  interpolator: sitkBSpline
  correctMask: true
  force2D: false
  label: 1
```

```python
from radiomics import featureextractor

extractor = featureextractor.RadiomicsFeatureExtractor("ml/configs/radiomics.yaml")

def radiomics_for(image_path: str, mask_path: str, label: int, prefix: str) -> dict:
    result = extractor.execute(image_path, mask_path, label=label)
    return {f"rad_{prefix}_{k}": float(v) for k, v in result.items() if not k.startswith("diagnostics_")}
```

Practical rules: skip regions below a minimum voxel count (record NaN + a `*_missing` flag, don't extract unstable
features from a handful of voxels); keep `diagnostics_*` output in a separate QC table; remember the CFB-GBM
provider also ships pre-computed PyRadiomics features (extracted with its own normalisation and bin width) —
**do not mix those with your own extraction** without checking the settings match. Radiomics is sensitive to
resampling, discretisation and normalisation, so any change in Stage 2 requires re-extraction.

### 4.2 Deep MRI features (3D CNN)

See `MODEL_ARCHITECTURE.md` §2.2. Two modes: (a) fine-tune end-to-end inside the model; (b) extract **frozen**
embeddings (e.g. the 512-d pooled vector of a 3D ResNet-18 on a tumor-centred crop) and store them as `deep_*` columns.
For mode (b) use a pre-trained or self-supervised backbone and **extract embeddings out-of-fold** if the backbone was
trained on your labels — otherwise the embeddings leak label information into downstream CV. ⚠ sketch (MONAI; check
the `resnet18` signature in your version):

```python
import torch
from monai.networks.nets import resnet18

backbone = resnet18(spatial_dims=3, n_input_channels=4, num_classes=1, feed_forward=False)  # returns pooled 512-d features
backbone.eval()

@torch.no_grad()
def embed(batch: torch.Tensor) -> torch.Tensor:        # batch: [B, 4, 96, 96, 96] preprocessed crops
    return backbone(batch)                               # [B, 512]
```

### 4.3 Temporal features from longitudinal scans

Computed at `T0` from scans dated ≤ `T0` only: tumor-volume change (absolute, log-ratio, rate per 30 days) per region
(see `temporal_features` above, **✔ tested**), days between scans, `has_prior` flag, and optionally the delta of
radiomics features between the registered earlier scan and `T0`. When no prior scan exists, features are NaN with
`has_prior = 0`; the model and the app must both handle this.

### 4.4 Clinical features

| Feature | Encoding | Leakage caution |
|---|---|---|
| age, KPS | numeric (+ missing flag) | KPS must be the value known at `T0` |
| sex | categorical | — |
| MGMT, IDH | `methylated/unmethylated/unknown`, `mutant/wildtype/unknown` (one-hot) | `unknown` is a real category, not an error |
| extent of resection | ordinal/one-hot (gross-total, subtotal, biopsy) | derive from the immediate post-op scan or record, not from later scans |
| radiotherapy, dose (Gy), chemotherapy, regimen | bool, numeric, grouped categorical | include only therapy **already delivered by `T0`**; cumulative cycles completed *after* `T0` are leakage |
| days since surgery / since RT end | numeric | compute from dated events ≤ `T0` |
| dataset/site | categorical (analysis only) | usually excluded from the deployed model; use it for site-effect analysis |

The fields mirror the application's optional clinical form, so the same encoding applies to uploaded cases. Fit
imputers and category lists on training data; store them in `features.json`.

### 4.5 Normalisation, selection and the patient-level table

- With few events and hundreds of radiomics features, selection **must** happen inside cross-validation — never on the whole dataset first. This is the most common source of inflated results in radiomics studies.
- Order inside each training fold: drop near-constant features → drop highly correlated features → scale → select top-*k* (univariate, or L1/tree importance) → fit classifier. The pipeline below does this and is **✔ tested**; on 300 pure-noise features it scores ≈ chance, as an honest pipeline should, while a planted signal is detected.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_tabular_pipeline(k_features: int = 20, C_clf: float = 0.5) -> Pipeline:
    """EVERYTHING that learns from data (imputation, scaling, selection) lives inside the pipeline,
    so it is re-fitted on the training part of every fold - this is what prevents selection leakage."""
    return Pipeline([
        ("var", VarianceThreshold(1e-8)),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k_features)),          # k is a hyperparameter: tune it in the INNER loop
        ("clf", LogisticRegression(C=C_clf, class_weight="balanced", max_iter=2000)),
    ])


def grouped_oof_predictions(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 42):
    """Patient-grouped, class-stratified CV. Returns out-of-fold probabilities and the fold id of each row."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof, fold_id = np.full(len(y), np.nan), np.full(len(y), -1)
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        assert set(groups[tr]).isdisjoint(groups[te]), "patient appears in both train and test"
        model = make_tabular_pipeline().fit(X[tr], y[tr])
        oof[te], fold_id[te] = model.predict_proba(X[te])[:, 1], k
    return oof, fold_id
```

- Patient-level table layout (parquet): `sample_id, patient_id, dataset, T0, y_6m, rad_*, deep_*, tmp_*, clin_*, *_missing, split_fold`. Keep `patient_id` for grouping; keep `sample_id` unique.
- Keep the **ordered list of feature names and all fitted preprocessors** — the backend needs them (`features.json`).
- Report the number of features vs events; with fewer than ~10 events per candidate feature, expect instability and prefer strong regularisation, low-dimensional models and honest uncertainty.

---

## Stage 5 — Model development

**Status: [Planned].** Architecture rationale: `MODEL_ARCHITECTURE.md`. Build in this order and stop adding
complexity when it stops helping on patient-level held-out data.

| # | Model | Purpose | Why suitable | Main risk |
|---|---|---|---|---|
| 5.1 | **XGBoost** (clinical; clinical + radiomics) | Strong tabular baseline | handles missing values and mixed types; works at n ≈ hundreds; explainable with SHAP | overfitting radiomics; selection leakage |
| 5.2 | **3D ResNet-18** | MRI feature extraction / end-to-end classifier | learns features beyond radiomics | high variance with few patients; shortcut learning |
| 5.3 | **Siamese 3D CNN** | Longitudinal change between two scans | clinicians read progression as change | few patients with ≥ 2 timepoints; registration errors |
| 5.4 | **MLP** | Process and combine branch features (Stage 6) | small, regularisable fusion head | overfits if branches are large |
| 5.5 | **Cox / Random Survival Forest** (optional) | Time-to-progression using censored follow-up | uses all patients, no hard 6-month cut | proportional-hazards assumption; calibration at 6 months |

### 5.1 XGBoost — ⚠ sketch

```python
import xgboost as xgb

def make_xgb(n_pos: int, n_neg: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=3,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0,
        scale_pos_weight=n_neg / max(n_pos, 1),            # computed on the TRAINING fold only
        eval_metric="aucpr", early_stopping_rounds=30,      # requires an eval_set at fit time (a validation split of training PATIENTS)
        tree_method="hist", random_state=42, n_jobs=-1)
```

Run it inside the grouped nested-CV scheme of Stage 7 (selection/scaling steps go in a pipeline; trees do not need scaling). Variants: clinical-only and clinical + radiomics + tumor-volume/temporal features. Pass missing values as NaN.

### 5.2 3D ResNet-18 — ⚠ sketch

Input `[B, C, 96, 96, 96]` tumor-centred crops (C = available sequences, optionally + mask). Use MONAI for transforms and the network; TorchIO is an alternative for augmentation.

```python
import torch, torch.nn as nn
from monai.networks.nets import resnet18

model = resnet18(spatial_dims=3, n_input_channels=4, num_classes=1)           # logit output
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos))            # neg/pos from the training fold
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
scaler = torch.cuda.amp.GradScaler()                                         # mixed precision on GPU

for x, y in train_loader:                                                    # y float tensor [B]
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = loss_fn(model(x.cuda()).squeeze(1), y.cuda())
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
```

Augmentation (training only; decide per hypothesis whether left–right flips are appropriate): small affine, intensity scale/shift, noise, bias-field simulation. Never augment validation/test. Start with a **frozen** backbone + trained head; unfreeze last blocks only if validation improves. Weights from medical-image pre-training (e.g. MedicalNet) are an option — check licence and input-channel handling.

### 5.3 Siamese 3D CNN — ⚠ sketch

```python
import torch, torch.nn as nn

class SiameseDelta(nn.Module):
    """Shared encoder on (earlier, T0) crops -> [f0, f0-f1, |f0-f1|] -> temporal embedding."""
    def __init__(self, encoder: nn.Module, d_enc: int, d_out: int = 128):
        super().__init__()
        self.encoder = encoder                                   # e.g. resnet18(..., feed_forward=False) -> [B, 512]
        self.proj = nn.Sequential(nn.Linear(3 * d_enc + 2, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(0.3))

    def forward(self, x_prev, x_t0, days_between, has_prior):
        f1, f0 = self.encoder(x_prev), self.encoder(x_t0)
        f1 = f1 * has_prior.unsqueeze(1)                          # zero the prior branch if no prior scan exists
        z = torch.cat([f0, f0 - f1, (f0 - f1).abs(), days_between.unsqueeze(1), has_prior.unsqueeze(1)], dim=1)
        return self.proj(z)
```

Register the earlier scan to `T0` first (Stage 2.3). Cohorts without ≥ 2 timepoints cannot train this branch; report the effective n.

### 5.4 MLP — see Stage 6 (`MultimodalFusion`).

### 5.5 Survival models (optional) — ⚠ sketch

```python
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

y_surv = Surv.from_arrays(event=df["event"].astype(bool), time=df["time_to_event_days"])   # time measured from T0
rsf = RandomSurvivalForest(n_estimators=300, min_samples_leaf=10, random_state=42, n_jobs=-1).fit(X_tr, y_surv_tr)
risk = rsf.predict(X_te)                                                                  # higher = higher risk
cindex = concordance_index_censored(y_te["event"], y_te["time"], risk)[0]
cox = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, fit_baseline_model=True)  # elastic-net Cox
```

Time must be measured from `T0`. To compare with the binary model, evaluate the predicted survival probability at 183 days. Report the C-index and calibration of the 6-month risk.

---

## Stage 6 — Multimodal feature fusion

**Status: [Planned]** (module sketch below is **⚠ untested**). Integration point: `stage_multimodal_fusion` + `TrainedModelService.predict`.

### 6.1 How the branches connect

```mermaid
flowchart LR
  A["MRI branch: 3D ResNet-18<br/>512-d to 128-d"] --> F
  B["Temporal branch: Siamese + volume deltas<br/>to 128-d"] --> F
  C["Radiomics branch: selected features<br/>MLP to 64-d"] --> F
  D["Clinical branch: encoded fields<br/>MLP to 64-d"] --> F
  M["Availability flags per branch"] --> F
  F["Fusion: concat (baseline) or gated (advanced)"] --> H["MLP head 64-d to 1 logit"]
  H --> S["sigmoid, then calibrator"]
```

Each branch is trained or pre-computed first; recommended order: **(1)** freeze/pre-compute branch embeddings
(out-of-fold where a branch was trained on your labels) and train only the fusion head — cheap and low-variance;
**(2)** joint fine-tuning only if (1) shows a gain over the best single branch.

### 6.2 Fusion module — ⚠ sketch

```python
import torch
import torch.nn as nn

class BranchProj(nn.Module):
    def __init__(self, d_in: int, d_out: int, p: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(p))
    def forward(self, x): return self.net(x)

class MultimodalFusion(nn.Module):
    """inputs: {branch: [B, d_in]}; avail: {branch: [B] with 1 = present, 0 = missing}.
    Missing branches are zeroed and flagged; training randomly drops branches (modality dropout)
    so the model still works when a modality, the prior scan, or clinical data are absent."""
    def __init__(self, dims: dict, d: int = 64, mode: str = "concat", p_drop_branch: float = 0.2, p: float = 0.4):
        super().__init__()
        self.names, self.mode, self.p_drop_branch = list(dims), mode, p_drop_branch
        self.proj = nn.ModuleDict({n: BranchProj(dims[n], d) for n in self.names})
        k = len(self.names)
        if mode == "gated":
            self.gate = nn.Linear(d * k, k)
        fused_dim = d * k + k if mode == "concat" else d             # concat also receives the K availability flags
        self.head = nn.Sequential(nn.Linear(fused_dim, 64), nn.GELU(), nn.Dropout(p), nn.Linear(64, 1))

    def forward(self, inputs: dict, avail: dict) -> torch.Tensor:
        a_eff, zs = [], []
        for n in self.names:
            a = avail[n].float()
            if self.training and self.p_drop_branch > 0:
                a = a * (torch.rand_like(a) > self.p_drop_branch).float()    # NOTE: do not let every branch drop at once
            a_eff.append(a)
            zs.append(self.proj[n](inputs[n]) * a.unsqueeze(1))
        if self.mode == "concat":
            fused = torch.cat(zs + [torch.stack(a_eff, dim=1)], dim=1)
        else:                                                                # gated: sigmoid gates, not softmax (safe if all missing)
            gates = torch.sigmoid(self.gate(torch.cat(zs, dim=1))) * torch.stack(a_eff, dim=1)   # [B, K]
            fused = (gates.unsqueeze(2) * torch.stack(zs, dim=1)).sum(dim=1)                      # [B, d]
        return self.head(fused).squeeze(1)                                   # logits
```

### 6.3 Attention fusion (advanced experiment)

Treat each available branch embedding as a token, add a learnable query token, apply one small multi-head attention
layer with a key-padding mask for missing branches, and classify from the query output. Expect high overfitting risk
at this sample size; adopt only with clear held-out gains over concatenation.

### 6.4 Baselines you must beat

Best single branch; late fusion (average or logistic-regression stacking of calibrated per-branch probabilities, with
stacking trained on out-of-fold predictions). If late fusion matches deep fusion, prefer it: simpler and easier to ship.

### 6.5 Binary classification head

One logit, `BCEWithLogitsLoss` with `pos_weight` from the training fold, then calibrate (Stage 7.7). The target is
`y_6m` from Stage 1. A risk category is derived later from a threshold chosen on validation data.

---

## Stage 7 — Model training and validation

**Status: [Planned].** Code lives in `ml/training/` and `ml/evaluation/`.

### 7.1 Patient-level splits

1. Hold out a **test set of patients** first (e.g. 20–25 %, stratified on the event and, if several cohorts are used, on cohort), grouped by patient. Freeze it in `splits.json`. Do not look at it until Stage 9.
2. Run all development (CV, tuning, model selection) on the remaining patients.
3. When there are very few events, replace the single hold-out with **repeated nested grouped CV** and report that you did so; an outer test of a few events has huge variance.

### 7.2 Grouped cross-validation and nested tuning — **✔ tested**

`StratifiedGroupKFold` keeps every patient's samples in one fold and balances event rates. Hyperparameters are chosen in an *inner* loop that sees only the outer-training patients.

```python
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from cv_pipeline import make_tabular_pipeline


def nested_grouped_cv(X, y, groups, outer_splits=5, inner_splits=3, seed=42,
                      grid=None):
    """Outer loop = unbiased performance estimate. Inner loop = hyperparameter choice, using TRAINING patients only."""
    grid = grid or {"select__k": [5, 10, 20], "clf__C": [0.05, 0.5]}
    outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    oof, chosen = np.full(len(y), np.nan), []
    for tr, te in outer.split(X, y, groups):
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        search = GridSearchCV(make_tabular_pipeline(), grid, cv=inner, scoring="average_precision", refit=True)
        search.fit(X[tr], y[tr], groups=groups[tr])               # groups routed to the inner splitter
        oof[te] = search.predict_proba(X[te])[:, 1]
        chosen.append(search.best_params_)
    return oof, chosen
```

(The sample uses the pipeline from Stage 4.5; on pure-noise data both the plain and the nested versions score ≈ chance, which is the expected honest result.)

### 7.3 Class imbalance

- Use class weights (`class_weight="balanced"`, `pos_weight`, `scale_pos_weight`) computed on the **training fold**.
- Report **PR-AUC and calibration**, not only accuracy/ROC-AUC (accuracy is meaningless at 10–30 % prevalence).
- Oversampling (SMOTE) only on tabular features and only **inside** training folds; do not synthesise images. Prefer weighting.
- Keep stratification on the event in every split and report event counts per fold.

### 7.4 Hyperparameter tuning

Small grids or random search inside the inner CV loop; Optuna is fine if the budget is bounded. Keep search spaces
small relative to the number of events; log every trial (config + inner score). Never tune on the test set or on
outer-fold results.

### 7.5 Early stopping and regularisation

- Early stopping monitors **validation loss** on a validation set made of *training-fold patients* (not the outer test fold); keep the best checkpoint; patience ~10–20 epochs. Validation AUC on a handful of events is too noisy to monitor.
- Regularisation: weight decay, dropout (0.3–0.5), modality dropout, data augmentation (train only), frozen/partially-frozen backbones, small embeddings, ensembling across folds/seeds.
- Prefer the simplest model whose performance is within the uncertainty of the best.

### 7.6 Preventing data leakage — checklist

| Leak | Prevention |
|---|---|
| Same patient in train and test | `groups = patient_id` everywhere; assert disjointness (done in the sample code) |
| Selection/scaling/imputation on all data | everything inside the CV pipeline |
| Label-defining information used as a feature | review features against the label definition (e.g. RANO volumes at the scan that defines the label) |
| Post-`T0` scans/therapy in features | enforce `date ≤ T0` in the feature builder; unit-test it |
| Backbone trained on labels, embeddings reused across folds | extract embeddings out-of-fold |
| Segmenter trained on test patients | use the same patient folds for the segmenter |
| Duplicate patients across datasets/versions | de-duplicate IDs/hashes across cohorts |
| Peeking at the test set | one evaluation, after freezing all decisions |
| Threshold chosen on test | choose on validation/inner folds |

### 7.7 Calibration

Fit Platt scaling or isotonic regression on **out-of-fold validation predictions**, evaluate on held-out data, and save
the calibrator with the model. Report Brier score, ECE and the calibration curve.

### 7.8 External validation

If a second cohort is compatible (same `T0` semantics, label definition, modalities after harmonisation), evaluate a
**frozen** model on it without any refitting; or use leave-one-dataset-out CV. Expect degradation from site, scanner
and protocol differences; report it as a primary finding, not a footnote.

### 7.9 Evaluation metrics — **✔ tested**

| Metric | Definition / library |
|---|---|
| Accuracy | `accuracy_score` at the chosen threshold |
| Precision | `precision_score` (TP / (TP + FP)) |
| Recall = Sensitivity | TP / (TP + FN) |
| Specificity | TN / (TN + FP) |
| F1-score | `f1_score` |
| ROC-AUC | `roc_auc_score` (threshold-free) |
| PR-AUC | `average_precision_score` (preferred when events are rare) |
| Brier score | `brier_score_loss` (mean squared error of probabilities) |
| Calibration | `calibration_curve`, expected calibration error (below) |
| C-index | `sksurv.metrics.concordance_index_censored` (survival models) |

```python
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate_binary(y, p, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, yhat)), "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)), "f1": float(f1_score(y, yhat, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],   # same layout as metrics.json
    }


def bootstrap_ci_by_patient(y, p, groups, metric, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Resample PATIENTS (not rows) with replacement, so repeated scans of one patient are not treated as independent."""
    rng = np.random.default_rng(seed)
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    ids = np.unique(groups)
    index_of = {g: np.flatnonzero(groups == g) for g in ids}
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([index_of[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        if len(np.unique(y[idx])) < 2:        # AUC undefined with one class
            continue
        stats.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), len(stats)
```

Put thresholded metrics at **one pre-declared operating point**, e.g. the threshold giving a target sensitivity on
validation data. Always give bootstrap confidence intervals resampled by **patient** (above).

### 7.10 Writing `metrics.json` for the app — **✔ tested** (round-trips through `GET /models/evaluation`)

```python
import json
from pathlib import Path

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from metrics import evaluate_binary


def _thin(a, b, max_points=200):
    idx = np.unique(np.linspace(0, len(a) - 1, min(len(a), max_points)).astype(int))
    return [float(a[i]) for i in idx], [float(b[i]) for i in idx]


def build_metrics_json(y, p, threshold, *, model_version, split, shap_importance=None, model_comparison=None) -> dict:
    """Schema = API_DOCUMENTATION.md section 7. Only put numbers here that were computed from held-out predictions."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    m = evaluate_binary(y, p, threshold)
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=5, strategy="quantile")
    out = {
        "model_version": model_version, "split": split, "n_samples": int(len(y)),
        "scalars": {k: m[k] for k in ("roc_auc", "pr_auc", "accuracy", "precision", "recall",
                                       "sensitivity", "specificity", "f1", "brier")},
        "roc": dict(zip(("fpr", "tpr"), _thin(fpr, tpr))),
        "pr": dict(zip(("recall", "precision"), _thin(recall, precision))),
        "calibration": {"mean_predicted": [float(v) for v in mean_pred], "fraction_positive": [float(v) for v in frac_pos]},
        "confusion_matrix": m["confusion_matrix"],
    }
    if shap_importance:
        out["shap_importance"] = shap_importance
    if model_comparison:
        out["model_comparison"] = model_comparison
    return out


def write_metrics_json(path, metrics: dict) -> None:
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
```

Only held-out (outer-fold or test) predictions go in here. Save the raw predictions (`sample_id, patient_id, y, p, fold`)
alongside so every figure can be regenerated.

### 7.11 Experiment hygiene

Config file per run, fixed seeds (Python/NumPy/PyTorch, and note GPU non-determinism), `git` commit hash and library
versions stored with the run, fold predictions saved, and a short experiment log of what was tried (including failures).

---

## Stage 8 — Explainability

**Status: [Planned].** Integration: `stage_explainability` → `InferenceOutput.top_features` and `explainability_artifacts`.

### 8.1 SHAP for clinical and radiomics features — ⚠ sketch

```python
import shap

explainer = shap.TreeExplainer(model)                       # model = fitted XGBoost classifier (final estimator)
sv = explainer.shap_values(X_test)                           # [n_samples, n_features]; log-odds contributions
global_importance = abs(sv).mean(axis=0)                     # -> metrics.json "shap_importance" (top ~15)
top_k = sorted(zip(feature_names, sv[i]), key=lambda t: abs(t[1]), reverse=True)[:8]   # per-case -> top_features (signed)
```

If you use a pipeline with selection/scaling, explain the **final estimator** on the transformed matrix and map names
through the selector (`get_feature_names_out`). Compute global importance on held-out folds, not training data.
Radiomics features are correlated: SHAP splits credit among them, so interpret **groups** (e.g. all `rad_T1ce_*`) as well
as single features.

### 8.2 Grad-CAM for the MRI model — ⚠ sketch

```python
from monai.visualize import GradCAM

cam = GradCAM(nn_module=model, target_layers="layer4")      # last residual stage of the 3D ResNet; check the layer name
heat = cam(x=batch)                                          # [B, 1, d, h, w] at feature-map resolution
# resize to the crop size, map back into scan space, save as NIfTI -> overlay in the viewer (roadmap I4/I5)
```

Save the heat-map as a NIfTI aligned with the crop's reference scan so the Niivue viewer can display it as an overlay.

### 8.3 Feature-contribution analysis

Grouped permutation importance (permute a whole branch — all radiomics, all clinical — on held-out data and measure the
drop in PR-AUC/AUC) and the ablation table of Stage 9 show which *sources* matter. Report both with CIs.

### 8.4 Limitations (state them in the report and in the app)

- SHAP/Grad-CAM describe **what the model used**, not causal biology.
- Correlated features share or shift attribution; results change with the background distribution.
- Grad-CAM is coarse (feature-map resolution), can highlight resection cavities or artefacts, and can look plausible for a model that learned shortcuts.
- Run sanity checks: randomise model weights and confirm the maps change; compare maps across folds for stability; inspect failures, not only successes.
- Explanations on tiny test sets are anecdotal; never present single cases as validation.

---

## Stage 9 — Final model selection

**Status: [Planned].** Compare **five** candidates under identical splits, preprocessing, labels and metrics:

| # | Candidate | Inputs |
|---|---|---|
| 1 | Clinical-only | clinical features |
| 2 | Radiomics + clinical | + radiomics, tumor volumes |
| 3 | MRI-only CNN | `T0` images (± mask) |
| 4 | Longitudinal MRI model | `T0` + prior scan (Siamese) + deltas |
| 5 | Full multimodal fusion | all branches |

### 9.1 Pre-registered selection protocol (write it down before touching the test set)

1. **Primary criterion:** PR-AUC (and ROC-AUC) on patient-grouped outer folds, with patient-bootstrap 95 % CIs.
2. **Calibration:** Brier score and calibration curve must be acceptable after calibration.
3. **Parsimony:** pick the simplest model whose primary metric is within the CI/one standard error of the best.
4. **Robustness:** behaviour with missing modalities/prior scan; leave-one-dataset-out or site subgroup results; stability across folds/seeds.
5. **Deployability:** inference time and memory on the target machine (a laptop CPU for serving), mask/segmentation requirement (Stage 3 design decision), dependency weight.
6. **Interpretability:** can SHAP/Grad-CAM outputs be produced and sanity-checked?
7. **Audit:** the leakage checklist (7.6) is signed off.

### 9.2 Reporting table (fill from held-out predictions only)

| Model | n (patients / events) | PR-AUC [CI] | ROC-AUC [CI] | Brier | Sens. / Spec. at threshold | Notes |
|---|---|---|---|---|---|---|
| 1 … 5 | | | | | | |

Then evaluate the **selected** model once on the frozen test set (and external cohort if available), set the risk
threshold from validation data, and release it as in Stage 10. If no multimodal model beats the clinical/radiomics
baseline, **say so** — that is a valid and useful research result.

---

## Stage 10 — Model deployment

**Status: [Planned]** for real models. **[Implemented]:** the inference interface, manifest reader, model-status endpoint,
mock/real separation and version recording (`Prediction.model_version`). The application needs **no route changes** to
serve a trained model — it already routes `POST /predictions` → background pipeline → `InferenceService`.

### 10.1 Saving trained models

| Model type | Save as | Notes |
|---|---|---|
| scikit-learn pipeline (imputer, scaler, selector, classifier, calibrator) | `joblib.dump(pipeline, "model.joblib")` | keep **all** preprocessing inside the one pipeline |
| XGBoost | `model.save_model("model.json")` | the JSON format is more portable across versions than pickle |
| PyTorch | `torch.save(model.state_dict(), "model.pt")` + the architecture config | load with `torch.load(..., map_location="cpu", weights_only=True)` |
| Survival models | joblib | store the baseline hazard (Cox) or the fitted forest |

**Security:** `joblib`/pickle/`torch.load` can execute arbitrary code from a malicious file. Only load checkpoints you
created, keep `ml/checkpoints/` out of untrusted upload paths, and record a SHA-256 of each weights file in the manifest
(verify it at load time).

Record library versions with every checkpoint (`pip freeze` → `requirements-lock.txt` in the model folder).

### 10.2 Checkpoint layout, manifest and feature schema

```text
ml/checkpoints/<name>/            # e.g. radiomics_clinical-0.1.0   (set ACTIVE_MODEL=<name>)
├── manifest.json
├── features.json
├── model.joblib | model.json | model.pt
├── metrics.json                  # Stage 7.10
└── requirements-lock.txt
```

```json
{
  "name": "radiomics_clinical",
  "version": "0.1.0",
  "horizon_months": 6,
  "threshold": null,
  "architecture": "StandardScaler + SelectKBest + LogisticRegression (example)",
  "weights": "model.joblib",
  "weights_sha256": "<sha256 of the weights file>",
  "feature_schema": "features.json",
  "trained_on": "<dataset names + versions + date>",
  "metrics_file": "metrics.json",
  "code_commit": "<git hash>"
}
```

`threshold` is `null` until a threshold has been chosen on validation data with a stated criterion; only then does the
app show a risk category. `features.json` lists the ordered feature names and the preprocessing parameters the online
path must reproduce:

```json
{
  "features": ["clin_age", "clin_mgmt_methylated", "rad_T1ce_ET_firstorder_Mean", "tmp_ET_log_ratio"],
  "preprocessing": { "orientation": "RAS", "spacing_mm": [1, 1, 1], "intensity": "zscore_in_brain_mask", "radiomics_config": "radiomics.yaml" },
  "label_map": { "ET": 3, "NCR_NET": 1, "EDEMA_SNFH": 2 }
}
```

### 10.3 Loading checkpoints — `TrainedModelService` (**✔ tested** against the real interface with a synthetic model)

The placeholder in `backend/app/inference/real.py` documents the contract. A concrete implementation for a joblib model
looks like this (the sample was run with a synthetic logistic-regression pipeline: it loads, handles missing and extra
features, matched the offline prediction to within 1e-4, honours the threshold, and raises `ModelNotAvailableError` when
unconfigured or missing). Put it in `real.py` (or a new module), then change **one line** in
`inference/registry.py` to instantiate it instead of `TrainedModelService`.

```python
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from app.inference.base import FeatureContribution, InferenceInput, InferenceOutput, ModelNotAvailableError, ModelStatus
from app.inference.real import TrainedModelService

log = logging.getLogger(__name__)


class TabularModelService(TrainedModelService):
    """Serves a scikit-learn/XGBoost-style model saved with joblib (imputer/scaler/selector/calibrator INSIDE the pipeline).
    Checkpoint layout: <model_root>/<active_model>/{manifest.json, features.json, <weights>}"""

    def _dir(self) -> Path:
        return self.model_root / self.active_model

    def _load(self) -> None:
        try:
            manifest = json.loads((self._dir() / "manifest.json").read_text(encoding="utf-8"))
            schema = json.loads((self._dir() / manifest["feature_schema"]).read_text(encoding="utf-8"))
            model = joblib.load(self._dir() / manifest["weights"])   # SECURITY: joblib/pickle executes code - load only files you created
        except (OSError, KeyError, ValueError) as e:
            raise ModelNotAvailableError("Model files are missing or invalid.") from e
        self._manifest, self._features, self._model, self._loaded = manifest, schema["features"], model, True
        log.info("model %s loaded", manifest.get("version"))

    def status(self) -> ModelStatus:
        base = super().status()
        if self._loaded:
            return ModelStatus("trained", False, True, self._manifest.get("version"), "Model loaded.", base.details)
        if base.details.get("manifest_found"):
            return ModelStatus("trained", False, False, base.model_version,
                               "Manifest found; weights are loaded on the first prediction.", base.details)
        return base                                                  # no model configured / manifest missing

    def predict(self, data: InferenceInput) -> InferenceOutput:
        if not self.active_model:
            raise ModelNotAvailableError("No model configured.")
        if not self._loaded:
            self._load()
        if not data.features:
            raise ModelNotAvailableError("No features were provided to the model.")
        row = pd.DataFrame([data.features]).reindex(columns=self._features)      # unknown extras dropped, missing -> NaN
        p = float(self._model.predict_proba(row)[:, 1][0])
        thr = self._manifest.get("threshold")                                     # None => no validated threshold => no category
        category = None if thr is None else ("higher risk" if p >= thr else "lower risk")
        return InferenceOutput(probability=round(p, 4), risk_category=category, model_version=self._manifest["version"],
                               is_mock=False, top_features=[], notes="")
```

For a PyTorch fusion model, `_load()` builds the architecture from the manifest, loads the `state_dict`, calls `.eval()`,
and `predict()` runs under `torch.no_grad()` on CPU (or GPU if present) and applies the saved calibrator. Load once and
cache (the registry already caches the service instance).

### 10.4 Preprocessing pipeline integration

Implement the real stages in `backend/app/services/pipeline/real.py` by calling the **same functions** used in training:

```python
# ⚠ sketch - real.py
def stage_mri_preprocessing(self, ctx):
    from ml_pkg.preprocessing import preprocess_case            # the importable ml/ package (Stage 0.4)
    scans = [(s.modality, s.timepoint_index, s.stored_path) for s in ctx.scans]
    ctx.report("Loading MRI volumes", 0.05)
    ctx.artifacts["preprocessed"] = preprocess_case(scans, cfg_path="ml/configs/preprocess.yaml",
                                                    out_dir=ctx.workdir, progress=lambda msg, f: ctx.report(msg, f))
```

Guidelines: write large arrays to `ctx.workdir` and pass **paths** in `ctx.artifacts`; call `ctx.report(message, fraction)`
inside long loops so the processing screen shows live progress; raise `PipelineError("CODE", "message")` for expected
failures (the UI shows code and message) — never let raw exceptions leak details; process one case at a time on a
16 GB laptop; heavy GPU work belongs in a Celery worker or separate service rather than the web process (`services/task_queue.py`
is the swap point). DICOM uploads must be converted to NIfTI (e.g. `dcm2niix`) as the first real step — not implemented yet.

### 10.5 FastAPI inference endpoints

There is deliberately **no** public "predict from features" route: inference runs inside the pipeline so that
validation, preprocessing, provenance and progress reporting cannot be bypassed. Layering:

```text
route (api/routes/predictions.py)  →  prediction_service  →  task_queue  →  orchestrator
        →  PipelineBackend.stage_*  →  InferenceService.predict  →  result_generation
```

If you need a developer-only endpoint for debugging (e.g. `POST /models/predict` taking a feature row), add it behind
a config flag that is off by default and never in a shared deployment.

### 10.6 Input validation (defence in depth)

1. **Pydantic** validates request bodies and form fields (types, ranges, enums) — [Implemented].
2. **Upload validation** checks file type, size, headers/archives — [Implemented].
3. **Pipeline stage 1** checks scan validity, file existence/size, available modalities and timepoints, missing clinical fields — [Implemented]; extend with the model's **minimum required inputs** (e.g. fail with `INPUT_VALIDATION_FAILED` if `T1ce` is absent for a model that needs it).
4. **Model-level schema check**: compare the feature vector with `features.json` — unexpected NaN rate, out-of-range values (vs. training ranges) — and record warnings in the result's `input_summary.warnings`; refuse (`PipelineError`) when the input is clearly out of distribution (e.g. missing the mask that radiomics needs).

### 10.7 Prediction response format

The model returns an `InferenceOutput`; result generation stores it and the API serves it unchanged
(`GET /predictions/{id}/result`, full shape in `API_DOCUMENTATION.md` §5):

| `InferenceOutput` field | Result field | Rule |
|---|---|---|
| `probability` | `probability` | calibrated 6-month probability; never rounded to a fake precision (4 decimals is enough) |
| `risk_category` | `risk_category` | `null` unless the manifest defines a validated threshold |
| `model_version` | `model_version` (+ `Prediction.model_version`) | from `manifest.version` |
| `is_mock` | `probability_is_synthetic` | **always `false`** for real models |
| `top_features` | `top_features` | signed SHAP contributions, `synthetic: false` |
| `explainability_artifacts` | `explainability` | references to saved heat-map/figure files (serving endpoint is roadmap I4) |

### 10.8 Model version management

- One immutable folder per released version (`<name>-<semver>`); **never overwrite** a released folder.
- `ACTIVE_MODEL` selects the version; switching or rolling back = change the variable and restart.
- Every prediction stores the `model_version` it used, so old results stay interpretable.
- Keep a `CHANGELOG.md` in `ml/checkpoints/` (what changed, data, metrics, who approved) and verify `weights_sha256` at load.
- Never serve a model whose `metrics.json` is missing — Model Insights would show empty states and the release would be unreviewable.

---

## Stage 11 — Frontend integration

**Status: [Implemented]** for the communication and workflow; **[Planned]** for artefact display.

### 11.1 How the React app talks to FastAPI

| Step | Frontend (`src/services/api.ts`) | Backend |
|---|---|---|
| Clinical data | `createPatient(payload)` → `POST /patients` (empty optional fields are omitted) | validated by Pydantic; stored |
| MRI upload | `uploadScan(patientId, file, meta, onProgress)` → multipart `POST /patients/{id}/scans` via `XMLHttpRequest` (real progress events) | streamed to disk, validated |
| Submit | `createPrediction({patient_id, scan_ids, mode, horizon_months})` → `202` | queued; background task starts |
| Progress | `usePredictionStatus(id)` polls `GET /predictions/{id}/status` every second | returns DB-backed stage states |
| Result | `getResult(id)`, `reportUrl(id)` | JSON result; HTML report |

Everything uses the relative base URL `/api/v1` (Vite proxy in development). Errors arrive as the standard envelope and
are shown with their messages and codes.

### 11.2 What changes when the real model arrives

1. **Results:** nothing to change — `probability_is_synthetic = false` removes the "synthetic placeholder" styling, and `risk_category` appears automatically when the manifest has a threshold.
2. **Model Insights:** renders `metrics.json` automatically (ROC, PR, calibration, confusion matrix, SHAP, comparison).
3. **Grad-CAM / SHAP images and viewer overlays (planned):** add an authenticated-by-origin artefact endpoint (e.g. `GET /predictions/{id}/artifacts/{name}`, **not implemented**) and mask serving; then pass `overlayUrl` to `NiivueViewer` (already supported) and add a gallery to Results/Insights.
4. **Mode selection:** keep *Demo* clearly separated; hide it in production with `DEMO_MODE_ENABLED=false`.
5. **Disclaimers stay.** The research-use notice must remain on Results, reports and Settings.

### 11.3 Deploying beyond localhost

`npm run build` produces `frontend/dist/`; serve it from a static server/reverse proxy that forwards `/api` to Uvicorn
(then no CORS is needed), or set `VITE_API_URL` and `CORS_ORIGINS`. Raise the proxy's request-body limit and timeouts
for large uploads. **Add authentication and audit logging before exposing the service to anyone else** — none exists.

---

## Stage 12 — System integration and testing

**Status: [Implemented]** for the backend suite (16 tests); frontend/browser flows were exercised with scripts during the
build but are not committed as a suite; model-specific tests are **[Planned]**.

### 12.1 API testing

`cd backend && pytest -q` (16 tests). They use FastAPI's `TestClient` with a temporary database/upload folder, run the
pipeline synchronously in the same process, and cover: health, patient CRUD/search, upload success and every rejection
path, demo prediction lifecycle, honest real-mode failure, validation-error privacy, scan serving, history search,
evaluation endpoint. Add a test with every new endpoint or stage.

### 12.2 MRI upload testing

| Case | How | Expected |
|---|---|---|
| Valid NIfTI / `.nii.gz` | `backend/scripts/make_phantom_nifti.py` | 201, header info |
| Wrong extension / empty / corrupt / fake gzip | crafted bytes | 422 `UNSUPPORTED_FILE_TYPE` / `EMPTY_FILE` / `INVALID_MRI_FILE` |
| NIfTI-2, 2-D, 4-D | header edits | rejected / rejected / accepted with warning |
| DICOM zip valid / no DICOM / bad preamble / path traversal | crafted zips | 201 / 422 / 422 / 422 |
| Over the size limit | `MAX_UPLOAD_MB=1`, 2 MB body | 413 `FILE_TOO_LARGE`, no partial file left |
| Large real file | `curl -F file=@big.nii.gz …` while watching process memory | memory stays flat (streaming) |
| Patient deletion | delete after upload | folder removed |

All except the last-but-one are automated in `tests/test_uploads.py` / `test_api.py`.

### 12.3 Model inference testing — **[Planned]** (pattern **✔ tested** with a synthetic model)

1. **Parity test:** for 5–10 held-out cases store the offline prediction; assert `service.predict` (or a full pipeline run) reproduces it within a tolerance (e.g. 1e-4 for tabular, looser for GPU nets).
2. **Contract test:** probability in [0, 1]; `risk_category` is `None` when `threshold` is null; `is_mock` false; `model_version` equals the manifest.
3. **Robustness tests:** missing optional clinical fields, missing prior scan, missing modality → documented behaviour (warning or `PipelineError`, never a silent default).
4. **Determinism:** repeated runs give identical outputs.
5. **Failure tests:** no `ACTIVE_MODEL`, missing/corrupt weights, hash mismatch → `MODEL_NOT_AVAILABLE`.

### 12.4 Frontend ↔ backend integration

Recommended: commit a Playwright test that (1) seeds demo data, (2) runs a demo prediction to completion, asserting the
stage list advances only as the backend reports it, (3) uploads phantom volumes and opens the viewer, (4) runs a
real-mode prediction and asserts the `STAGE_NOT_IMPLEMENTED` error panel (until stages exist). Use a fresh temporary
database and `DEMO_STAGE_DELAY_SECONDS=0.2` to keep it fast. Add `npm run build` (type-check) to CI.

### 12.5 Error-handling matrix

| Situation | Expected behaviour |
|---|---|
| Backend down | Top bar shows "API offline"; pages show "Cannot reach the backend" |
| Connection lost during processing | Banner "Connection lost", polling retries; the server-side run continues |
| Server restarted mid-run | Prediction reported failed with `INTERRUPTED` after restart |
| Unimplemented real stage | Failed with `STAGE_NOT_IMPLEMENTED`, later stages `skipped` |
| Model missing | `MODEL_NOT_AVAILABLE` at the prediction stage |
| Corrupt/oversized upload | 422/413 with a clear message; no partial file kept |
| Unexpected exception | `INTERNAL_ERROR` with a generic message; details only in server logs |
| Result requested too early | 409 `RESULT_NOT_READY`; the UI redirects to the processing screen |

### 12.6 Performance testing

- **Upload:** time a 1–2 GB upload and watch memory (streaming should keep it flat); check proxy/body-size limits end to end.
- **Stage timing:** read `elapsed_seconds` per stage from `/status` for several cases; identify the slow stage (registration and skull stripping usually dominate).
- **Inference on the target laptop:** wall-clock and peak RAM for one full case (`/usr/bin/time -v` on Linux, Task Manager/psutil on Windows). Target: fits in 16 GB with the app and browser open.
- **Concurrency:** submit 2–3 predictions at once; SQLite (WAL) is fine for a few, but heavy compute in the web process will starve other requests — move to a worker (Celery) if you see it.
- Record the numbers in the report; do not quote them as properties of the model.

---

## Stage 13 — Final evaluation and documentation

**Status: [Planned].**

### 13.1 Experimental reporting

Follow a reporting guideline for prediction-model studies (e.g. **TRIPOD+AI**) and imaging-AI studies (e.g. **CLAIM**) —
check their current versions. At minimum report: cohort definitions and sources (with versions/DOIs), the flow diagram of
exclusions, `T0` and label definitions, event counts per split, preprocessing, feature and model specifications,
hyperparameter search procedure, split strategy, metrics with patient-bootstrap CIs, calibration, subgroup/site results,
failure cases, and code/commit.

### 13.2 Model comparison and visualisations

Produce, from saved held-out predictions only: the five-model comparison table (Stage 9.2); ROC, PR and calibration
curves; confusion matrix at the declared threshold; SHAP summary; Grad-CAM examples **with failure cases**; ablation
(branch removal) chart; optional decision-curve analysis and Kaplan–Meier curves for risk groups (survival). Save
figures programmatically (script + seed) so they can be regenerated, and export `metrics.json` for the app.

### 13.3 Limitations to state explicitly

Small, selected, single-site-heavy public cohorts; label noise (pseudo-progression, derived GTVs); survivorship bias
(CFB-GBM contains only deceased patients); cohorts without non-progressors (RHUH-GBM); mask dependence at serving time;
harmonisation across scanners; limited external validity; explainability maps are not causal; the application is a
prototype without authentication or clinical safety validation.

### 13.4 Research conclusions

Draw conclusions only from the held-out evidence, with intervals. Acceptable conclusions include: "a multimodal model did
not outperform the clinical/radiomics baseline"; "performance degraded on the external cohort"; "calibration was
poor despite acceptable AUC". Avoid causal language and avoid any claim of clinical utility — that requires prospective
validation outside the scope of this project.

### 13.5 Final academic report — suggested outline

1. Introduction and clinical background (recurrence vs pseudo-progression)
2. Related work
3. Data: sources, ethics/licences, inclusion/exclusion flow, label definition (`T0`, horizon, censoring)
4. Methods: preprocessing, segmentation, features, models, fusion, training/validation, explainability, calibration
5. Application architecture (frontend, backend, pipeline, model integration) — reuse `SYSTEM_ARCHITECTURE.md`
6. Results: baselines, ablations, final model, calibration, external validation, explainability, runtime
7. Discussion: findings, failure analysis, limitations, ethical considerations
8. Conclusion and future work
9. Reproducibility statement and appendices (configs, QC report, extra tables)

### 13.6 Implemented vs planned vs future research (final accounting)

| Capability | Status |
|---|---|
| Web application, API, storage, upload validation, background pipeline, demo mode, reports, viewer, records/history, insights shell | **Implemented** |
| Pipeline stages 1 and 8 (real) | **Implemented** |
| Dataset curation, `T0`/label table, splits | **Planned** |
| Preprocessing, QC, segmentation handling, feature extraction | **Planned** |
| Baseline, CNN, Siamese, fusion models; calibration; evaluation; `metrics.json` | **Planned** |
| SHAP / Grad-CAM generation and display | **Planned** |
| Trained-model serving, versioning, parity tests | **Planned** |
| Mask upload/overlay, DICOM conversion/viewing, authentication, Alembic, Celery | **Planned** |
| Gated/attention fusion, deep survival, external multi-site validation, uncertainty, prospective evaluation | **Future research** |

---

## Appendix A — Pre-flight checklist before training

- [ ] Licences recorded; clinical files read; outcome definitions written (Stage 1)
- [ ] `T0`, label (`y_6m`), censoring policy and exclusions frozen; event counts per split known
- [ ] Preprocessing policy chosen (and not repeated where the provider already did it); QC report reviewed
- [ ] Mask conventions mapped; mask alignment verified; serving-time mask strategy decided
- [ ] Features built with `date ≤ T0`; leakage checklist (7.6) reviewed
- [ ] Patient-level splits and seeds saved; test set sealed
- [ ] Baselines (clinical-only, radiomics + clinical) run before any deep model
- [ ] Pre-registered selection protocol (9.1) written

## Appendix B — Reference code map

| Sample | Stage | Verified |
|---|---|---|
| `make_label` | 1.2 | ✔ tested |
| `check_volume` | 2.1 | ✔ tested (on a synthetic NIfTI) |
| `zscore_in_mask` | 2.5 | ✔ tested |
| `dice`, `hd95`, `region_volumes_ml` | 3.4–3.5 | ✔ tested |
| `temporal_features` | 3.4, 4.3 | ✔ tested |
| `make_tabular_pipeline`, `grouped_oof_predictions` | 4.5 | ✔ tested (noise ≈ chance; planted signal detected) |
| `nested_grouped_cv` | 7.2 | ✔ tested |
| `evaluate_binary`, `bootstrap_ci_by_patient`, `expected_calibration_error` | 7.9 | ✔ tested |
| `build_metrics_json` / `write_metrics_json` | 7.10 | ✔ tested (served by `GET /models/evaluation`) |
| `TabularModelService` | 10.3 | ✔ tested against the real interface (synthetic model) |
| ANTsPy, SimpleITK, PyRadiomics, MONAI, nnU-Net, XGBoost, SHAP, scikit-survival, PyTorch modules | various | ⚠ sketch (libraries not installed) |

All "✔ tested" runs used **synthetic data created for the test**; none of them is, or implies, a result on patient data.
