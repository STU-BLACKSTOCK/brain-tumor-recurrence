"""The 8 pipeline stages. Titles/descriptions/substeps are served to the UI via GET /pipeline/stages."""
from dataclasses import dataclass


@dataclass(frozen=True)
class StageDef:
    key: str
    title: str
    description: str
    substeps: tuple[str, ...]


STAGE_DEFS: tuple[StageDef, ...] = (
    StageDef("input_validation", "Input Validation",
             "Checks patient information, uploaded MRI files and available modalities.",
             ("Checking patient information", "Validating uploaded MRI files", "Checking available imaging modalities")),
    StageDef("mri_preprocessing", "MRI Preprocessing",
             "Prepares volumes: skull stripping (if required), registration, resampling, intensity normalisation.",
             ("Loading MRI volumes", "Checking image dimensions and spacing", "Skull stripping (if required)",
              "Registering images", "Resampling", "Normalising intensities")),
    StageDef("tumor_segmentation", "Tumor Segmentation",
             "Loads available tumor masks or runs the segmentation model, then measures tumor regions.",
             ("Loading tumor masks / segmentation model", "Identifying tumor regions", "Calculating tumor measurements")),
    StageDef("feature_extraction", "Feature Extraction",
             "Extracts radiomics and deep MRI features, temporal changes and clinical features.",
             ("Extracting radiomics features", "Extracting deep MRI features",
              "Calculating temporal changes", "Preparing clinical features")),
    StageDef("multimodal_fusion", "Multimodal Fusion",
             "Combines MRI, temporal and clinical information into a single representation.",
             ("Combining MRI features", "Combining temporal information", "Integrating clinical information")),
    StageDef("recurrence_prediction", "Recurrence Prediction",
             "Loads the trained model and estimates recurrence probability within the prediction window.",
             ("Loading the trained model", "Running inference", "Calculating recurrence probability")),
    StageDef("explainability", "Explainability",
             "Prepares feature importance and Grad-CAM / SHAP visualisations when available.",
             ("Preparing feature importance", "Generating Grad-CAM / SHAP visualisations")),
    StageDef("result_generation", "Result Generation",
             "Prepares the prediction summary, saves the record and generates the report.",
             ("Preparing prediction summary", "Saving prediction record", "Generating report")),
)
STAGE_BY_KEY = {s.key: s for s in STAGE_DEFS}
