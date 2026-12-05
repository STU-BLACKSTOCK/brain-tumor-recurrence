"""REAL pipeline.

- If `ACTIVE_MODEL` is empty/unconfigured, stages 2-5 fail loudly with `STAGE_NOT_IMPLEMENTED`.
- If the active model manifest has `requires_imaging: false` (Model 1: clinical-only), stages 2-3
  skip voxel processing, stage 4 encodes clinical features via `ml.feature_extraction.clinical`,
  and stages 6-8 run calibrated inference + SHAP + report.
- If the active model manifest has `requires_imaging: true` (Model 2+: clinical + imaging),
  stage 2 runs shared `ml.preprocessing.preprocess_case`, stage 3 validates masks/volumes,
  stage 4 extracts shared clinical + imaging biomarkers, stage 5 prepares the feature vector,
  and stages 6-8 run trained inference + SHAP + report.
"""
from pathlib import Path

from app.core.config import PROJECT_ROOT
from app.inference.base import ModelNotAvailableError
from app.inference.registry import get_inference_service
from app.services.pipeline.base import PipelineBackend, build_inference_input, clinical_dict
from app.services.pipeline.context import PipelineContext, PipelineError, StageNotImplementedError


class RealPipeline(PipelineBackend):
    def _manifest(self, ctx: PipelineContext) -> dict | None:
        svc = get_inference_service("real", ctx.settings)
        return svc.manifest_info() if hasattr(svc, "manifest_info") else None

    def _is_clinical_only(self, ctx: PipelineContext) -> bool:
        info = self._manifest(ctx)
        return bool(info is not None and info.get("requires_imaging") is False)

    def _is_imaging_model(self, ctx: PipelineContext) -> bool:
        info = self._manifest(ctx)
        return bool(info is not None and info.get("requires_imaging") is True)

    def _is_deep_cnn(self, ctx: PipelineContext) -> bool:
        info = self._manifest(ctx)
        return bool(info is not None and info.get("architecture_type") == "resnet3d")

    def _is_siamese(self, ctx: PipelineContext) -> bool:
        info = self._manifest(ctx)
        return bool(info is not None and info.get("architecture_type") == "siamese3d")

    def _is_fusion(self, ctx: PipelineContext) -> bool:
        info = self._manifest(ctx)
        return bool(info is not None and info.get("architecture_type") == "multimodal_fusion")

    def _is_mask_scan(self, scan) -> bool:
        fname = (scan.original_filename or "").lower()
        return "mask" in fname or (scan.modality == "OTHER" and "seg" in fname)

    def stage_mri_preprocessing(self, ctx: PipelineContext) -> None:
        if self._is_clinical_only(ctx):
            ctx.report("Clinical-only active model: skipping voxel preprocessing.", 1.0)
            return
        if not self._is_imaging_model(ctx):
            raise StageNotImplementedError(
                "mri_preprocessing", "No trained imaging model active. Configure ACTIVE_MODEL or implement ml/preprocessing.")
        from ml.preprocessing.volume import preprocess_case, preprocess_volume
        import yaml

        nifti_scans = [(s.modality, s.timepoint_index, s.stored_path) for s in ctx.scans
                       if s.file_format != "dicom_zip" and s.stored_path and not self._is_mask_scan(s)]
        if not nifti_scans:
            raise PipelineError("UNSUPPORTED_IMAGING_INPUT", "Imaging model requires uploaded NIfTI volumes (.nii / .nii.gz).")
        cfg_path = PROJECT_ROOT / "ml" / "configs" / "preprocess.yaml"
        ctx.artifacts["preprocessed"] = preprocess_case(
            nifti_scans,
            cfg_path=cfg_path,
            out_dir=ctx.workdir,
            progress=lambda msg, frac: ctx.report(msg, frac),
        )
        mask_scan = next((s for s in ctx.scans if s.file_format != "dicom_zip" and s.stored_path and self._is_mask_scan(s)), None)
        if mask_scan is not None:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            spacing = tuple(float(x) for x in cfg.get("target_spacing_mm", [1.0, 1.0, 1.0]))
            mask_dst = ctx.workdir / "preprocessed" / "tumor_mask.nii.gz"
            preprocess_volume(mask_scan.stored_path, mask_dst, modality="MASK", target_spacing=spacing, is_mask=True)
            ctx.artifacts["preprocessed_mask"] = str(mask_dst)

    def stage_tumor_segmentation(self, ctx: PipelineContext) -> None:
        if self._is_clinical_only(ctx):
            ctx.report("Clinical-only active model: skipping tumor segmentation.", 1.0)
            return
        if not self._is_imaging_model(ctx):
            raise StageNotImplementedError(
                "tumor_segmentation", "Implement in ml/segmentation (load masks or run nnU-Net).")
        mask_path = ctx.artifacts.get("preprocessed_mask")
        if not mask_path:
            from ml.segmentation.auto_segment import segment_tumor_auto

            ctx.report("No mask uploaded: running automated Stage 3 segmentation", 0.3)
            prep_vols = {v["modality"]: v["output_path"] for v in ctx.artifacts["preprocessed"]["volumes"] if v["modality"] != "OTHER"}
            auto_path = ctx.workdir / "preprocessed" / "auto_mask.nii.gz"
            try:
                seg_info = segment_tumor_auto(prep_vols, auto_path)
            except ValueError as e:
                if self._is_deep_cnn(ctx) or self._is_siamese(ctx):
                    ctx.report("No tumor mask generated: 3D CNN will crop around brain center.", 1.0)
                    return
                raise PipelineError("MISSING_TUMOR_MASK", str(e)) from e
            mask_path = seg_info["output_path"]
            ctx.artifacts["preprocessed_mask"] = mask_path
            ctx.artifacts["auto_segmented"] = True
            checks = ctx.artifacts.setdefault("input_checks", {})
            warnings = list(checks.get("warnings", []))
            warnings.append("Automated heuristic tumor mask generated in Stage 3 (no expert mask uploaded); upload an expert mask for calibrated volumetrics.")
            checks["warnings"] = warnings
        from ml.segmentation.metrics import region_volumes_ml, validate_mask_alignment
        import nibabel as nib
        import numpy as np

        prep_vols = ctx.artifacts["preprocessed"]["volumes"]
        ref_path = prep_vols[0]["output_path"]
        align = validate_mask_alignment(mask_path, ref_path)
        if not align["aligned"]:
            raise PipelineError("MASK_ALIGNMENT_ERROR", "Uploaded tumor mask does not match preprocessed image dimensions/affine.")
        m_img = nib.load(str(mask_path))
        labels = (self._manifest(ctx) or {}).get("label_map") or {"NCR_NET": 1, "EDEMA_SNFH": 2, "ET": 3, "CAVITY": 4}
        ctx.artifacts["mask_path"] = mask_path
        ctx.artifacts["tumor_metrics"] = region_volumes_ml(np.asanyarray(m_img.dataobj), m_img.header.get_zooms()[:3], labels)
        ctx.report("Tumor mask validated and volumes computed", 1.0)

    def _build_crop_payload(self, ctx: PipelineContext, *, tp_idx: int | None = None, tag: str = "t0") -> dict:
        import nibabel as nib
        import numpy as np
        from ml.models.resnet3d import extract_tumor_crop_with_box

        all_vols = ctx.artifacts["preprocessed"]["volumes"]
        subset = [v for v in all_vols if tp_idx is None or v.get("timepoint_index") == tp_idx]
        prep_vols = {v["modality"]: v["output_path"] for v in (subset or all_vols)}
        preproc_ref_path = prep_vols.get("T1ce") or next(iter(prep_vols.values()))
        ref_img = nib.load(preproc_ref_path)
        ref_shape = ref_img.shape[:3]
        vols = [
            np.asanyarray(nib.load(prep_vols[m]).dataobj).astype(np.float32) if m in prep_vols else np.zeros(ref_shape, dtype=np.float32)
            for m in ("T1", "T1ce", "T2", "FLAIR")
        ]
        mask_path = ctx.artifacts.get("mask_path")
        mask_arr = np.asanyarray(nib.load(str(mask_path)).dataobj) if mask_path else None
        crop_size = tuple(int(x) for x in (self._manifest(ctx) or {}).get("crop_size", [96, 96, 96]))
        crop, crop_box = extract_tumor_crop_with_box(vols, mask=mask_arr, crop_size=crop_size)
        crop_file = ctx.workdir / f"crop_{tag}.npy"
        np.save(crop_file, crop)
        ref_scan = next((s for s in ctx.scans if s.file_format != "dicom_zip" and not self._is_mask_scan(s) and (tp_idx is None or s.timepoint_index == tp_idx)), ctx.scans[0])
        return {
            "crop_path": str(crop_file),
            "crop_box": crop_box,
            "preproc_ref_path": preproc_ref_path,
            "ref_nifti_path": ref_scan.stored_path,
            "ref_scan_id": ref_scan.id,
            "artifact_dir": str(ctx.workdir / "artifacts"),
        }

    def _build_siamese_payload(self, ctx: PipelineContext) -> dict:
        img_scans = [s for s in ctx.scans if s.file_format != "dicom_zip" and not self._is_mask_scan(s)]
        tps = sorted({s.timepoint_index for s in img_scans})
        latest_tp = tps[-1] if tps else 0
        payload = self._build_crop_payload(ctx, tp_idx=latest_tp, tag="t0")
        if len(tps) >= 2:
            prev_tp = tps[-2]
            prev_payload = self._build_crop_payload(ctx, tp_idx=prev_tp, tag="prev")
            d0 = next((s.acquisition_date for s in img_scans if s.timepoint_index == latest_tp and s.acquisition_date), None)
            d1 = next((s.acquisition_date for s in img_scans if s.timepoint_index == prev_tp and s.acquisition_date), None)
            days = float(max(1, (d0 - d1).days)) if (d0 and d1 and d0 > d1) else 90.0
            payload.update({"prev_crop_path": prev_payload["crop_path"], "days_between": days, "has_prior": 1.0})
        else:
            payload.update({"prev_crop_path": None, "days_between": 0.0, "has_prior": 0.0})
        return payload

    def stage_feature_extraction(self, ctx: PipelineContext) -> None:
        from ml.feature_extraction.clinical import encode_clinical_record

        if self._is_clinical_only(ctx):
            ctx.report("Encoding clinical features", 0.5)
            ctx.artifacts["features"] = encode_clinical_record(clinical_dict(ctx.patient))
            ctx.report("Clinical features encoded", 1.0)
            return
        if not self._is_imaging_model(ctx):
            raise StageNotImplementedError(
                "feature_extraction", "Implement in ml/feature_extraction.")

        if self._is_deep_cnn(ctx):
            ctx.report("Building 3D MRI tensor crop", 0.4)
            ctx.artifacts["features"] = self._build_crop_payload(ctx)
            ctx.report("3D MRI crop prepared", 1.0)
            return

        if self._is_siamese(ctx):
            ctx.report("Building longitudinal (T-1, T0) MRI crops", 0.4)
            ctx.artifacts["features"] = self._build_siamese_payload(ctx)
            ctx.report("Longitudinal MRI crops prepared", 1.0)
            return

        from ml.feature_extraction.radiomics import extract_multimodal_imaging_features

        ctx.report("Extracting clinical and 3D tumor biomarkers", 0.3)
        feats = encode_clinical_record(clinical_dict(ctx.patient))
        feats.update({f"vol_{k}_ml": v for k, v in ctx.artifacts["tumor_metrics"].items()})
        prep_vols = {v["modality"]: v["output_path"] for v in ctx.artifacts["preprocessed"]["volumes"] if v["modality"] != "OTHER"}
        labels = (self._manifest(ctx) or {}).get("label_map") or {"NCR_NET": 1, "EDEMA_SNFH": 2, "ET": 3, "CAVITY": 4}
        rad_cfg = PROJECT_ROOT / "ml" / "configs" / "radiomics.yaml"
        feats.update(extract_multimodal_imaging_features(prep_vols, ctx.artifacts["mask_path"], labels=labels, radiomics_cfg=rad_cfg))
        if self._is_fusion(ctx):
            ctx.report("Building 3D MRI tensor crop for fusion branch", 0.7)
            crop_payload = self._build_crop_payload(ctx)
            ctx.artifacts["features"] = {"tabular": feats, **crop_payload}
        else:
            ctx.artifacts["features"] = feats
        ctx.report("Features extracted", 1.0)

    def stage_multimodal_fusion(self, ctx: PipelineContext) -> None:
        if self._is_clinical_only(ctx) or self._is_imaging_model(ctx):
            feats = ctx.artifacts.get("features")
            if feats is None:
                raise PipelineError("MISSING_FEATURES", "Features are missing.")
            ctx.report("Preparing feature vector", 0.5)
            ctx.artifacts["fusion_features"] = feats
            ctx.report("Feature vector ready", 1.0)
            return
        raise StageNotImplementedError(
            "multimodal_fusion", "Implement in ml/fusion -> ctx.artifacts['fusion_features'].")

    def stage_recurrence_prediction(self, ctx: PipelineContext) -> None:
        features = ctx.artifacts.get("fusion_features")
        if features is None:
            raise PipelineError("MISSING_FEATURES", "Fusion features are missing; earlier stages did not produce them.")
        ctx.report("Loading the trained model", 0.2)
        svc = get_inference_service("real", ctx.settings)
        try:
            ctx.report("Running inference", 0.6)
            ctx.artifacts["inference_output"] = svc.predict(build_inference_input(ctx, features))
        except ModelNotAvailableError as e:
            raise PipelineError("MODEL_NOT_AVAILABLE", str(e)) from e

    def stage_explainability(self, ctx: PipelineContext) -> None:
        out = ctx.artifacts["inference_output"]
        ctx.report("Preparing feature importance", 0.5)
        for art in out.explainability_artifacts:
            fname = art.get("filename")
            if fname:
                art["url"] = f"/api/v1/predictions/{ctx.prediction.id}/artifacts/{fname}"
        if not out.top_features and not out.explainability_artifacts:
            ctx.report("No explainability output available from the model.", 1.0)
        else:
            ctx.report(f"Computed {len(out.top_features)} feature attribution(s) and {len(out.explainability_artifacts)} visual artifact(s).", 1.0)
