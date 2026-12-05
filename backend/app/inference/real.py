"""Real (trained) model service.

Loads checkpoints from `ml/checkpoints/<ACTIVE_MODEL>/`:
    manifest.json     {"name": "...", "version": "...", "horizon_months": 6,
                       "threshold": 0.5 | null, "architecture": "...",
                       "input_modalities": ["clinical"], "requires_imaging": false,
                       "weights": "model.joblib", "weights_sha256": "...",
                       "feature_schema": "features.json",
                       "trained_on": "...", "metrics_file": "metrics.json"}
    features.json     {"features": [...]}
    model.joblib      {"model": fitted estimator, ...}
"""
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

from app.inference.base import (FeatureContribution, InferenceInput, InferenceOutput, InferenceService,
                                ModelNotAvailableError, ModelStatus)

log = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TrainedModelService(InferenceService):
    def __init__(self, model_root: Path, active_model: Optional[str]):
        self.model_root, self.active_model = model_root, active_model
        self._loaded = False
        self._manifest: dict[str, Any] = {}
        self._features: list[str] = []
        self._bundle: dict[str, Any] = {}
        self._load_error: Optional[str] = None

    def _model_dir(self) -> Optional[Path]:
        if not self.active_model:
            return None
        return self.model_root / self.active_model

    def _manifest_path(self) -> Optional[Path]:
        d = self._model_dir()
        if d is None:
            return None
        p = d / "manifest.json"
        return p if p.is_file() else None

    def manifest_info(self) -> Optional[dict[str, Any]]:
        """Read manifest.json safely without raising on missing files."""
        mp = self._manifest_path()
        if mp is None:
            return None
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _load(self) -> None:
        d = self._model_dir()
        if d is None:
            raise ModelNotAvailableError("No model configured. Train a model and set ACTIVE_MODEL.")
        mp = self._manifest_path()
        if mp is None:
            raise ModelNotAvailableError(f"manifest.json not found for ACTIVE_MODEL '{self.active_model}'.")
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            schema_path = d / manifest["feature_schema"]
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            weights_path = d / manifest["weights"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as e:
            raise ModelNotAvailableError("Model manifest or feature schema is missing or invalid.") from e

        if not weights_path.is_file():
            raise ModelNotAvailableError(f"Model weights file '{manifest.get('weights')}' not found.")

        expected_hash = manifest.get("weights_sha256")
        if expected_hash and _sha256(weights_path) != expected_hash:
            raise ModelNotAvailableError("Model weights SHA-256 verification failed.")

        if weights_path.suffix == ".joblib":
            import joblib
            loaded = joblib.load(weights_path)  # SECURITY: load only verified local project checkpoints
            bundle = loaded if isinstance(loaded, dict) and "model" in loaded else {"model": loaded}
            if "late_stacker" in bundle:
                bundle["arch_type"] = "multimodal_fusion"
                res_name = bundle.get("resnet_ckpt") or schema.get("resnet_ckpt")
                if res_name:
                    res_dir = self.model_root / res_name
                    res_pt = res_dir / "model.pt"
                    if res_pt.is_file():
                        import torch
                        from ml.models.resnet3d import ResNet3D18

                        res_schema = json.loads((res_dir / "features.json").read_text(encoding="utf-8"))
                        res_net = ResNet3D18(**(res_schema.get("model_kwargs") or {}))
                        res_net.load_state_dict(torch.load(res_pt, map_location="cpu", weights_only=True))
                        res_net.eval()
                        bundle["resnet_net"] = res_net
        elif weights_path.suffix == ".pt":
            import torch
            from ml.models.resnet3d import ResNet3D18
            from ml.models.siamese3d import SiameseDelta3D

            arch_type = manifest.get("architecture_type", "resnet3d")
            kwargs = schema.get("model_kwargs") or {}
            if arch_type == "resnet3d":
                net = ResNet3D18(**kwargs)
            elif arch_type == "siamese3d":
                enc = ResNet3D18(in_channels=int(kwargs.get("in_channels", 4)), proj_dim=128)
                net = SiameseDelta3D(enc, d_enc=int(kwargs.get("d_enc", 512)), d_out=int(kwargs.get("d_out", 128)))
            else:
                raise ModelNotAvailableError(f"Unsupported PyTorch architecture '{arch_type}'.")
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.eval()
            calibrator = None
            cal_name = manifest.get("calibrator")
            if cal_name and (d / cal_name).is_file():
                import joblib
                calibrator = joblib.load(d / cal_name)
            bundle = {"model": net, "arch_type": arch_type, "calibrator": calibrator, "crop_size": schema.get("crop_size", [96, 96, 96])}
        else:
            raise ModelNotAvailableError(f"Unsupported weights format '{weights_path.suffix}'.")

        self._manifest = manifest
        self._features = list(schema.get("features", []))
        self._bundle = bundle
        self._loaded = True
        self._load_error = None
        log.info("loaded trained model %s from %s", manifest.get("version"), self.active_model)

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self._load()

    def status(self) -> ModelStatus:
        manifest = self._manifest_path()
        if not self.active_model:
            return ModelStatus("trained", False, False, None,
                               "No model configured. Train a model and set ACTIVE_MODEL.",
                               {"manifest_found": False})
        if manifest is None:
            return ModelStatus("trained", False, False, None,
                               f"manifest.json not found for ACTIVE_MODEL '{self.active_model}'.",
                               {"manifest_found": False})
        info = self.manifest_info()
        if info is None:
            return ModelStatus("trained", False, False, None, "manifest.json is unreadable or invalid.",
                               {"manifest_found": True})
        if not self._loaded:
            try:
                self._load()
            except ModelNotAvailableError as e:
                self._load_error = str(e)
        details = {
            "manifest_found": True,
            "architecture": info.get("architecture"),
            "horizon_months": info.get("horizon_months"),
            "requires_imaging": info.get("requires_imaging", True),
            "input_modalities": info.get("input_modalities", []),
        }
        msg = (
            f"Loaded {info.get('architecture', 'model')} (trained on {info.get('trained_on', 'local data')})."
            if self._loaded else (self._load_error or "Model not loaded.")
        )
        return ModelStatus("trained", False, self._loaded, info.get("version"), msg, details)

    def _compute_shap(self, row) -> list[FeatureContribution]:
        pipe = self._bundle.get("explainer_pipe")
        if pipe is None:
            return []
        try:
            import numpy as np
            import shap

            X_t = pipe[:-1].transform(row)
            clf = pipe.named_steps["clf"]
            if str(self._bundle.get("model_type", "")).endswith("_xgb"):
                sv = shap.TreeExplainer(clf).shap_values(X_t)
            else:
                bg = np.asarray(self._bundle.get("background", X_t))
                sv = shap.LinearExplainer(clf, bg).shap_values(X_t)
            vals = np.asarray(sv).reshape(-1)
            names = self._bundle.get("feature_names") or self._features
            contribs = [
                FeatureContribution(name=str(n), contribution=round(float(v), 4), synthetic=False)
                for n, v in zip(names, vals)
                if abs(float(v)) > 1e-6
            ]
            contribs.sort(key=lambda c: abs(c.contribution), reverse=True)
            return contribs[:8]
        except Exception:  # noqa: BLE001
            log.exception("failed to compute SHAP attributions")
            return []

    def predict(self, data: InferenceInput) -> InferenceOutput:
        self.ensure_loaded()
        if not data.features:
            raise ModelNotAvailableError("No features were provided to the model.")

        if self._bundle.get("arch_type") == "resnet3d":
            return self._predict_resnet3d(data)
        if self._bundle.get("arch_type") == "siamese3d":
            return self._predict_siamese3d(data)
        if self._bundle.get("arch_type") == "multimodal_fusion":
            return self._predict_fusion(data)

        import pandas as pd

        row = pd.DataFrame([data.features]).reindex(columns=self._features)
        prob = float(self._bundle["model"].predict_proba(row)[:, 1][0])
        thr = self._manifest.get("threshold")
        category = None if thr is None else ("higher risk" if prob >= float(thr) else "lower risk")
        contribs = self._compute_shap(row)
        note = f"Trained model output ({self._manifest.get('architecture', 'tabular')})."
        if not self._manifest.get("requires_imaging", True):
            note += " Clinical-only baseline: MRI image features are not yet included in this model."
        return InferenceOutput(
            probability=round(prob, 4),
            risk_category=category,
            model_version=str(self._manifest.get("version", self.active_model)),
            is_mock=False,
            top_features=contribs,
            notes=note,
        )

    def _run_resnet_crop(self, net, features: dict) -> tuple[float, list[dict]]:
        import numpy as np
        import torch
        from ml.explainability.gradcam import GradCAM3D, save_heatmap_nifti

        crop_path = features.get("crop_path")
        if not crop_path or not Path(crop_path).is_file():
            raise ModelNotAvailableError("Preprocessed MRI crop is missing for 3D CNN inference.")
        crop = np.load(crop_path).astype(np.float32)
        x = torch.from_numpy(crop)[None]
        with torch.no_grad():
            logit = float(net(x).item())
            prob = float(1.0 / (1.0 + np.exp(-logit)))

        artifacts: list[dict] = []
        ref_path = features.get("ref_nifti_path")
        art_dir = features.get("artifact_dir")
        if ref_path and art_dir:
            try:
                cam = GradCAM3D(net, net.layer4)
                heat = cam(x)
                cam.close()
                hm_path = save_heatmap_nifti(
                    heat,
                    ref_path,
                    Path(art_dir) / "gradcam_t0.nii.gz",
                    preproc_ref_path=features.get("preproc_ref_path"),
                    crop_box=features.get("crop_box"),
                )
                artifacts.append({
                    "kind": "gradcam",
                    "label": "3D Grad-CAM activation",
                    "filename": hm_path.name,
                    "ref_scan_id": features.get("ref_scan_id"),
                })
            except Exception:  # noqa: BLE001
                log.exception("failed to generate 3D Grad-CAM artifact")
        return prob, artifacts

    def _predict_resnet3d(self, data: InferenceInput) -> InferenceOutput:
        import numpy as np

        prob, artifacts = self._run_resnet_crop(self._bundle["model"], data.features)
        cal = self._bundle.get("calibrator")
        if cal is not None:
            prob = float(cal.predict_proba(np.array([[prob]]))[:, 1][0])

        thr = self._manifest.get("threshold")
        category = None if thr is None else ("higher risk" if prob >= float(thr) else "lower risk")
        return InferenceOutput(
            probability=round(prob, 4),
            risk_category=category,
            model_version=str(self._manifest.get("version", self.active_model)),
            is_mock=False,
            top_features=[],
            explainability_artifacts=artifacts,
            notes=f"Trained 3D ResNet-18 MRI output ({self._manifest.get('version')}).",
        )

    def _predict_siamese3d(self, data: InferenceInput) -> InferenceOutput:
        import numpy as np
        import torch
        from ml.explainability.gradcam import GradCAM3D, save_heatmap_nifti

        net = self._bundle["model"]
        crop_path = data.features.get("crop_path")
        if not crop_path or not Path(crop_path).is_file():
            raise ModelNotAvailableError("Preprocessed MRI crop is missing for Siamese 3D inference.")
        x_t0 = torch.from_numpy(np.load(crop_path).astype(np.float32))[None]
        prev_path = data.features.get("prev_crop_path")
        has_prior = float(data.features.get("has_prior", 0.0)) > 0 and bool(prev_path and Path(prev_path).is_file())
        if has_prior:
            x_prev = torch.from_numpy(np.load(str(prev_path)).astype(np.float32))[None]
            days = torch.tensor([float(data.features.get("days_between", 90.0))], dtype=torch.float32)
            prior_t = torch.tensor([1.0], dtype=torch.float32)
        else:
            x_prev = torch.zeros_like(x_t0)
            days = torch.tensor([0.0], dtype=torch.float32)
            prior_t = torch.tensor([0.0], dtype=torch.float32)

        with torch.no_grad():
            logit = float(net(x_prev, x_t0, days, prior_t).item())
            prob = float(1.0 / (1.0 + np.exp(-logit)))

        artifacts: list[dict] = []
        ref_path = data.features.get("ref_nifti_path")
        art_dir = data.features.get("artifact_dir")
        if ref_path and art_dir:
            try:
                cam = GradCAM3D(net.encoder, net.encoder.layer4)
                heat = cam(x_t0)
                cam.close()
                hm_path = save_heatmap_nifti(
                    heat,
                    ref_path,
                    Path(art_dir) / "gradcam_t0.nii.gz",
                    preproc_ref_path=data.features.get("preproc_ref_path"),
                    crop_box=data.features.get("crop_box"),
                )
                artifacts.append({
                    "kind": "gradcam",
                    "label": "3D Grad-CAM activation",
                    "filename": hm_path.name,
                    "ref_scan_id": data.features.get("ref_scan_id"),
                })
            except Exception:  # noqa: BLE001
                log.exception("failed to generate Siamese 3D Grad-CAM artifact")

        thr = self._manifest.get("threshold")
        category = None if thr is None else ("higher risk" if prob >= float(thr) else "lower risk")
        mode_note = "longitudinal (T-1, T0) pair" if has_prior else "single-timepoint fallback (no prior scan)"
        return InferenceOutput(
            probability=round(prob, 4),
            risk_category=category,
            model_version=str(self._manifest.get("version", self.active_model)),
            is_mock=False,
            top_features=[],
            explainability_artifacts=artifacts,
            notes=f"Trained Siamese 3D CNN output ({self._manifest.get('version')}) using {mode_note}.",
        )

    def _predict_fusion(self, data: InferenceInput) -> InferenceOutput:
        import numpy as np
        import pandas as pd

        tab = data.features.get("tabular") if isinstance(data.features.get("tabular"), dict) else data.features
        clin_cols = self._bundle.get("clin_cols") or []
        comb_cols = self._bundle.get("comb_cols") or self._features

        row_clin = pd.DataFrame([tab]).reindex(columns=clin_cols)
        row_comb = pd.DataFrame([tab]).reindex(columns=comb_cols)
        p_clin = float(self._bundle["clin_model"].predict_proba(row_clin)[:, 1][0])
        p_rad = float(self._bundle["rad_model"].predict_proba(row_comb)[:, 1][0])

        artifacts: list[dict] = []
        resnet_net = self._bundle.get("resnet_net")
        if resnet_net is not None and data.features.get("crop_path"):
            p_mri, artifacts = self._run_resnet_crop(resnet_net, data.features)
        else:
            p_mri = 0.5

        prob = float(self._bundle["late_stacker"].predict_proba(np.array([[p_clin, p_rad, p_mri]]))[0])
        thr = self._manifest.get("threshold")
        category = None if thr is None else ("higher risk" if prob >= float(thr) else "lower risk")
        contribs = self._compute_shap(row_comb)
        note = (
            f"Multimodal LateFusionStacker (Clinical {p_clin:.1%}, "
            f"Radiomics+Volumes {p_rad:.1%}, 3D ResNet-18 {p_mri:.1%})."
        )
        return InferenceOutput(
            probability=round(prob, 4),
            risk_category=category,
            model_version=str(self._manifest.get("version", self.active_model)),
            is_mock=False,
            top_features=contribs,
            explainability_artifacts=artifacts,
            notes=note,
        )
