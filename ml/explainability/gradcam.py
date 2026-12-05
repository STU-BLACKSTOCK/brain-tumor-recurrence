"""Pure-PyTorch 3D Grad-CAM for volumetric MRI models with NIfTI overlay export."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM3D:
    """Computes a normalized 3D Grad-CAM heatmap upsampled to the input crop/volume shape."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._h1 = target_layer.register_forward_hook(self._save_acts)
        self._h2 = target_layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, _mod, _inp, out) -> None:
        self._acts = out.detach()

    def _save_grads(self, _mod, _gin, gout) -> None:
        self._grads = gout[0].detach()

    def close(self) -> None:
        self._h1.remove()
        self._h2.remove()

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        self.model.eval()
        x_in = x.detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x_in)
        logit.sum().backward()
        assert self._acts is not None and self._grads is not None

        weights = self._grads.mean(dim=(2, 3, 4), keepdim=True)  # GAP over D, H, W
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True))
        up = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)
        arr = up[0, 0].detach().cpu().numpy()
        mx = float(arr.max())
        if mx > 1e-8:
            arr = arr / mx
        return arr.astype(np.float32)


def save_heatmap_nifti(
    heatmap: np.ndarray,
    ref_nifti_path: str | Path,
    out_path: str | Path,
    *,
    preproc_ref_path: str | Path | None = None,
    crop_box: dict | None = None,
    threshold: float = 0.2,
) -> Path:
    """Place crop Grad-CAM at its exact brain location, mask outside-brain air, and align to ref_nifti_path."""
    import SimpleITK as sitk

    hm = heatmap.astype(np.float32)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if crop_box is not None and preproc_ref_path is not None and Path(preproc_ref_path).is_file():
        pre_img = nib.load(str(preproc_ref_path))
        pre_arr = np.asanyarray(pre_img.dataobj)
        canvas = np.zeros(tuple(crop_box["vol_shape"]), dtype=np.float32)
        src_sl = tuple(slice(a, b) for a, b in crop_box["src_slices"])
        dst_sl = tuple(slice(a, b) for a, b in crop_box["dst_slices"])
        canvas[src_sl] = hm[dst_sl]
        # Mask background air & suppress weak tail values so only focal attention glows
        if pre_arr.shape == canvas.shape:
            canvas[pre_arr == 0] = 0.0
        mx = float(canvas.max())
        if mx > 1e-8:
            canvas = canvas / mx
        canvas[canvas < threshold] = 0.0

        tmp_ras = out.parent / f"_tmp_ras_{out.name}"
        nib.save(nib.Nifti1Image(canvas, pre_img.affine), str(tmp_ras))
        sitk_hm = sitk.ReadImage(str(tmp_ras))
        sitk_ref = sitk.ReadImage(str(ref_nifti_path))
        aligned = sitk.Resample(sitk_hm, sitk_ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        sitk.WriteImage(aligned, str(out))
        tmp_ras.unlink(missing_ok=True)
        return out

    ref = nib.load(str(ref_nifti_path))
    target_shape = ref.shape[:3]
    arr = hm
    if arr.shape != target_shape:
        t = torch.from_numpy(arr)[None, None]
        arr = F.interpolate(t, size=target_shape, mode="trilinear", align_corners=False)[0, 0].numpy()
    nib.save(nib.Nifti1Image(arr, ref.affine), str(out))
    return out
