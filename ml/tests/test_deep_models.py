from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from ml.explainability.gradcam import GradCAM3D, save_heatmap_nifti
from ml.fusion.multimodal import LateFusionStacker, MultimodalFusion
from ml.models.resnet3d import ResNet3D18, extract_tumor_crop
from ml.models.siamese3d import SiameseDelta3D
from ml.models.survival import CoxPHSurvival, concordance_index


def test_resnet3d_siamese_fusion_and_gradcam(tmp_path):
    vol = np.random.default_rng(1).normal(size=(32, 32, 32)).astype(np.float32)
    msk = np.zeros((32, 32, 32), dtype=np.int16)
    msk[10:20, 10:20, 10:20] = 3

    crop = extract_tumor_crop([vol, vol, vol, vol], mask=msk, crop_size=(32, 32, 32))
    assert crop.shape == (4, 32, 32, 32)
    x = torch.from_numpy(crop)[None]  # [1, 4, 32, 32, 32]

    resnet = ResNet3D18(in_channels=4, proj_dim=32)
    assert resnet(x).shape == (1,)
    assert resnet.forward_features(x).shape == (1, 512)

    cam = GradCAM3D(resnet, resnet.layer4)
    heat = cam(x)
    cam.close()
    assert heat.shape == (32, 32, 32) and 0.0 <= float(heat.min()) <= float(heat.max()) <= 1.0

    ref_nii = tmp_path / "ref.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(ref_nii))
    hm_path = save_heatmap_nifti(heat, ref_nii, tmp_path / "gradcam.nii.gz")
    assert hm_path.is_file() and nib.load(str(hm_path)).shape == (32, 32, 32)

    siamese = SiameseDelta3D(resnet, d_enc=512, d_out=32)
    out_sia = siamese(x, x, torch.tensor([60.0]), torch.tensor([1.0]))
    out_noprior = siamese(torch.zeros_like(x), x, torch.tensor([0.0]), torch.tensor([0.0]))
    assert out_sia.shape == (1,) and out_noprior.shape == (1,)

    for mode in ("concat", "gated"):
        fus = MultimodalFusion({"mri": 32, "clin": 8}, d=16, mode=mode, p_drop_branch=0.2)
        fus.train()
        logits = fus(
            {"mri": torch.randn(3, 32), "clin": torch.randn(3, 8)},
            {"mri": torch.tensor([1, 0, 1]), "clin": torch.tensor([1, 1, 0])},
        )
        assert logits.shape == (3,)

    lf = LateFusionStacker().fit(np.array([[0.2, 0.3], [0.8, 0.7], [0.1, 0.2], [0.9, 0.8]]), np.array([0, 1, 0, 1]))
    assert lf.predict_proba(np.array([[0.7, 0.8]])).shape == (1,)


def test_survival_cox_and_cindex():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 4))
    risk_true = 1.5 * X[:, 0] - 0.8 * X[:, 1]
    t = np.exp(-0.5 * risk_true) * 200.0
    e = rng.random(40) > 0.25
    m = CoxPHSurvival(l2=0.5).fit(X, e, t)
    c = concordance_index(e, t, m.predict_risk(X))
    assert c > 0.75
    p183 = m.predict_event_prob_at(X, horizon_days=183.0)
    assert p183.shape == (40,) and np.all((p183 >= 0.0) & (p183 <= 1.0))
