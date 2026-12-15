"""MoGe-2 depth prior with a whitened low-rank log-depth basis.

Besides the metric depth, this extractor stores the features that enter the last
1x1 convolution of MoGe-2's points head. With the model's ``exp`` remap the
predicted z channel is ``log z_raw = w^T f + b``, so a per-image linear
correction of those features is (to first order) a linear correction of
log-depth. The features are pooled to a coarse grid, centred, and whitened per
image (PCA, unit variance per direction). All directions are stored sorted by
decreasing variance, so any rank r can be used later by taking the first r.
"""

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from mpsfm.extraction.base_model import BaseModel


def whiten(features: torch.Tensor):
    """PCA-whiten ``[C, h, w]`` features. Returns ``[C, h, w]`` directions and eigenvalues (descending)."""
    channels, height, width = features.shape
    flat = features.reshape(channels, -1).double()
    centered = flat - flat.mean(dim=1, keepdim=True)
    covariance = centered @ centered.T / centered.shape[1]
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    eigenvalues, eigenvectors = eigenvalues.flip(0), eigenvectors.flip(1)
    eigenvalues = eigenvalues.clamp_min(1e-12)
    whitened = (eigenvectors / eigenvalues.sqrt()).T @ centered
    return whitened.float().reshape(channels, height, width), eigenvalues.float()


class MoGe2(BaseModel):
    default_conf = {
        "return_types": ["depth", "valid", "basis", "basis_eigenvalues"],
        "model_name": "Ruicheng/moge-2-vitl-normal",
        "revision": "cb0e8bbd6b1e243589717c78e750b1ba4c093acf",  # Hugging Face revision of model.pt
        "resolution_level": 9,
        "max_size": 1536,  # long side of the network input (and stored depth)
        "basis_size": 320,  # long side of the stored basis grid
        "use_known_fov": True,
        "use_fp16": True,
        "require_download": False,
    }
    name = "moge2"

    def _init(self, conf):
        from moge.model.v2 import MoGeModel

        self.model = MoGeModel.from_pretrained(self.conf.model_name, revision=self.conf.revision).cuda().eval()
        assert self.model.remap_output == "exp", "basis assumes log-linear depth output"
        self._features = []
        self.model.points_head.output_blocks[-1].register_forward_hook(
            lambda module, inputs, output: self._features.append(inputs[0].detach())
        )

    def _forward(self, data):
        image = data["image"]
        height, width = image.shape[:2]
        scale = min(1.0, self.conf.max_size / max(height, width))
        if scale < 1:
            image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(image).cuda().permute(2, 0, 1).float() / 255

        fov_x = None
        if self.conf.use_known_fov and "intrinsics" in data:
            fx = float(data["intrinsics"][0])
            fov_x = math.degrees(2 * math.atan(width / (2 * fx)))

        self._features.clear()
        out = self.model.infer(
            tensor, resolution_level=self.conf.resolution_level, fov_x=fov_x, use_fp16=self.conf.use_fp16
        )
        assert len(self._features) == 1
        features = self._features.pop()[0].float()  # [32, h, w]

        depth = out["depth"]
        valid = out["mask"] & torch.isfinite(depth) & (depth > 0)
        depth = torch.where(valid, depth, torch.zeros_like(depth))

        fh, fw = features.shape[-2:]
        bscale = min(1.0, self.conf.basis_size / max(fh, fw))
        grid = (max(1, round(fh * bscale)), max(1, round(fw * bscale)))
        pooled = F.adaptive_avg_pool2d(features[None], grid)[0]
        basis, eigenvalues = whiten(pooled)

        result = {
            "depth": depth.cpu().numpy().astype(np.float32),
            "valid": valid.cpu().numpy(),
            "basis": basis.cpu().numpy().astype(np.float16),
            "basis_eigenvalues": eigenvalues.cpu().numpy(),
        }
        if "normals" in self.conf.return_types and "normal" in out:
            result["normals"] = out["normal"].cpu().numpy().astype(np.float32)
        return {k: v for k, v in result.items() if k in self.conf.return_types}
