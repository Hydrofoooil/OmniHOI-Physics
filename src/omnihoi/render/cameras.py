"""pytorch3d camera construction for the OpenCV working frame.

Everything downstream lives in the OpenCV camera frame, so the extrinsics are
identity — only K and the image size vary (full frame vs crop frame). The
ledger check pins this construction against a CPU fillPoly reference once;
after that every renderer (hard depth, soft sil) must build cameras here.
"""

from __future__ import annotations

import numpy as np
import torch


def make_cameras(K: np.ndarray, image_hw: tuple[int, int], device="cpu"):
    from pytorch3d.utils import cameras_from_opencv_projection

    H, W = image_hw
    R = torch.eye(3, dtype=torch.float32)[None]
    tvec = torch.zeros(1, 3, dtype=torch.float32)
    # pytorch3d (0.7.9) samples pixel i at screen coordinate i+0.5 but
    # cameras_from_opencv_projection copies K verbatim, i.e. it treats OpenCV
    # (u,v) as corner-origin. OpenCV's convention puts pixel i's center AT i,
    # so shift the principal point by +0.5 px; the ledger square test asserts
    # this (a point at u=301.0 must land on pixel 301's sample).
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    camera_matrix = torch.as_tensor(K, dtype=torch.float32)[None]
    image_size = torch.tensor([[H, W]], dtype=torch.float32)
    return cameras_from_opencv_projection(R, tvec, camera_matrix, image_size).to(device)
