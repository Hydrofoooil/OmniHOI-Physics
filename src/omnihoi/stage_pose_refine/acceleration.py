"""Crop-frame rendering for formal Stage 5.

Stage 5 renders only an aspect-preserving crop around the hand mask and the
hand's projection.  The ordinal pack is built on the full image first and then
sliced, the camera principal point shifts by the crop origin, and the soft
rasterizer's sigma is rescaled so the crop reproduces the full image's pixel
weights.  A hand that approaches the crop border (the guard band) raises
``Stage5ROIOverflow`` and is rerun on the full image.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Stage5ROI:
    x0: int
    y0: int
    x1: int
    y1: int
    full_width: int
    full_height: int
    guard_px: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def slices(self):
        return slice(self.y0, self.y1), slice(self.x0, self.x1)

    @property
    def soft_sigma_scale(self) -> float:
        """Squared NDC scale preserving full-image soft-raster weights."""
        x_scale = self.full_width / self.width
        y_scale = self.full_height / self.height
        return (0.5 * (x_scale + y_scale)) ** 2

    @property
    def is_full_image(self) -> bool:
        return self.x0 == 0 and self.y0 == 0 and self.x1 == self.full_width and self.y1 == self.full_height


class Stage5ROIOverflow(RuntimeError):
    """The hand left the crop's guarded projection envelope."""


def _project(verts_cam: torch.Tensor, K: np.ndarray) -> torch.Tensor:
    K_t = torch.as_tensor(K, dtype=verts_cam.dtype, device=verts_cam.device)
    uvw = verts_cam @ K_t.T
    if bool((uvw[..., 2] <= 0).any()):
        raise Stage5ROIOverflow("Stage 5 hand has a vertex behind the camera")
    return uvw[..., :2] / uvw[..., 2:3]


def build_stage5_roi(
    mask: np.ndarray,
    verts_cam: torch.Tensor,
    K: np.ndarray,
    margin_px: int,
    guard_px: int,
    alignment: int = 1,
) -> Stage5ROI:
    """Cover mask/projection and preserve the full image's aspect ratio.

    PyTorch3D stores soft-raster distances in squared NDC units. Keeping the
    crop aspect ratio equal to the full image lets one scalar sigma rescaling
    reproduce the original pixel weights instead of changing the objective.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("Stage 5 ROI needs a non-empty 2D hand mask")
    if margin_px < 0 or guard_px < 0 or guard_px >= margin_px:
        raise ValueError("Stage 5 ROI needs 0 <= guard < margin")
    if alignment <= 0:
        raise ValueError("Stage 5 ROI alignment must be positive")
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    uv = _project(verts_cam.detach(), K).reshape(-1, 2).cpu().numpy()
    min_x = min(float(xs.min()), float(uv[:, 0].min())) - margin_px
    max_x = max(float(xs.max() + 1), float(uv[:, 0].max())) + margin_px
    min_y = min(float(ys.min()), float(uv[:, 1].min())) - margin_px
    max_y = max(float(ys.max() + 1), float(uv[:, 1].max())) + margin_px
    base_x0 = max(0, int(math.floor(min_x / alignment)) * alignment)
    base_y0 = max(0, int(math.floor(min_y / alignment)) * alignment)
    base_x1 = min(width, int(math.ceil(max_x / alignment)) * alignment)
    base_y1 = min(height, int(math.ceil(max_y / alignment)) * alignment)
    if base_x1 <= base_x0 or base_y1 <= base_y0:
        raise ValueError("Stage 5 ROI is empty")

    crop_width = base_x1 - base_x0
    crop_height = base_y1 - base_y0
    aspect = width / height
    if crop_width / crop_height < aspect:
        crop_width = max(crop_width, int(round(crop_height * aspect)))
    else:
        crop_height = max(crop_height, int(round(crop_width / aspect)))
    if crop_width >= width or crop_height >= height:
        return full_image_roi(mask.shape)

    def place_interval(low: int, high: int, size: int, limit: int):
        center = 0.5 * (low + high)
        start = int(round(center - 0.5 * size))
        start = min(start, low)
        start = max(start, high - size)
        start = min(max(start, 0), limit - size)
        if start > low or start + size < high:
            raise RuntimeError("failed to place aspect-preserving Stage 5 ROI")
        return start, start + size

    x0, x1 = place_interval(base_x0, base_x1, crop_width, width)
    y0, y1 = place_interval(base_y0, base_y1, crop_height, height)
    return Stage5ROI(x0, y0, x1, y1, width, height, guard_px)


def full_image_roi(shape: tuple[int, int], guard_px: int = 0) -> Stage5ROI:
    height, width = shape
    return Stage5ROI(0, 0, width, height, width, height, guard_px)


def crop_camera_K(K: np.ndarray, roi: Stage5ROI) -> np.ndarray:
    cropped = np.asarray(K, dtype=np.float64).copy()
    cropped[0, 2] -= roi.x0
    cropped[1, 2] -= roi.y0
    return cropped


def crop_ordinal_pack(pack, roi: Stage5ROI):
    """Slice a pack built on the full image, preserving full-domain diagnostics."""
    if roi.is_full_image:
        return pack
    result = copy.copy(pack)
    ys, xs = roi.slices
    result.D_O = pack.D_O[ys, xs]
    result.domain = pack.domain[ys, xs]
    result.y = pack.y[ys, xs]
    return result


def assert_roi_contains(verts_cam: torch.Tensor, K: np.ndarray, roi: Stage5ROI) -> None:
    """Fail before rendering if the hand approaches the crop boundary."""
    if roi.is_full_image:
        return
    uv = _project(verts_cam.detach(), K)
    u, v = uv[..., 0], uv[..., 1]
    guard = roi.guard_px
    inside = (u >= roi.x0 + guard) & (u < roi.x1 - guard) & (v >= roi.y0 + guard) & (v < roi.y1 - guard)
    if not bool(inside.all()):
        raise Stage5ROIOverflow(
            f"hand projection left ROI [{roi.x0},{roi.y0},{roi.x1},{roi.y1}] with {guard}px guard"
        )
