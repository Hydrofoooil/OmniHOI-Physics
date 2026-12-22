"""CropSpec: the crop transform, saved to disk and used for every full<->crop
pixel conversion. Nobody converts coordinates outside this module.

Definition: integer window [x0, x0+w) x [y0, y0+h) in the full image, then a
uniform resize by `scale` to (out_w, out_h). All target-bundle rasters and
keypoints live in the crop frame.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CropSpec:
    x0: int
    y0: int
    w: int
    h: int
    scale: float
    full_w: int
    full_h: int

    @property
    def out_w(self) -> int:
        return int(round(self.w * self.scale))

    @property
    def out_h(self) -> int:
        return int(round(self.h * self.scale))

    def full_to_crop(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        return (uv - np.array([self.x0, self.y0])) * self.scale

    def crop_to_full(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        return uv / self.scale + np.array([self.x0, self.y0])

    def K_crop(self, K_full: np.ndarray) -> np.ndarray:
        """Intrinsics valid in the crop frame (crop then uniform resize)."""
        K = np.asarray(K_full, dtype=np.float64).copy()
        K[0, 0] *= self.scale
        K[1, 1] *= self.scale
        K[0, 2] = (K[0, 2] - self.x0) * self.scale
        K[1, 2] = (K[1, 2] - self.y0) * self.scale
        return K

    def apply_to_image(self, img: np.ndarray, interpolation=None) -> np.ndarray:
        import cv2

        if interpolation is None:
            interpolation = cv2.INTER_LINEAR
        patch = img[self.y0 : self.y0 + self.h, self.x0 : self.x0 + self.w]
        return cv2.resize(patch, (self.out_w, self.out_h), interpolation=interpolation)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)


def make_crop(
    boxes_xyxy: np.ndarray, full_w: int, full_h: int, margin_frac: float, target_size: int
) -> CropSpec:
    """Union of boxes + margin, clamped to the image, resized to target_size."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    x1, y1 = boxes[:, 0].min(), boxes[:, 1].min()
    x2, y2 = boxes[:, 2].max(), boxes[:, 3].max()
    diag = float(np.hypot(x2 - x1, y2 - y1))
    m = margin_frac * diag
    x0 = max(0, int(np.floor(x1 - m)))
    y0 = max(0, int(np.floor(y1 - m)))
    x3 = min(full_w, int(np.ceil(x2 + m)))
    y3 = min(full_h, int(np.ceil(y2 + m)))
    w, h = x3 - x0, y3 - y0
    scale = target_size / max(w, h)
    return CropSpec(x0=x0, y0=y0, w=w, h=h, scale=scale, full_w=full_w, full_h=full_h)
