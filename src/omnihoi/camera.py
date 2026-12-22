"""Camera math: the only implementation of quaternion/projection conventions.

Conventions (match v2p's record.json, verified against D_composite):
  - quaternions are (w, x, y, z)
  - record.json's camera.quat_wxyz_ros is the OpenCV optical frame
    (z-forward, x-right, y-down) camera-to-world rotation R_wc
  - world frame: USD stage, z-up, meters
  - the whole estimator works in the OpenCV *camera frame*; world coords are
    only touched at import (object -> cam) and export (hand -> world),
    because world offsets are ~24 m and everything downstream is float32.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def quat_wxyz_to_R(q) -> np.ndarray:
    """Rotation matrix from a (w, x, y, z) quaternion (column-vector convention)."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def project_points(K: np.ndarray, pts_cam: np.ndarray) -> np.ndarray:
    """Project Nx3 OpenCV-camera-frame points with 3x3 K -> Nx2 pixels."""
    pts_cam = np.asarray(pts_cam, dtype=np.float64)
    uvw = (K @ pts_cam.T).T
    return uvw[:, :2] / uvw[:, 2:3]


def backproject_depth(K: np.ndarray, uv: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pixels (N,2) + depth (N,) -> camera-frame points (N,3), along sim K rays."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (uv[:, 0] - cx) / fx * z
    y = (uv[:, 1] - cy) / fy * z
    return np.stack([x, y, z], axis=1)


@dataclass(frozen=True)
class CameraParameters:
    """Camera pose and intrinsics from record.json."""

    R_wc: np.ndarray  # (3,3) camera-to-world rotation, OpenCV optical frame
    p_cam: np.ndarray  # (3,) camera position in world, meters
    K: np.ndarray  # (3,3) intrinsics, pixels
    width: int
    height: int

    def world_to_cam(self, pts_world: np.ndarray) -> np.ndarray:
        return (np.asarray(pts_world, dtype=np.float64) - self.p_cam) @ self.R_wc

    def cam_to_world(self, pts_cam: np.ndarray) -> np.ndarray:
        return np.asarray(pts_cam, dtype=np.float64) @ self.R_wc.T + self.p_cam

    @property
    def T_world_from_camera(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R_wc
        T[:3, 3] = self.p_cam
        return T

    @property
    def T_camera_from_world(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R_wc.T
        T[:3, 3] = -self.R_wc.T @ self.p_cam
        return T
