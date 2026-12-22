"""The object mesh of record.json posed into the camera frame, and its hard
depth/mask render (Stage 3's cloud window, Stage 5's ordinal object depth).
Everything OpenCV camera-frame, meters.
"""

from __future__ import annotations

import numpy as np
import torch

from omnihoi.io.record import CaptureRecord
from omnihoi.render.scene import hard_depth_mask


def load_object_cam(rec: CaptureRecord):
    """Object mesh transformed into the camera frame (the working frame)."""
    import trimesh

    mesh = trimesh.load(rec.obj_mesh_path, force="mesh", process=False)
    verts_obj = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    T = rec.T_obj_cam
    verts_cam = verts_obj @ T[:3, :3].T + T[:3, 3]
    return verts_cam, faces


def render_object(rec: CaptureRecord, K: np.ndarray, image_hw: tuple[int, int], device="cuda"):
    """Returns (depth +inf on background, mask) numpy arrays."""
    verts_cam, faces = load_object_cam(rec)
    depth, mask = hard_depth_mask(
        torch.as_tensor(verts_cam, dtype=torch.float32), torch.as_tensor(faces), K, image_hw, device=device
    )
    return (depth.cpu().numpy().astype(np.float32), mask.cpu().numpy().astype(np.uint8))


def project_object_bbox(rec: CaptureRecord) -> np.ndarray:
    """Full-frame xyxy bbox of the projected object (Stage 3's dense window)."""
    from omnihoi.camera import project_points

    verts_cam, _ = load_object_cam(rec)
    uv = project_points(rec.camera.K, verts_cam)
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])
