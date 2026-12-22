"""Closest-triangle SDF and its spatial derivative for contact repair.

The object passed by the retargeter is already in the robot frame. Numerical
work is performed in centered coordinates. Distances are positive outside.
No change to the rendered mesh, collision geometry or robot poses is needed.
"""

from __future__ import annotations
import numpy as np
import warp as wp
from omnihoi.utils.mesh_projection import _project


class TriangleObjectSDF:
    def __init__(self, mesh, device="cuda"):
        wp.init()
        vertices = np.asarray(mesh.vertices, np.float64)
        faces = np.array(mesh.faces, dtype=np.int32, order="C", copy=True)
        if not len(faces) or not np.isfinite(vertices).all():
            raise ValueError("invalid object mesh")
        self.origin = vertices.mean(0)
        xyz = vertices - self.origin
        a, b, c = xyz[faces].transpose(1, 0, 2)
        if np.sum(a * np.cross(b, c)) < 0:
            faces[:, [1, 2]] = faces[:, [2, 1]]
        # On short triangle lists, a direct double-precision projection
        # avoids loss of precision on extremely long, narrow planar faces.
        self.small = (xyz, faces.astype(np.int64)) if len(faces) < 64 else None
        self.device = wp.get_device(device)
        self.v = wp.array(xyz.astype(np.float32), dtype=wp.vec3, device=self.device)
        self.f = wp.array(faces.ravel(), dtype=wp.int32, device=self.device)
        self.mesh = wp.Mesh(points=self.v, indices=self.f, support_winding_number=True)
        self.scratch = {}
        self.inv = np.eye(4)

    def set_pose(self, T):
        self.inv = np.linalg.inv(np.asarray(T, np.float64))

    def query(self, points, gradient):
        p = np.atleast_2d(np.asarray(points, np.float64))
        if p.shape[1] != 3:
            raise ValueError("expected 3D samples")
        if not len(p):
            return np.zeros(0), np.zeros((0, 3)) if gradient else None
        R = self.inv[:3, :3]
        x = p @ R.T + (self.inv[:3, 3] - self.origin)
        n = len(x)
        if n in self.scratch:
            samples, nearest, sign = self.scratch[n]
            samples.assign(x.astype(np.float32))
        else:
            samples = wp.array(x.astype(np.float32), dtype=wp.vec3, device=self.device)
            nearest = wp.empty(n, dtype=wp.vec3, device=self.device)
            sign = wp.empty(n, dtype=wp.float32, device=self.device)
            # Only the full dense surface and anchors are repeated large
            # allocations. Do not accumulate a cache of active set sizes.
            if n >= 2048 and len(self.scratch) < 3:
                self.scratch[n] = samples, nearest, sign
        wp.launch(_project, dim=n, inputs=[self.mesh.id, samples, nearest, sign, 1], device=self.device)
        if self.small is not None:
            import igl

            _, _, cp = igl.point_mesh_squared_distance(x, *self.small)
            diff = x - cp
        else:
            diff = x - nearest.numpy()
        d = np.sqrt(np.einsum("ij,ij->i", diff, diff)) * sign.numpy()
        if not np.isfinite(d).all():
            raise ValueError("nonfinite mesh distance")
        if not gradient:
            return d, None
        direction = np.divide(diff, d[:, None], out=np.zeros_like(diff), where=np.abs(d[:, None]) > 1.0e-9)
        return d, direction @ R

    def phi(self, points):
        return self.query(points, False)[0]

    def phi_and_grad(self, points, h=1.0e-4):
        return self.query(points, True)
