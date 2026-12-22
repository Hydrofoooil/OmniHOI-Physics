"""Triangle-level discretization of MANO self-penetration, including folds.

The contact set is held fixed during differentiation. For two intersecting
facets, separation through either outward halfspace is sufficient. Optimize
the smaller of those two plane displacements (metres). This also detects
same-digit intersections, which part/capsule-based checks omit by design.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class TriangleSelfPenetration(nn.Module):
    def __init__(self, faces, mode="triangle"):
        from igl.copyleft.cgal import remesh_self_intersections

        super().__init__()
        self.query = remesh_self_intersections
        self.connectivity = np.ascontiguousarray(faces.detach().cpu(), dtype=np.int64)
        self.register_buffer("faces", torch.from_numpy(self.connectivity))
        self.winding = None
        self.mode = mode

    @staticmethod
    def displacement(plane, other):
        normal = torch.linalg.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0])
        unit = torch.nn.functional.normalize(normal, dim=-1, eps=1.0e-12)
        # A minimum over the three vertices suffices by linearity over the face.
        signed = ((other - plane[:, 0:1]) * unit[:, None]).sum(-1)
        return torch.relu(-signed.amin(dim=1))

    def forward(self, vertices):
        v = np.ascontiguousarray(vertices.detach().cpu(), dtype=np.float64)
        if self.winding is None:
            # Center before taking the volume because the wrist is open.
            tri = (v - v.mean(0))[self.connectivity]
            vol = (tri[:, 0] * np.cross(tri[:, 1], tri[:, 2])).sum()
            self.winding = 1 if vol > 0 else -1
        pairs = self.query(v, self.connectivity, detect_only=True)[2]
        n = vertices.new_tensor(len(pairs), dtype=torch.long)
        if len(pairs) == 0:
            zero = vertices.sum() * 0.0
            return zero, n, zero.detach()
        ids = torch.as_tensor(pairs, dtype=torch.long, device=vertices.device)
        triangles = vertices[self.faces[ids]]
        if self.winding < 0:
            triangles = triangles.flip(-2)
        x, y = triangles.unbind(1)
        if self.mode != "triangle":
            # A contact normal must push both incident sheets to their
            # exterior. Freeze it while differentiating the support gap so
            # rotating a triangle alone can't turn off this normal force.
            def normal(tri):
                n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                return torch.nn.functional.normalize(n, dim=-1, eps=1.0e-10)

            nx, ny = normal(x.detach()), normal(y.detach())
            axis = torch.nn.functional.normalize(nx - ny, dim=-1, eps=1.0e-7)
            axis = torch.where(((axis * nx).sum(-1) > 0.05)[:, None], axis, nx)

            def gap(axis):
                return torch.relu(
                    ((x * axis[:, None]).sum(-1)).amax(1) - ((y * axis[:, None]).sum(-1)).amin(1)
                )

            if self.mode == "bisector":
                depth = gap(axis)
            elif self.mode == "tangent":
                depth = torch.minimum(gap(nx), gap(-ny))
            else:
                raise ValueError(self.mode)
            # Fixed support size, including a small per-pair barrier at
            # tangency. Exact non-intersecting surfaces have zero cost.
            cost = torch.linalg.vector_norm(depth + 0.00025) / 4.0
            return cost, n, depth.detach().max() * 1000.0
        depth = torch.minimum(self.displacement(x, y), self.displacement(y, x))
        # A fixed denominator avoids rewarding an increase in the number of
        # contacts. Include a small sub-voxel margin for near-tangent events.
        cost = torch.linalg.vector_norm(depth + 1.0e-4) / 4.0
        return cost, n, depth.detach().max() * 1000.0
