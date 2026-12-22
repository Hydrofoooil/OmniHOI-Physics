"""Signed distances at moving samples, on a fixed reconstructed mesh.

The mesh and its tree live for one refinement. Nearest triangles and signs
are discrete choices. Holding the closest point fixed in the backward pass
gives the distance gradient almost everywhere, including on edge and vertex
Voronoi cells. Keeping the tree in local coordinates avoids large offsets
due to depth or camera translation. No gradient to the object is required.
"""

from __future__ import annotations
import numpy as np
import torch
import warp as wp


from omnihoi.utils.mesh_projection import _project


class MeshSDF:
    def __init__(self, vertices, faces, device="cuda", winding=True):
        wp.init()
        v = np.asarray(vertices, np.float64)
        f = np.array(faces, dtype=np.int32, order="C", copy=True)
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError("nonfinite or empty object surface")
        if not f.size or f.ndim != 2 or f.shape[1] != 3 or f.min() < 0 or f.max() >= len(v):
            raise ValueError("unexpected object triangulation")
        ref = v.mean(0)
        if winding:
            a, b, c = (v - ref)[f].transpose(1, 0, 2)
            if (a * np.cross(b, c)).sum() < 0:
                f[:, [1, 2]] = f[:, [2, 1]]
        self.origin = torch.as_tensor(ref, device=device, dtype=torch.float32)
        self.v = torch.as_tensor(v - ref, device=device, dtype=torch.float32).contiguous()
        self.f = torch.as_tensor(f.reshape(-1), device=device, dtype=torch.int32).contiguous()
        self.device = wp.device_from_torch(self.origin.device)
        self.winding = bool(winding)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.origin.device))):
            self.mesh = wp.Mesh(
                points=wp.from_torch(self.v, dtype=wp.vec3),
                indices=wp.from_torch(self.f, dtype=wp.int32),
                support_winding_number=self.winding,
            )

    def __call__(self, points):
        if points.ndim != 2 or points.shape[1] != 3 or points.device != self.origin.device:
            raise ValueError("expected 3D points on mesh device")
        if points.shape[0] == 0:
            return points.sum(dim=-1)
        x = (points - self.origin).float().contiguous()
        closest = torch.empty_like(x)
        sign = torch.empty(len(x), device=x.device, dtype=x.dtype)
        stream = wp.stream_from_torch(torch.cuda.current_stream(x.device))
        wp.launch(
            _project,
            len(x),
            inputs=[
                self.mesh.id,
                wp.from_torch(x.detach(), dtype=wp.vec3),
                wp.from_torch(closest, dtype=wp.vec3),
                wp.from_torch(sign),
                int(self.winding),
            ],
            device=self.device,
            stream=stream,
        )
        return torch.linalg.vector_norm(x - closest, dim=-1) * sign
