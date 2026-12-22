"""A submillimetre buffer for the existing self-penetration regularizer.

Each vertex or edge midpoint can approach the interior of another triangle.
Closest-point barycentrics are discrete correspondences, fixed for one Adam
iteration. Exact intersecting pairs are still tested, including folded edges
where there is no penetrating vertex. No per-object geometry is involved.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree
from .self_triangles import TriangleSelfPenetration


class BufferedTriangles(TriangleSelfPenetration):
    def __init__(self, faces, margin=0.0004):
        super().__init__(faces)
        self.margin = float(margin)
        f = self.connectivity
        edges = np.unique(np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
        v = np.arange(f.max() + 1)
        self.src = np.concatenate([np.stack([v, v], axis=-1), edges])
        self.register_buffer("probe_ids", torch.from_numpy(self.src))
        self.register_buffer("edge_ids", torch.from_numpy(edges))

    @staticmethod
    def dots(x, y):
        return np.einsum("ij,ij->i", x, y)

    def corresponding(self, v):
        f = self.connectivity
        t = v[f]
        u = t[:, 1] - t[:, 0]
        w = t[:, 2] - t[:, 0]
        n = np.cross(u, w)
        nv = np.zeros_like(v)
        for k in range(3):
            np.add.at(nv, f[:, k], n)
        n *= self.winding / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-14)
        qp = v[self.src].mean(1)
        nq = nv[self.src].sum(1)
        nq *= self.winding / np.maximum(np.linalg.norm(nq, axis=1, keepdims=True), 1.0e-14)
        c = t.mean(1)
        # Bound every triangle by its circum-ball about the centroid.
        radius = np.max(np.linalg.norm(t - c[:, None], axis=2), axis=1)
        pairs = cKDTree(c).query_ball_tree(cKDTree(qp), r=self.margin + min(0.012, np.max(radius)))
        idx = np.repeat(np.arange(len(c)), np.fromiter(map(len, pairs), int))
        src = np.concatenate(pairs).astype(int)
        valid = self.dots(n[idx], nq[src]) < -0.35
        idx, src = idx[valid], src[valid]
        incident = (f[idx, :, None] == self.src[src, None, :]).any(axis=(1, 2))
        idx, src = idx[~incident], src[~incident]
        d = qp[src] - t[idx, 0]
        h = self.dots(d, n[idx])
        # Restrict the buffer to the exterior, apart from very shallow
        # new intersections. Deep penetrations are handled by the parent.
        good = (h < self.margin) & (h > -self.margin)
        idx, src, d = idx[good], src[good], d[good]
        uu, ww, uw = self.dots(u[idx], u[idx]), self.dots(w[idx], w[idx]), self.dots(u[idx], w[idx])
        du, dw = self.dots(d, u[idx]), self.dots(d, w[idx])
        det = np.maximum(uu * ww - uw**2, 1.0e-23)
        a, b = (du * ww - dw * uw) / det, (dw * uu - du * uw) / det
        inside = (a >= 0.0) & (b >= 0.0) & (a + b <= 1.0)
        return src[inside], idx[inside]

    def forward(self, vertices):
        primary, count, maximum = super().forward(vertices)
        v = np.ascontiguousarray(vertices.detach().cpu(), dtype=np.float64)
        src, idx = self.corresponding(v)
        if not len(src):
            return primary, count, maximum
        p = vertices[self.probe_ids[torch.as_tensor(src, device=vertices.device)]].mean(1)
        tri = vertices[self.faces[torch.as_tensor(idx, device=vertices.device)]]
        n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n = self.winding * torch.nn.functional.normalize(n, dim=-1, eps=1.0e-12)
        gap = ((p - tri[:, 0]) * n).sum(-1)
        near = torch.linalg.vector_norm(torch.relu(self.margin - gap))
        return primary + 0.33 * near, count, maximum
