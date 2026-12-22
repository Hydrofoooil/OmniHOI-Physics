"""Mesh-based self penetration, including vertices inside the overlap volume.

At a folded wrist or crossing between fingers the intersection contour alone
can have very shallow plane violations. Probing the winding number just
outside the skin distinguishes a truly internal vertex from an exterior one.
Use the closest exit on another surface sheet. Exact triangle intersections
are retained as an additional discretization, so erosion to an edge-only
overlap cannot disable the regularizer.
"""

from __future__ import annotations
import numpy as np
import torch
from .self_triangles import TriangleSelfPenetration
from .losses_physics import _WRIST_CLOSING_FACES


def orient_cap(faces, cap):
    edges = {(int(a), int(b)) for a, b in faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)}
    for a, b in cap[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2):
        if (a, b) in edges:
            return cap[:, ::-1].copy()
        if (b, a) in edges:
            return cap
    raise ValueError("Wrist cap does not match the given hand")


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def correspondences(vertices, faces, closed, sign, near):
    import igl
    from trimesh.triangles import closest_point, points_to_barycentric

    v = vertices - vertices.mean(0)
    t = v[closed]
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * sign
    vn = np.zeros_like(v)
    for i in range(3):
        np.add.at(vn, closed[:, i], normals)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1.0e-15)
    # Recenter the query for libigl's single-precision acceleration tree.
    w = sign * igl.fast_winding_number(v, closed, v + vn * 3.0e-5)
    active = np.flatnonzero(w > 0.55)
    if not len(active):
        return None
    normals = normals[: len(faces)]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-15)
    t = t[: len(faces)]
    c = t.mean(1)
    delta = v[active, None] - c[None]
    mask = (dot(delta, delta) < 0.020**2) & ~near[active]
    mask &= (vn[active] @ normals.T) < 0.05
    mask &= dot(delta, normals[None]) < 0.0
    i, j = np.nonzero(mask)
    if not len(i):
        return None
    closest = closest_point(t[j], v[active[i]])
    diff = closest - v[active[i]]
    dd = dot(diff, diff)
    # Reject tangential matches and the opposite wall of a narrow digit.
    valid = (dd < 0.012**2) & (dot(diff, normals[j]) > 0.15 * np.sqrt(dd))
    if not valid.any():
        return None
    eligible = np.flatnonzero(valid)
    sort = eligible[np.argsort(dd[eligible])]
    best = sort[np.unique(i[sort], return_index=True)[1]]
    bary = points_to_barycentric(t[j[best]], closest[best])
    src = active[i[best]]
    finite = np.isfinite(bary).all(1)
    return src[finite], j[best][finite], bary[finite]


class VolumeSelfPenetration(TriangleSelfPenetration):
    def __init__(self, faces):
        super().__init__(faces)
        f = self.connectivity
        self.closed = np.vstack([f, orient_cap(f, _WRIST_CLOSING_FACES)])
        one = np.eye(f.max() + 1, dtype=bool)
        for i in range(3):
            one[f[:, i], f[:, (i + 1) % 3]] = True
            one[f[:, i], f[:, (i - 1) % 3]] = True
        # Adjacent skin is an invalid exit, especially at a knuckle.
        self.near = one[:, f[:, 0]] | one[:, f[:, 1]] | one[:, f[:, 2]]

    def forward(self, vertices):
        contour, count, peak = super().forward(vertices)
        if not count:
            return contour, count, peak
        v = np.ascontiguousarray(vertices.detach().cpu(), dtype=np.float64)
        hits = correspondences(v, self.connectivity, self.closed, self.winding, self.near)
        if hits is None or not len(hits[0]):
            return contour, count, peak
        src, face, bary = hits
        ids = torch.as_tensor(src, device=vertices.device)
        tri = vertices[self.faces[torch.as_tensor(face, device=vertices.device)]]
        weights = vertices.new_tensor(bary)
        delta = vertices[ids] - (weights[..., None] * tri).sum(dim=1)
        inner = torch.linalg.vector_norm(delta) / 3.0
        depth = delta.detach().norm(dim=1).max() * 1000.0
        return contour + inner, count, torch.maximum(peak, depth)
