"""Positive area quadrature on the MANO finger surface.

Each finger indicator is linearly interpolated across boundary triangles.
The contributions to the full-surface integrals then sum exactly to the
area outside the wrist-driven palm. Palmar-side attraction still uses only
unambiguous pad faces.
"""

from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch


def triangle_rule(rule="interior"):
    if rule == "boundary":
        # Symmetric degree-three formula with vertices, edge midpoints
        # and the barycenter. A narrow edge crossing can be missed when
        # all evaluation points are strictly interior.
        corners = np.eye(3)
        midpoints = 0.5 * (1.0 - corners)
        return (
            np.vstack((corners, midpoints, np.ones((1, 3)) / 3.0)),
            np.array([1.0 / 20] * 3 + [2.0 / 15] * 3 + [9.0 / 20]),
        )
    if rule == "composite":
        # Apply the same three-point rule as the baseline to four equal
        # subtriangles. This leaves the area and the five masks unchanged.
        pts = np.eye(3)
        mid = 0.5 * (1.0 - pts)
        faces = np.stack([pts, np.roll(mid, -1, axis=0), np.roll(mid, 1, axis=0)], axis=1)
        sub = np.concatenate([faces, mid[None]], axis=0)
        bary = pts * 0.5 + 1.0 / 6
        return (bary @ sub).reshape(-1, 3), np.full(12, 1.0 / 12.0)
    if rule != "interior":
        raise ValueError(f"unknown surface quadrature {rule}")
    a, b = 0.059715871789770, 0.797426985353087
    x, y = (1.0 - a) * 0.5, (1.0 - b) * 0.5
    points = np.array(
        [[1 / 3, 1 / 3, 1 / 3], [a, x, x], [x, a, x], [x, x, a], [b, y, y], [y, b, y], [y, y, b]]
    )
    weights = np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3)
    return points, weights


@lru_cache(maxsize=4)
def chain_vertex_labels(mano_data_dir):
    """Partition the five wrist-to-tip chains on the rest surface.

    Preserve every digit label. Assign otherwise-unowned metacarpal and
    wrist vertices to their closest wrist-to-MCP segment, computed once
    in the template pose. Mirroring the hand preserves distances and IDs.
    There is no attraction on these extended supports or on the wrist cap.
    """
    import smplx
    from .losses_selfpen import vertex_finger_labels, _point_segment_distance

    model = smplx.MANOLayer(model_path=mano_data_dir, is_rhand=True, use_pca=False)
    eye = torch.eye(3)[None, None]
    out = model(betas=torch.zeros(1, 10), global_orient=eye, hand_pose=eye.repeat(1, 15, 1, 1))
    verts, joints = out.vertices[0].detach(), out.joints[0].detach()
    dist = _point_segment_distance(verts, joints[:1].expand(5, -1), joints[[13, 1, 4, 10, 7]])
    labels = vertex_finger_labels(mano_data_dir)
    return np.where(labels < 0, dist.argmin(1).numpy(), labels)


class FingerQuadrature:
    def __init__(self, faces, mano_data_dir, device, *, full_chain=False, rule="interior"):
        from .losses_physics import pad_side_vertices
        from .losses_selfpen import vertex_finger_labels

        f = faces.detach().cpu().numpy().astype(np.int64)
        digit_labels = vertex_finger_labels(mano_data_dir)[f]
        labels = chain_vertex_labels(mano_data_dir)[f] if full_chain else digit_labels
        votes = (labels[:, :, None] == np.arange(5)).sum(1)
        self.face_digit = torch.as_tensor(
            np.where(votes.max(1) >= 2, votes.argmax(1), -1), device=device, dtype=torch.long
        )
        pad = pad_side_vertices(mano_data_dir)[f].all(1)
        bary, weight = triangle_rule(rule)
        fid, alpha, digit, keep = [], [], [], []
        for d in range(5):
            membership = labels == d
            idx = np.flatnonzero(membership.any(1))
            fid.extend(idx)
            alpha.extend((membership[idx] @ bary.T) * weight)
            digit.extend([d] * len(idx))
            keep.extend(pad[idx] & (digit_labels[idx] == d).all(1))
        self.faces = torch.as_tensor(f[fid], dtype=torch.long, device=device)
        self.bary = torch.as_tensor(bary, dtype=torch.float32, device=device)
        self.alpha = torch.as_tensor(np.array(alpha), dtype=torch.float32, device=device)
        self.ids = torch.as_tensor(digit, dtype=torch.long, device=device).repeat_interleave(len(bary))
        self.pad = torch.as_tensor(keep, dtype=torch.bool, device=device).repeat_interleave(len(bary))

    def __call__(self, verts):
        tri = verts[self.faces]
        points = (self.bary @ tri).reshape(-1, 3)
        area = 0.5 * torch.linalg.vector_norm(
            torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), dim=-1
        )
        return points, (area[:, None] * self.alpha).flatten()

    def metadata(self, device):
        return self.ids, self.pad


class ExactSDF:
    """Evaluate the same Kaolin point-to-surface SDF directly on moving queries.

    Use a fixed mesh, avoiding grid blur across thin walls and zero gradients
    outside the stored volume. Sign tests have no derivative. The squared
    distance backpropagates through the actual closest face/edge/vertex.
    """

    def __init__(self, vertices, faces, device):
        self.v = torch.as_tensor(vertices, device=device, dtype=torch.float32).contiguous()
        self.f = torch.as_tensor(faces, device=device, dtype=torch.long).contiguous()
        self.tri = self.v[self.f][None].contiguous()

    def __call__(self, points):
        from kaolin.ops.mesh import check_sign
        from kaolin.metrics.trianglemesh import point_to_mesh_distance

        x = points[None].contiguous()
        with torch.no_grad():
            inside = check_sign(self.v[None], self.f, x.detach())[0]
        square, _, _ = point_to_mesh_distance(x, self.tri)
        d = torch.sqrt(square[0].clamp_min(1.0e-16))
        return torch.where(inside, -d, d)
