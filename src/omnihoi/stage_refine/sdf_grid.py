"""Differentiable signed-distance grid for an object mesh in camera space.

Kaolin supplies unsigned point-to-mesh distances and an inside/outside label.
The resulting grid is sampled with trilinear interpolation during grasp pose
optimisation. A shallow inward probe and an independent flood-fill check gate
whether the sign channel is trustworthy enough for the unified grasp well.
"""

from __future__ import annotations

import numpy as np
import torch


PROBE_DEPTH_M = 0.0005
PROBE_MIN_FRAC = 0.9
GRID_MAX_DISAGREE = 0.02


def grid_bounds(verts_cam: np.ndarray, margin_m: float, voxel_m: float):
    """Return per-axis bounds and counts with exactly cubic voxels."""
    if margin_m <= 0 or voxel_m <= 0:
        raise ValueError("margin_m and voxel_m must be positive")
    verts = np.asarray(verts_cam, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise ValueError(f"verts_cam must be finite (N,3), got {verts.shape}")
    lo = verts.min(0) - margin_m
    hi = verts.max(0) + margin_m
    counts = np.maximum(2, np.ceil((hi - lo) / voxel_m).astype(np.int64) + 1)
    hi = lo + (counts - 1) * voxel_m
    return lo, hi, counts


def build_sdf_grid(
    verts_cam: np.ndarray, faces: np.ndarray, voxel_m: float, margin_m: float, device: str = "cuda"
) -> dict:
    """Build a cubic object SDF grid and report whether its sign is trusted."""
    from kaolin.metrics.trianglemesh import point_to_mesh_distance
    from kaolin.ops.mesh import check_sign, index_vertices_by_faces

    verts_np = np.asarray(verts_cam, dtype=np.float64)
    faces_np = np.asarray(faces, dtype=np.int64)
    if faces_np.ndim != 2 or faces_np.shape[1] != 3:
        raise ValueError(f"faces must have shape (F,3), got {faces_np.shape}")
    if faces_np.size == 0 or faces_np.min() < 0 or faces_np.max() >= len(verts_np):
        raise ValueError("faces contain invalid vertex indices")

    lo_np, hi_np, counts = grid_bounds(verts_np, margin_m, voxel_m)
    verts_t = torch.as_tensor(verts_np, dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(faces_np, dtype=torch.long, device=device)
    lo = torch.as_tensor(lo_np, dtype=torch.float32, device=device)
    hi = torch.as_tensor(hi_np, dtype=torch.float32, device=device)

    axes = [torch.linspace(lo[i], hi[i], int(counts[i]), device=device) for i in range(3)]
    zz, yy, xx = torch.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    points = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)

    face_vertices = index_vertices_by_faces(verts_t[None], faces_t)
    distances = []
    signs = []
    for chunk in torch.split(points, 262144):
        distance_sq, _, _ = point_to_mesh_distance(chunk[None].contiguous(), face_vertices)
        distances.append(torch.sqrt(distance_sq[0].clamp(min=0)))
        signs.append(check_sign(verts_t[None], faces_t, chunk[None].contiguous())[0])
    distance = torch.cat(distances)
    inside = torch.cat(signs)
    sdf = torch.where(inside, -distance, distance).reshape(int(counts[2]), int(counts[1]), int(counts[0]))

    # Check 1: points only 0.5 mm inward from the object surface should be
    # inside. The shallow depth avoids crossing thin walls during the check.
    import trimesh

    mesh = trimesh.Trimesh(verts_np, faces_np, process=False)
    probe = mesh.vertices - mesh.vertex_normals * PROBE_DEPTH_M
    stride = max(1, len(probe) // 500)
    probe_t = torch.as_tensor(probe[::stride], dtype=torch.float32, device=device)
    probe_phi = sample_sdf(sdf, lo, hi, probe_t)
    probe_frac_neg = float((probe_phi < 0).float().mean())

    # Check 2: the unsigned near-surface shell blocks a flood fill from the
    # grid boundary. Ray-cast sign and flood-fill outside should have opposite
    # booleans everywhere away from that shell.
    from scipy import ndimage

    unsigned = sdf.abs().cpu().numpy()
    shell = unsigned < 0.75 * voxel_m
    labels, _ = ndimage.label(~shell)
    border = np.unique(
        np.concatenate(
            [
                labels[0].ravel(),
                labels[-1].ravel(),
                labels[:, 0].ravel(),
                labels[:, -1].ravel(),
                labels[:, :, 0].ravel(),
                labels[:, :, -1].ravel(),
            ]
        )
    )
    outside = np.isin(labels, border[border != 0])
    judged = ~shell
    sign_inside = sdf.cpu().numpy() < 0
    disagree = float(((sign_inside == outside) & judged).sum() / max(int(judged.sum()), 1))

    return {
        "sdf": sdf.cpu().numpy(),
        "lo": lo.cpu().numpy(),
        "hi": hi.cpu().numpy(),
        "counts": counts.astype(np.int64),
        "voxel_m": np.float64(voxel_m),
        "margin_m": np.float64(margin_m),
        "sign_ok": bool(probe_frac_neg > PROBE_MIN_FRAC and disagree < GRID_MAX_DISAGREE),
        "probe_frac_neg": np.float64(probe_frac_neg),
        "grid_disagree_frac": np.float64(disagree),
    }


def sample_sdf(sdf: torch.Tensor, lo, hi, points: torch.Tensor) -> torch.Tensor:
    """Trilinearly sample the SDF; points outside the grid get no gradient."""
    lo_t = torch.as_tensor(lo, dtype=torch.float32, device=points.device)
    hi_t = torch.as_tensor(hi, dtype=torch.float32, device=points.device)
    grid_xyz = (points - lo_t) / (hi_t - lo_t) * 2 - 1
    grid = grid_xyz.view(1, 1, 1, -1, 3)
    volume = sdf.view(1, 1, *sdf.shape)
    sampled = torch.nn.functional.grid_sample(
        volume, grid, mode="bilinear", padding_mode="border", align_corners=True
    ).view(-1)
    outside = (grid_xyz.abs() > 1).any(dim=1)
    return torch.where(outside, sampled.detach().abs() + 0.05, sampled)


class StencilSDF:
    """Exact trilinear neighbourhoods for fixed, non-differentiable gate probes.

    Dense grids for out-of-contact samples are unnecessary. Build each of the
    eight needed corners at the same linspace locations as build_sdf_grid,
    using the same Kaolin distance and sign. Optimizing a hand still uses the
    checked full-resolution dense volume, including the original sign tests.
    """

    def __init__(self, verts_cam, faces, voxel_m, margin_m, device):
        lo, hi, counts = grid_bounds(verts_cam, margin_m, voxel_m)
        self.lo = torch.as_tensor(lo, device=device, dtype=torch.float32)
        self.hi = torch.as_tensor(hi, device=device, dtype=torch.float32)
        self.last = torch.as_tensor(counts - 1, device=device, dtype=torch.long)
        self.axes = [
            torch.linspace(self.lo[i], self.hi[i], int(counts[i]), device=device) for i in range(3)
        ]
        self.v = torch.as_tensor(verts_cam, device=device, dtype=torch.float32)
        self.f = torch.as_tensor(faces, device=device, dtype=torch.long)

    @torch.no_grad()
    def __call__(self, points):
        from kaolin.metrics.trianglemesh import point_to_mesh_distance
        from kaolin.ops.mesh import check_sign, index_vertices_by_faces

        rel = (points - self.lo) / (self.hi - self.lo) * 2 - 1
        pixel = torch.minimum(((rel + 1) * 0.5 * self.last).clamp_min(0), self.last)
        start = torch.minimum(pixel.floor().long(), self.last - 1)
        # x is the fastest-moving axis in the dense [z,y,x] grid.
        delta = torch.tensor(
            [[i % 2, (i // 2) % 2, i // 4] for i in range(8)], dtype=torch.long, device=points.device
        )
        idx = (start[:, None, :] + delta[None, :, :]).reshape(-1, 3)
        corners = torch.stack([a[idx[:, i]] for i, a in enumerate(self.axes)], dim=1)
        fv = index_vertices_by_faces(self.v[None], self.f)
        d2, _, _ = point_to_mesh_distance(corners[None].contiguous(), fv)
        sign = check_sign(self.v[None], self.f, corners[None].contiguous())[0]
        dist = torch.sqrt(d2[0].clamp(min=0))
        sdf = torch.where(sign, -dist, dist).view(-1, 1, 2, 2, 2)
        grid = ((pixel - start) * 2 - 1).view(-1, 1, 1, 1, 3)
        value = torch.nn.functional.grid_sample(
            sdf, grid, mode="bilinear", padding_mode="border", align_corners=True
        ).flatten()
        return torch.where((rel.abs() > 1).any(dim=1), value.abs() + 0.05, value)
