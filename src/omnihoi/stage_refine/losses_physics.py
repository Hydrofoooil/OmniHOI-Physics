"""Surface quadrature and hand-object area utilities for the Stage 6 grasp loss.

The fingerwise objective integrates three deterministic points per unambiguous
finger triangle, measures the object surface swallowed by the wrist-closed
hand per finger, and exposes masks for routing each objective to that finger's
three MANO pose rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


_PAD_CACHE: dict[str, np.ndarray] = {}

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
# MANO pose rows follow joint indices 1..15. Their finger ownership follows the
# dominant skinning-weight map used by ``vertex_finger_labels``.
THETA_FINGER_IDS = np.array([1, 1, 1, 2, 2, 2, 4, 4, 4, 3, 3, 3, 0, 0, 0], dtype=np.int64)

# MANO wrist cap from hassony2/handobjectconsist. MANO is open at the wrist, so
# an inside/outside query against the hand needs these faces first.
_WRIST_CLOSING_FACES = np.array(
    [
        [92, 38, 122],
        [234, 92, 122],
        [239, 234, 122],
        [279, 239, 122],
        [215, 279, 122],
        [215, 122, 118],
        [215, 118, 117],
        [215, 117, 119],
        [215, 119, 120],
        [215, 120, 108],
        [215, 108, 79],
        [215, 79, 78],
        [215, 78, 121],
        [214, 215, 121],
    ],
    dtype=np.int64,
)


def pad_side_vertices(mano_data_dir: str) -> np.ndarray:
    """Return the 778 template vertices on the gripping side of MANO."""
    cache_key = str(Path(mano_data_dir).resolve())
    cached = _PAD_CACHE.get(cache_key)
    if cached is not None:
        return cached

    import smplx

    from omnihoi.stage_refine.losses_selfpen import vertex_finger_labels

    model = smplx.MANOLayer(model_path=mano_data_dir, is_rhand=True, use_pca=False)
    identity = torch.eye(3)[None, None]
    output = model(
        betas=torch.zeros(1, 10),
        global_orient=identity,
        hand_pose=identity.repeat(1, 15, 1, 1),
    )
    verts = output.vertices[0].detach().cpu().numpy()
    faces = np.asarray(model.faces, dtype=np.int64)

    face_normal = np.cross(
        verts[faces[:, 1]] - verts[faces[:, 0]],
        verts[faces[:, 2]] - verts[faces[:, 0]],
    )
    normal = np.zeros_like(verts)
    for corner in range(3):
        np.add.at(normal, faces[:, corner], face_normal)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12

    labels = vertex_finger_labels(mano_data_dir)
    palm_direction = normal[labels == -1].mean(0)
    palm_direction /= np.linalg.norm(palm_direction) + 1e-12
    pad = (normal @ palm_direction) > 0
    _PAD_CACHE[cache_key] = pad
    return pad


class FingerSurfaceQuadrature:
    """Three fixed quadrature points on every unambiguous finger face.

    Each point carries one third of its current triangle area. Faces crossing a
    finger/palm seam are omitted rather than assigned arbitrarily. Point and area
    values remain differentiable, while callers may detach the area measure when
    the objective should differentiate only through signed distance.
    """

    _BARY = torch.tensor(
        [
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ],
        dtype=torch.float32,
    )

    def __init__(self, faces: torch.Tensor, mano_data_dir: str):
        faces = faces.detach().cpu().to(torch.long)
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
            raise ValueError(f"faces must have shape (F,3), got {faces.shape}")

        from omnihoi.stage_refine.losses_selfpen import vertex_finger_labels

        faces_np = faces.numpy()
        vertex_finger = vertex_finger_labels(mano_data_dir)
        per_face = vertex_finger[faces_np]
        same_finger = (per_face == per_face[:, :1]).all(1)
        finger_face = np.where(same_finger, per_face[:, 0], -1)
        eligible = np.flatnonzero(finger_face >= 0)
        if eligible.size == 0:
            raise ValueError("no unambiguous finger faces found")

        pad_vertex = pad_side_vertices(mano_data_dir)
        pad_face = pad_vertex[faces_np].all(1)
        face_ids = torch.as_tensor(eligible, dtype=torch.long)
        self.faces = faces
        self.face_ids = face_ids.repeat_interleave(3)
        self.bary = self._BARY.repeat(len(eligible), 1)
        self.finger_ids = torch.as_tensor(finger_face[eligible], dtype=torch.long).repeat_interleave(3)
        self.pad_point = torch.as_tensor(pad_face[eligible], dtype=torch.bool).repeat_interleave(3)

        for finger, name in enumerate(FINGER_NAMES):
            if not bool((self.finger_ids == finger).any()):
                raise ValueError(f"no quadrature points for {name}")
            if not bool(((self.finger_ids == finger) & self.pad_point).any()):
                raise ValueError(f"no pad-side quadrature points for {name}")

    def __call__(self, verts: torch.Tensor):
        faces = self.faces.to(verts.device)
        triangles = verts[faces[self.face_ids.to(verts.device)]]
        bary = self.bary.to(verts.device)[..., None]
        points = (triangles * bary).sum(1)

        unique_triangles = verts[faces[self.face_ids[::3].to(verts.device)]]
        face_area = 0.5 * torch.linalg.norm(
            torch.cross(
                unique_triangles[:, 1] - unique_triangles[:, 0],
                unique_triangles[:, 2] - unique_triangles[:, 0],
                dim=1,
            ),
            dim=1,
        )
        point_area = face_area.repeat_interleave(3) / 3.0
        return points, point_area

    def metadata(self, device: str | torch.device):
        return (
            self.finger_ids.to(device),
            self.pad_point.to(device),
        )


def theta_finger_masks(device: str | torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return five (15,1) masks selecting each finger's MANO pose rows."""
    ids = torch.as_tensor(THETA_FINGER_IDS, dtype=torch.long, device=device)
    return torch.stack([(ids == finger).to(dtype)[:, None] for finger in range(len(FINGER_NAMES))])


class ObjectSurfaceSampler:
    """Fixed points sampled uniformly by area from the object surface."""

    def __init__(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        n_points: int,
        seed: int = 0,
        device: str | torch.device = "cuda",
    ):
        if n_points <= 0:
            raise ValueError("n_points must be positive")
        verts_t = torch.as_tensor(np.asarray(verts), dtype=torch.float64)
        faces_t = torch.as_tensor(np.asarray(faces), dtype=torch.long)
        if verts_t.ndim != 2 or verts_t.shape[1] != 3 or faces_t.ndim != 2 or faces_t.shape[1] != 3:
            raise ValueError("object verts/faces must have shapes (V,3)/(F,3)")
        triangles = verts_t[faces_t]
        area = 0.5 * torch.linalg.norm(
            torch.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=1), dim=1
        )
        total_area = area.sum()
        if not torch.isfinite(total_area) or float(total_area) <= 0:
            raise ValueError("object mesh has invalid total surface area")

        generator = torch.Generator().manual_seed(seed)
        face_ids = torch.multinomial(area / total_area, n_points, replacement=True, generator=generator)
        random = torch.rand(n_points, 2, generator=generator, dtype=torch.float64)
        sqrt_u = torch.sqrt(random[:, 0])
        bary = torch.stack(
            [
                1 - sqrt_u,
                sqrt_u * (1 - random[:, 1]),
                sqrt_u * random[:, 1],
            ],
            dim=1,
        )
        points = (triangles[face_ids] * bary[..., None]).sum(1)
        self.points = points.to(dtype=torch.float32, device=device)
        self.total_area_m2 = float(total_area)
        self.area_per_point_m2 = self.total_area_m2 / n_points


def closed_hand_faces(faces: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """Append the 14 MANO wrist-cap triangles for inside/outside queries."""
    faces_np = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    combined = np.concatenate([faces_np, _WRIST_CLOSING_FACES], axis=0)
    return torch.as_tensor(combined, dtype=torch.long, device=device)


def face_finger_ids(faces: torch.Tensor, mano_data_dir: str, device: str | torch.device) -> torch.Tensor:
    """Label MANO faces owned unambiguously by one finger; palm/seams are -1."""
    from omnihoi.stage_refine.losses_selfpen import vertex_finger_labels

    faces_np = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    per_face = vertex_finger_labels(mano_data_dir)[faces_np]
    same_finger = (per_face == per_face[:, :1]).all(1)
    finger_ids = np.where(same_finger, per_face[:, 0], -1)
    return torch.as_tensor(finger_ids, dtype=torch.long, device=device)


def closed_hand_face_finger_ids(
    faces: torch.Tensor, mano_data_dir: str, device: str | torch.device
) -> torch.Tensor:
    """Label closed-hand faces that belong unambiguously to one finger."""
    finger_ids = face_finger_ids(faces, mano_data_dir, device="cpu").numpy()
    finger_ids = np.concatenate(
        [
            finger_ids,
            np.full(len(_WRIST_CLOSING_FACES), -1, dtype=np.int64),
        ]
    )
    return torch.as_tensor(finger_ids, dtype=torch.long, device=device)


def finger_object_surface_area(
    verts: torch.Tensor,
    closed_faces: torch.Tensor,
    face_finger_ids: torch.Tensor,
    sampler: ObjectSurfaceSampler,
    area_ref_m2: float = 1e-4,
    sigma_m: float = 0.001,
):
    """Return per-finger object-surface patches swallowed by the closed hand.

    The hard forward label requires an object sample to be inside the complete
    wrist-closed hand and nearest to a face owned unambiguously by that finger;
    the backward uses a sigmoid of the signed point-to-hand distance (width
    ``sigma_m``) as a straight-through occupancy derivative. Object sample
    weights and nearest-face ownership are fixed during backward.
    """
    if area_ref_m2 <= 0 or sigma_m <= 0:
        raise ValueError("area_ref_m2 and sigma_m must be positive")
    if closed_faces.ndim != 2 or closed_faces.shape[1] != 3:
        raise ValueError("closed_faces must have shape (F,3)")
    if face_finger_ids.shape != closed_faces.shape[:1]:
        raise ValueError("face_finger_ids must have one entry for every closed-hand face")

    from omnihoi.stage_refine.distance import point_to_mesh_distance
    from kaolin.ops.mesh import check_sign, index_vertices_by_faces

    points = sampler.points[None]
    face_verts = index_vertices_by_faces(verts[None], closed_faces)
    squared_distance, face_index, _ = point_to_mesh_distance(points.contiguous(), face_verts)
    distance = torch.sqrt(squared_distance[0].clamp(min=1e-12))
    nearest_finger = face_finger_ids[face_index[0]].detach()
    with torch.no_grad():
        inside = check_sign(verts.detach()[None], closed_faces, points.contiguous())[0]
    signed_distance = torch.where(inside, -distance, distance)
    soft_inside = torch.sigmoid(-signed_distance / sigma_m)

    # Per-finger occupancy is a segment sum over the samples each finger owns
    # (owner -1 = wrist closing faces, no finger); one index_add replaces the
    # per-finger loop and one transfer replaces six synchronisations.
    n_fingers = len(FINGER_NAMES)
    owned_any = nearest_finger >= 0
    owner = nearest_finger.clamp(min=0)
    hard_inside = inside & owned_any
    hard_counts = torch.zeros(n_fingers, dtype=torch.long, device=verts.device).index_add(
        0, owner[hard_inside], torch.ones_like(owner[hard_inside])
    )
    hard_occupancy_sum = hard_counts.to(verts.dtype)
    surrogate = (soft_inside - soft_inside.detach())[owned_any]
    occupancy_sum = hard_occupancy_sum + torch.zeros(
        n_fingers, dtype=verts.dtype, device=verts.device
    ).index_add(0, owner[owned_any], surrogate)
    area_m2 = occupancy_sum * sampler.area_per_point_m2
    hard_area_m2 = (hard_occupancy_sum * sampler.area_per_point_m2).detach()
    counts = (
        torch.stack([hard_counts, inside.sum()[None].expand(1).long()[:1].expand(n_fingers)]).cpu().numpy()
    )
    return (
        area_m2 / area_ref_m2,
        hard_area_m2,
        tuple(int(value) for value in counts[0]),
        int(counts[1][0]),
    )
