"""Finger-vs-finger penetration.

Nothing else in the loss set can see this. The image losses only ever compare
the front-most visible surface, so a finger pushed inside its neighbour is
free -- often cheaper, since it removes silhouette area that did not match.
The SDF term knows about the object only, and the joint-limit prior is a
coarse +-2 rad placeholder that never fires on lateral splay. This term keeps
finger crossing visible to the formal pose and grasp objectives.

Each digit is three capsules along its bone chain. Radii are calibrated once
from the MANO template as the 20th percentile of the distance from a bone's
own vertices to its axis, which puts the capsule strictly inside the flesh:
in the rest pose with the fingers straight and touching, the tightest
cross-finger pair still clears 1.33x the sum of its radii, so legitimate
contact stays silent and only real crossing costs anything.

Fingers only. The palm is a poor fit for a capsule, and the audit found it in
under 7% of the crossings -- it is adjacent digits sliding sideways through
each other almost every time.
"""

from __future__ import annotations

import numpy as np
import torch

# OpenPose finger order, matching the 21-joint array the refiner carries:
# joint 0 is the wrist, then four joints per finger (3 joints + fingertip).
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# MANOLayer skinning-weight index -> finger, or -1 for the wrist-driven palm
_WEIGHT_TO_FINGER = {
    0: -1,
    1: 1,
    2: 1,
    3: 1,
    4: 2,
    5: 2,
    6: 2,
    7: 4,
    8: 4,
    9: 4,
    10: 3,
    11: 3,
    12: 3,
    13: 0,
    14: 0,
    15: 0,
}
_MANO_CHAINS = {0: [13, 14, 15], 1: [1, 2, 3], 2: [4, 5, 6], 3: [10, 11, 12], 4: [7, 8, 9]}
RADIUS_PERCENTILE = 20.0
_TEMPLATE_CACHE: dict[str, tuple] = {}


def vertex_finger_labels(mano_data_dir: str) -> np.ndarray:
    """(778,) int8: which finger each template vertex belongs to, -1 = palm.

    Uses the dominant MANO skinning weight, so the palm is exactly the
    wrist-driven region. Topology is shared by both hands, so the labels hold
    after the left-hand x-mirror.
    """
    import smplx

    model = smplx.MANOLayer(model_path=mano_data_dir, is_rhand=True, use_pca=False)
    dominant = model.lbs_weights.detach().cpu().numpy().argmax(1)
    return np.array([_WEIGHT_TO_FINGER[int(j)] for j in dominant], np.int8)


def _point_segment_distance(points: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(N,3) x (B,3),(B,3) -> (N,B) distance to each capsule axis."""
    ab = b - a  # (B,3)
    ap = points[:, None] - a[None]  # (N,B,3)
    t = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)).clamp(0.0, 1.0)
    return (ap - t[..., None] * ab).norm(dim=-1)


def template_capsules(mano_data_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-bone (radius, length) in metres, from the zero-pose mean template."""
    cached = _TEMPLATE_CACHE.get(mano_data_dir)
    if cached is not None:
        return cached
    import smplx
    from smplx.vertex_ids import vertex_ids

    model = smplx.MANOLayer(model_path=mano_data_dir, is_rhand=True, use_pca=False)
    eye = torch.eye(3)[None, None]
    out = model(betas=torch.zeros(1, 10), global_orient=eye, hand_pose=eye.repeat(1, 15, 1, 1))
    verts = out.vertices[0].detach()
    joints = out.joints[0].detach()
    tips = list(vertex_ids["mano"].values())  # thumb, index, middle, ring, pinky

    ends = []
    for f in range(5):
        chain = [joints[j] for j in _MANO_CHAINS[f]] + [verts[tips[f]]]
        ends.extend((chain[k], chain[k + 1]) for k in range(3))
    a = torch.stack([e[0] for e in ends])
    b = torch.stack([e[1] for e in ends])

    # assign every finger vertex to its nearest bone, then size that bone so it
    # sits inside the flesh rather than wrapping it
    labels = vertex_finger_labels(mano_data_dir)
    dist = _point_segment_distance(verts, a, b)  # (778,15)
    nearest = dist.argmin(1).numpy()
    radii = np.zeros(15, np.float64)
    for bone in range(15):
        own = (nearest == bone) & (labels == bone // 3)
        source = dist[:, bone].numpy()[own if own.any() else nearest == bone]
        radii[bone] = np.percentile(source, RADIUS_PERCENTILE)
    lengths = (b - a).norm(dim=-1).numpy().astype(np.float64)
    _TEMPLATE_CACHE[mano_data_dir] = (radii, lengths)
    return radii, lengths


class HandSurfaceQuadrature(torch.nn.Module):
    """Three deterministic points on every hand triangle."""

    _BARY = torch.tensor(
        [
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ],
        dtype=torch.float32,
    )

    def __init__(self, faces: torch.Tensor):
        super().__init__()
        faces = faces.detach().to(dtype=torch.long)
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
            raise ValueError(f"faces must have shape (F,3), got {faces.shape}")
        self.register_buffer("faces", faces.clone())
        self.register_buffer("face_ids", torch.arange(len(faces)).repeat_interleave(3))
        self.register_buffer("bary", self._BARY.repeat(len(faces), 1))

    def forward(self, verts: torch.Tensor):
        triangles = verts[self.faces[self.face_ids]]
        points = (triangles * self.bary[..., None]).sum(1)
        unique_triangles = verts[self.faces]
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


def _surface_inside_mesh(
    source_verts: torch.Tensor,
    quadrature: HandSurfaceQuadrature,
    target_verts: torch.Tensor,
    target_closed_faces: torch.Tensor,
    area_ref_m2: float,
    area_softness_m: float,
):
    from omnihoi.stage_refine.distance import point_to_mesh_distance
    from kaolin.ops.mesh import check_sign, index_vertices_by_faces

    if area_ref_m2 <= 0 or area_softness_m <= 0:
        raise ValueError("inter-hand area reference and softness must be positive")
    points, point_area = quadrature(source_verts)
    target_face_verts = index_vertices_by_faces(target_verts[None], target_closed_faces)
    squared_distance, _, _ = point_to_mesh_distance(points[None].contiguous(), target_face_verts)
    distance = torch.sqrt(squared_distance[0].clamp(min=1e-12))
    with torch.no_grad():
        inside = check_sign(
            target_verts.detach()[None], target_closed_faces, points.detach()[None].contiguous()
        )[0]
    area = point_area.detach()
    inside_f = inside.to(area.dtype)
    inside_area = (area * inside_f).sum()
    depth_integral = (area * inside_f * distance).sum()
    mean_depth = depth_integral / inside_area.clamp(min=1e-12)

    signed_distance = torch.where(inside, -distance, distance)
    soft_inside = torch.sigmoid(-signed_distance / area_softness_m)
    straight_through_inside = inside_f + soft_inside - soft_inside.detach()
    scaled_area = (area * straight_through_inside).sum() / area_ref_m2
    exp_area = torch.exp(scaled_area)
    area_weighted_depth = exp_area * mean_depth

    zero = (source_verts.sum() + target_verts.sum()) * 0.0
    return {
        "depth_integral": depth_integral + zero,
        "inside_area": inside_area,
        "mean_depth": mean_depth + zero,
        "scaled_area": scaled_area,
        "exp_area": exp_area,
        "area_weighted_depth": area_weighted_depth + zero,
        "max_depth": torch.where(inside, distance.detach(), distance.detach().new_zeros(())).max(),
        "n_inside": int(inside.sum()),
    }


class InterHandPenetration(torch.nn.Module):
    """Symmetric complete-surface penetration between two hands.

    Each direction (hand A's surface inside hand B, and B inside A) costs
    ``exp(S) * mean depth``, ``S`` being the hard inside area over the source
    hand's area reference with a sigmoid straight-through backward; the loss is
    the mean of the two directions."""

    def __init__(
        self,
        faces_a: torch.Tensor,
        closed_faces_a: torch.Tensor,
        faces_b: torch.Tensor,
        closed_faces_b: torch.Tensor,
        area_ref_a_m2: float = 1e-4,
        area_ref_b_m2: float = 1e-4,
        area_softness_a_m: float = 1e-3,
        area_softness_b_m: float = 1e-3,
    ):
        super().__init__()
        for name, value in (
            ("area_ref_a_m2", area_ref_a_m2),
            ("area_ref_b_m2", area_ref_b_m2),
            ("area_softness_a_m", area_softness_a_m),
            ("area_softness_b_m", area_softness_b_m),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        self.surface_a = HandSurfaceQuadrature(faces_a)
        self.surface_b = HandSurfaceQuadrature(faces_b)
        self.register_buffer("closed_faces_a", closed_faces_a.detach().to(dtype=torch.long))
        self.register_buffer("closed_faces_b", closed_faces_b.detach().to(dtype=torch.long))
        self.area_ref_a_m2 = float(area_ref_a_m2)
        self.area_ref_b_m2 = float(area_ref_b_m2)
        self.area_softness_a_m = float(area_softness_a_m)
        self.area_softness_b_m = float(area_softness_b_m)

    def forward(self, verts_a: torch.Tensor, verts_b: torch.Tensor):
        a_in_b = _surface_inside_mesh(
            verts_a,
            self.surface_a,
            verts_b,
            self.closed_faces_b,
            self.area_ref_a_m2,
            self.area_softness_a_m,
        )
        b_in_a = _surface_inside_mesh(
            verts_b,
            self.surface_b,
            verts_a,
            self.closed_faces_a,
            self.area_ref_b_m2,
            self.area_softness_b_m,
        )
        inside_area = a_in_b["inside_area"] + b_in_a["inside_area"]
        loss = 0.5 * (a_in_b["area_weighted_depth"] + b_in_a["area_weighted_depth"])
        max_depth = torch.maximum(a_in_b["max_depth"], b_in_a["max_depth"])
        stats = {
            "max_inter_hand_pen_mm": float(max_depth) * 1000.0,
            "inter_hand_pen_area_cm2": float(inside_area.detach()) * 1e4,
            "n_inter_hand_pen": (a_in_b["n_inside"] + b_in_a["n_inside"]),
            "a_in_b_area_cm2": float(a_in_b["inside_area"].detach()) * 1e4,
            "b_in_a_area_cm2": float(b_in_a["inside_area"].detach()) * 1e4,
            "n_a_in_b": a_in_b["n_inside"],
            "n_b_in_a": b_in_a["n_inside"],
            "a_in_b_mean_depth_mm": float(a_in_b["mean_depth"].detach()) * 1000.0,
            "b_in_a_mean_depth_mm": float(b_in_a["mean_depth"].detach()) * 1000.0,
            "a_in_b_scaled_area": float(a_in_b["scaled_area"].detach()),
            "b_in_a_scaled_area": float(b_in_a["scaled_area"].detach()),
            "a_in_b_exp_area": float(a_in_b["exp_area"].detach()),
            "b_in_a_exp_area": float(b_in_a["exp_area"].detach()),
            "a_in_b_loss_mm": float(a_in_b["area_weighted_depth"].detach()) * 1000.0,
            "b_in_a_loss_mm": float(b_in_a["area_weighted_depth"].detach()) * 1000.0,
        }
        return loss, stats


class SelfPenetration(torch.nn.Module):
    """Hinge on how far a finger's surface sank into another finger's capsule.

    Normalised by the number of violating samples, exactly like the object
    penetration term, so the two weights live on the same scale.
    """

    def __init__(
        self,
        faces: torch.Tensor,
        mano_data_dir: str,
        n_points: int = 2000,
        seed: int = 0,
        *,
        radius_scale: float = 1.0,
        tail_fraction: float = 0.0,
        geometry: str = "capsule",
    ):
        super().__init__()
        if radius_scale <= 0 or not 0 <= tail_fraction <= 1:
            raise ValueError("Invalid capsule radius or tail fraction")
        self.tail_count = max(1, round(tail_fraction * n_points)) if tail_fraction else 0
        self.radius_scale = float(radius_scale)
        faces_np = faces.detach().cpu().numpy()
        labels = vertex_finger_labels(mano_data_dir)
        self.surface = None
        if geometry == "volume":
            from .self_volume import VolumeSelfPenetration

            self.surface = VolumeSelfPenetration(faces)
            return
        if geometry == "clearance":
            from .self_clearance import BufferedTriangles

            self.surface = BufferedTriangles(faces)
            return
        if geometry in ("triangle", "bisector", "tangent"):
            from .self_triangles import TriangleSelfPenetration

            self.surface = TriangleSelfPenetration(faces, mode=geometry)
            return
        if geometry in ("surface", "buffered"):
            from .self_surface import SurfaceSelfPenetration

            self.surface = SurfaceSelfPenetration(
                faces, labels, tail_fraction or 0.008, margin=0.00035 if geometry == "buffered" else 0.0
            )
            return
        if geometry != "capsule":
            raise ValueError(f"Unknown self-penetration geometry: {geometry}")
        # a face belongs to the finger its vertices mostly belong to; faces
        # straddling the palm seam are dropped rather than guessed
        per_face = labels[faces_np]
        finger_face = np.where((per_face == per_face[:, :1]).all(1), per_face[:, 0], -1)
        eligible = np.flatnonzero(finger_face >= 0)
        if eligible.size == 0:
            raise ValueError("no finger faces found for self-penetration")

        g = torch.Generator().manual_seed(seed)
        pick = torch.randint(0, int(eligible.size), (n_points,), generator=g)
        w = torch.rand(n_points, 3, generator=g)

        radii, lengths = template_capsules(mano_data_dir)
        bone_finger = torch.arange(15) // 3
        point_finger = torch.as_tensor(finger_face[eligible][pick.numpy()], dtype=torch.long)

        self.register_buffer("face_ids", torch.as_tensor(eligible[pick.numpy()], dtype=torch.long))
        self.register_buffer("bary", w / w.sum(1, keepdim=True))
        self.register_buffer("faces", faces.detach().clone())
        # a sample never tests against its own digit; adjacent bones within a
        # finger legitimately overlap at the knuckles
        self.register_buffer("pairs", point_finger[:, None] != bone_finger[None])
        self.register_buffer("radii", torch.as_tensor(radii, dtype=torch.float32))
        self.register_buffer("template_length", torch.as_tensor(lengths, dtype=torch.float32))
        # OpenPose indices of each bone's two endpoints
        starts = [1 + 4 * f + k for f in range(5) for k in range(3)]
        self.register_buffer("bone_a", torch.as_tensor(starts))
        self.register_buffer("bone_b", torch.as_tensor(starts) + 1)

    def forward_tensors(self, verts: torch.Tensor, joints: torch.Tensor):
        """Scalar-geometry loss/count/depth without Python synchronisation."""
        if self.surface is not None:
            return self.surface(verts)
        tri = verts[self.faces[self.face_ids]]  # (N,3,3)
        points = (tri * self.bary[..., None]).sum(1)
        a, b = joints[self.bone_a], joints[self.bone_b]
        scale = (b - a).norm(dim=-1).sum() / self.template_length.sum().clamp(min=1e-9)
        radii = self.radii * scale * self.radius_scale
        gap = _point_segment_distance(points, a, b)  # (N,15)
        viol = torch.relu(radii[None] - gap) * self.pairs
        deepest = viol.max(dim=1).values  # (N,)
        count = (deepest > 0).sum()
        if self.tail_count:
            # A fixed support avoids rewarding extra shallow intersections
            # when the original mean over violating samples is minimized.
            loss = deepest.topk(self.tail_count, sorted=False).values.mean()
        else:
            loss = deepest.sum() / count.clamp(min=1)
        return loss, count, deepest.max() * 1000.0

    def forward(self, verts: torch.Tensor, joints: torch.Tensor):
        loss, count, max_depth_mm = self.forward_tensors(verts, joints)
        stats = {
            "max_selfpen_mm": float(max_depth_mm.detach()),
            "n_selfpen": int(count),
        }
        return loss, stats
