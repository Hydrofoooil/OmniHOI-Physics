"""Minimal-displacement projection of crossing fingers out of the object.

A MANO hand is re-posed from the formal Stage 6 parameters (finger rotations,
shape, global orient, rigid placement, hand scale). Fingers whose joint
polyline crosses an object are repaired by one small constrained problem:

* variables: a rotation delta for each of the three pose rows of every
  flagged finger plus a rigid delta of the whole hand (translation and a
  rotation about the wrist), so "retract along the chain" and "move the hand"
  are just coordinates of the same vector;
* constraints per flagged finger, each a scalar driven to zero: the polyline
  length from the first entry point to the tip (keeps decreasing under both
  escape mechanisms, unlike SDF depth or the inside chord), the clearance
  deficit below the margin once the polyline is clear, and the deepest finger
  vertex still inside the object;
* metric: reprojected displacement of every MANO vertex in pixels plus a
  small 3D term, so changes the image cannot see (depth translation) are
  cheap and changes that rewrite the silhouette (opening or twisting a
  finger) are expensive.

Each Gauss-Newton step linearizes the constraints analytically from the
kinematic Jacobians (finite differences of joints and vertices, which are
smooth) and the local surface geometry at the entry point, the closest
polyline sample and the deepest vertex; the raw crossing quantities are
kinked, so differencing them directly gave unusable directions. The
metric-weighted minimal-norm solution is line-searched on the exact discrete
checks (no crossing, margin kept, finger vertices out, no other finger or the
palm made worse). A converged solution whose mean vertex displacement exceeds
the cap is rejected and the hand flagged instead.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from omnihoi.mano_layer import ManoLayer, rot6d_to_rotmat
from omnihoi.stage_mano_repair.geometry import (
    FINGER_CHAINS,
    ObjectProbe,
    polyline_crossings,
    to_local,
)
from omnihoi.stage_refine.losses_physics import FINGER_NAMES, THETA_FINGER_IDS

REPAIR_LABELS_DEFAULT = ("pass_through", "tip_inside")
POLYLINE_SAMPLES_PER_SEGMENT = 6
LABEL_ORDER = {"clear": 0, "tip_inside": 1, "pass_through": 2, "wrist_inside": 3}
FD_ROTATION_RAD = 0.01
FD_TRANSLATION_M = 0.0005
MIN_ENTRY_COSINE = 0.2
SOFT_VERTEX_TOLERANCE_M = 0.002

# Finger degrees of freedom of the repair vector (anatomical hinges, 2026-09-04):
# MCP flexion + abduction, PIP flexion, DIP flexion (4 dof per finger); thumb CMC
# free (3), MP flexion + abduction, IP flexion (6 dof). Hinge axes come from
# MANO's own mean pose (``pose_mean``: the direction each joint bends in the
# relaxed hand) when that joint's mean rotation is large enough to define a
# direction, else from the flat template (normal of the palm x bone); on 465
# WiLoR hands they are within 4-13 deg of the dominant data axis.  Three free
# rotation vectors per finger (the first solver) let the cheapest crossing-free
# pose fold the finger in depth and twist the PIP/DIP hinges (audit 036: 58% of
# repaired fingers gained >15 deg of twist, articulation error 5.5 -> 8.0 mm).
POSE_MEAN_AXIS_MIN_DEG = 20.0
HINGE_FINGERS = ("index", "middle", "ring", "pinky")
# Absolute joint-angle limits (deg, flexion positive) used by the anatomy
# guard. The guard is non-worsening: a step is rejected only if the summed
# excess beyond these limits (plus the Z-fold excess) grows over the start.
JOINT_LIMITS_DEG = {
    "mcp_flex": (-30.0, 100.0),
    "mcp_abd": (-35.0, 35.0),
    "pip_flex": (-15.0, 115.0),
    "dip_flex": (-15.0, 95.0),
    "mp_flex": (-30.0, 80.0),
    "mp_abd": (-35.0, 35.0),
    "ip_flex": (-30.0, 95.0),
}
# PIP and DIP bending in opposite directions, both beyond this, is a Z-fold.
ZFOLD_MIN_DEG = 15.0
ANATOMY_TOLERANCE_DEG = 0.5


@dataclass
class HandParams:
    theta_6d: np.ndarray  # (15, 6)
    betas: np.ndarray  # (10,)
    global_orient: np.ndarray  # (1, 3, 3)
    T_HI: np.ndarray  # (4, 4) full camera-frame rigid placement
    hand_scale: float
    is_right: bool


class SurfaceDistance:
    """Clearance oracle: cached Stage 6 SDF grid, else nearest surface sample."""

    def __init__(
        self,
        sdf_npz: str | None,
        probe: ObjectProbe,
        pose: np.ndarray,
        fallback_samples: int = 60000,
        *,
        sdf_pack=None,
    ):
        self.grid = None
        if sdf_pack is not None or sdf_npz:
            data = sdf_pack if sdf_pack is not None else np.load(sdf_npz, allow_pickle=False)
            self.grid = {
                "sdf": np.asarray(data["sdf"], np.float32),
                "lo": np.asarray(data["lo"], np.float64),
                "hi": np.asarray(data["hi"], np.float64),
                "counts": np.asarray(data["counts"], np.int64),
            }
        points, _ = trimesh_sample(probe, fallback_samples)
        self.samples = points @ pose[:3, :3].T + pose[:3, 3]
        self.tree = cKDTree(self.samples)

    def nearest(self, points_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(unsigned distance, closest surface sample) per camera-frame point."""
        points_cam = np.asarray(points_cam, np.float64).reshape(-1, 3)
        distance, index = self.tree.query(points_cam)
        return distance, self.samples[index]

    def clearance(self, points_cam: np.ndarray) -> np.ndarray:
        return self.nearest(points_cam)[0]

    def signed(self, points_cam: np.ndarray) -> np.ndarray | None:
        """Signed distance from the cached grid (negative inside), if any."""
        if self.grid is None:
            return None
        grid = self.grid
        points_cam = np.asarray(points_cam, np.float64).reshape(-1, 3)
        fraction = (points_cam - grid["lo"]) / (grid["hi"] - grid["lo"])
        index = fraction * (grid["counts"] - 1)
        outside = np.any((fraction < 0.0) | (fraction > 1.0), axis=1)
        values = map_coordinates(
            grid["sdf"], [index[:, 2], index[:, 1], index[:, 0]], order=1, mode="nearest"
        )
        values = np.asarray(values, np.float64)
        values[outside] = np.abs(values[outside]) + 0.05
        return values

    def outward(self, point_cam: np.ndarray) -> np.ndarray:
        """Unit direction that increases the signed distance at ``point_cam``."""
        point_cam = np.asarray(point_cam, np.float64)
        if self.grid is not None:
            step = 0.001
            offsets = np.eye(3) * step
            plus = self.signed(point_cam[None] + offsets)
            minus = self.signed(point_cam[None] - offsets)
            gradient = (plus - minus) / (2.0 * step)
            norm = float(np.linalg.norm(gradient))
            if norm > 1.0e-6:
                return gradient / norm
        _, closest = self.nearest(point_cam[None])
        direction = closest[0] - point_cam
        norm = float(np.linalg.norm(direction))
        return direction / norm if norm > 1.0e-9 else np.asarray([0.0, 0.0, -1.0])


def trimesh_sample(probe: ObjectProbe, count: int):
    import trimesh

    return trimesh.sample.sample_surface(probe.mesh, count, seed=0)


class HandPoser:
    """Re-pose MANO from Stage 6 parameters exactly as ``HandState`` does."""

    def __init__(self, mano_data_dir: str):
        from omnihoi.stage_refine.losses_selfpen import vertex_finger_labels

        self.mano = ManoLayer(mano_data_dir)
        self.mano.eval()
        # (778,) int8, -1 = palm, 0..4 = thumb..pinky (dominant skinning weight)
        self.vertex_labels = vertex_finger_labels(mano_data_dir)
        self.dof_spec = self._build_dof_spec()

    def _build_dof_spec(self) -> dict[str, list[tuple]]:
        """finger -> [(row_slot 0..2, unit axis in the parent frame, name)].

        MANO applies a joint's rotation in its parent's rest frame, and every
        rest frame is the template frame, so hinge axes are constant template
        vectors regardless of the pose. Flexion is oriented positive along the
        mean-pose bending direction.
        """
        with torch.no_grad():
            eye = torch.eye(3)
            _, joints = self.mano(
                eye.view(1, 1, 3, 3),
                eye.view(1, 1, 3, 3).expand(1, 15, 3, 3).contiguous(),
                torch.zeros(1, 10),
            )
        J = joints[0].numpy().astype(np.float64)
        pose_mean = self.mano.mano.pose_mean.detach().cpu().numpy()[3:].reshape(15, 3)
        palm = np.cross(J[5] - J[0], J[17] - J[0])
        palm /= np.linalg.norm(palm)
        level_names = {"hinge": ("mcp", "pip", "dip"), "thumb": ("cmc", "mp", "ip")}
        spec: dict[str, list[tuple]] = {}
        for finger in FINGER_NAMES:
            chain = FINGER_CHAINS[finger]
            rows = finger_rows(finger)
            names = level_names["thumb" if finger == "thumb" else "hinge"]
            spec[finger] = []
            for slot in range(3):
                bone = J[chain[slot + 2]] - J[chain[slot + 1]]
                bone /= np.linalg.norm(bone)
                template_axis = np.cross(palm, bone)
                template_axis /= np.linalg.norm(template_axis)
                mean_vec = pose_mean[rows[slot]]
                mean_deg = float(np.degrees(np.linalg.norm(mean_vec)))
                if mean_deg >= POSE_MEAN_AXIS_MIN_DEG:
                    flex = mean_vec / np.linalg.norm(mean_vec)
                else:
                    flex = template_axis * (1.0 if float(template_axis @ mean_vec) >= 0.0 else -1.0)
                abd = np.cross(bone, flex)
                abd /= np.linalg.norm(abd)
                level = names[slot]
                if finger == "thumb" and slot == 0:
                    spec[finger] += [(0, np.eye(3)[k], f"cmc_{'xyz'[k]}") for k in range(3)]
                elif slot == 0 or (finger == "thumb" and slot == 1):
                    spec[finger] += [(slot, flex, f"{level}_flex"), (slot, abd, f"{level}_abd")]
                else:
                    spec[finger].append((slot, flex, f"{level}_flex"))
        return spec

    def joint_angles_deg(self, theta_rotmats: np.ndarray, finger: str) -> dict[str, float]:
        """Named hinge angles of one finger (rotation vector projected on each axis)."""
        rows = finger_rows(finger)
        angles = {}
        for slot, axis, name in self.dof_spec[finger]:
            if name.startswith("cmc_"):
                continue
            rotvec = Rotation.from_matrix(theta_rotmats[rows[slot]]).as_rotvec()
            angles[name] = float(np.degrees(rotvec @ axis))
        return angles

    def anatomy_violation_deg(self, theta_rotmats: np.ndarray, fingers) -> float:
        """Summed excess (deg) beyond the joint limits plus Z-fold excess."""
        total = 0.0
        for finger in fingers:
            angles = self.joint_angles_deg(theta_rotmats, finger)
            for name, value in angles.items():
                lo, hi = JOINT_LIMITS_DEG[name]
                total += max(0.0, value - hi) + max(0.0, lo - value)
            pip, dip = angles.get("pip_flex"), angles.get("dip_flex")
            if pip is not None and dip is not None and pip * dip < 0.0:
                total += max(0.0, min(abs(pip), abs(dip)) - ZFOLD_MIN_DEG)
        return float(total)

    @torch.no_grad()
    def pose(self, params: HandParams) -> tuple[np.ndarray, np.ndarray]:
        hand_pose = rot6d_to_rotmat(torch.as_tensor(params.theta_6d, dtype=torch.float32))[None]
        betas = torch.as_tensor(params.betas, dtype=torch.float32)[None]
        orient = torch.as_tensor(params.global_orient, dtype=torch.float32)[None]
        verts, joints = self.mano(orient, hand_pose, betas)
        verts = self.mano.apply_side(verts, params.is_right)[0]
        joints = self.mano.apply_side(joints, params.is_right)[0]
        wrist = joints[0]
        verts = wrist + float(params.hand_scale) * (verts - wrist)
        joints = wrist + float(params.hand_scale) * (joints - wrist)
        rotation = torch.as_tensor(params.T_HI[:3, :3], dtype=torch.float32)
        translation = torch.as_tensor(params.T_HI[:3, 3], dtype=torch.float32)
        verts = verts @ rotation.T + translation
        joints = joints @ rotation.T + translation
        return (verts.cpu().numpy().astype(np.float64), joints.cpu().numpy().astype(np.float64))

    def faces(self, is_right: bool) -> np.ndarray:
        return self.mano.faces_for_side(is_right).cpu().numpy().astype(np.int64)


def finger_rows(finger: str) -> np.ndarray:
    return np.flatnonzero(THETA_FINGER_IDS == FINGER_NAMES.index(finger))


def _rotmats(theta_6d: np.ndarray) -> np.ndarray:
    return rot6d_to_rotmat(torch.as_tensor(theta_6d, dtype=torch.float64)).numpy()


def _to_6d(rotations: np.ndarray) -> np.ndarray:
    return rotations[:, :, :2].transpose(0, 2, 1).reshape(len(rotations), 6)


def finger_dof_offsets(fingers: list[str], dof_spec: dict) -> list[int]:
    """Start index of every flagged finger's block in ``x`` plus the total."""
    offsets = [0]
    for finger in fingers:
        offsets.append(offsets[-1] + len(dof_spec[finger]))
    return offsets


def apply_delta(
    params: HandParams, x: np.ndarray, fingers: list[str], wrist_cam: np.ndarray, dof_spec: dict
) -> HandParams:
    """Apply the repair vector: per-row finger rotations then the rigid delta.

    ``x`` = [per flagged finger one angle per dof in ``dof_spec`` (rotation
    about a fixed axis in the parent frame; a row with several dofs sums its
    axis-angle contributions) ..., root translation (3), root rotation vector
    (3)]. The root rotation acts about the current camera-frame wrist so
    translation and rotation coordinates stay decoupled.
    """
    theta = _rotmats(params.theta_6d)
    offsets = finger_dof_offsets(fingers, dof_spec)
    for index, finger in enumerate(fingers):
        rows = finger_rows(finger)
        deltas = np.zeros((3, 3))
        for k, (slot, axis, _) in enumerate(dof_spec[finger]):
            deltas[slot] += x[offsets[index] + k] * axis
        for slot, row in enumerate(rows):
            if np.any(deltas[slot]):
                theta[row] = Rotation.from_rotvec(deltas[slot]).as_matrix() @ theta[row]
    base = offsets[-1]
    translation = x[base : base + 3]
    rotation = Rotation.from_rotvec(x[base + 3 : base + 6]).as_matrix()
    T = np.asarray(params.T_HI, np.float64).copy()
    T_new = np.eye(4)
    T_new[:3, :3] = rotation @ T[:3, :3]
    T_new[:3, 3] = rotation @ (T[:3, 3] - wrist_cam) + wrist_cam + translation
    return replace(params, theta_6d=_to_6d(theta), T_HI=T_new)


def polyline_samples(joints_cam: np.ndarray, chain: tuple[int, ...]):
    """Dense samples along the finger polyline with their (segment, beta)."""
    points = np.asarray(joints_cam, np.float64)[list(chain)]
    samples, segments, betas = [], [], []
    for segment, (start, end) in enumerate(zip(points[:-1], points[1:])):
        for beta in np.linspace(0.0, 1.0, POLYLINE_SAMPLES_PER_SEGMENT, endpoint=False):
            samples.append(start + beta * (end - start))
            segments.append(segment)
            betas.append(float(beta))
    samples.append(points[-1])
    segments.append(len(points) - 2)
    betas.append(1.0)
    return np.asarray(samples), np.asarray(segments), np.asarray(betas)


def finger_status(
    joints_cam: np.ndarray,
    finger: str,
    objects: list[tuple[ObjectProbe, np.ndarray, SurfaceDistance]],
    margin_m: float,
    verts_cam: np.ndarray | None = None,
    vertex_labels: np.ndarray | None = None,
    vertex_tolerance_m: float = 0.001,
) -> dict:
    """Crossing label, constraint residuals and linearization anchors.

    ``feasible`` requires (1) no polyline crossing, (2) polyline clearance
    >= ``margin_m``, and (3) when finger vertices are given, a maximum finger
    vertex depth <= ``vertex_tolerance_m`` (depth from the cached SDF when
    present, else the distance to the surface of parity-inside vertices).
    """
    chain = FINGER_CHAINS[finger]
    worst = {
        "label": "clear",
        "crossings": 0,
        "inside_length_m": 0.0,
        "entry_to_tip_m": 0.0,
        "min_chord_m": None,
        "object": None,
        "result": None,
        "entry": None,
    }
    for probe, pose, surface in objects:
        result = polyline_crossings(probe, to_local(joints_cam, pose), chain)
        if LABEL_ORDER[result["label"]] > LABEL_ORDER[worst["label"]] or (
            result["label"] != "clear" and result["entry_to_tip_m"] > worst["entry_to_tip_m"]
        ):
            entry = None
            if result["first_entry"] is not None:
                first = result["first_entry"]
                rotation = np.asarray(pose, np.float64)[:3, :3]
                direction = rotation @ np.asarray(first["direction_local"], np.float64)
                if first["normal_local"] is None:
                    normal = surface.outward(joints_cam[chain[0]])
                else:
                    normal = rotation @ np.asarray(first["normal_local"], np.float64)
                entry = {
                    "segment": int(first["segment"]),
                    "alpha": float(first["alpha"]),
                    "normal": normal,
                    "direction": direction,
                }
            worst = {
                "label": result["label"],
                "crossings": result["crossings"],
                "inside_length_m": result["inside_length_m"],
                "entry_to_tip_m": result["entry_to_tip_m"],
                "min_chord_m": result["min_chord_m"],
                "object": probe.object_id,
                "result": result,
                "entry": entry,
            }
    samples, segments, betas = polyline_samples(joints_cam, chain)
    closest = None
    clearance = np.inf
    for _, _, surface in objects:
        signed = surface.signed(samples)
        if signed is not None:
            index = int(np.argmin(signed))
            value = float(signed[index])
            direction = surface.outward(samples[index])
        else:
            distance, points = surface.nearest(samples)
            index = int(np.argmin(distance))
            value = float(distance[index])
            offset = samples[index] - points[index]
            norm = float(np.linalg.norm(offset))
            direction = offset / norm if norm > 1.0e-9 else np.zeros(3)
        if value < clearance:
            clearance = value
            closest = {"segment": int(segments[index]), "beta": float(betas[index]), "direction": direction}
    worst["clearance_m"] = clearance
    worst["closest"] = closest
    worst["finger_verts_inside"] = 0
    worst["finger_verts_max_depth_m"] = 0.0
    worst["deepest"] = None
    if verts_cam is not None and vertex_labels is not None:
        selected_index = np.flatnonzero(np.asarray(vertex_labels) == FINGER_NAMES.index(finger))
        selected = np.asarray(verts_cam, np.float64)[selected_index]
        inside = 0
        depth = 0.0
        deepest = None
        for probe, pose, surface in objects:
            signed = surface.signed(selected)
            if signed is not None:
                local_depth = np.maximum(-signed, 0.0)
                inside += int((signed < 0.0).sum())
            elif probe.watertight:
                mask = probe.caster.contains(to_local(selected, pose))
                inside += int(mask.sum())
                local_depth = np.zeros(len(selected))
                if mask.any():
                    local_depth[mask] = surface.clearance(selected[mask])
            else:
                continue
            index = int(np.argmax(local_depth))
            if local_depth[index] > depth:
                depth = float(local_depth[index])
                vertex = int(selected_index[index])
                deepest = {"vertex": vertex, "direction": surface.outward(np.asarray(verts_cam)[vertex])}
        worst["finger_verts_inside"] = inside
        worst["finger_verts_max_depth_m"] = depth
        worst["deepest"] = deepest
    deficit = max(0.0, margin_m - clearance) if worst["label"] == "clear" else margin_m
    depth_excess = max(0.0, worst["finger_verts_max_depth_m"] - vertex_tolerance_m)
    worst["residual_m"] = worst["entry_to_tip_m"] + deficit + depth_excess
    worst["feasible"] = (
        worst["label"] == "clear"
        and clearance >= margin_m
        and worst["finger_verts_max_depth_m"] <= vertex_tolerance_m
    )
    # Topological goal only: no crossing and no finger vertex deeper than the
    # soft tolerance. The margin is a nicety that sits at the noise floor of a
    # 1 mm SDF grid on non-watertight meshes, so it must not block acceptance.
    worst["feasible_soft"] = (
        worst["label"] == "clear" and worst["finger_verts_max_depth_m"] <= SOFT_VERTEX_TOLERANCE_M
    )
    return worst


def constraint_rows(
    status: dict,
    chain: tuple[int, ...],
    jac_joints: np.ndarray,
    jac_verts: np.ndarray,
    margin_m: float,
    vertex_tolerance_m: float,
    guard: dict | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Analytic first-order rows (d residual / d x) and residual values.

    Without ``guard`` the finger is flagged: drive entry-to-tip, clearance
    deficit and vertex depth to zero. With ``guard`` (its initial status) the
    finger only contributes rows for what became worse than at the start, so
    the solver actively keeps the other fingers where they were instead of the
    line search merely rejecting steps.
    """
    rows, values = [], []
    if guard is not None:
        if LABEL_ORDER[status["label"]] > LABEL_ORDER[guard["label"]] and status["entry"] is not None:
            entry = status["entry"]
            a, b = chain[entry["segment"]], chain[entry["segment"] + 1]
            jac_point = (1.0 - entry["alpha"]) * jac_joints[a] + entry["alpha"] * jac_joints[b]
            cosine = float(np.dot(entry["normal"], entry["direction"]))
            if cosine > -MIN_ENTRY_COSINE:
                cosine = -MIN_ENTRY_COSINE
            rows.append((entry["normal"] @ jac_point) / cosine)
            values.append(float(status["entry_to_tip_m"]))
        allowed = max(guard["finger_verts_max_depth_m"], vertex_tolerance_m)
        excess = status["finger_verts_max_depth_m"] - allowed
        if excess > 0.0 and status["deepest"] is not None:
            deepest = status["deepest"]
            rows.append(-(deepest["direction"] @ jac_verts[deepest["vertex"]]))
            values.append(float(excess))
        return rows, values
    if status["label"] != "clear" and status["entry"] is not None:
        entry = status["entry"]
        a, b = chain[entry["segment"]], chain[entry["segment"] + 1]
        jac_point = (1.0 - entry["alpha"]) * jac_joints[a] + entry["alpha"] * jac_joints[b]
        normal, direction = entry["normal"], entry["direction"]
        cosine = float(np.dot(normal, direction))
        if cosine > -MIN_ENTRY_COSINE:
            cosine = -MIN_ENTRY_COSINE
        rows.append((normal @ jac_point) / cosine)
        values.append(float(status["entry_to_tip_m"]))
    elif status["label"] == "clear":
        deficit = margin_m - status["clearance_m"]
        if deficit > 0.0 and status["closest"] is not None:
            closest = status["closest"]
            a, b = chain[closest["segment"]], chain[closest["segment"] + 1]
            jac_point = (1.0 - closest["beta"]) * jac_joints[a] + closest["beta"] * jac_joints[b]
            rows.append(-(closest["direction"] @ jac_point))
            values.append(float(deficit))
    excess = status["finger_verts_max_depth_m"] - vertex_tolerance_m
    if excess > 0.0 and status["deepest"] is not None:
        deepest = status["deepest"]
        rows.append(-(deepest["direction"] @ jac_verts[deepest["vertex"]]))
        values.append(float(excess))
    return rows, values


def hand_metrics(
    poser: HandPoser, params: HandParams, objects: list[tuple[ObjectProbe, np.ndarray, SurfaceDistance]]
) -> dict:
    verts, joints = poser.pose(params)
    inside = np.zeros(len(verts), bool)
    depth = np.zeros(len(verts), np.float64)
    for probe, pose, surface in objects:
        signed = surface.signed(verts)
        if signed is not None:
            inside |= signed < 0.0
            depth = np.maximum(depth, np.maximum(-signed, 0.0))
        elif probe.watertight:
            inside |= probe.caster.contains(to_local(verts, pose))
    return {
        "verts_inside_count": int(inside.sum()),
        "verts_max_sdf_depth_mm": float(depth.max() * 1000.0),
        "verts": verts,
        "joints": joints,
    }


def project(points_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    z = np.maximum(points_cam[:, 2], 1.0e-6)
    u = K[0, 0] * points_cam[:, 0] / z + K[0, 2]
    v = K[1, 1] * points_cam[:, 1] / z + K[1, 2]
    return np.stack([u, v], axis=1)


def repair_hand(
    poser: HandPoser,
    params: HandParams,
    objects: list[tuple[ObjectProbe, np.ndarray, SurfaceDistance]],
    K: np.ndarray,
    margin_m: float = 0.002,
    labels=REPAIR_LABELS_DEFAULT,
    cap_mean_joint_mm: float = 10.0,
    lambda_3d_px2_per_mm2: float = 0.05,
    max_iterations: int = 15,
    vertex_tolerance_m: float = 0.001,
    only_fingers: list[str] | None = None,
    adaptive: bool = False,
    require_margin: bool = False,
    trust_region: bool = False,
) -> dict:
    """Project the hand to a crossing-free pose with minimal image change.

    ``only_fingers`` restricts the flagged set (e.g. the fingers a block made
    worse); every other finger then only contributes guard rows that keep it
    from getting worse than the starting state. The line search also rejects
    steps that increase the summed joint-limit / Z-fold excess of the flagged
    fingers over the start (anatomy guard).
    """
    labels = set(labels)
    vertex_labels = poser.vertex_labels
    dof_spec = poser.dof_spec

    def status(verts, joints, finger):
        value = finger_status(
            joints,
            finger,
            objects,
            margin_m,
            verts_cam=verts,
            vertex_labels=vertex_labels,
            vertex_tolerance_m=vertex_tolerance_m,
        )
        if adaptive:
            # Algorithm in the appendix: a crossed thin wall may give the
            # opposite SDF gradient. First retract to the entry, then remove
            # the deepest remaining surface intrusion.
            clear = value["label"] == "clear"
            depth = value["finger_verts_max_depth_m"]
            value["residual_m"] = depth if clear else value["entry_to_tip_m"]
            value["feasible"] = clear and depth <= 0.00025
            value["feasible_soft"] = clear and depth <= vertex_tolerance_m
            if require_margin:
                # Enforce the original 2-mm polyline clearance on top of the
                # two-stage crossing/depth residual. A small positive linear
                # target offset absorbs numerical error at the boundary.
                gap = max(0.0, margin_m - value["clearance_m"])
                if clear:
                    value["residual_m"] += gap
                value["feasible"] &= gap == 0.0
                value["feasible_soft"] &= gap == 0.0
        return value

    before = hand_metrics(poser, params, objects)
    status_before = {finger: status(before["verts"], before["joints"], finger) for finger in FINGER_NAMES}
    flagged = [
        finger
        for finger in FINGER_NAMES
        if status_before[finger]["label"] in labels and (only_fingers is None or finger in only_fingers)
    ]
    others = [finger for finger in FINGER_NAMES if finger not in flagged]
    result = {
        "flagged_fingers": flagged,
        "status": "clear",
        "changed": False,
        "iterations": 0,
        "cost_px": 0.0,
        "cost_mm": 0.0,
        "residual_history_mm": [],
        "params_after": params,
        "verts_before": before["verts"],
        "joints_before": before["joints"],
        "verts_after": before["verts"],
        "joints_after": before["joints"],
        "status_before": {f: _public(s) for f, s in status_before.items()},
        "status_after": {f: _public(s) for f, s in status_before.items()},
        "root_shift_mm": 0.0,
        "root_rotation_deg": 0.0,
        "joint_delta_deg": {},
        "tip_shift_mm": {f: 0.0 for f in FINGER_NAMES},
        "verts_inside_before": before["verts_inside_count"],
        "verts_inside_after": before["verts_inside_count"],
        "max_sdf_depth_mm_before": before["verts_max_sdf_depth_mm"],
        "max_sdf_depth_mm_after": before["verts_max_sdf_depth_mm"],
        "unresolved_fingers": [],
        "trace": [],
        "anatomy_violation_deg": [0.0, 0.0],
    }
    if not flagged:
        return result

    wrist_cam = before["joints"][0].copy()
    joints0 = before["joints"]
    verts0 = before["verts"]
    pixels0 = project(verts0, K)
    offsets = finger_dof_offsets(flagged, dof_spec)
    dimension = offsets[-1] + 6
    steps = np.concatenate(
        [np.full(offsets[-1], FD_ROTATION_RAD), np.full(3, FD_TRANSLATION_M), np.full(3, FD_ROTATION_RAD)]
    )
    violation0 = poser.anatomy_violation_deg(_rotmats(params.theta_6d), flagged)
    result["anatomy_violation_deg"] = [violation0, violation0]

    def candidate_params(x):
        return apply_delta(params, x, flagged, wrist_cam, dof_spec)

    if adaptive:
        from .projection import angle_bounds, pose_jacobian, projected_goals, signed_guards

        bounds = angle_bounds(poser, _rotmats(params.theta_6d), flagged, JOINT_LIMITS_DEG)
        allowed = np.full(len(verts0), np.inf)
        for finger in others:
            allowed[vertex_labels == FINGER_NAMES.index(finger)] = max(
                status_before[finger]["finger_verts_max_depth_m"], vertex_tolerance_m
            )

    def kinematics(x: np.ndarray):
        candidate = candidate_params(x)
        verts, joints = poser.pose(candidate)
        return candidate, verts, joints

    def anatomy_blocked(candidate: HandParams) -> tuple[bool, float]:
        violation = poser.anatomy_violation_deg(_rotmats(candidate.theta_6d), flagged)
        return violation > violation0 + ANATOMY_TOLERANCE_DEG, violation

    def relative_residual(now: dict, was: dict) -> float:
        value = 0.0
        if LABEL_ORDER[now["label"]] > LABEL_ORDER[was["label"]]:
            value += now["entry_to_tip_m"]
        allowed = max(was["finger_verts_max_depth_m"], vertex_tolerance_m)
        value += max(0.0, now["finger_verts_max_depth_m"] - allowed)
        return value

    def evaluate(x: np.ndarray):
        candidate, verts, joints = kinematics(x)
        statuses = {finger: status(verts, joints, finger) for finger in FINGER_NAMES}
        residual = float(
            sum(statuses[f]["residual_m"] for f in flagged)
            + sum(relative_residual(statuses[f], status_before[f]) for f in others)
        )
        return candidate, verts, joints, statuses, residual

    def worse_elsewhere(statuses) -> bool:
        for finger in others:
            now = statuses[finger]
            was = status_before[finger]
            if LABEL_ORDER[now["label"]] > LABEL_ORDER[was["label"]]:
                return True
            if (
                now["finger_verts_max_depth_m"]
                > max(was["finger_verts_max_depth_m"], vertex_tolerance_m) + 5.0e-4
            ):
                return True
        return False

    def displacement(verts):
        return (
            float(np.linalg.norm(project(verts, K) - pixels0, axis=1).mean()),
            float(np.linalg.norm(verts - verts0, axis=1).mean() * 1000.0),
        )

    x = np.zeros(dimension)
    candidate, verts, joints, statuses, residual = evaluate(x)
    history = [residual * 1000.0]
    feasible = all(statuses[f]["feasible"] for f in flagged)
    iterations = 0
    stalled = False
    trace: list[dict] = []
    fx, fy = K[0, 0], K[1, 1]
    while not feasible and iterations < max_iterations and not stalled:
        iterations += 1
        if adaptive:
            jac_verts, jac_joints = pose_jacobian(poser, candidate_params, x, steps)
        else:
            jac_joints = np.zeros((21, 3, dimension))
            jac_verts = np.zeros((len(verts0), 3, dimension))
            for k in range(dimension):
                probe_x = x.copy()
                probe_x[k] += steps[k]
                _, verts_k, joints_k = kinematics(probe_x)
                jac_joints[:, :, k] = (joints_k - joints) / steps[k]
                jac_verts[:, :, k] = (verts_k - verts) / steps[k]
        rows, values = [], []
        for finger in FINGER_NAMES:
            current = statuses[finger]
            if adaptive and finger in flagged and current["label"] != "clear":
                current = dict(current, deepest=None)
            finger_rows_, finger_values = constraint_rows(
                current,
                FINGER_CHAINS[finger],
                jac_joints,
                jac_verts,
                (margin_m + 0.00005 if require_margin else 0.0) if adaptive else margin_m,
                0.0 if adaptive and finger in flagged else vertex_tolerance_m,
                guard=None if finger in flagged else status_before[finger],
            )
            rows += finger_rows_
            values += finger_values
        if not rows:
            stalled = True
            break
        jac_r = np.stack(rows)
        r = np.asarray(values)
        # metric: pixel displacement of every vertex plus a small 3D term
        z = np.maximum(verts[:, 2], 1.0e-6)
        jx, jy, jz = jac_verts[:, 0, :], jac_verts[:, 1, :], jac_verts[:, 2, :]
        jac_u = (fx / z)[:, None] * jx - (fx * verts[:, 0] / z**2)[:, None] * jz
        jac_v = (fy / z)[:, None] * jy - (fy * verts[:, 1] / z**2)[:, None] * jz
        jac_mm = jac_verts.reshape(-1, dimension) * 1000.0
        metric = (
            jac_u.T @ jac_u
            + jac_v.T @ jac_v
            + lambda_3d_px2_per_mm2 * (jac_mm.T @ jac_mm)
            + 1.0e-6 * np.eye(dimension)
        )
        if adaptive:
            guards = signed_guards(objects, verts, jac_verts, allowed)
            if trust_region:
                from .projection import trust_goals, nearby_self_guards

                surface_guards = nearby_self_guards(verts, jac_verts, poser.faces(params.is_right))
                goals = trust_goals(
                    x,
                    metric,
                    jac_r,
                    r,
                    guards,
                    bounds,
                    jac_verts,
                    verts - verts0,
                    cap_mean_joint_mm,
                    surface_guards,
                )
            else:
                goals = projected_goals(x, metric, jac_r, r, guards, bounds)
        else:
            metric_inv = np.linalg.inv(metric)
            gram = jac_r @ metric_inv @ jac_r.T
            damping = 1.0e-3 * max(float(np.trace(gram)) / len(rows), 1.0e-12)
            multiplier = np.linalg.solve(gram + damping * np.eye(len(rows)), jac_r @ x - r)
            x_goal = metric_inv @ jac_r.T @ multiplier
            goals = (x_goal,)
        accepted = False
        attempts = []
        alphas = tuple(2.0**-i for i in range(8 if adaptive else 6))
        for x_goal in goals:
            goal_step_mm = float(np.linalg.norm((jac_mm @ (x_goal - x)).reshape(-1, 3), axis=1).mean())
            for alpha in alphas:
                x_try = x + alpha * (x_goal - x)
                cand_try, verts_try, joints_try, statuses_try, residual_try = evaluate(x_try)
                feasible_try = all(statuses_try[f]["feasible"] for f in flagged)
                blocked_anatomy, violation_try = anatomy_blocked(cand_try)
                blocked = worse_elsewhere(statuses_try) or blocked_anatomy
                if adaptive and displacement(verts_try)[1] > cap_mean_joint_mm:
                    blocked = True
                attempts.append(
                    {
                        "alpha": alpha,
                        "residual_mm": residual_try * 1000.0,
                        "feasible": feasible_try,
                        "blocked_elsewhere": blocked,
                        "blocked_anatomy": blocked_anatomy,
                        "anatomy_violation_deg": violation_try,
                        "per_finger": {
                            f: {
                                "label": statuses_try[f]["label"],
                                "entry_to_tip_mm": statuses_try[f]["entry_to_tip_m"] * 1000.0,
                                "clearance_mm": statuses_try[f]["clearance_m"] * 1000.0,
                                "verts_depth_mm": statuses_try[f]["finger_verts_max_depth_m"] * 1000.0,
                            }
                            for f in flagged
                        },
                    }
                )
                if blocked:
                    continue
                if feasible_try or residual_try < residual - 1.0e-6:
                    x, candidate, verts, joints, statuses, residual = (
                        x_try,
                        cand_try,
                        verts_try,
                        joints_try,
                        statuses_try,
                        residual_try,
                    )
                    feasible = feasible_try
                    accepted = True
                    break
            if accepted:
                break
        trace.append(
            {
                "iteration": iterations,
                "goal_step_mm": goal_step_mm,
                "rows": len(rows),
                "accepted": accepted,
                "attempts": attempts,
            }
        )
        history.append(residual * 1000.0)
        if not accepted:
            stalled = True

    if adaptive and all(statuses[f]["feasible_soft"] for f in flagged):
        # A large first-entry residual can make a Newton iteration jump far
        # beyond the last crossing. Backtrack toward the anchor while keeping
        # the nonlinear feasibility and the anatomical/displacement guards.
        original_x = x.copy()
        left, right = 0.0, 1.0
        for _ in range(7):
            factor = 0.5 * (left + right)
            test = factor * original_x
            pp, vv, jj, ss, rr = evaluate(test)
            if (
                all(ss[f]["feasible" if feasible else "feasible_soft"] for f in flagged)
                and not worse_elsewhere(ss)
                and not anatomy_blocked(pp)[0]
                and displacement(vv)[1] <= cap_mean_joint_mm
            ):
                right = factor
                if displacement(vv)[0] < displacement(verts)[0]:
                    x, candidate, verts, joints, statuses, residual = test, pp, vv, jj, ss, rr
            else:
                left = factor

    cost_px, cost_mm = displacement(verts)
    after = hand_metrics(poser, candidate, objects)
    status_after = {finger: status(after["verts"], after["joints"], finger) for finger in FINGER_NAMES}
    soft = all(statuses[f]["feasible_soft"] for f in flagged) and not worse_elsewhere(statuses)
    if (feasible or soft) and cost_mm > cap_mean_joint_mm:
        outcome = "rejected_over_cap"
    elif feasible:
        outcome = "resolved"
    elif soft:
        outcome = "resolved_soft"
    else:
        outcome = "unresolved"
    apply = outcome in ("resolved", "resolved_soft")
    final_params = candidate if apply else params
    final = after if apply else before
    final_status = status_after if apply else status_before
    base = offsets[-1]
    joint_delta = {}
    for index, finger in enumerate(flagged):
        joint_delta[finger] = {
            name: float(np.degrees(x[offsets[index] + k]))
            for k, (_, _, name) in enumerate(dof_spec[finger])
        }
    violation_after = poser.anatomy_violation_deg(_rotmats(final_params.theta_6d), flagged)
    result.update(
        {
            "status": outcome,
            "anatomy_violation_deg": [violation0, violation_after],
            "changed": apply
            and (
                not np.allclose(final_params.theta_6d, params.theta_6d)
                or not np.allclose(final_params.T_HI, params.T_HI)
            ),
            "iterations": iterations,
            "cost_px": cost_px,
            "cost_mm": cost_mm,
            "residual_history_mm": history,
            "params_after": final_params,
            "verts_after": final["verts"],
            "joints_after": final["joints"],
            "status_after": {f: _public(s) for f, s in final_status.items()},
            "root_shift_mm": float(np.linalg.norm(x[base : base + 3]) * 1000.0) if apply else 0.0,
            "root_rotation_deg": float(np.degrees(np.linalg.norm(x[base + 3 : base + 6])))
            if apply
            else 0.0,
            "joint_delta_deg": (
                joint_delta if apply else {f: {name: 0.0 for _, _, name in dof_spec[f]} for f in flagged}
            ),
            "tip_shift_mm": {
                finger: float(
                    np.linalg.norm(
                        final["joints"][FINGER_CHAINS[finger][-1]] - joints0[FINGER_CHAINS[finger][-1]]
                    )
                    * 1000.0
                )
                for finger in FINGER_NAMES
            },
            "verts_inside_after": final["verts_inside_count"],
            "max_sdf_depth_mm_after": final["verts_max_sdf_depth_mm"],
            "unresolved_fingers": [
                finger for finger in FINGER_NAMES if final_status[finger]["label"] in labels
            ],
            "candidate_cost_px": cost_px,
            "candidate_cost_mm": cost_mm,
            "trace": trace,
        }
    )
    return result


def _public(status: dict) -> dict:
    return {
        "label": status["label"],
        "crossings": int(status["crossings"]),
        "inside_length_mm": float(status["inside_length_m"] * 1000.0),
        "entry_to_tip_mm": float(status.get("entry_to_tip_m", 0.0) * 1000.0),
        "min_chord_mm": (None if status["min_chord_m"] is None else float(status["min_chord_m"] * 1000.0)),
        "object": status["object"],
        "clearance_mm": float(status["clearance_m"] * 1000.0),
        "finger_verts_inside": int(status.get("finger_verts_inside", 0)),
        "finger_verts_max_depth_mm": float(status.get("finger_verts_max_depth_m", 0.0) * 1000.0),
        "residual_mm": float(status.get("residual_m", 0.0) * 1000.0),
    }
