"""Chain-projection repair of a Wuji Shadow pose against the contact object.

The MANO crossing repair (``stage_mano_repair.repair``) is re-used on the
standard Shadow model: each finger's keypoint chain (wrist -> knuckle ->
middle -> distal -> tip, the same 21-point layout as MANO) is walked against
the object mesh, and a metric-weighted minimal-norm Gauss-Newton step drives
every violated scalar to zero under an exact discrete line search.  Four
kinds of scalar are driven; for a finger whose chain still crosses the object
only the crossing scalar is active (the others switch on once it is clear,
and the line search ranks "fewer crossing fingers" above any geometric
residual):

* crossing: the polyline length from the first entry point to the tip
  (``pass_through`` / ``tip_inside`` fingers retract along their own chain or
  the hand moves; unlike an SDF depth it does not saturate on thin objects);
* depth: the deepest vertex of the finger's full visual mesh (every vertex of
  the Shadow visual geometry, not a subsample) may not sit further inside the
  object than the single depth tolerance.  Every vertex deeper than that is
  one row, and all rows of a finger share one direction: minus the mean
  outward normal of the finger's own penetrating surface (the way it pushed
  in, reversed).  Object surface normals are never used for the direction,
  so a thin object cannot point a vertex at its far face;
* band: every MANO-active finger (``contact_guidance``) keeps its closest
  anchor within the contact band of its own region, i.e. the pad is pulled
  back onto the surface instead of merely out of the object.  Fingers without
  a MANO region are never pulled into contact;
* swallowed object: the object surface samples (the guidance's 20k points)
  lying deeper than the depth tolerance inside a finger's visual link meshes.
  The scalar is the square root of the area-weighted excess depth over the
  tolerance (a length, comparable with the other terms, continuous in the
  pose); every such sample is one row along the finger's exit direction (the
  link SDF gradient when the finger has no penetrating vertex).  This is the
  mirror of the depth term and sees what it cannot: a thin object entirely
  inside a finger has a small hand-vertex depth but a large swallowed area.

All five fingers are treated alike: whatever violates a scalar at the current
iterate gets rows, every joint and the wrist root are free (the root within
its caps), and the line search accepts a step when the whole hand improves
in the lexicographic order (fewer crossing fingers, then a smaller summed
geometric residual).  The line search tries the full step and three halvings
(``LINE_SEARCH_ALPHAS``).  A finger nudged into the object while another is
freed repairs itself on the following iterations.  The outcome is binary: the pose
is delivered when the end state is strictly better than the start in that
order and no finger's crossing label is worse; otherwise the Wuji pose is
kept.  The metric charges
anchor displacement (the MANO contact intent) and root motion far more than
finger joint changes, so the solver prefers bending fingers over moving the
hand.
"""

from __future__ import annotations

import time

import numpy as np
import trimesh

from omnihoi.stage_dex_retarget.contact_guidance import (
    PALM_ID,
    PART_NAMES,
)
from omnihoi.robot_hand import get_profile as replay_hand_profile, project_to_coupled
from omnihoi.stage_dex_retarget.hand_profiles import finger_ids
from omnihoi.stage_mano_repair.geometry import (
    FINGER_CHAINS,
    ObjectProbe,
    polyline_crossings,
)

CHAIN_REPAIR_LABELS = ("pass_through", "tip_inside", "wrist_inside")
LABEL_ORDER = {"clear": 0, "tip_inside": 1, "pass_through": 2, "wrist_inside": 3}
MIN_ENTRY_COSINE = 0.2
# Halvings stop at 1/8: on the 56-hand test set (2026-09-05) 1/16 and 1/32
# were accepted in 4.6% of the steps with median residual drops of 0.05 and
# 0.12 mm -- noise for the discrete measures -- while costing two extra
# evaluations on every rejected iteration.
LINE_SEARCH_ALPHAS = (1.0, 0.5, 0.25, 0.125)
GUARD_SLACK_M = 0.0005
FEASIBLE_EPS_M = 2.0e-5

CHAIN_REPAIR_CONFIG_KEYS = (
    "repair_dense_depth_tolerance_m",
    "repair_contact_gap_m",
    "repair_root_translation_cap_m",
    "repair_root_rotation_cap_rad",
    "repair_max_iterations",
    "repair_step_cap_m",
    "repair_metric_anchor_weight_per_mm2",
    "repair_metric_root_translation_weight_per_mm2",
    "repair_metric_root_rotation_weight_per_deg2",
    "repair_metric_joint_weight_per_deg2",
)


def validate_chain_repair_config(config: dict) -> None:
    for name in CHAIN_REPAIR_CONFIG_KEYS:
        value = float(config.get(name, 0.0))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"contact_refine.{name} must be finite and positive")
    offset = float(config.get("repair_contact_offset_m", np.nan))
    if not np.isfinite(offset) or abs(offset) > 0.005:
        raise ValueError("contact_refine.repair_contact_offset_m must be finite and within 5 mm")


def _finger_of_body_names(names: list[str], prefix: str, profile) -> np.ndarray:
    """Part id per body: finger by link prefix, the palm body PALM_ID."""
    stripped = [name[len(prefix) :] if name.startswith(prefix) else name for name in names]
    parts = finger_ids(stripped, profile.finger_link_prefixes).astype(np.int64)
    parts[np.asarray([name == profile.palm_link for name in stripped])] = PALM_ID
    return parts


def _outward(field, point: np.ndarray) -> np.ndarray:
    _, gradient = field.phi_and_grad(point[None])
    gradient = np.asarray(gradient, np.float64).reshape(3)
    norm = float(np.linalg.norm(gradient))
    return gradient / norm if norm > 1.0e-9 else np.zeros(3)


def _outward_batch(field, points: np.ndarray) -> np.ndarray:
    """Unit outward SDF gradient at every point (zero where undefined)."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    _, gradient = field.phi_and_grad(points)
    gradient = np.asarray(gradient, np.float64).reshape(len(points), 3)
    norm = np.linalg.norm(gradient, axis=1, keepdims=True)
    return np.divide(gradient, norm, out=np.zeros_like(gradient), where=norm > 1.0e-9)


class _Evaluator:
    """Exact per-finger status of one Shadow pose against the object."""

    def __init__(
        self,
        refiner,
        field,
        probe: ObjectProbe,
        anchors: np.ndarray,
        anchor_fingers: np.ndarray,
        targets: list,
        config: dict,
        object_points: np.ndarray,
        sample_area: float,
    ):
        self.refiner = refiner
        self.object_points = np.asarray(object_points, np.float64).reshape(-1, 3)
        self.sample_area = float(sample_area)
        # Finger links with an SDF of their visual mesh; object samples inside
        # them are the swallowed-object term.  Flat list indexed by "link".
        self.links = []
        self.finger_links = {finger: [] for finger in range(len(PART_NAMES))}
        profile = refiner.profile
        for link_name, body_id, sdf, lower, upper in refiner.link_sdfs():
            finger = (
                PALM_ID
                if link_name == profile.palm_link
                else int(finger_ids([link_name], profile.finger_link_prefixes)[0])
            )
            if finger < 0:
                continue
            self.finger_links[finger].append(len(self.links))
            self.links.append((int(body_id), sdf, lower, upper))
        self.robot = refiner.robot
        self.field = field
        self.probe = probe
        self.anchors = np.asarray(anchors, np.int64)
        self.anchor_fingers = np.asarray(anchor_fingers, np.int64)
        self.targets = targets
        self.config = config
        model = self.robot.model
        mujoco = refiner.mujoco
        body_names = [
            str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(body)))
            for body in range(model.nbody)
        ]
        body_fingers = _finger_of_body_names(body_names, refiner.body_prefix, profile)
        self.dense_fingers = body_fingers[refiner.dense_surface_body]
        self.dense_tolerance = float(config["repair_dense_depth_tolerance_m"])
        self.gap = float(config["repair_contact_gap_m"])
        # Weight of the contact band, applied to its residual term and to its
        # Gauss-Newton row alike (1 = same currency as a millimetre of depth).
        self.band_weight = float(config.get("repair_band_weight", 1.0))
        self.active = np.asarray(
            [
                bool(np.any(self.anchor_fingers == finger)) and targets[finger] is not None
                for finger in range(len(PART_NAMES))
            ]
        )

    def _object_inside(self) -> dict:
        """Per finger: object samples deeper than the tolerance inside any of
        the finger's link meshes (robot state must be current)."""
        points = self.object_points
        data = self.robot.data
        result = {}
        for finger in range(len(PART_NAMES)):
            depth = np.zeros(len(points), np.float64)
            link_of = np.full(len(points), -1, np.int64)
            local_of = np.zeros((len(points), 3), np.float64)
            for link in self.finger_links[finger]:
                body_id, sdf, lower, upper = self.links[link]
                if not len(points):
                    break
                rotation = data.xmat[body_id].reshape(3, 3)
                local = (points - data.xpos[body_id]) @ rotation
                candidates = np.flatnonzero(np.all((local >= lower) & (local <= upper), axis=1))
                if not len(candidates):
                    continue
                value = sdf.penetration(local[candidates])
                deeper = value > depth[candidates]
                rows = candidates[deeper]
                depth[rows] = value[deeper]
                link_of[rows] = link
                local_of[rows] = local[rows]
            violating = np.flatnonzero(depth > self.dense_tolerance)
            result[finger] = {
                "indices": violating,
                "links": link_of[violating],
                "local": local_of[violating],
                "depths": depth[violating],
                "max_depth_m": float(depth.max()) if len(points) else 0.0,
            }
        return result

    def hand_gradients(self, inside: dict) -> np.ndarray:
        """Unit gradient of the link SDF (pointing deeper into the link) at the
        swallowed samples, world frame, by central differences."""
        step = 5.0e-4
        local = np.asarray(inside["local"], np.float64).reshape(-1, 3)
        links = np.asarray(inside["links"], np.int64)
        result = np.zeros((len(local), 3), np.float64)
        for link in np.unique(links):
            rows = np.flatnonzero(links == link)
            body_id, sdf, _, _ = self.links[int(link)]
            if sdf.tree is not None:
                result[rows] = sdf.inward(local[rows]) @ self.robot.data.xmat[body_id].reshape(3, 3).T
                continue
            gradient = np.empty((len(rows), 3), np.float64)
            for axis in range(3):
                offset = np.zeros(3)
                offset[axis] = step
                plus = np.asarray(sdf((local[rows] + offset).astype(np.float32)), np.float64)
                minus = np.asarray(sdf((local[rows] - offset).astype(np.float32)), np.float64)
                gradient[:, axis] = (plus - minus) / (2.0 * step)
            world = gradient @ self.robot.data.xmat[body_id].reshape(3, 3).T
            norm = np.linalg.norm(world, axis=1, keepdims=True)
            result[rows] = np.divide(world, norm, out=np.zeros_like(world), where=norm > 1.0e-9)
        return result

    def evaluate(self, qpos: np.ndarray) -> dict:
        robot = self.robot
        robot.set_qpos(qpos)
        keypoints = robot.keypoints_full()
        samples = robot.surface_points()
        dense = self.refiner._dense_surface_points()
        dense_phi = self.field.phi(dense)
        anchor_points = samples[self.anchors]
        object_inside = self._object_inside()
        statuses = {}
        for finger, name in enumerate(PART_NAMES):
            chain = FINGER_CHAINS.get(name)
            if chain is None:
                # The palm has no keypoint chain: never a crossing.
                crossing = {"label": "clear", "entry_to_tip_m": 0.0, "first_entry": None}
            else:
                crossing = polyline_crossings(self.probe, keypoints, chain)
            entry = None
            if crossing["first_entry"] is not None:
                first = crossing["first_entry"]
                normal = first["normal_local"]
                if normal is None:
                    normal = _outward(self.field, keypoints[chain[0]])
                entry = {
                    "segment": int(first["segment"]),
                    "alpha": float(first["alpha"]),
                    "normal": np.asarray(normal, np.float64),
                    "direction": np.asarray(first["direction_local"], np.float64),
                }
            dense_rows = np.flatnonzero(self.dense_fingers == finger)
            dense_depth = 0.0
            dense_deepest = None
            # Every vertex of the finger deeper than the tolerance: each one
            # becomes a depth row (a single "deepest vertex" row cannot see
            # that pulling one vertex out pushes its neighbours in).
            dense_violating = np.empty(0, np.int64)
            dense_violating_depth = np.empty(0, np.float64)
            if len(dense_rows):
                local = np.maximum(-dense_phi[dense_rows], 0.0)
                index = int(np.argmax(local))
                dense_depth = float(local[index])
                if dense_depth > 0.0:
                    dense_deepest = int(dense_rows[index])
                deep = np.flatnonzero(local > self.dense_tolerance)
                dense_violating = dense_rows[deep]
                dense_violating_depth = local[deep]
            dense_excess_sum = float(np.maximum(dense_violating_depth - self.dense_tolerance, 0.0).sum())
            band = None
            band_anchor = None
            band_direction = None
            if self.active[finger]:
                anchor_rows = np.flatnonzero(self.anchor_fingers == finger)
                points = anchor_points[anchor_rows]
                distance, index = self.targets[finger].query(points, k=1)
                best = int(np.argmin(distance))
                band = float(distance[best])
                band_anchor = int(self.anchors[anchor_rows[best]])
                offset = points[best] - self.targets[finger].data[int(index[best])]
                norm = float(np.linalg.norm(offset))
                band_direction = offset / norm if norm > 1.0e-9 else np.zeros(3)
            inside = object_inside[finger]
            inside_count = int(len(inside["indices"]))
            statuses[name] = {
                "label": crossing["label"],
                "entry_to_tip_m": float(crossing["entry_to_tip_m"]),
                "entry": entry,
                "object_inside": inside,
                "object_inside_count": inside_count,
                # Smooth in the pose: sqrt(area-weighted excess depth / tolerance)
                # instead of sqrt(count * area), so a sample crossing the 2 mm
                # threshold no longer makes the residual jump.
                "object_inside_len_m": float(
                    np.sqrt(
                        self.sample_area
                        * np.maximum(inside["depths"] - self.dense_tolerance, 0.0).sum()
                        / self.dense_tolerance
                    )
                ),
                "object_inside_max_m": inside["max_depth_m"],
                "dense_depth_m": dense_depth,
                "dense_deepest": dense_deepest,
                "dense_violating": dense_violating,
                "dense_violating_depth": dense_violating_depth,
                "dense_excess_sum_m": dense_excess_sum,
                "band_m": band,
                "band_anchor": band_anchor,
                "band_direction": band_direction,
            }
        if self.config.get("repair_replay_weight", 0) > 0:
            geometry = self.refiner.replay_geometry
            tol = float(self.config.get("repair_replay_tolerance_m", self.dense_tolerance))
            for part, data in geometry.query(qpos, tol).items():
                statuses[part]["replay"] = data
        return {"keypoints": keypoints, "samples": samples, "dense_phi": dense_phi, "statuses": statuses}

    def residual(self, status: dict) -> float:
        """Per-finger residual, gated by the crossing state.

        A crossing finger contributes its crossing length only: the depth,
        swallowed-object and band terms stay switched off until the chain is
        back outside the object (their per-point directions are unreliable
        while the finger is through it, and their many rows would outvote
        the single crossing row).  A clear finger contributes
        depth excess + sqrt(swallowed object area) + band excess.
        """
        if status["label"] != "clear":
            return self.config.get("repair_crossing_weight", 1.0) * float(status["entry_to_tip_m"])
        if self.config.get("repair_l1_accept", False):
            # The line search in the retargeting algorithm uses the L1
            # norm of the same residual vector as the normal equations.
            # This includes every active visual vertex and object sample.
            value = status["dense_excess_sum_m"] + float(
                (status["object_inside"]["depths"] - self.dense_tolerance).sum()
            )
        else:
            value = max(0.0, status["dense_depth_m"] - self.dense_tolerance)
            value += status["object_inside_len_m"]
        if "replay" in status:
            value += self.config["repair_replay_weight"] * float(status["replay"]["excess"].sum())
        if status["band_m"] is not None:
            value += self.band_weight * max(0.0, status["band_m"] - self.gap)
        return float(value)

    def clear(self, status: dict) -> bool:
        """Crossing-free, within the depth tolerance and swallowing no object
        sample deeper than it (band ignored)."""
        return bool(
            status["label"] == "clear"
            and status["dense_depth_m"] <= self.dense_tolerance + FEASIBLE_EPS_M
            and status["object_inside_count"] == 0
            and ("replay" not in status or not len(status["replay"]["excess"]))
        )

    def in_band(self, status: dict) -> bool:
        return bool(status["band_m"] is None or status["band_m"] <= self.gap + FEASIBLE_EPS_M)

    def feasible(self, status: dict) -> bool:
        return self.clear(status) and self.in_band(status)

    def worse(self, now: dict, was: dict) -> bool:
        if LABEL_ORDER[now["label"]] > LABEL_ORDER[was["label"]]:
            return True
        if now["dense_depth_m"] > max(was["dense_depth_m"], self.dense_tolerance) + GUARD_SLACK_M:
            return True
        if now["object_inside_len_m"] > was["object_inside_len_m"] + GUARD_SLACK_M:
            return True
        if (
            now["band_m"] is not None
            and was["band_m"] is not None
            and now["band_m"] > max(was["band_m"], self.gap) + GUARD_SLACK_M
        ):
            return True
        return False

    def relative_residual(self, now: dict, was: dict) -> float:
        value = 0.0
        if LABEL_ORDER[now["label"]] > LABEL_ORDER[was["label"]]:
            value += now["entry_to_tip_m"]
        value += max(0.0, now["dense_depth_m"] - max(was["dense_depth_m"], self.dense_tolerance))
        value += max(0.0, now["object_inside_len_m"] - was["object_inside_len_m"])
        if now["band_m"] is not None and was["band_m"] is not None:
            value += self.band_weight * max(0.0, now["band_m"] - max(was["band_m"], self.gap))
        return float(value)


def _public(status: dict) -> dict:
    return {
        "replay_depth_mm": 1000.0 * status.get("replay", {}).get("peak", 0.0),
        "label": status["label"],
        "entry_to_tip_mm": status["entry_to_tip_m"] * 1000.0,
        "dense_depth_mm": status["dense_depth_m"] * 1000.0,
        "dense_violating_count": int(len(status["dense_violating"])),
        "dense_excess_sum_mm": status["dense_excess_sum_m"] * 1000.0,
        "object_inside_count": int(status["object_inside_count"]),
        "object_inside_area_mm2": status["object_inside_len_m"] ** 2 * 1.0e6,
        "object_inside_max_depth_mm": status["object_inside_max_m"] * 1000.0,
        "band_mm": (None if status["band_m"] is None else status["band_m"] * 1000.0),
    }


def repair_chain(
    refiner,
    qpos0: np.ndarray,
    object_mesh: trimesh.Trimesh,
    field,
    anchors: np.ndarray,
    anchor_fingers: np.ndarray,
    guidance: dict,
    joint_limits: np.ndarray | None,
) -> tuple[np.ndarray, dict]:
    """Project ``qpos0`` to a crossing-free, in-band Shadow pose.

    Returns the accepted qpos (``qpos0`` itself when the repair is rejected or
    unresolved) and a JSON-safe report.
    """
    from scipy.spatial import cKDTree

    config = refiner.config
    validate_chain_repair_config(config)
    robot = refiner.robot
    mujoco = refiner.mujoco
    nv = robot.nv
    qpos0 = np.asarray(qpos0, np.float64)
    anchors = np.asarray(anchors, np.int64)
    anchor_fingers = np.asarray(anchor_fingers, np.int64)

    # Band targets: region points shifted along the outward normal by the
    # contact offset (negative = slightly inside), so "anchor within gap of a
    # target" means the pad sits in [offset - gap, offset + gap] of the surface.
    offset = float(config["repair_contact_offset_m"])
    targets = []
    for points, normals in zip(
        guidance["target_points_by_finger"], guidance["target_normals_by_finger"], strict=True
    ):
        points = np.asarray(points, np.float64).reshape(-1, 3)
        normals = np.asarray(normals, np.float64).reshape(-1, 3)
        targets.append(cKDTree(points + offset * normals) if len(points) else None)
    palm_points = np.asarray(guidance.get("palm_target_points", np.empty((0, 3))), np.float64).reshape(
        -1, 3
    )
    palm_normals = np.asarray(guidance.get("palm_target_normals", np.empty((0, 3))), np.float64).reshape(
        -1, 3
    )
    targets.append(cKDTree(palm_points + offset * palm_normals) if len(palm_points) else None)
    probe = ObjectProbe("contact_object", "<stage7 object mesh>", mesh=object_mesh)
    # Swallowed-object term: the guidance's object surface samples, each
    # standing for an equal share of the object's surface area.
    object_points = np.asarray(guidance.get("object_points", np.empty((0, 3))), np.float64).reshape(-1, 3)
    if config.get("repair_reverse_samples"):
        # Refine integration on the object surface independently of the
        # anchor sampling, which must match the original contact targets.
        object_points = trimesh.sample.sample_surface(
            object_mesh, int(config["repair_reverse_samples"]), seed=int(config["object_surface_seed"])
        )[0]
    sample_area = float(object_mesh.area) / max(len(object_points), 1)
    evaluator = _Evaluator(
        refiner, field, probe, anchors, anchor_fingers, targets, config, object_points, sample_area
    )

    joint_lower = robot.joint_lower.copy()
    joint_upper = robot.joint_upper.copy()
    if joint_limits is not None:
        limits = np.asarray(joint_limits, np.float64)
        joint_lower = np.maximum(joint_lower, limits[:, 0])
        joint_upper = np.minimum(joint_upper, limits[:, 1])
    # A geared hand (the Inspire: 12 joints, 6 motors) can only hold poses on the
    # coupling manifold.  Nothing upstream knows that -- Pinocchio drops the URDF
    # <mimic> tag, so the Wuji solution this starts from violates the relations by
    # a median 44 deg -- and simply projecting the finished pose costs a median
    # 17 mm of fingertip placement, which is enough to lose the grasp.  So the
    # start point is projected once and every candidate the line search evaluates
    # is projected again: the search then happens on the manifold instead of being
    # corrected off it afterwards.  A fully actuated hand is unaffected.
    coupled_names = [name[len(refiner.body_prefix) :] for name in refiner.model_joint_names]
    replay_profile = replay_hand_profile(refiner.profile.name)
    couple_limits = (joint_lower, joint_upper)

    def couple(values: np.ndarray) -> np.ndarray:
        if not replay_profile.coupled_joints:
            return values
        projected, _ = project_to_coupled(
            replay_profile, values, joint_names=coupled_names, limits=couple_limits
        )
        return projected

    if replay_profile.coupled_joints:
        qpos0 = np.asarray(qpos0, np.float64).copy()
        qpos0[7:] = couple(np.clip(qpos0[7:], joint_lower, joint_upper))

    tangent_lower = joint_lower - qpos0[7:]
    tangent_upper = joint_upper - qpos0[7:]
    if config.get("repair_joint_cap_rad", 0.0) > 0:
        cap = float(config["repair_joint_cap_rad"])
        tangent_lower = np.maximum(tangent_lower, -cap)
        tangent_upper = np.minimum(tangent_upper, cap)
        if np.any(tangent_lower > tangent_upper):
            raise ValueError("no allowed joint increment inside the URDF limits")

    # Joint -> finger map in tangent coordinates (6 root + finger joints).
    prefix = refiner.body_prefix
    joint_fingers = np.full(nv, -1, np.int64)
    for index, name in enumerate(refiner.model_joint_names):
        short = name[len(prefix) :].lower()
        for finger, finger_prefix in enumerate(refiner.profile.finger_link_prefixes):
            if short.startswith(finger_prefix):
                joint_fingers[6 + index] = finger
                break

    translation_cap = float(config["repair_root_translation_cap_m"])
    rotation_cap = float(config["repair_root_rotation_cap_rad"])
    max_iterations = int(config["repair_max_iterations"])
    w_anchor = float(config["repair_metric_anchor_weight_per_mm2"]) * 1.0e6
    w_root_t = float(config["repair_metric_root_translation_weight_per_mm2"]) * 1.0e6
    w_root_r = float(config["repair_metric_root_rotation_weight_per_deg2"]) * (180.0 / np.pi) ** 2
    w_joint = float(config["repair_metric_joint_weight_per_deg2"]) * (180.0 / np.pi) ** 2

    def project(x: np.ndarray) -> np.ndarray:
        value = np.asarray(x, np.float64).copy()
        norm = float(np.linalg.norm(value[:3]))
        if norm > translation_cap:
            value[:3] *= translation_cap / norm
        norm = float(np.linalg.norm(value[3:6]))
        if norm > rotation_cap:
            value[3:6] *= rotation_cap / norm
        value[6:] = np.clip(value[6:], tangent_lower, tangent_upper)
        return value

    def kinematics(x: np.ndarray):
        candidate = robot.integrate(qpos0, x)
        candidate[7:] = couple(np.clip(candidate[7:], joint_lower, joint_upper))
        return candidate

    x = np.zeros(nv, np.float64)
    qpos = kinematics(x)
    state = evaluator.evaluate(qpos)
    samples0 = state["samples"].copy()
    status_before = {name: dict(status) for name, status in state["statuses"].items()}
    flagged = [name for name in PART_NAMES if not evaluator.feasible(status_before[name])]
    report = {
        "status": "clear",
        "changed": False,
        "flagged_fingers": flagged,
        "working_fingers": [],
        "active_fingers": [
            PART_NAMES[finger] for finger in range(len(PART_NAMES)) if evaluator.active[finger]
        ],
        "iterations": 0,
        "stalled": False,
        "mean_surface_displacement_mm": 0.0,
        "root_translation_mm": 0.0,
        "root_rotation_deg": 0.0,
        "joint_max_delta_deg": 0.0,
        "residual_history_mm": [],
        "trace": [],
        "per_finger_before": {name: _public(status) for name, status in status_before.items()},
        "per_finger_after": {name: _public(status) for name, status in status_before.items()},
        "unresolved_fingers": [],
        "contact_offset_mm": offset * 1000.0,
        "contact_gap_mm": float(config["repair_contact_gap_m"]) * 1000.0,
    }
    if not flagged:
        return qpos0.copy(), report

    # No working/guarded split: every finger that
    # violates anything at the current iterate gets rows, all joints and the
    # root are free, and a finger pushed into the object while freeing another
    # simply gets rows of its own on the next iteration.  Acceptance is the
    # lexicographic order on the sum over all five fingers, so such a trade
    # is taken only when the hand as a whole improves.  Fingers without rows
    # receive no joint motion from the minimal-norm step.
    # Ordered on purpose: the residual sums over it, and a set of strings
    # iterates in a per-process (hash-seed) order that changes the last bits.
    working = tuple(PART_NAMES)
    others = []
    free_index = np.arange(nv)
    report["working_fingers"] = list(PART_NAMES)

    def total_residual(statuses: dict) -> tuple[int, float]:
        """(crossing working fingers, geometric residual in metres).

        Compared lexicographically: freeing a finger from the object is
        progress even though its depth, swallowed and band terms switch on
        at that moment and may raise the geometric part.
        """
        crossing = sum(1 for name in working if statuses[name]["label"] != "clear")
        value = sum(evaluator.residual(statuses[name]) for name in working)
        value += sum(evaluator.relative_residual(statuses[name], status_before[name]) for name in others)
        return crossing, float(value)

    def better(now: tuple, was: tuple) -> bool:
        return now[0] < was[0] or (now[0] == was[0] and now[1] < was[1] - 1.0e-6)

    def worse_elsewhere(statuses: dict) -> bool:
        return any(evaluator.worse(statuses[name], status_before[name]) for name in others)

    def keypoint_jacobians_full() -> np.ndarray:
        compact = robot.keypoint_jacobians()
        full = np.zeros((21, 3, nv), np.float64)
        full[np.asarray(robot.kp_ids, np.int64)] = compact
        return full

    def constraint_rows(state: dict, jac_keypoints: np.ndarray):
        rows, values = [], []
        coherence = {}
        statuses = state["statuses"]
        sample_cache = {}

        def sample_jacobian(index: int) -> np.ndarray:
            if index not in sample_cache:
                sample_cache[index] = robot.surface_jacobians(np.asarray([index]))[0]
            return sample_cache[index]

        for name in PART_NAMES:
            status = statuses[name]
            chain = FINGER_CHAINS.get(name)
            guard = None if name in working else status_before[name]
            finger_exit = None
            crossing_row = (
                status["label"] != "clear"
                and status["entry"] is not None
                and (guard is None or LABEL_ORDER[status["label"]] > LABEL_ORDER[guard["label"]])
            )
            if crossing_row:
                entry = status["entry"]
                a, b = chain[entry["segment"]], chain[entry["segment"] + 1]
                jac_point = (1.0 - entry["alpha"]) * jac_keypoints[a] + entry["alpha"] * jac_keypoints[b]
                cosine = float(np.dot(entry["normal"], entry["direction"]))
                if cosine > -MIN_ENTRY_COSINE:
                    cosine = -MIN_ENTRY_COSINE
                row = (entry["normal"] @ jac_point) / cosine
                if config.get("repair_tail_derivative") and status["label"] != "wrist_inside":
                    from .crossing_length import tail_jacobian

                    ids = list(chain)
                    row += tail_jacobian(
                        state["keypoints"][ids], jac_keypoints[ids], entry["segment"], entry["alpha"]
                    )
                # Calibrate one chain row against a variable number of mesh
                # samples on an uncrossed link. Use the same multiplier for
                # the residual, its derivative and the line search.
                weight = config.get("repair_crossing_weight", 1.0)
                rows.append(weight * row)
                values.append(weight * status["entry_to_tip_m"])
            if guard is None and status["label"] != "clear":
                # Crossing working finger: the crossing row alone drives it.
                continue
            allowed = (
                evaluator.dense_tolerance
                if guard is None
                else max(guard["dense_depth_m"], evaluator.dense_tolerance)
            )
            deep = status["dense_violating_depth"] > allowed
            if deep.any():
                indices = status["dense_violating"][deep]
                excess = status["dense_violating_depth"][deep] - allowed
                points = refiner._dense_surface_points()[indices]
                # One direction per finger: minus the mean outward normal of
                # the finger's own penetrating surface -- the way the surface
                # pushed in, reversed.  It never consults the object's normals,
                # so thin objects cannot point it at the far face.
                bodies = refiner.dense_surface_body[indices]
                rotations = robot.data.xmat[bodies].reshape(-1, 3, 3)
                world = np.einsum("nij,nj->ni", rotations, refiner.dense_surface_normal_local[indices])
                mean = world.mean(axis=0)
                norm = float(np.linalg.norm(mean))
                # For an uncrossed digit, the local linearization of each
                # signed distance can differ across adjacent faces. Keep the
                # entry direction for actual crossings in the branch above.
                if norm > 1.0e-9 and not config.get("repair_exact_jacobian", False):
                    finger_exit = -mean / norm
                    normals = np.tile(finger_exit, (len(indices), 1))
                else:
                    normals = _outward_batch(field, points)
                jacobians = refiner._dense_surface_jacobians(indices)
                rows.extend(-np.einsum("kc,kcv->kv", normals, jacobians))
                values.extend(excess.tolist())
                # Diagnostic: |mean unit normal| (1 = all rows agree on the
                # exit direction, 0 = opposite faces cancel out).
                coherence[name] = float(np.linalg.norm(normals.mean(axis=0)))
            if "replay" in status and len(status["replay"]["excess"]):
                samples = status["replay"]
                scale = float(config["repair_replay_weight"])
                jac = refiner._point_jacobians(samples["points"], samples["bodies"])
                rows.extend(-scale * np.einsum("kc,kcv->kv", samples["normals"], jac))
                values.extend((scale * samples["excess"]).tolist())
            # Swallowed object samples: move the link along the inward SDF
            # gradient by the sample's excess depth so the sample leaves it.
            inside = status["object_inside"]
            allowed_len = 0.0 if guard is None else guard["object_inside_len_m"]
            if len(inside["indices"]) and status["object_inside_len_m"] > allowed_len + FEASIBLE_EPS_M:
                points = evaluator.object_points[inside["indices"]]
                bodies = [evaluator.links[int(link)][0] for link in inside["links"]]
                # The link leaves along the finger's exit direction; without
                # one (no violating vertex) fall back to the link SDF gradient.
                gradients = (
                    np.tile(finger_exit, (len(points), 1))
                    if finger_exit is not None
                    else evaluator.hand_gradients(inside)
                )
                jacobians = refiner._point_jacobians(points, np.asarray(bodies))
                rows.extend(-np.einsum("kc,kcv->kv", gradients, jacobians))
                values.extend((inside["depths"] - evaluator.dense_tolerance).tolist())
                coherence["object:" + name] = float(np.linalg.norm(gradients.mean(axis=0)))
            if status["band_m"] is not None:
                allowed = (
                    evaluator.gap
                    if guard is None
                    else max(
                        guard["band_m"] if guard["band_m"] is not None else evaluator.gap, evaluator.gap
                    )
                )
                excess = status["band_m"] - allowed
                if excess > 0.0 and status["band_anchor"] is not None:
                    rows.append(
                        evaluator.band_weight
                        * (status["band_direction"] @ sample_jacobian(status["band_anchor"]))
                    )
                    values.append(evaluator.band_weight * excess)
        return rows, values, coherence

    def metric_matrix() -> np.ndarray:
        matrix = np.zeros((nv, nv), np.float64)
        if len(anchors):
            jac_anchor = robot.surface_jacobians(anchors)
            flat = jac_anchor.reshape(-1, nv)
            matrix += w_anchor * (flat.T @ flat) / max(len(anchors), 1)
        matrix[:3, :3] += w_root_t * np.eye(3)
        matrix[3:6, 3:6] += w_root_r * np.eye(3)
        joint_index = np.arange(6, nv)
        matrix[joint_index, joint_index] += w_joint
        return matrix

    step_cap = float(config["repair_step_cap_m"])

    def all_feasible(statuses: dict) -> bool:
        return all(evaluator.feasible(statuses[name]) for name in working)

    # One joint solve: the crossing, depth and band rows of every working
    # finger are driven to zero together, i.e. the residual is
    # indicator(crossing) * crossing length + depth excess + band excess.
    # The former two-phase schedule (clear the object first, then pull the pad
    # into the band) dated from the squeeze band inside the object, where the
    # two criteria conflicted; with the band centred on the surface they agree.
    history = [total_residual(state["statuses"])[1] * 1000.0]
    iterations = 0
    stalled = False
    trace = []
    residual = total_residual(state["statuses"])
    start_residual = residual
    previous_valid = None
    feasible = all_feasible(state["statuses"])
    # A neighboring robot pose, expressed in the current object frame,
    # is a proposed first step. Keep the original Wuji anchor selection,
    # joint and root bounds, and the same per-finger and lexicographic tests.
    seed = getattr(refiner, "transported_qpos", None)
    if seed is not None:
        dq = np.zeros(nv, np.float64)
        mujoco.mj_differentiatePos(robot.model, dq, 1.0, qpos0, seed)
        weight = float(config.get("repair_object_warm", 1.0))
        if not 0.0 < weight <= 1.0 or not np.isfinite(dq).all():
            raise ValueError("invalid object-frame warm start")
        report["object_warm"] = {
            "accepted": False,
            "distance_mm": float(np.linalg.norm(dq[:3]) * 1000.0),
            "rotation_deg": float(np.rad2deg(np.linalg.norm(dq[3:6]))),
        }
        # A release or a new grasp may change the contact side. Never
        # interpolate a long arc through the object in this case.
        if (
            np.linalg.norm(dq[:3]) <= 2.5 * translation_cap
            and np.linalg.norm(dq[3:6]) <= 2.5 * rotation_cap
        ):
            for ratio in (weight, weight * 0.5, weight * 0.25):
                trial_x = project(ratio * dq)
                trial_qpos = kinematics(trial_x)
                ts = evaluator.evaluate(trial_qpos)
                score = total_residual(ts["statuses"])
                if better(score, residual) and all(
                    LABEL_ORDER[ts["statuses"][name]["label"]] <= LABEL_ORDER[status_before[name]["label"]]
                    for name in working
                ):
                    x, qpos, state, residual = trial_x, trial_qpos, ts, score
                    previous_valid = (x, qpos, state, residual, 0)
                    feasible = all_feasible(ts["statuses"])
                    history.append(residual[1] * 1000.0)
                    report["object_warm"].update(accepted=True, ratio=ratio)
                    break
        robot.set_qpos(qpos)
    while not feasible and iterations < max_iterations and not stalled:
        iterations += 1
        t_iteration = time.perf_counter()
        robot.set_qpos(qpos)
        jac_keypoints = keypoint_jacobians_full()
        rows, values, coherence = constraint_rows(state, jac_keypoints)
        if not rows:
            stalled = True
            break
        jac_r = np.stack(rows)[:, free_index]
        r = np.asarray(values, np.float64)
        metric = metric_matrix()[np.ix_(free_index, free_index)]
        metric += 1.0e-9 * np.trace(metric) / len(free_index) * np.eye(len(free_index))
        metric_inv = np.linalg.inv(metric)
        # Damped minimal-norm Gauss-Newton step. Solved in the tangent space
        # (one equation per free coordinate) rather than through the row Gram
        # matrix: with one row per violating vertex there can be thousands of
        # rows, and (J^T J + damping M)^-1 J^T equals
        # M^-1 J^T (J M^-1 J^T + damping I)^-1 exactly (push-through identity).
        gain = float(np.einsum("rv,vw,rw->", jac_r, metric_inv, jac_r))
        damping = float(config.get("repair_damping", 1.0e-2)) * max(gain / len(rows), 1.0e-12)
        # Optionally account for saturated joints in the same damped
        # normal equations. Increase damping only after the prescribed
        # geometric backtracking fails. The returned pose is always scored
        # by the original lexicographic crossing/residual test.
        bounded = bool(config.get("repair_bounded_step", False))
        if bounded:
            from .bounded_step import box_solve, tangent_add
        factors = (1.0, 20.0, 200.0) if bounded else (1.0,)
        alphas = LINE_SEARCH_ALPHAS + ((0.0625, 0.03125) if bounded else ())
        accepted = False
        attempts = []
        for factor in factors:
            robot.set_qpos(qpos)
            delta = np.zeros(nv, np.float64)
            A = jac_r.T @ jac_r + factor * damping * metric
            b = -(jac_r.T @ r)
            if bounded:
                lower = np.r_[np.full(6, -np.inf), tangent_lower - x[6:]]
                upper = np.r_[np.full(6, np.inf), tangent_upper - x[6:]]
                delta[free_index] = box_solve(A, b, lower[free_index], upper[free_index])
            else:
                delta[free_index] = np.linalg.solve(A, b)
            # Trust region on the predicted motion of keypoints and anchors.
            predicted = np.einsum("kcv,v->kc", jac_keypoints, delta)
            motion = float(np.linalg.norm(predicted, axis=1).max())
            if len(anchors):
                anchor_motion = np.einsum("acv,v->ac", robot.surface_jacobians(anchors), delta)
                motion = max(motion, float(np.linalg.norm(anchor_motion, axis=1).max()))
            step_scale = min(1.0, step_cap / motion) if motion > 0 else 1.0
            delta *= step_scale
            motion *= step_scale
            linearize_ms = (time.perf_counter() - t_iteration) * 1000.0
            for alpha in alphas:
                t_attempt = time.perf_counter()
                x_try = project(tangent_add(x, alpha * delta) if bounded else x + alpha * delta)
                qpos_try = kinematics(x_try)
                state_try = evaluator.evaluate(qpos_try)
                residual_try = total_residual(state_try["statuses"])
                ok_try = all_feasible(state_try["statuses"])
                blocked = worse_elsewhere(state_try["statuses"])
                attempts.append(
                    {
                        "damping_factor": factor,
                        "alpha": alpha,
                        "motion_mm": alpha * motion * 1000.0,
                        "residual_mm": residual_try[1] * 1000.0,
                        "crossing_fingers": residual_try[0],
                        "feasible": ok_try,
                        "blocked": blocked,
                        "evaluate_ms": (time.perf_counter() - t_attempt) * 1000.0,
                        "per_finger": {name: _public(state_try["statuses"][name]) for name in working},
                    }
                )
                if blocked:
                    continue
                if ok_try or better(residual_try, residual):
                    x, qpos, state, residual = x_try, qpos_try, state_try, residual_try
                    feasible = ok_try
                    if config.get("repair_remember_valid", False) and all(
                        LABEL_ORDER[state["statuses"][k]["label"]] <= LABEL_ORDER[status_before[k]["label"]]
                        for k in working
                    ):
                        previous_valid = (x, qpos, state, residual, iterations)
                    accepted = True
                    break
            if accepted:
                break
        trace.append(
            {
                "iteration": iterations,
                "rows": len(rows),
                "depth_normal_coherence": coherence,
                "step_scale": step_scale,
                "motion_mm": motion * 1000.0,
                "linearize_ms": linearize_ms,
                "accepted": accepted,
                "attempts": attempts,
            }
        )
        history.append(residual[1] * 1000.0)
        if not accepted:
            stalled = True

    if previous_valid is not None:
        # Tentative iterates can trade one crossing against another. If
        # this violates the final no-worse guard, return the last accepted
        # iterate satisfying the guard instead of discarding all progress.
        x, qpos, state, residual, k_valid = previous_valid
        report["accepted_iteration"] = int(k_valid)
        robot.set_qpos(qpos)
    displacement_mm = float(np.linalg.norm(state["samples"] - samples0, axis=1).mean() * 1000.0)
    # Two outcomes only.  "improved": no guarded finger worse, no working
    # finger's crossing label worse, and the end state's (crossing fingers,
    # geometric residual) strictly better than the start's -- the same order
    # the line search accepts steps by.  Otherwise the Wuji pose is kept.
    labels_kept = all(
        LABEL_ORDER[state["statuses"][name]["label"]] <= LABEL_ORDER[status_before[name]["label"]]
        for name in working
    )
    improved = bool(
        better(residual, start_residual) and labels_kept and not worse_elsewhere(state["statuses"])
    )
    outcome = "improved" if improved else "not_improved"
    apply = improved
    final_qpos = qpos if apply else qpos0.copy()
    final_statuses = state["statuses"] if apply else status_before
    velocity = np.zeros(nv, np.float64)
    mujoco.mj_differentiatePos(robot.model, velocity, 1.0, qpos0, final_qpos)
    report.update(
        {
            "status": outcome,
            "changed": bool(apply and not np.array_equal(final_qpos, qpos0)),
            "iterations": iterations,
            "stalled": stalled,
            "link_solids": dict(getattr(refiner, "link_solid_report", {})),
            "reached": {
                "clear": all(evaluator.clear(final_statuses[name]) for name in working),
                "in_band": all(evaluator.in_band(final_statuses[name]) for name in working),
            },
            "feasible": bool(all(evaluator.feasible(final_statuses[name]) for name in working)),
            "mean_surface_displacement_mm": displacement_mm if apply else 0.0,
            "candidate_mean_surface_displacement_mm": displacement_mm,
            "root_translation_mm": float(np.linalg.norm(velocity[:3]) * 1000.0),
            "root_rotation_deg": float(np.degrees(np.linalg.norm(velocity[3:6]))),
            "joint_max_delta_deg": float(np.degrees(np.max(np.abs(velocity[6:])))),
            "residual_history_mm": [float(value) for value in history],
            "trace": trace,
            "per_finger_after": {name: _public(status) for name, status in final_statuses.items()},
            "unresolved_fingers": [
                name for name in PART_NAMES if not evaluator.feasible(final_statuses[name])
            ],
        }
    )
    return final_qpos, report
