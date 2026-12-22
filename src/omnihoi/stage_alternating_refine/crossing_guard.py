"""Finger-crossing entry repair and per-block guard for the alternating runner.

Two hooks around the formal Stage 5 / Stage 6 cycles:

* ``entry_repair`` runs once after the 10 mm interaction gate and before the
  first cycle. Every gate-in hand whose finger polyline crosses the object is
  projected to the nearest crossing-free pose by
  ``stage_mano_repair.repair.repair_hand`` (finger rotations and the rigid
  placement as one vector, reprojected-vertex metric). The repaired pose
  becomes the optimisation start and the Stage 5 prior anchor; a hand whose
  repair is rejected (mean vertex displacement over the cap) keeps its Stage 4
  pose and is flagged for review.
* ``block_guard`` runs after every block of either stage. It only ray-casts
  the five finger polylines (cheap) and compares the crossing label with the
  block start. Fingers that got worse first get a short projection (the same
  solver, restricted to those fingers, from the block end). Each hand shares
  one displacement budget across both stages and any retries in a cycle.
  If the projection cannot clear them, their three pose rows revert
  to the block start, and if that does not restore the label (a Stage 6 block
  also moved the rigid placement) the whole hand reverts. Block starts are
  known crossing-free states, so reverting never needs a search.

Both hooks share one CPU ``HandPoser`` and the object probes built from the
record mesh and the cached Stage 6 SDF grid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from omnihoi.mano_layer import rotmat_to_6d
from omnihoi.stage_mano_repair.geometry import ObjectProbe
from omnihoi.stage_mano_repair.repair import (
    LABEL_ORDER,
    HandParams,
    HandPoser,
    SurfaceDistance,
    finger_rows,
    finger_status,
    repair_hand,
)
from omnihoi.stage_refine.losses_physics import FINGER_NAMES

CONFIG_KEYS = (
    "labels",
    "margin_mm",
    "cap_mean_vertex_mm",
    "lambda_3d_px2_per_mm2",
    "max_iterations",
    "block_guard_iterations",
    "block_guard_cap_mean_vertex_mm",
)


RETRY_KEYS = (
    "retry",
    "retry_iterations",
    "retry_after_cycle",
    "relative_cap",
    "check_self",
    "finger_fallback",
    "constrained",
    "original_entry",
    "trust_region",
    "entry_subsets",
    "guard_backtrack",
)


def validate_config(config: dict) -> dict:
    config = dict(config or {})
    missing = [key for key in CONFIG_KEYS if key not in config]
    unknown = sorted(set(config) - set(CONFIG_KEYS) - set(RETRY_KEYS))
    if missing or unknown:
        raise ValueError(f"crossing_repair keys: missing {missing}, unknown {unknown}")
    if not isinstance(config["labels"], (list, tuple)) or not config["labels"]:
        raise ValueError("crossing_repair.labels must be a non-empty list")
    for key in (
        "margin_mm",
        "cap_mean_vertex_mm",
        "lambda_3d_px2_per_mm2",
        "block_guard_cap_mean_vertex_mm",
    ):
        if float(config[key]) < 0.0:
            raise ValueError(f"crossing_repair.{key} must be >= 0")
    for key in ("max_iterations", "block_guard_iterations"):
        if int(config[key]) < 1:
            raise ValueError(f"crossing_repair.{key} must be >= 1")
    if int(config.get("retry_iterations", 8)) < 1 or int(config.get("retry_after_cycle", 1)) < 1:
        raise ValueError("Invalid projection retry schedule")
    if float(config.get("relative_cap", 0)) < 0:
        raise ValueError("Projection cap relative to the distal phalanx must be nonnegative")
    return config


class CrossingGuard:
    def __init__(
        self, mano_data_dir: str, record, sdf_cache: str | Path | None, config: dict, *, sdf_pack=None
    ):
        self.config = validate_config(config)
        self.poser = HandPoser(mano_data_dir)
        pose = np.asarray(record.T_obj_cam, np.float64)
        probe = ObjectProbe(Path(record.obj_mesh_path).stem, record.obj_mesh_path)
        sdf_path = str(sdf_cache) if sdf_cache and Path(sdf_cache).is_file() else None
        self.objects = [(probe, pose, SurfaceDistance(sdf_path, probe, pose, sdf_pack=sdf_pack))]
        self.constrained = bool(config.get("constrained", False))
        self._cycle_remaining_mm: dict[tuple[int, int], float] = {}
        self.K = np.asarray(record.camera.K, np.float64)
        self.margin_m = float(self.config["margin_mm"]) / 1000.0
        self.labels = tuple(self.config["labels"])

    def _remaining_mm(self, cycle: int, hand) -> float:
        return self._cycle_remaining_mm.get(
            (cycle, int(hand.index)), float(self.config["block_guard_cap_mean_vertex_mm"])
        )

    # -- state helpers -----------------------------------------------------
    @staticmethod
    def _theta_6d(state: dict, slot: int, hand) -> np.ndarray:
        if "theta_6d" in state:
            return np.asarray(state["theta_6d"][slot], np.float64)
        import torch

        return rotmat_to_6d(torch.as_tensor(hand.hand_pose, dtype=torch.float64)).cpu().numpy()

    def _params(self, state: dict, slot: int, hand) -> HandParams:
        betas = (
            np.asarray(state["betas"][slot], np.float64)
            if "betas" in state
            else np.asarray(hand.betas, np.float64)
        )
        orient = (
            np.asarray(state["global_orient"][slot], np.float64)
            if "global_orient" in state
            else np.asarray(hand.global_orient, np.float64)[None]
        )
        return HandParams(
            theta_6d=self._theta_6d(state, slot, hand),
            betas=betas,
            global_orient=orient.reshape(1, 3, 3),
            T_HI=np.asarray(state["T_HI"][slot], np.float64),
            hand_scale=float(state["hand_scale"][slot]),
            is_right=bool(hand.is_right),
        )

    def labels_for(self, joints_cam: np.ndarray) -> dict[str, dict]:
        return {
            finger: finger_status(joints_cam, finger, self.objects, self.margin_m)
            for finger in FINGER_NAMES
        }

    def _write_hand(
        self, state: dict, slot: int, hand, params: HandParams, verts: np.ndarray, joints: np.ndarray
    ) -> None:
        count = len(state["hand_index"])
        for key, value, shape in (
            ("theta_6d", params.theta_6d, (count, 15, 6)),
            ("betas", params.betas, (count, 10)),
            ("global_orient", params.global_orient, (count, 1, 3, 3)),
            ("T_HI", params.T_HI, (count, 4, 4)),
            ("verts_cam", verts, (count, 778, 3)),
            ("joints_cam", joints, (count, 21, 3)),
        ):
            if key not in state:
                state[key] = np.zeros(shape, np.float64)
            state[key] = np.asarray(state[key], np.float64).copy()
            state[key][slot] = value
        if "faces" not in state:
            state["faces"] = np.zeros((count, 1538, 3), np.int64)
        state["faces"] = np.asarray(state["faces"]).copy()
        state["faces"][slot] = self.poser.faces(bool(hand.is_right))

    def _materialize(self, state: dict, hands) -> list[HandParams]:
        """Read every hand's parameters BEFORE any slot is written back.

        ``_write_hand`` creates missing state arrays (theta_6d, betas, ...)
        for all slots at once, so reading slot k after writing slot 0 would
        return zeros instead of the Stage 1 pose. Reading all slots first, and
        writing every slot back immediately, keeps the state consistent for
        multi-hand frames.
        """
        params = [self._params(state, slot, hand) for slot, hand in enumerate(hands)]
        for slot, (hand, value) in enumerate(zip(hands, params)):
            verts, joints = self.poser.pose(value)
            self._write_hand(state, slot, hand, value, verts, joints)
        return params

    # -- entry repair --------------------------------------------------------
    def entry_repair(self, state: dict, hands) -> list[dict]:
        """Repair every gate-in hand in place; return per-hand reports."""
        reports = []
        all_params = self._materialize(state, hands)
        for slot, hand in enumerate(hands):
            params = all_params[slot]
            adapt = self.constrained and not self.config.get("original_entry", False)
            result = repair_hand(
                self.poser,
                params,
                self.objects,
                self.K,
                margin_m=self.margin_m,
                labels=self.labels,
                cap_mean_joint_mm=float(self.config["cap_mean_vertex_mm"]),
                lambda_3d_px2_per_mm2=float(self.config["lambda_3d_px2_per_mm2"]),
                max_iterations=int(self.config["max_iterations"]),
                adaptive=adapt,
                require_margin=adapt,
                trust_region=self.config.get("trust_region", False),
            )
            applied = result["status"] in ("resolved", "resolved_soft")
            final = result["params_after"] if applied else params
            verts = result["verts_after"] if applied else result["verts_before"]
            joints = result["joints_after"] if applied else result["joints_before"]
            self._write_hand(state, slot, hand, final, verts, joints)
            if applied:
                # the repaired pose is the new Stage 5 prior anchor
                if "stage5_theta_prior_6d" in state:
                    prior = np.asarray(state["stage5_theta_prior_6d"], np.float64).copy()
                    prior[slot] = final.theta_6d
                    state["stage5_theta_prior_6d"] = prior
            reports.append(
                {
                    "hand_index": int(hand.index),
                    "side": "R" if hand.is_right else "L",
                    "flagged_fingers": list(result["flagged_fingers"]),
                    "status": result["status"],
                    "applied": applied,
                    "iterations": int(result["iterations"]),
                    "cost_px": float(result["cost_px"]),
                    "cost_mm": float(result["cost_mm"]),
                    "root_shift_mm": float(result["root_shift_mm"]),
                    "root_rotation_deg": float(result["root_rotation_deg"]),
                    "tip_shift_mm": {
                        f: float(result["tip_shift_mm"][f]) for f in result["flagged_fingers"]
                    },
                    "labels_before": {
                        f: s["label"] for f, s in result["status_before"].items() if s["label"] != "clear"
                    },
                    "labels_after": {
                        f: s["label"] for f, s in result["status_after"].items() if s["label"] != "clear"
                    },
                    "verts_inside": [int(result["verts_inside_before"]), int(result["verts_inside_after"])],
                    "max_sdf_depth_mm": [
                        float(result["max_sdf_depth_mm_before"]),
                        float(result["max_sdf_depth_mm_after"]),
                    ],
                    "unresolved_fingers": list(result["unresolved_fingers"]),
                    "joint_delta_deg": result["joint_delta_deg"],
                    "anatomy_violation_deg": [float(v) for v in result["anatomy_violation_deg"]],
                }
            )
        if self.constrained and self.config.get("entry_subsets", False):
            # A failed joint linearization has applied zero motion. Re-solve
            # smaller active sets, protecting the remaining chains. Charge
            # every accepted correction to the same entry displacement cap.
            failed = {
                item["hand_index"]
                for item in reports
                if not item["applied"] and len(item["flagged_fingers"]) > 1
            }
            if failed:
                extra = self.retry_crossings(state, hands, 0, entry=failed)
                for slot, (hand, item) in enumerate(zip(hands, reports)):
                    sub = [r for r in extra if r["hand_index"] == int(hand.index)]
                    if not sub:
                        continue
                    item["subset_projections"] = sub
                    if "stage5_theta_prior_6d" in state:
                        prior = np.asarray(state["stage5_theta_prior_6d"], np.float64).copy()
                        prior[slot] = self._theta_6d(state, slot, hand)
                        state["stage5_theta_prior_6d"] = prior
        return reports

    def retry_crossings(self, state, hands, cycle, *, entry=None):
        """Recheck unresolved crossings at the end of *each* 5+6 cycle.

        The older block guard only reacts to a worse label, so it cannot
        clear pre-existing passes that failed the first projection. All
        retries use the same MANO variables, pixel metric and ray tests.
        """
        if entry is None and (
            not self.config.get("retry", False) or cycle < int(self.config.get("retry_after_cycle", 1))
        ):
            return []
        reports = []
        for slot, hand in enumerate(hands):
            if entry is not None and int(hand.index) not in entry:
                continue
            start_j = np.asarray(state["joints_cam"][slot], np.float64)
            was = self.labels_for(start_j)
            pending = [f for f in FINGER_NAMES if was[f]["label"] in self.labels]
            if not pending:
                continue
            if entry is None:
                cap = self._remaining_mm(cycle, hand)
            else:
                cap = float(self.config["cap_mean_vertex_mm"])
                relative = float(self.config.get("relative_cap", 0.0))
                if relative:
                    unit = float(np.linalg.norm(start_j[8] - start_j[7])) * 1000.0
                    cap = min(2 * cap, max(cap, relative * unit))
            if cap <= 0.0:
                continue
            check = self.config.get("check_self", False)
            if check:
                from igl.copyleft.cgal import remesh_self_intersections

                faces = np.asarray(state["faces"][slot], np.int64)

                def collision_pairs(vertices):
                    return len(remesh_self_intersections(vertices, faces, detect_only=True)[2])

                self_before = collision_pairs(np.asarray(state["verts_cam"][slot], np.float64))
            if entry is not None:
                order = sorted(pending, key=lambda key: was[key]["entry_to_tip_m"])
                # Decrease the size of the working set only if the previous
                # trial failed. Use the same residual and damped solve.
                groups = [order[:k] for k in range(len(order) - 1, 1, -1)]
            else:
                groups = [pending]
            if self.config.get("finger_fallback", False) and len(pending) > 1:
                groups += [[f] for f in sorted(pending, key=lambda key: was[key]["entry_to_tip_m"])]
            for fingers in groups:
                if not any(was[f]["label"] in self.labels for f in fingers):
                    continue
                params = self._params(state, slot, hand)
                res = repair_hand(
                    self.poser,
                    params,
                    self.objects,
                    self.K,
                    margin_m=self.margin_m,
                    labels=self.labels,
                    cap_mean_joint_mm=cap,
                    lambda_3d_px2_per_mm2=float(self.config["lambda_3d_px2_per_mm2"]),
                    max_iterations=int(self.config.get("retry_iterations", 8)),
                    only_fingers=fingers,
                    adaptive=True,
                    require_margin=self.constrained,
                    trust_region=self.config.get("trust_region", False),
                )
                if not res["changed"] or not 0.0 <= res["cost_mm"] <= cap:
                    continue
                after = res["verts_after"]
                now = self.labels_for(res["joints_after"])
                if any(LABEL_ORDER[now[f]["label"]] > LABEL_ORDER[was[f]["label"]] for f in FINGER_NAMES):
                    continue
                if check:
                    count = collision_pairs(after)
                    if count > self_before:
                        continue
                    self_before = count
                self._write_hand(state, slot, hand, res["params_after"], after, res["joints_after"])
                reports.append(
                    {
                        "cycle": int(cycle),
                        "phase": "stage6" if entry is None else "entry",
                        "action": "retry_projection",
                        "hand_index": int(hand.index),
                        "side": "R" if hand.is_right else "L",
                        "fingers": fingers,
                        "projection_status": res["status"],
                        "projection_iterations": int(res["iterations"]),
                        "projection_cost_mm": float(res["cost_mm"]),
                        "projection_cost_px": float(res["cost_px"]),
                        "labels_block_end": {f: was[f]["label"] for f in fingers},
                        "labels_after_revert": {f: now[f]["label"] for f in fingers},
                    }
                )
                cap -= float(res["cost_mm"])
                if entry is None:
                    self._cycle_remaining_mm[cycle, int(hand.index)] = cap
                if cap <= 0.0:
                    break
                was = now
                if not any(now[f]["label"] in self.labels for f in FINGER_NAMES):
                    break
        return reports

    # -- per-block guard -----------------------------------------------------
    def _shorten_block(self, start, end, was):
        """Line search along the rejected block update, before undoing it.

        This does not spend any repair displacement. It only shortens the
        original Adam update, jointly for the hand shape, articulation and
        rigid motion. Do not mix old rotations and a new shape on rejection.
        """
        import torch
        from scipy.spatial.transform import Rotation
        from omnihoi.mano_layer import rot6d_to_rotmat

        def unpack(p):
            R = rot6d_to_rotmat(torch.as_tensor(p.theta_6d, dtype=torch.float64))
            return np.concatenate([R.numpy(), p.T_HI[None, :3, :3]])

        initial = unpack(start)
        relative = Rotation.from_matrix(initial.transpose(0, 2, 1) @ unpack(end)).as_rotvec()
        for scale in (0.75, 0.5, 0.25, 0.125, 0.0625):
            rotations = initial @ Rotation.from_rotvec(scale * relative).as_matrix()
            T = start.T_HI.copy()
            T[:3, :3] = rotations[-1]
            T[:3, 3] += scale * (end.T_HI[:3, 3] - T[:3, 3])
            candidate = HandParams(
                theta_6d=rotations[:-1, :, :2].transpose(0, 2, 1).reshape(-1, 6),
                betas=start.betas + scale * (end.betas - start.betas),
                global_orient=start.global_orient,
                T_HI=T,
                hand_scale=start.hand_scale,
                is_right=start.is_right,
            )
            v, j = self.poser.pose(candidate)
            current = self.labels_for(j)
            if all(LABEL_ORDER[current[f]["label"]] <= LABEL_ORDER[was[f]["label"]] for f in FINGER_NAMES):
                return scale, candidate, v, j, current
        return None

    def block_guard(self, before: dict, after: dict, hands, phase: str, cycle: int) -> list[dict]:
        """Revert fingers (or hands) whose crossing label worsened in a block."""
        reports = []
        for slot, hand in enumerate(hands):
            joints_before = np.asarray(before["joints_cam"][slot], np.float64)
            joints_after = np.asarray(after["joints_cam"][slot], np.float64)
            was = self.labels_for(joints_before)
            now = self.labels_for(joints_after)
            worse = [f for f in FINGER_NAMES if LABEL_ORDER[now[f]["label"]] > LABEL_ORDER[was[f]["label"]]]
            if not worse:
                continue
            params_after = self._params(after, slot, hand)
            cap = self._remaining_mm(cycle, hand)
            projection = repair_hand(
                self.poser,
                params_after,
                self.objects,
                self.K,
                margin_m=self.margin_m,
                labels=self.labels,
                cap_mean_joint_mm=cap,
                lambda_3d_px2_per_mm2=float(self.config["lambda_3d_px2_per_mm2"]),
                max_iterations=int(self.config["block_guard_iterations"]),
                only_fingers=worse,
                adaptive=self.constrained,
                require_margin=self.constrained,
                trust_region=self.config.get("trust_region", False),
            )
            if (
                projection["status"] in ("resolved", "resolved_soft")
                and 0.0 <= projection["cost_mm"] <= cap
            ):
                fixed = self.labels_for(projection["joints_after"])
                if all(
                    LABEL_ORDER[fixed[f]["label"]] <= LABEL_ORDER[was[f]["label"]] for f in FINGER_NAMES
                ):
                    self._write_hand(
                        after,
                        slot,
                        hand,
                        projection["params_after"],
                        projection["verts_after"],
                        projection["joints_after"],
                    )
                    self._cycle_remaining_mm[cycle, int(hand.index)] = cap - float(projection["cost_mm"])
                    reports.append(
                        {
                            "cycle": int(cycle),
                            "phase": phase,
                            "hand_index": int(hand.index),
                            "side": "R" if hand.is_right else "L",
                            "fingers": worse,
                            "action": "projection",
                            "projection_status": projection["status"],
                            "projection_iterations": int(projection["iterations"]),
                            "projection_cost_mm": float(projection["cost_mm"]),
                            "projection_cost_px": float(projection["cost_px"]),
                            "labels_block_end": {f: now[f]["label"] for f in worse},
                            "labels_after_revert": {f: fixed[f]["label"] for f in worse},
                        }
                    )
                    continue
            if self.config.get("guard_backtrack", False):
                params_before = self._params(before, slot, hand)
                accepted = self._shorten_block(params_before, params_after, was)
                if accepted is None:
                    scale = 0.0
                    candidate = params_before
                    verts = before["verts_cam"][slot]
                    joints = before["joints_cam"][slot]
                    fixed = was
                else:
                    scale, candidate, verts, joints, fixed = accepted
                self._write_hand(after, slot, hand, candidate, verts, joints)
                reports.append(
                    {
                        "cycle": int(cycle),
                        "phase": phase,
                        "hand_index": int(hand.index),
                        "side": "R" if hand.is_right else "L",
                        "fingers": worse,
                        "action": "block_backtrack" if scale else "hand_revert",
                        "step_fraction": scale,
                        "projection_status": projection["status"],
                        "projection_cost_mm": float(projection["cost_mm"]),
                        "labels_block_end": {f: now[f]["label"] for f in worse},
                        "labels_after_revert": {f: fixed[f]["label"] for f in worse},
                    }
                )
                continue
            theta = np.asarray(params_after.theta_6d, np.float64).copy()
            theta_before = self._theta_6d(before, slot, hand)
            for finger in worse:
                rows = finger_rows(finger)
                theta[rows] = theta_before[rows]
            candidate = HandParams(
                theta_6d=theta,
                betas=params_after.betas,
                global_orient=params_after.global_orient,
                T_HI=params_after.T_HI,
                hand_scale=params_after.hand_scale,
                is_right=params_after.is_right,
            )
            verts, joints = self.poser.pose(candidate)
            fixed = self.labels_for(joints)
            action = "finger_revert"
            if any(LABEL_ORDER[fixed[f]["label"]] > LABEL_ORDER[was[f]["label"]] for f in FINGER_NAMES):
                candidate = HandParams(
                    theta_6d=theta_before,
                    betas=params_after.betas,
                    global_orient=params_after.global_orient,
                    T_HI=np.asarray(before["T_HI"][slot], np.float64),
                    hand_scale=params_after.hand_scale,
                    is_right=params_after.is_right,
                )
                verts, joints = self.poser.pose(candidate)
                action = "hand_revert"
            self._write_hand(after, slot, hand, candidate, verts, joints)
            reports.append(
                {
                    "cycle": int(cycle),
                    "phase": phase,
                    "hand_index": int(hand.index),
                    "side": "R" if hand.is_right else "L",
                    "fingers": worse,
                    "action": action,
                    "projection_status": projection["status"],
                    "projection_cost_mm": float(projection["cost_mm"]),
                    "labels_block_end": {f: now[f]["label"] for f in worse},
                    "labels_after_revert": {f: self.labels_for(joints)[f]["label"] for f in worse},
                }
            )
        return reports
