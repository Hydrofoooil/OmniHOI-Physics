"""Physics-in-the-loop keyframe optimisation of a robot-hand in-hand trajectory (the physics stage).

Single source of uncertainty: the executed trajectory is the PCHIP interpolation of the
adaptive keyframes (``build_input.py``), and the optimisation changes only
the keyframes.  Per keyframe and optimised hand the variables are residuals in [-1, 1]: one per
actuated finger joint (scaled by ``--joint-bound-deg``; the wrist joints stay at the base) and a
6-DoF root residual (``--root-trans-bound-cm`` / ``--root-rot-bound-deg``).  Residuals are
interpolated with PCHIP by default and added to the base control. Keyframe 0 also
sets the initial hand configuration.  Finger flexion joints in reference contact around a keyframe may
only close (``--contact-bounds``).

Receding horizon over keyframes: keyframe ``k`` is optimised with CMA-ES (nominal physics, small
population, early stopping, warm start from ``k-1``; one CMA per hand with ``--per-hand-cma``) on
a rollout from keyframe ``k-1``'s committed state to ``k`` + lookahead; a keyframe whose
warm-start loss is already below the skip threshold is accepted without search.  Loss =
held-object position/rotation error + reference contact recall + grasp opposition (two opposing contact
normals with normal force above a target) + hand-object penetration beyond a tolerance + terminal
terms + residual prior/smoothness.  The final continuous rollout falls back to the base trajectory
if it tracks worse.  The video driver supplies ``real_video.physics.OPTIMIZER_ARGS``.

Runs in the physics environment; outputs replay.npz (standard replay contract),
metrics.json and keyframe_report.json in ``--out-dir``.
"""

from __future__ import annotations

from omnihoi.resources import DATA_ROOT as _DATA_ROOT, PHYSICS_ROOT


import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path

import cma
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from omnihoi_physics.shadow_config import ShadowRefinementConfig
from omnihoi_physics.shadow_data import ShadowTrajectory
from omnihoi_physics.shadow_io import save_shadow_refinement_result
from omnihoi_physics.shadow_losses import shadow_trajectory_loss
from omnihoi_physics.shadow_metrics import evaluate_shadow_trajectory, shadow_metrics_json
from omnihoi_physics.shadow_optimizer import ShadowRefinementResult, ShadowWindowResult
from omnihoi_physics.shadow_scene import build_shadow_scene
from omnihoi_physics.shadow_simulation import ShadowMujocoSimulator, ShadowSimulatorState
from omnihoi_physics.shadow_splines import DenseShadowControl, ShadowControlSample

from omnihoi.robot_hand import ReplayHandProfile, actuator_for_joint, get_profile, apply_hand_joint_physics

FAILURE = 1.0e12
DEFAULT_OFFSET_INTERPOLATION = "pchip"


def hand_actuator_bounds(model, layout) -> list:
    """Return an (N, 2) array of angular bounds in radians for each hand.

    The rows follow the actuator vector. Each position actuator drives a
    single joint. When a control range is absent, use the joint limits
    from the hand model, such as the XHand URDF or the Shadow MJCF.
    """
    bounds = []
    for hand in layout.hands:
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(n)) for n in hand.actuator_names]
        if any(i < 0 for i in ids):
            raise ValueError("actuator name not in the compiled model")
        rows = np.asarray(model.actuator_ctrlrange[ids], dtype=np.float64)
        # MuJoCo reports a zero range for a joint actuator without a
        # control limit. Applying that range would lock the fingers at zero.
        for row, actuator in enumerate(ids):
            if model.actuator_ctrllimited[actuator]:
                continue
            if int(model.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                raise ValueError("an unlimited non-joint actuator has no fallback bound")
            joint = int(model.actuator_trnid[actuator, 0])
            if not model.jnt_limited[joint]:
                rows[row] = (-np.inf, np.inf)
            else:
                rows[row] = model.jnt_range[joint]
        bounds.append(rows)
    return bounds


def clamp_to_bounds(values: np.ndarray, bounds: list, rows=None) -> np.ndarray:
    """Clamp the (hands, actuators) array in place using per-hand limits.

    By default each column corresponds to an actuator. If rows are supplied,
    clamp only the specified columns for each hand using the matching bounds.
    """
    for hand in range(len(bounds)):
        lo, hi = bounds[hand][:, 0], bounds[hand][:, 1]
        if rows is None:
            np.clip(values[hand], lo, hi, out=values[hand])
        else:
            idx = rows[hand]
            values[hand, idx] = np.clip(values[hand, idx], lo[idx], hi[idx])
    return values


def hand_body_suffix(name: str) -> str:
    """Body name of the hand model without the scene's ``gal_h<i>_`` prefix."""
    return name.split("_", 2)[2] if name.startswith("gal_h") else name


# ---------------------------------------------------------------------------
# simulator with per-frame hand-object contact forces and an exact checkpoint
@dataclass(frozen=True)
class WarmStartState(ShadowSimulatorState):
    """Library checkpoint plus the constraint-solver warm start.  Without it a rollout resumed
    from a checkpoint diverges from the continuous rollout (empty_bowl_cup in-hand: object position
    differs by 5.1 mm mean / 72 mm max over 382 frames; with it 0.05 mm / 3.5 mm), i.e. the
    optimiser would be scoring a different trajectory than the one finally replayed."""

    qacc_warmstart: np.ndarray = None


class ContactHistory(list):
    """The 60 Hz contacts and optional peak depths within their intervals."""

    def __init__(self):
        super().__init__()
        self.interval_depth = []
        self.interval_load = []


def contact_digits(sim, profile):
    """Identify each contact geometry by digit, merging the five palm entries.

    Resolve any intermediate bodies by following the parent chain to
    the nearest labeled rigid body. A label is only compared within a hand.
    """
    model = sim.model
    labels = np.full(model.nbody, -1, dtype=np.int32)
    for row in sim._contact_body_ids:
        for digit, parts in enumerate(np.asarray(row).reshape(5, profile.links_per_finger)):
            for part, body in enumerate(parts):
                if body <= 0:
                    continue
                label = 5 if part == 0 else digit
                labels[body] = label if labels[body] in [-1, label] else 5
    for b in range(1, len(labels)):
        if labels[b] < 0:
            labels[b] = labels[model.body_parentid[b]]
    labels[labels < 0] = 5
    return labels[model.geom_bodyid]


class ForceRecordingSimulator(ShadowMujocoSimulator):
    """Records, per recorded frame and hand, the (normal force, world normal into the object)
    of every contact between the hand and its assigned object; checkpoints carry the solver
    warm start so window rollouts reproduce the continuous acceptance rollout."""

    def __init__(self, model, layout):
        super().__init__(model, layout)
        self.contact_records = ContactHistory()
        self.substep_depth = False
        self.opposition_digits = None
        self.load_penetration = False
        self.load_compliance = False
        self.interval_load = False
        self.pen_all_objects = False
        self.plane_depth = None
        self.share_opposition = False
        self._last_tick = None

    def capture_state(self) -> WarmStartState:
        base = super().capture_state()
        return WarmStartState(
            **{f: getattr(base, f) for f in base.__dataclass_fields__},
            qacc_warmstart=self.data.qacc_warmstart.copy(),
        )

    def restore_state(self, state) -> None:
        super().restore_state(state)
        warm = getattr(state, "qacc_warmstart", None)
        if warm is not None:
            self.data.qacc_warmstart[:] = warm

    def rollout(self, *args, **kwargs):
        self.contact_records = ContactHistory()
        self._last_tick = None
        self._depth = np.zeros(self.hand_count)
        self._peak_load = np.zeros(self.hand_count)
        if self.substep_depth:
            self._assigned = (args[0] if args else kwargs["trajectory"]).hand_object_assignment
        return super().rollout(*args, **kwargs)

    def _collect_exposure(self):
        """Measure load and penetration at the same contact instant."""
        if self.plane_depth is not None:
            self.plane_depth.measure(self.data, self._depth)
        c = self.data.contact
        if not len(c):
            return
        ids = np.flatnonzero((c.efc_address >= 0) & (c.geom >= 0).all(axis=1))
        load = np.zeros(self.hand_count)
        force = np.empty(6)
        for i in ids:
            g1, g2 = c.geom[i]
            h, o = self._hand_geom_owner[g1], self._object_geom_owner[g2]
            if h < 0 or o < 0:
                h, o = self._hand_geom_owner[g2], self._object_geom_owner[g1]
            if h < 0 or o < 0 or (not self.pen_all_objects and o != self._assigned[h]):
                continue
            mujoco.mj_contactForce(self.model, self.data, int(i), force)
            intrusion = max(0.0, (c.includemargin[i] if self.load_compliance else 0.0) - c.dist[i])
            load[h] += force[0] * intrusion * intrusion
            self._depth[h] = max(self._depth[h], -c.dist[i])
        np.maximum(self._peak_load, load, out=self._peak_load)

    def _set_control(self, sample):
        # The parent calls this right before stepping. The solver contacts
        # still correspond to the previous tick. Endpoints are collected by
        # _record, which marks them consumed to avoid double counting.
        if (
            self.substep_depth
            and self._last_tick is not None
            and self.data.time != self._last_tick
            and (self.data.ncon or self.plane_depth is not None)
        ):
            if self.interval_load:
                self._collect_exposure()
                super()._set_control(sample)
                return
            c = self.data.contact
            idx = (c.efc_address >= 0) & (c.dist < 0.0) & (c.geom >= 0).all(axis=1)
            a, b = c.geom[idx].T
            dist = -c.dist[idx]
            for hand_geom, obj_geom in ((a, b), (b, a)):
                h = self._hand_geom_owner[hand_geom]
                o = self._object_geom_owner[obj_geom]
                good = (h >= 0) & (o == self._assigned[h])
                np.maximum.at(self._depth, h[good], dist[good])
        super()._set_control(sample)

    def _record(self, trajectory, frame, sample):
        out = super()._record(trajectory, frame, sample)
        force = np.empty(6, dtype=np.float64)
        per_hand = []
        for hand in range(self.hand_count):
            target = int(trajectory.hand_object_assignment[hand])
            entries = []
            for index in range(self.data.ncon):
                contact = self.data.contact[index]
                if contact.efc_address < 0:
                    continue
                g1, g2 = int(contact.geom1), int(contact.geom2)
                h1, h2 = int(self._hand_geom_owner[g1]), int(self._hand_geom_owner[g2])
                o1, o2 = int(self._object_geom_owner[g1]), int(self._object_geom_owner[g2])
                if h1 == hand and o2 == target:
                    sign = 1.0  # contact normal points from geom1 (hand) into geom2 (object)
                elif h2 == hand and o1 == target:
                    sign = -1.0
                else:
                    continue
                mujoco.mj_contactForce(self.model, self.data, index, force)
                entry = (
                    float(force[0]),
                    sign * np.asarray(contact.frame[:3], dtype=np.float64),
                    max(-float(contact.dist), 0.0),
                )
                if self.opposition_digits is not None:
                    entry += (8 * hand + int(self.opposition_digits[g1 if sign == 1.0 else g2]),)
                if self.load_compliance:
                    entry += (max(0.0, float(contact.includemargin - contact.dist)),)
                entries.append(entry)
            per_hand.append(entries)
        self.contact_records.append(per_hand)
        if self.interval_load:
            self._collect_exposure()
            self.contact_records.interval_load.append(self._peak_load.copy())
            self._peak_load.fill(0.0)
        if self.substep_depth:
            self._last_tick = self.data.time
            endpoint = [max([entry[2] for entry in hand], default=0.0) for hand in per_hand]
            self.contact_records.interval_depth.append(np.maximum(endpoint, self._depth))
            self._depth.fill(0.0)
        return out


# ---------------------------------------------------------------------------
# hand-hand contacts (the physics backend leaves them off: hand geoms carry contype = hand bit and
# conaffinity = object bits only).  Following the SPIDER scene convention measured on 2026-09-05
# (explicit pair list: fingertip segments + palm only, middle/proximal segments never collide),
# a dedicated contact bit is given to the fingertip hulls (contype+conaffinity) and to the palm
# hulls (conaffinity only), so fingertips collide with each other and with the palm, within a hand
# and across hands, while the joint-overlapping proximal hulls stay out.  Pairs collide when
# contype1 & conaffinity2 or contype2 & conaffinity1; MuJoCo 3.x also keeps compile-time per-body
# masks (body_contype/body_conaffinity) for the broadphase, so those are widened too.  Link
# membership is decided by the exact body-name suffix, not a substring test.
_SELF_CONTACT_BIT = 16


def enable_hand_self_collision(sim: ShadowMujocoSimulator, mode: int, profile: ReplayHandProfile) -> dict:
    """Modes: 1 fingertip (last phalanx) hulls collide with each other and with the palm;
    2 also the second-to-last phalanx (Shadow middle / XHand proximal); 3 every hand geom.
    Profiles with ``self_collision_scheme == 'envelope_tips_palm'`` use one convex envelope per
    fingertip link at modes 1 and 2 (see ``_enable_envelope_self_collision``)."""
    model = sim.model
    owner = np.asarray(sim._hand_geom_owner)
    hand_geoms = [int(g) for g in np.flatnonzero(owner >= 0) if int(model.geom_contype[g]) != 0]
    sides = [str(hand.side) for hand in sim.layout.hands]
    if profile.self_collision_scheme == "envelope_tips_palm" and mode in (1, 2):
        return _enable_envelope_self_collision(sim, profile, hand_geoms, sides, mode)
    active_by_hand, palm_by_hand = {}, {}
    for hand, side in enumerate(sides):
        active_by_hand[hand] = (
            None
            if mode == 3
            else (set(profile.tip_links(side)) | (set(profile.mid_links(side)) if mode == 2 else set()))
        )
        palm_by_hand[hand] = profile.palm_link(side)
    counts = {"active": 0, "palm": 0}
    bodies_active, bodies_palm = set(), set()
    for g in hand_geoms:
        hand = int(owner[g])
        active = active_by_hand[hand]
        link = hand_body_suffix(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g]))
        )
        if active is None or link in active:
            model.geom_contype[g] = int(model.geom_contype[g]) | _SELF_CONTACT_BIT
            model.geom_conaffinity[g] = int(model.geom_conaffinity[g]) | _SELF_CONTACT_BIT
            bodies_active.add(int(model.geom_bodyid[g]))
            counts["active"] += 1
        elif link == palm_by_hand[hand]:
            model.geom_conaffinity[g] = int(model.geom_conaffinity[g]) | _SELF_CONTACT_BIT
            bodies_palm.add(int(model.geom_bodyid[g]))
            counts["palm"] += 1
    for b in bodies_active:
        model.body_contype[b] = int(model.body_contype[b]) | _SELF_CONTACT_BIT
        model.body_conaffinity[b] = int(model.body_conaffinity[b]) | _SELF_CONTACT_BIT
    for b in bodies_palm:
        model.body_conaffinity[b] = int(model.body_conaffinity[b]) | _SELF_CONTACT_BIT
    print(
        f"[kf] self-collision mode {mode}: {counts['active']} fingertip{'/middle' if mode == 2 else ''} hulls on {len(bodies_active)} links + {counts['palm']} palm hulls",
        flush=True,
    )
    return counts


def envelope_bodies_for(profile: ReplayHandProfile, mode: int, sides) -> tuple[str, ...]:
    """Unprefixed hand bodies that get a convex self-collision envelope (scene-build time)."""
    if profile.self_collision_scheme != "envelope_tips_palm" or mode not in (1, 2):
        return ()
    names = []
    for side in sides:
        names.extend(profile.tip_links(side))
        if mode == 2:
            names.extend(profile.mid_links(side))
    return tuple(dict.fromkeys(names))


def _enable_envelope_self_collision(sim, profile: ReplayHandProfile, hand_geoms, sides, mode) -> dict:
    """Same pairing as 'tips_palm' (fingertips with each other, in and across hands, and with
    the palm) but the fingertip side of every pair is the link's single convex envelope
    (built by build_shadow_scene from the visual meshes) rather than its CoACD hulls; the
    palm keeps its hulls as receivers.  Hand-object contact is untouched."""
    model = sim.model
    owner = np.asarray(sim._hand_geom_owner)
    palm_by_hand = {h: profile.palm_link(side) for h, side in enumerate(sides)}
    counts = {"envelopes": 0, "palm": 0}
    bodies_active, bodies_palm = set(), set()
    for g in [int(g) for g in np.flatnonzero(owner >= 0)]:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "gal_self_envelope_" in name:
            model.geom_contype[g] = int(model.geom_contype[g]) | _SELF_CONTACT_BIT
            model.geom_conaffinity[g] = int(model.geom_conaffinity[g]) | _SELF_CONTACT_BIT
            bodies_active.add(int(model.geom_bodyid[g]))
            counts["envelopes"] += 1
    for g in hand_geoms:
        hand = int(owner[g])
        link = hand_body_suffix(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g]))
        )
        if link == palm_by_hand[hand]:
            model.geom_conaffinity[g] = int(model.geom_conaffinity[g]) | _SELF_CONTACT_BIT
            bodies_palm.add(int(model.geom_bodyid[g]))
            counts["palm"] += 1
    if counts["envelopes"] == 0:
        raise RuntimeError(
            "envelope self-collision requested but the scene has no gal_self_envelope_ geoms"
        )
    for b in bodies_active:
        model.body_contype[b] = int(model.body_contype[b]) | _SELF_CONTACT_BIT
        model.body_conaffinity[b] = int(model.body_conaffinity[b]) | _SELF_CONTACT_BIT
    for b in bodies_palm:
        model.body_conaffinity[b] = int(model.body_conaffinity[b]) | _SELF_CONTACT_BIT
    print(
        f"[kf] self-collision mode {mode} (convex envelopes): {counts['envelopes']} fingertip{'/middle' if mode == 2 else ''} envelopes on {len(bodies_active)} links + {counts['palm']} palm hulls",
        flush=True,
    )
    return counts


# ---------------------------------------------------------------------------
# joint-level parametrisation: finger joint residuals + 6-DoF root residual per hand
def _hand_maps(traj: ShadowTrajectory, layout, hand: int, profile: ReplayHandProfile):
    """(prefixed joint -> actuator index, prefixed joint -> qpos column) of one hand."""
    side = str(layout.hands[hand].side)
    act_names = [hand_body_suffix(str(n)) for n in layout.hands[hand].actuator_names]
    joint_names = [str(n) for n in traj.joint_names[hand]]
    if tuple(joint_names) != profile.joint_names(side):
        raise ValueError(
            f"hand {hand}: joint names {joint_names[:3]}... are not the {profile.name} export order"
        )
    coupled = profile.coupled_joint_names
    act_of, qpos_of = {}, {}
    for column, joint in enumerate(joint_names):
        qpos_of[joint] = 7 + column
        if profile.strip_prefix(side, joint) in coupled:
            # A mechanism drives this joint from another one, so the replay MJCF
            # gives it no actuator and a control written to it would be ignored.
            # It still occupies a qpos column, which is why only act_of skips it.
            continue
        actuator = actuator_for_joint(profile, side, joint)
        matches = [i for i, n in enumerate(act_names) if n == actuator]
        if len(matches) != 1:
            raise ValueError(
                f"hand {hand}: cannot resolve actuator {actuator} for joint {joint} in {act_names[:4]}..."
            )
        act_of[joint] = matches[0]
    return side, act_of, qpos_of


class JointMap:
    """Per hand: the finger actuators (all but the wrist joints: 22 Shadow, 12 XHand), their
    qpos columns, which are flexion joints and which finger (thumb..pinky) each belongs to.
    Actuator order follows the hand's actuator vector, as before."""

    def __init__(self, traj: ShadowTrajectory, layout, profile: ReplayHandProfile):
        self.hand_count = traj.hand_count
        self.profile = profile
        self.n_joints = len(profile.actuated_joint_order)
        self.actuator_index, self.qpos_index, self.flexion, self.finger = [], [], [], []
        for hand in range(self.hand_count):
            side, act_of, qpos_of = _hand_maps(traj, layout, hand, profile)
            by_actuator = sorted(act_of.items(), key=lambda kv: kv[1])
            a_idx, q_idx, flex, fing = [], [], [], []
            for joint, a in by_actuator:
                bare = profile.strip_prefix(side, joint)
                if bare in profile.wrist_joints:
                    continue
                a_idx.append(a)
                q_idx.append(qpos_of[joint])
                flex.append(bare in profile.flexion_joints)
                fing.append(profile.finger_of_joint(bare))
            if len(a_idx) != self.n_joints:
                raise ValueError(
                    f"hand {hand}: expected {self.n_joints} finger actuators, found {len(a_idx)}"
                )
            self.actuator_index.append(np.asarray(a_idx, np.int64))
            self.qpos_index.append(np.asarray(q_idx, np.int64))
            self.flexion.append(np.asarray(flex, bool))
            self.finger.append(np.asarray(fing, np.int64))
        self.dim = self.n_joints + 6  # [finger joints, 3 root translation, 3 root rotation vector]


def _apply_root(pos: np.ndarray, quat_wxyz: np.ndarray, trans: np.ndarray, rotvec: np.ndarray):
    """Root residual: translation added in world, rotation (rotation vector, world frame) composed on the left."""
    new_pos = pos + trans
    if np.any(rotvec):
        rot = Rotation.from_rotvec(rotvec) * Rotation.from_quat(quat_wxyz[[1, 2, 3, 0]])
        q = rot.as_quat()[[3, 0, 1, 2]]
    else:
        q = quat_wxyz
    return new_pos, q


class JointResidualControl:
    """Dense base commands with interpolated keyframe offsets."""

    def __init__(
        self,
        base: DenseShadowControl,
        key_frames: np.ndarray,
        residual: np.ndarray,
        jmap: JointMap,
        joint_bound: float,
        trans_bound: float,
        rot_bound: float,
        bounds: list | None = None,
        interpolation: str = DEFAULT_OFFSET_INTERPOLATION,
    ):
        self.base = base
        self.key_frames = np.asarray(key_frames, dtype=np.float64)
        self.residual = np.asarray(residual, dtype=np.float64)  # [K, H, 28]
        self.jmap = jmap
        self.joint_bound = joint_bound
        self.trans_bound = trans_bound
        self.rot_bound = rot_bound
        self.bounds = bounds
        self.start_time = base.start_time
        self.end_time = base.end_time
        if interpolation not in ("linear", "pchip"):
            raise ValueError(f"Unknown residual interpolation {interpolation!r}")
        self.cubic = (
            PchipInterpolator(self.key_frames, self.residual, axis=0, extrapolate=False)
            if interpolation == "pchip"
            else None
        )

    def residual_at(self, time: float) -> np.ndarray:
        t = float(time)
        k = self.key_frames
        if t <= k[0]:
            return self.residual[0]
        if t >= k[-1]:
            return self.residual[-1]
        if self.cubic is not None:
            return self.cubic(t)
        j = int(np.searchsorted(k, t, side="right") - 1)
        w = (t - k[j]) / (k[j + 1] - k[j])
        return (1.0 - w) * self.residual[j] + w * self.residual[j + 1]

    def evaluate(self, time: float) -> ShadowControlSample:
        sample = self.base.evaluate(time)
        r = self.residual_at(time)
        control = sample.actuator_control.copy()
        pos = sample.root_position.copy()
        quat = sample.root_quaternion.copy()
        n = self.jmap.n_joints
        for hand in range(r.shape[0]):
            control[hand, self.jmap.actuator_index[hand]] += r[hand, :n] * self.joint_bound
            pos[hand], quat[hand] = _apply_root(
                pos[hand],
                quat[hand],
                r[hand, n : n + 3] * self.trans_bound,
                r[hand, n + 3 : n + 6] * self.rot_bound,
            )
        if self.bounds is not None:
            clamp_to_bounds(control, self.bounds)
        return ShadowControlSample(root_position=pos, root_quaternion=quat, actuator_control=control)


def initial_trajectory_joints(
    traj: ShadowTrajectory,
    residual0: np.ndarray,
    jmap: JointMap,
    joint_bound: float,
    trans_bound: float,
    rot_bound: float,
    bounds: list | None = None,
) -> ShadowTrajectory:
    q = np.asarray(traj.initial_hand_qpos, dtype=np.float64).copy()
    n = jmap.n_joints
    for hand in range(q.shape[0]):
        q[hand, jmap.qpos_index[hand]] += residual0[hand, :n] * joint_bound
        if bounds is not None:
            act = jmap.actuator_index[hand]
            idx = jmap.qpos_index[hand]
            q[hand, idx] = np.clip(q[hand, idx], bounds[hand][act, 0], bounds[hand][act, 1])
        q[hand, :3], q[hand, 3:7] = _apply_root(
            q[hand, :3],
            q[hand, 3:7],
            residual0[hand, n : n + 3] * trans_bound,
            residual0[hand, n + 3 : n + 6] * rot_bound,
        )
    return replace(traj, initial_hand_qpos=q)


# ---------------------------------------------------------------------------
# loss
def _geodesic_deg(a_wxyz: np.ndarray, b_wxyz: np.ndarray) -> np.ndarray:
    ra = Rotation.from_quat(a_wxyz.reshape(-1, 4)[:, [1, 2, 3, 0]])
    rb = Rotation.from_quat(b_wxyz.reshape(-1, 4)[:, [1, 2, 3, 0]])
    return np.degrees((ra.inv() * rb).magnitude()).reshape(a_wxyz.shape[:-1])


def opposition_score(entries) -> float:
    if len(entries) < 2:
        return 0.0
    f = np.asarray([e[0] for e in entries])
    n = np.stack([e[1] for e in entries])
    m = np.minimum.outer(f, f) * np.maximum(0.0, -(n @ n.T))
    if len(entries[0]) > 3:
        ids = np.asarray([e[3] for e in entries])
        m[ids[:, None] == ids[None, :]] = 0.0
    return float(m.max())


def position_distance(traj, displacement, weights):
    scale = weights.get("height_weight", 1.0)
    if scale == 1.0:
        return np.linalg.norm(displacement, axis=-1)
    normal = np.asarray(traj.support_plane_normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    z = displacement @ normal
    # An anisotropic position error. Require the lift height but allow
    # modest deviations of the horizontal path when grasping.
    return np.sqrt(np.maximum(0.0, (displacement**2).sum(-1) + (scale - 1.0) * z**2))


def pose_cost(residual, scale: float, transition: float):
    """A squared norm with optional Huber tails, in units of scale."""
    e = np.asarray(residual) / scale
    if not transition:
        return float(np.mean(e**2))
    norm = np.abs(e)
    return float(np.mean(np.where(norm <= transition, e**2, transition * (2.0 * norm - transition))))


def window_loss(
    traj: ShadowTrajectory,
    trace,
    records,
    opt_hands: np.ndarray,
    weights: dict,
    residual_window: np.ndarray,
    candidate: bool = False,
) -> dict:
    frames = trace.frame_indices
    transition = weights.get("pose_huber", 0.0)
    contact_cap = weights.get("contact_cap_m", 0.03)
    objs = sorted(
        {
            int(traj.hand_object_assignment[h])
            for h in opt_hands
            if traj.object_dynamic[int(traj.hand_object_assignment[h])]
        }
    )
    if objs:
        pos = position_distance(
            traj, trace.object_position[:, objs] - traj.object_position[frames][:, objs], weights
        )
        rot = _geodesic_deg(trace.object_quaternion[:, objs], traj.object_quaternion[frames][:, objs])
        object_position = pose_cost(pos, weights["pos_scale_m"], transition)
        object_rotation = pose_cost(rot, weights["rot_scale_deg"], transition)
    else:
        object_position = object_rotation = 0.0
    expected = traj.contact_object_index[frames][:, opt_hands] >= 0
    if expected.any():
        dist = trace.contact_distance[:, opt_hands][expected]
        contact_recall = float(np.mean((np.minimum(dist, contact_cap) / 0.01) ** 2))
    else:
        contact_recall = 0.0
    hold = expected.any(axis=2)  # [T, len(opt_hands)]
    share = bool(weights.get("share_opposition", False))
    if share:
        assigned = traj.hand_object_assignment[opt_hands]
        hold = (traj.contact_object_index[frames][:, opt_hands] == assigned[None, :, None]).any(axis=2)
        hold &= assigned[None, :] >= 0
    if hasattr(trace, "force_opposition"):
        scores = trace.force_opposition[:, opt_hands][hold]
        opposition = (
            float(np.maximum(0.0, 1.0 - scores / weights["force_target_n"]).mean()) if scores.size else 0.0
        )
        depth = np.max(trace.hand_object_depth[:, opt_hands], axis=1)
    else:
        opp = []
        for t in range(len(frames)):
            for j, h in enumerate(opt_hands):
                if hold[t, j]:
                    if share and t < len(records):
                        group = np.flatnonzero(
                            traj.hand_object_assignment == traj.hand_object_assignment[h]
                        )
                        score = opposition_score([e for i in group for e in records[t][i]])
                    else:
                        score = opposition_score(records[t][int(h)]) if t < len(records) else 0.0
                    opp.append(max(0.0, 1.0 - score / weights["force_target_n"]))
        opposition = float(np.mean(opp)) if opp else 0.0
        # hand-object penetration of the optimised hands: a jammed object (pushed inside the fingertip
        # hulls) tracks "stably" without a real grasp, so depth beyond a contact-compliance tolerance
        # is penalised (mean of squared excess + worst frame)
        depth = np.zeros(len(frames))
        for t in range(len(frames)):
            if t < len(records):
                depth[t] = max([e[2] for h in opt_hands for e in records[t][int(h)]] + [0.0])
        if getattr(records, "interval_depth", None):
            depth = np.max(np.asarray(records.interval_depth)[:, opt_hands], axis=1)
    excess = np.maximum(depth - weights["pen_tol_m"], 0.0) / weights["pen_scale_m"]
    penetration = float(np.mean(excess**2) + excess.max() ** 2)
    if weights.get("pen_tail", 0.0):
        # Keep the compliance band and the original worst-frame cost.
        # Use a steeper tail on *sustained* deep embedding, which can
        # otherwise carry an object along without a functioning grasp.
        penetration += weights["pen_tail"] * float(np.mean((excess * np.maximum(excess - 1.0, 0.0)) ** 2))
    # Force-weighted squared penetration, in the same units as E_pen.
    # Use either the mesh surface or the active contact margin as the
    # boundary of the compliant layer. The original depth diagnostic
    # below is always the geometric penetration, independent of this choice.
    # A logarithmic tail avoids letting a brief impact dominate an entire
    # horizon while making sustained, highly loaded embedding unattractive.
    pressure_N = weights.get("pen_load_n", 0.0)
    if pressure_N:
        if hasattr(trace, "force_opposition"):
            loaded = trace.penetration_load[:, opt_hands].sum(axis=1)
        elif getattr(records, "interval_load", None):
            loaded = np.asarray(records.interval_load)[:, opt_hands].sum(axis=1)
        else:
            idx = 4 if weights.get("load_compliance", False) else 2
            loaded = np.asarray(
                [sum(e[0] * e[idx] ** 2 for h in opt_hands for e in step[int(h)]) for step in records],
                dtype=float,
            )
        profile = np.log1p(loaded / (pressure_N * weights["pen_scale_m"] ** 2)) ** 2
        penetration += float(
            np.mean(profile) + weights.get("load_peak", 0.0) * np.max(profile, initial=0.0)
        )
        if weights.get("pen_focus", 0.0) and "commit_frame" in weights:
            use = frames <= weights["commit_frame"]
            if use.any():
                penetration += weights["pen_focus"] * float(np.mean(profile[use] + excess[use] ** 2))
    offsets = residual_window[-1] if candidate else residual_window
    prior = float(np.mean(offsets**2))
    smooth = float(np.mean(np.diff(residual_window, axis=0) ** 2)) if residual_window.shape[0] > 1 else 0.0
    # terminal terms: the state the window leaves behind (a grasp that is being lost at the
    # end of the lookahead costs little in the window means but everything afterwards)
    if objs:
        terminal_position = pose_cost(pos[-1], weights["pos_scale_m"], transition)
        terminal_rotation = pose_cost(rot[-1], weights["rot_scale_deg"], transition)
    else:
        terminal_position = terminal_rotation = 0.0
    if expected[-1].any():
        terminal_recall = float(
            np.mean(
                (np.minimum(trace.contact_distance[-1, opt_hands][expected[-1]], contact_cap) / 0.01) ** 2
            )
        )
    else:
        terminal_recall = 0.0
    terminal = terminal_position + terminal_rotation + terminal_recall
    terms = {
        "object_position": object_position,
        "object_rotation": object_rotation,
        "contact_recall": contact_recall,
        "opposition": opposition,
        "penetration": penetration,
        "prior": prior,
        "smooth": smooth,
        "terminal": terminal,
        "hand_object_depth_p95_mm": float(np.percentile(depth, 95) * 1000.0),
        "hand_object_depth_max_mm": float(depth.max() * 1000.0),
    }
    total = (
        weights["pos"] * object_position
        + weights["rot"] * object_rotation
        + weights["recall"] * contact_recall
        + weights["opp"] * opposition
        + weights["pen"] * penetration
        + weights["prior"] * prior
        + weights["smooth"] * smooth
        + weights["term"] * terminal
    )
    terms["total"] = float(total)
    return terms


def tracking_score(terms: dict, weights: dict) -> float:
    """Whole-trajectory quality used for the fallback decision: object tracking + contact terms only."""
    return float(
        weights["pos"] * terms["object_position"]
        + weights["rot"] * terms["object_rotation"]
        + weights["recall"] * terms["contact_recall"]
        + weights["opp"] * terms["opposition"]
        + weights["pen"] * terms.get("penetration", 0.0)
    )


# ---------------------------------------------------------------------------
# evaluation (shared by the parent and the fork-pool workers)
_CTX: dict | None = None


def _worker_init(ctx: dict) -> None:
    global _CTX
    _CTX = ctx
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def evaluate_candidate(
    ctx: dict,
    k: int,
    start: int,
    end: int,
    checkpoint: ShadowSimulatorState | None,
    committed: np.ndarray,
    candidate: np.ndarray,
    measure_error=False,
) -> dict:
    """Loss of keyframe ``k`` taking the residual ``candidate`` ([len(opt_hands), dim], in [-1, 1]);
    uncommitted offsets are predicted only for this candidate rollout."""
    traj, sim = ctx["traj"], ctx["sim"]
    opt = ctx["opt_hands"]
    residual = committed.copy()
    forecast = ctx.get("forecast")
    residual[k:, opt] = forecast.predict(k, candidate) if forecast is not None else candidate[None]
    control = make_control(ctx, residual)
    eval_traj = make_initial(ctx, residual[0]) if checkpoint is None else traj
    try:
        if ctx.get("search") is not None:
            trace = ctx["search"].rollout(eval_traj, control, int(start), int(end), checkpoint)
        else:
            trace = sim.rollout(eval_traj, control, int(start), int(end), initial_state=checkpoint)
        w = ctx["weights"]
        if w.get("pen_focus", 0.0):
            w = dict(w, commit_frame=int(ctx["key_frames"][k]))
        terms = window_loss(
            traj, trace, sim.contact_records, opt, w, residual[max(k - 1, 0) : k + 1, opt], candidate=True
        )
    except (FloatingPointError, mujoco.FatalError):
        return {"total": FAILURE}
    if not np.isfinite(terms["total"]):
        return {"total": FAILURE}
    if measure_error:
        from .grasp_coordinates import warm_error

        terms["_warm_error"] = warm_error(traj, trace, int(ctx["key_frames"][k]))
    return terms


def _file_sha256(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, TypeError):
        return None


def make_control(ctx: dict, residual: np.ndarray):
    return JointResidualControl(
        ctx["base"],
        ctx["key_frames"],
        residual,
        ctx["jmap"],
        ctx["joint_bound"],
        ctx["trans_bound"],
        ctx["rot_bound"],
        ctx["act_bounds"],
        ctx.get("interpolation", DEFAULT_OFFSET_INTERPOLATION),
    )


def make_initial(ctx: dict, residual0: np.ndarray) -> ShadowTrajectory:
    return initial_trajectory_joints(
        ctx.get("initial", ctx["traj"]),
        residual0,
        ctx["jmap"],
        ctx["joint_bound"],
        ctx["trans_bound"],
        ctx["rot_bound"],
        ctx["act_bounds"],
    )


def _worker_task(task):
    k, start, end, checkpoint, committed, candidate, *flags = task
    return evaluate_candidate(
        _CTX,
        k,
        start,
        end,
        checkpoint,
        committed,
        np.asarray(candidate, dtype=np.float64).reshape(-1, _CTX["pdim"]),
        *flags,
    )


def _worker_ready(_index: int) -> int:
    return os.getpid()


class CandidatePool:
    """Fork pool for candidate rollouts that survives a worker dying.

    ``multiprocessing.Pool`` replaces a worker that dies -- 063: a MuJoCo rollout that overflows the
    1 GB constraint arena ("Insufficient arena memory") and then takes its process down -- but the
    task that worker held is lost and ``Pool.map`` waits for it forever (the optimisation hung at
    the same keyframe twice, silently).  ``concurrent.futures`` reports the death as
    ``BrokenProcessPool`` instead.  The candidates of that batch that did not finish are then run
    again one at a time in a fresh pool; a candidate that kills its worker a second time scores
    ``FAILURE``, exactly like a rollout that raises inside the worker.

    Every worker is forked when the pool is created (a warm-up round; ``ProcessPoolExecutor`` would
    otherwise fork them at the first submit), so the workers inherit the parent's state at the same
    point ``multiprocessing.Pool`` forked them.  A pool rebuilt after a crash forks from the parent's
    state at that moment; that is harmless because every rollout starts from an explicit state
    (the trajectory's initial state or the committed checkpoint passed with the task).
    """

    def __init__(self, workers: int, ctx: dict):
        self.workers, self.ctx = int(workers), ctx
        self.crashes: list[dict] = []
        self._start()

    def _start(self) -> None:
        self.executor = ProcessPoolExecutor(
            self.workers, mp_context=mp.get_context("fork"), initializer=_worker_init, initargs=(self.ctx,)
        )
        list(self.executor.map(_worker_ready, range(self.workers)))

    def _restart(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)
        self._start()

    def map(self, tasks: list) -> list:
        futures = [self.executor.submit(_worker_task, task) for task in tasks]
        results: list = [None] * len(tasks)
        lost = []
        for i, future in enumerate(futures):
            try:
                results[i] = future.result()
            except BrokenProcessPool:
                lost.append(i)
        if not lost:
            return results
        print(
            f"[kf] a worker died during a batch of {len(tasks)} candidates; re-running {len(lost)} of them "
            f"one at a time in a fresh pool",
            flush=True,
        )
        self._restart()
        failed = []
        for i in lost:
            try:
                results[i] = self.executor.submit(_worker_task, tasks[i]).result()
            except BrokenProcessPool:
                results[i] = {"total": FAILURE}
                failed.append(i)
                self._restart()
        self.crashes.append(
            {
                "keyframe": int(tasks[0][0]),
                "batch": len(tasks),
                "rerun": len(lost),
                "crashed_again": len(failed),
            }
        )
        print(
            f"[kf] keyframe {int(tasks[0][0])}: {len(failed)} candidate(s) crashed their worker again and "
            f"score FAILURE",
            flush=True,
        )
        return results

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------------------
def main(*, argv=None, inspect_scene=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--substep-depth",
        action="store_true",
        help="Use the deepest assigned hand/object contact over all physics steps in each frame interval for E_pen.",
    )
    p.add_argument(
        "--replay-only",
        action="store_true",
        help="Record the original continuous playback, with zero CMA-ES evaluations.",
    )
    p.add_argument(
        "--input",
        required=True,
        help="replay/input_kf.npz (build_input); its .keyframes.npz sidecar gives the keyframe grid",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--config", default=str(PHYSICS_ROOT / "configs/shadow.toml"))
    p.add_argument(
        "--right-hand-xml",
        default=None,
        help="Right-hand replay MJCF in data/replay_assets by default",
    )
    p.add_argument("--left-hand-xml", default=None)
    p.add_argument("--collision-cache", default=f"{_DATA_ROOT}/.cache/physics/coacd")
    p.add_argument("--kp", type=float, default=500.0)
    p.add_argument("--kv", type=float, default=3.0)
    p.add_argument("--friction", type=float, default=1.0)
    p.add_argument(
        "--lookahead-s", type=float, default=1.0, help="rollout horizon beyond the optimised keyframe"
    )
    p.add_argument("--population", type=int, default=8)
    p.add_argument("--max-gens", type=int, default=12)
    p.add_argument(
        "--per-hand-cma",
        action="store_true",
        help="optimise one hand at a time (block-coordinate descent) instead of one CMA over all hands at "
        "once; with a single optimised hand this is bit-identical to the joint mode",
    )
    p.add_argument(
        "--joint-cma",
        action="store_false",
        dest="per_hand_cma",
        default=argparse.SUPPRESS,
        help="Optimize both hands together within the same keyframe.",
    )
    p.add_argument(
        "--per-hand-sweeps",
        type=int,
        default=1,
        help="rounds of the per-hand sweep at each keyframe, so a hand can react to what the other changed",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=3,
        help="stop a keyframe after this many generations without >1%% improvement",
    )
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument(
        "--condition-cma",
        action="store_true",
        help="Initialize the CMA covariance for finger, wrist translation and wrist rotation separately. Preserve the previous-keyframe mean.",
    )
    p.add_argument(
        "--grasp-cma",
        type=float,
        default=0.0,
        help="Strength of covariance directions for grasp transport, closure and tracking drift.",
    )
    p.add_argument(
        "--contact-cma-mm",
        type=float,
        default=0.0,
        help="Shape the CMA covariance to limit marked-link perturbations. Zero disables; exclusive with --pivot-cma.",
    )
    p.add_argument(
        "--proposal-only",
        action="store_true",
        help="Diagnostic. Replay only the proposed offsets with no CMA search or fallback ranking.",
    )
    p.add_argument(
        "--offset-proposal", help="Name of an optional hand-only contact proposal stored beside the input."
    )
    p.add_argument(
        "--proposal-inherit",
        type=float,
        default=0.97,
        help="Carry this fraction of the deviation from the proposal into the lookahead.",
    )
    p.add_argument(
        "--proposal-inactive",
        action="store_true",
        help="Apply the kinematic proposal to hands outside the CMA search.",
    )
    p.add_argument(
        "--forecast-grasp",
        type=float,
        default=0.0,
        metavar="FRACTION",
        help="Transport offsets through object coordinates within an observed grasp (0..1).",
    )
    p.add_argument(
        "--forecast-seeds",
        type=int,
        default=0,
        help="Maximum demonstrated grasp proposals at a new contact before CMA-ES.",
    )
    p.add_argument(
        "--pivot-cma",
        type=float,
        default=0.0,
        metavar="FRACTION",
        help="precondition CMA wrist rotations about a fraction (0..1) of the wrist-to-object lever arm",
    )
    p.add_argument(
        "--skip-threshold",
        type=float,
        default=-1.0,
        help="accept the warm-start residual without search when its window loss is at most this",
    )
    p.add_argument(
        "--joint-bound-deg", type=float, default=20.0, help="residual bound of every finger joint"
    )
    p.add_argument("--root-trans-bound-cm", type=float, default=1.0)
    p.add_argument("--root-rot-bound-deg", type=float, default=5.0)
    p.add_argument("--w-pos", type=float, default=10.0)
    p.add_argument("--w-rot", type=float, default=10.0)
    p.add_argument("--w-recall", type=float, default=10.0)
    p.add_argument("--w-opp", type=float, default=5.0)
    p.add_argument("--w-prior", type=float, default=2.0)
    p.add_argument("--w-smooth", type=float, default=0.5)
    p.add_argument(
        "--w-term",
        type=float,
        default=10.0,
        help="weight of the terminal (last window frame) position/rotation/contact-recall terms",
    )
    p.add_argument(
        "--w-pen",
        type=float,
        default=0.0,
        help="weight of the hand-object penetration term (depth of the optimised hands into their object beyond --pen-tol-mm, scaled by --pen-scale-mm; mean of squares + worst frame); 0 = off (v1-v3)",
    )
    p.add_argument(
        "--share-opposition",
        action="store_true",
        help="Allow a pair on different hands assigned to the same object.",
    )
    p.add_argument(
        "--plane-pad-mm",
        type=float,
        default=None,
        help="Include the signed hand/support-plane gap in E_pen with this padding. No table force.",
    )
    p.add_argument(
        "--interval-load",
        action="store_true",
        help="Use each interval maximum of simultaneous compression load, sampled at solver rate.",
    )
    p.add_argument(
        "--pen-all-objects",
        action="store_true",
        help="Include finger penetration into non-assigned props. Opposition remains object specific.",
    )
    p.add_argument(
        "--pen-focus",
        type=float,
        default=0.0,
        help="Additional E_pen weight on the interval being committed, before the lookahead.",
    )
    p.add_argument(
        "--load-compliance",
        action="store_true",
        help="Weight penetration into the active contact margin by normal force.",
    )
    p.add_argument(
        "--load-peak", type=float, default=0.0, help="Peak coefficient of the load-weighted penetration."
    )
    p.add_argument(
        "--pen-load-n",
        type=float,
        default=0.0,
        help="Include force-weighted squared penetration in E_pen, normalized at this force.",
    )
    p.add_argument(
        "--distinct-opposition",
        action="store_true",
        help="Require opposing forces to be on separate digits or a digit and the palm.",
    )
    p.add_argument(
        "--height-weight",
        type=float,
        default=1.0,
        help="Weight of the squared position error along the support normal relative to lateral error.",
    )
    p.add_argument(
        "--pose-huber",
        type=float,
        default=0.0,
        help="Linear tails beyond this many pose scales (0 for purely squared error).",
    )
    p.add_argument(
        "--contact-cap-cm",
        type=float,
        default=3.0,
        help="Truncation radius of the link proximity loss in cm.",
    )
    p.add_argument(
        "--pen-tail",
        type=float,
        default=0.0,
        help="Extra curvature in E_pen beyond the tolerance plus one penetration scale.",
    )
    p.add_argument("--pen-tol-mm", type=float, default=4.0)
    p.add_argument("--pen-scale-mm", type=float, default=2.0)
    p.add_argument(
        "--contact-bounds",
        type=int,
        default=1,
        help="1: flexion joints of a finger whose phalanges are in reference contact around the keyframe may only close (residual in [0,1]); 0: all in [-1,1]",
    )
    p.add_argument("--pos-scale-cm", type=float, default=3.0)
    p.add_argument("--rot-scale-deg", type=float, default=30.0)
    p.add_argument("--force-target-n", type=float, default=0.5)
    p.add_argument(
        "--optimize-hand",
        type=int,
        nargs="*",
        default=None,
        help="hand indices (default: hands whose object is dynamic)",
    )
    p.add_argument(
        "--fallback-to-base",
        type=int,
        default=1,
        help="1: if the optimised continuous rollout scores worse than the unmodified base under the same loss, output the base (residuals zero) and flag it",
    )
    p.add_argument(
        "--self-collision",
        type=int,
        default=1,
        help="Hand contact modes. 0 disables self-collision; 1: SPIDER-style limited set — fingertip (distal) hulls collide with each other and with the palm, within a hand and across hands (~15 link pairs per hand); 2: also the middle phalanges; 3: every hand geom (CoACD hulls overlap at the joints, 4-12x slower, not recommended)",
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="kf")
    p.add_argument(
        "--native-steps",
        action="store_true",
        help="Record only the variables used for candidate scoring, via the MuJoCo C API.",
    )
    p.add_argument(
        "--support-warm",
        action="store_true",
        help="Start CMA at the same vertical displacement as a support-corrected initial object when the hand is marked in contact.",
    )
    p.add_argument(
        "--wrist-std-mm",
        type=float,
        default=0.0,
        help="Initial search std in millimeters for translation in conditioned CMA. Zero keeps the normalized defaults.",
    )
    p.add_argument(
        "--initial-support-mm",
        type=float,
        default=0.0,
        help="Optional upper bound on the first-frame object/support overlap correction in a video.",
    )
    p.add_argument(
        "--validate-clock",
        action="store_true",
        help="Reject MuJoCo rollouts that reset during an unstable substep.",
    )
    p.add_argument(
        "--offset-interpolation", choices=("pchip", "linear"), default=DEFAULT_OFFSET_INTERPOLATION
    )
    p.add_argument("--execution-scale", choices=("off", "standard", "extended", "adaptive"), default="off")
    p.add_argument("--primary-object")
    p.add_argument("--surface-contact", action="store_true")
    a = p.parse_args(argv)
    if a.execution_scale != "off" and (a.replay_only or a.proposal_only):
        p.error("Execution scaling requires an optimization run")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj = ShadowTrajectory.from_npz(a.input)
    profile = get_profile(traj.robot_hand)
    if a.right_hand_xml is None:
        a.right_hand_xml = str(profile.replay_mjcf("right"))
    if a.left_hand_xml is None:
        a.left_hand_xml = str(profile.replay_mjcf("left"))
    hand_collision = profile.hand_collision_geometry or "visual_mesh_coacd"
    side = np.load(Path(a.input).with_suffix(".keyframes.npz"), allow_pickle=False)
    key_idx = np.asarray(side["state_indices"], dtype=np.int64)
    if int(key_idx[0]) != 0 or int(key_idx[-1]) != traj.frame_count - 1 or np.any(np.diff(key_idx) <= 0):
        raise SystemExit("keyframe grid must be strictly increasing from frame 0 to the last frame")
    cfg = ShadowRefinementConfig.from_toml(a.config)
    sim_cfg = replace(
        cfg.simulation, friction=(a.friction, 0.01, 0.0002), position_kp=a.kp, position_kv=a.kv
    )
    hand_coacd_threshold_m = float(profile.hand_coacd_threshold_m or cfg.scene.hand_coacd_threshold_m)
    envelope_bodies = (
        envelope_bodies_for(profile, int(a.self_collision), traj.hand_sides) if a.self_collision else ()
    )
    scene = build_shadow_scene(
        traj,
        a.right_hand_xml,
        a.left_hand_xml,
        simulation=sim_cfg,
        floor_height_m=cfg.scene.floor_height_m,
        collision_decomposition=cfg.scene.collision_decomposition,
        coacd_threshold_m=cfg.scene.coacd_threshold_m,
        coacd_max_hulls=cfg.scene.coacd_max_hulls,
        hand_collision_geometry=hand_collision,
        hand_coacd_threshold_m=hand_coacd_threshold_m,
        hand_coacd_max_hulls=cfg.scene.hand_coacd_max_hulls,
        collision_cache_dir=a.collision_cache,
        self_collision_envelope_bodies=envelope_bodies,
    )
    # per-hand joint physics from the profile (armature, joint-limit solimp/solref), the same the
    # standalone replay uses.  Applied before the simulator exists so mj_setConst runs before any
    # stepping.
    physics_applied = apply_hand_joint_physics(scene.model, profile)
    print(f"[kf] hand joint physics: {physics_applied}", flush=True)
    sim = ForceRecordingSimulator(scene.model, scene.layout)
    sim.substep_depth = a.substep_depth
    if a.pen_load_n < 0.0 or a.load_peak < 0.0:
        raise ValueError("negative load parameter")
    if (a.load_compliance or a.load_peak) and a.pen_load_n <= 0.0:
        raise ValueError("load options require a positive force scale")
    sim.load_compliance = a.load_compliance
    if a.pen_focus < 0.0 or (a.pen_focus and not a.pen_load_n):
        raise ValueError("invalid penetration weight")
    if a.interval_load and not (a.substep_depth and a.pen_load_n):
        raise ValueError("interval load requires substep depth and positive force scale")
    if a.pen_all_objects and not a.interval_load:
        raise ValueError("select --interval-load")
    sim.interval_load = a.interval_load
    sim.pen_all_objects = a.pen_all_objects
    if a.plane_pad_mm is not None:
        if not a.interval_load or not np.isfinite(a.plane_pad_mm) or a.plane_pad_mm < 0:
            raise ValueError("plane query requires interval load and a non-negative pad")
        from .plane_clearance import PlaneDepth

        sim.plane_depth = PlaneDepth(sim, a.plane_pad_mm * 0.001)
    if a.share_opposition or a.pen_load_n:
        a.distinct_opposition = True
    if a.distinct_opposition:
        sim.opposition_digits = contact_digits(sim, profile)
    sim.load_penetration = bool(a.pen_load_n)
    sim.share_opposition = a.share_opposition
    if a.self_collision:
        enable_hand_self_collision(sim, int(a.self_collision), profile)
    jmap = JointMap(traj, scene.layout, profile)
    n_joints = jmap.n_joints
    pdim = jmap.dim
    if a.optimize_hand is None:
        opt = np.flatnonzero(traj.object_dynamic[traj.hand_object_assignment]).astype(np.int64)
        if opt.size == 0:
            opt = np.arange(traj.hand_count, dtype=np.int64)
    else:
        opt = np.asarray(a.optimize_hand, np.int64)
    base = sim.control_from_trajectory(traj)
    if (
        a.height_weight <= 0.0
        or min(a.pose_huber, a.pen_tail) < 0
        or min(a.pos_scale_cm, a.rot_scale_deg, a.force_target_n, a.pen_scale_mm, a.contact_cap_cm) <= 0
    ):
        raise ValueError("Loss scales must be positive and tail coefficients nonnegative")
    weights = {
        "plane_pad_mm": a.plane_pad_mm,
        "interval_load": a.interval_load,
        "pen_all_objects": a.pen_all_objects,
        "pen_focus": a.pen_focus,
        "load_compliance": a.load_compliance,
        "load_peak": a.load_peak,
        "share_opposition": a.share_opposition,
        "pen_load_n": a.pen_load_n,
        "height_weight": a.height_weight,
        "pose_huber": a.pose_huber,
        "pen_tail": a.pen_tail,
        "contact_cap_m": a.contact_cap_cm * 0.01,
        "pos": a.w_pos,
        "rot": a.w_rot,
        "recall": a.w_recall,
        "opp": a.w_opp,
        "pen": a.w_pen,
        "prior": a.w_prior,
        "smooth": a.w_smooth,
        "term": a.w_term,
        "pos_scale_m": a.pos_scale_cm / 100.0,
        "rot_scale_deg": a.rot_scale_deg,
        "force_target_n": a.force_target_n,
        "pen_tol_m": a.pen_tol_mm / 1000.0,
        "pen_scale_m": a.pen_scale_mm / 1000.0,
    }
    # residual-modified actuator commands are clamped to the actuator ctrlrange (the simulator clamps
    # them anyway) and the residual-modified initial qpos to the joint range
    act_bounds = hand_actuator_bounds(scene.model, scene.layout)
    ctx = {
        "traj": traj,
        "sim": sim,
        "base": base,
        "opt_hands": opt,
        "key_frames": key_idx.astype(np.float64),
        "interpolation": a.offset_interpolation,
        "act_bounds": act_bounds,
        "weights": weights,
        "pdim": pdim,
        "jmap": jmap,
        "joint_bound": np.deg2rad(a.joint_bound_deg),
        "trans_bound": a.root_trans_bound_cm / 100.0,
        "rot_bound": np.deg2rad(a.root_rot_bound_deg),
    }
    K, H, T = key_idx.size, traj.hand_count, traj.frame_count
    initial = traj
    support_report = []
    support_warm = np.zeros((len(opt), pdim))
    if a.support_warm and (not a.initial_support_mm or a.root_trans_bound_cm <= 0):
        raise ValueError("Support warm start requires a scene correction and a translation budget")
    if a.wrist_std_mm < 0 or (a.wrist_std_mm and (not a.condition_cma or a.root_trans_bound_cm <= 0)):
        raise ValueError("A wrist proposal scale requires conditioned CMA and a positive bound")
    if a.initial_support_mm:
        if traj.articulated:
            raise ValueError("Support checks are for rigid objects in real video")
        from .support import support_separation

        shifts, support_report = support_separation(sim, traj, max_shift_m=a.initial_support_mm * 0.001)
        if np.any(shifts):
            # Only _set_initial_objects reads these values. A constant
            # offset preserves the finite-difference initial velocity. The
            # loss, base control, and scorer all retain the input poses.
            initial = replace(traj, object_position=traj.object_position + shifts[None])
        if a.support_warm:
            for slot, h in enumerate(opt):
                oid = int(traj.hand_object_assignment[h])
                if oid >= 0 and np.any(traj.contact_object_index[0, h] == oid):
                    support_warm[slot, n_joints : n_joints + 3] = shifts[oid] / ctx["trans_bound"]
            support_warm = np.clip(support_warm, -1.0, 1.0)
        print(
            "[kf] initial support",
            support_report,
            "warm offset (m)",
            support_warm[:, n_joints : n_joints + 3] * ctx["trans_bound"],
            flush=True,
        )
    ctx["initial"] = initial
    if (a.proposal_inactive or a.proposal_only) and not a.offset_proposal:
        raise ValueError("missing proposal")
    if a.offset_proposal:
        if a.forecast_grasp or a.forecast_seeds or a.contact_bounds or a.replay_only:
            raise ValueError("offset proposals require free offsets without an alternative forecast")
        from .grasp_forecast import OffsetForecast

        ctx["forecast"] = OffsetForecast(ctx, a.input, a.offset_proposal, a.proposal_inherit)
        print(
            "[kf] offset proposals", a.offset_proposal, "clipped poses", ctx["forecast"].clipped, flush=True
        )
    if a.forecast_grasp:
        if a.contact_bounds or a.per_hand_cma:
            raise ValueError("grasp forecast requires free joint offsets and joint CMA")
        from .grasp_forecast import Transport

        ctx["forecast"] = Transport(ctx, a.forecast_grasp, a.forecast_seeds)
    elif a.forecast_seeds:
        raise ValueError("forecast seeds require a grasp forecast")
    if inspect_scene is not None:
        return inspect_scene(ctx, a, support_report)
    lookahead = int(round(a.lookahead_s * traj.fps))
    dim = int(opt.size * pdim)
    workers = max(1, int(a.workers))
    pchip = a.offset_interpolation == "pchip"
    if (a.native_steps or pchip) and not (a.replay_only or a.proposal_only):
        from omnihoi.stage_pd_replay.search_rollout import SearchRollout

        ctx["search"] = SearchRollout(sim, traj, base)
        ctx["search"].validate_clock = a.validate_clock
    pool = CandidatePool(workers, ctx) if workers > 1 and not (a.replay_only or a.proposal_only) else None

    def evaluate_many(k, start, end, checkpoint, committed, candidates, measure_error=False):
        flags = (True,) if measure_error else ()
        tasks = [
            (k, start, end, checkpoint, committed, np.asarray(c, dtype=np.float64), *flags)
            for c in candidates
        ]
        if pool is None:
            return [
                evaluate_candidate(
                    ctx,
                    k,
                    start,
                    end,
                    checkpoint,
                    committed,
                    np.asarray(c, dtype=np.float64).reshape(-1, pdim),
                    *flags,
                )
                for c in candidates
            ]
        return pool.map(tasks)

    # baseline (unmodified) rollout for the report
    base_trace = sim.rollout(initial, base, 0, T - 1)
    base_valid = abs(sim.data.time - (T - 1) / traj.fps) < 1.0e-7
    base_metrics = evaluate_shadow_trajectory(
        traj, base_trace, symmetry_aware_rotation=cfg.loss.symmetry_aware_rotation
    ).to_dict()
    base_loss_lib = shadow_trajectory_loss(traj, base_trace, cfg.loss).to_dict()
    base_loss = window_loss(
        traj, base_trace, sim.contact_records, opt, weights, np.zeros((K, opt.size, pdim))
    )
    print(
        f"[kf] {a.tag}: {K} keyframes, {T} frames @ {traj.fps:.0f} fps, hands {opt.tolist()}, dim {dim}, lookahead {lookahead} frames; base trans/rot {base_metrics['object_translation_mean_cm']:.2f} cm/{base_metrics['object_rotation_mean_deg']:.1f} deg recall {base_metrics['actual_contact_recall']:.2f}; base loss {base_loss['total']:.2f}",
        flush=True,
    )

    # reference contact per finger around every keyframe (phalanx links only; link 0 of each finger
    # group is the shared palm): contact links are ordered TH, FF, MF, RF, LF x (palm, prox, mid, dist)
    contact_links = traj.contact_object_index.reshape(T, H, 5, profile.links_per_finger)[:, :, :, 1:] >= 0
    contact_fingers = np.zeros((K, H, 5), dtype=bool)
    for k in range(K):
        lo = int(key_idx[k - 1]) if k >= 1 else 0
        hi = int(key_idx[k + 1]) if k + 1 < K else int(key_idx[k])
        contact_fingers[k] = contact_links[lo : hi + 1].any(axis=(0, 3))
    contact_cache = {}
    if (
        a.contact_cma_mm < 0
        or a.grasp_cma < 0
        or sum(bool(x) for x in [a.contact_cma_mm, a.pivot_cma, a.grasp_cma]) > 1
    ):
        raise ValueError("Select only one non-negative CMA preconditioner.")
    if a.grasp_cma and min(ctx["joint_bound"], ctx["rot_bound"], ctx["trans_bound"]) <= 0.0:
        raise ValueError("Grasp proposals require positive bounds")
    committed = np.zeros((K, H, pdim), dtype=np.float64)
    if a.proposal_only:
        committed[:, opt] = ctx["forecast"].ref
    if a.proposal_inactive:
        outside = np.setdiff1d(np.arange(H), opt)
        committed[:, outside] = ctx["forecast"].offsets[:, outside]
    checkpoint: ShadowSimulatorState | None = None
    started = time.perf_counter()
    report_rows = []
    windows = []
    total_evals = 0
    for k in range(0 if a.replay_only or a.proposal_only else K):
        t0 = time.perf_counter()
        start = int(key_idx[k - 1]) if k >= 1 else 0
        span_end = int(key_idx[k + 1]) if k + 1 < K else int(key_idx[k])
        end = int(min(max(span_end, int(key_idx[k]) + lookahead), T - 1))
        window_checkpoint = checkpoint if k >= 2 else None
        # Contact fingers may only flex further. Abduction, opposition and the root remain free.
        lower2d = np.full((opt.size, pdim), -1.0)
        if a.contact_bounds:
            for j, h in enumerate(opt):
                closing_only = jmap.flexion[int(h)] & contact_fingers[k, int(h)][jmap.finger[int(h)]]
                lower2d[j, :n_joints][closing_only] = 0.0
        upper2d = np.ones((opt.size, pdim))
        warm = committed[k - 1, opt].copy() if k >= 1 else support_warm.copy()
        warm = np.clip(warm, lower2d, upper2d)
        first = evaluate_many(
            k, start, end, window_checkpoint, committed, [warm.ravel()], measure_error=bool(a.grasp_cma)
        )[0]
        warm_error = first.pop("_warm_error", None)
        evals = 1
        gens = 0
        best_loss = first["total"]
        best_terms = first
        current = warm.copy()
        start_count = 0
        if "forecast" in ctx:
            proposals = ctx["forecast"].starts(k, warm)
            start_count = len(proposals)
            if proposals:
                tested = evaluate_many(
                    k,
                    start,
                    end,
                    window_checkpoint,
                    committed,
                    [q.ravel() for q in proposals],
                    measure_error=bool(a.grasp_cma),
                )
                evals += len(tested)
                for q, terms in zip(proposals, tested, strict=True):
                    if terms["total"] < best_loss:
                        current = q.copy()
                        warm_error = terms.pop("_warm_error", None)
                        best_loss = terms["total"]
                        best_terms = terms
        skipped = a.skip_threshold >= 0.0 and best_loss <= a.skip_threshold
        per_hand_evals = [0] * int(opt.size)
        if not skipped:
            # Search block.  ``--per-hand-cma`` replaces the single CMA over all optimised hands
            # (dim = hands x pdim) with block-coordinate descent: one CMA per hand over its own
            # pdim parameters while the other hands hold their current values.
            # With one shared vector, keyframe 0 is dominated by
            # whichever hand has the larger loss and the other never establishes a grasp -- across
            # 51 two-object tasks whose hands all start in contact, exactly one hand ends below 20%
            # contact retention in 24% of them while both do in only 2% (a 12:1 asymmetry that
            # "two objects is simply harder" cannot produce).
            # With a single optimised hand the two modes are bit-identical: one block, slot 0, and
            # the same CMA seed.
            blocks = (
                [(sw, j) for sw in range(a.per_hand_sweeps) for j in range(int(opt.size))]
                if a.per_hand_cma
                else [(0, None)]
            )
            for sweep, slot in blocks:
                if slot is None:
                    lo, up, x0 = lower2d.ravel(), upper2d.ravel(), current.ravel()
                    expand = lambda c: np.asarray(c, dtype=np.float64)
                else:
                    lo, up, x0 = lower2d[slot], upper2d[slot], current[slot]

                    def expand(c, _s=slot):
                        full = current.copy()
                        full[_s] = np.asarray(c, dtype=np.float64)
                        return full.ravel()

                from .pivot_coordinates import at_keyframe

                selected = opt if slot is None else opt[slot : slot + 1]
                physical = at_keyframe(traj, int(key_idx[k]), selected, x0, ctx, a.pivot_cma)
                extra_options = {}
                scale = a.sigma
                if a.condition_cma:
                    # In the normalized search box a 10-degree wrist rotation
                    # at a 12 cm lever arm moves a fingertip by 21 mm, more
                    # than twice the entire translation bound. Keep similar
                    # displacement scales. At an already good warm start use
                    # smaller steps to avoid breaking contact simultaneously
                    # on every digit. Never change the physical joint bounds.
                    s = np.ones_like(current)
                    s[:, n_joints : n_joints + 3] = (
                        a.wrist_std_mm * 0.001 / (ctx["trans_bound"] * a.sigma) if a.wrist_std_mm else 0.85
                    )
                    s[:, n_joints + 3 :] = 0.48
                    for idx, h in enumerate(opt):
                        tips = contact_fingers[k, h][jmap.finger[h]]
                        s[idx, :n_joints] = np.where(tips, 0.90, 0.58)
                    scale *= 0.95 if k == 0 else 0.35 + 0.50 * best_loss / (best_loss + 75.0)
                    extra_options = dict(
                        CMA_stds=(s.ravel() if slot is None else s[slot]).tolist(),
                        CMA_mirrors=0.25,
                        CMA_mirrormethod=0,
                    )
                if a.grasp_cma and warm_error is not None:
                    from .grasp_coordinates import mapping

                    std = scale * np.asarray(extra_options.get("CMA_stds", np.ones_like(x0)))
                    physical = mapping(ctx, k, selected, x0, std, warm_error, lo, up, a.grasp_cma)
                if a.contact_cma_mm:
                    from .contact_coordinates import mapping

                    std = scale * np.asarray(extra_options.get("CMA_stds", np.ones_like(x0)))
                    physical = mapping(
                        ctx,
                        int(key_idx[k]),
                        selected,
                        x0,
                        std,
                        a.contact_cma_mm * 0.001,
                        lo,
                        up,
                        contact_cache,
                    )
                es = cma.CMAEvolutionStrategy(
                    np.asarray(x0, dtype=np.float64).tolist(),
                    scale,
                    {
                        **extra_options,
                        "bounds": [np.asarray(lo).tolist(), np.asarray(up).tolist()],
                        "popsize": a.population,
                        "seed": a.seed + 1 + k + (0 if slot is None else slot * 100003 + sweep * 7919),
                        "verbose": -9,
                        "verb_disp": 0,
                        "verb_log": 0,
                    },
                )
                stale = 0
                block_gens = 0
                while not es.stop() and block_gens < a.max_gens:
                    abstract = es.ask()
                    cands = [physical(x) for x in abstract]
                    results = evaluate_many(
                        k, start, end, window_checkpoint, committed, [expand(c) for c in cands]
                    )
                    losses = [r["total"] for r in results]
                    es.tell(abstract, losses)
                    block_gens += 1
                    gens += 1
                    evals += len(cands)
                    if slot is not None:
                        per_hand_evals[slot] += len(cands)
                    i = int(np.argmin(losses))
                    if losses[i] < best_loss * (1.0 - 0.01):
                        stale = 0
                    else:
                        stale += 1
                    if losses[i] < best_loss:
                        best_loss = float(losses[i])
                        best_terms = results[i]
                        cand = np.asarray(cands[i], dtype=np.float64)
                        if slot is None:
                            current = cand.reshape(opt.size, pdim)
                        else:
                            current = current.copy()
                            current[slot] = cand
                    if stale >= a.patience + int(a.condition_cma and k == 0) * 2:
                        break
                if a.condition_cma and block_gens:
                    # Also simulate the final CMA mean, as it need not be one
                    # of the samples. It has no special acceptance criterion.
                    mean = np.clip(np.asarray(es.result.xfavorite), lo, up)
                    trial = expand(physical(mean))
                    trial_terms = evaluate_many(k, start, end, window_checkpoint, committed, [trial])[0]
                    evals += 1
                    if slot is not None:
                        per_hand_evals[slot] += 1
                    if trial_terms["total"] < best_loss:
                        current = trial.reshape(opt.size, pdim).copy()
                        best_loss = float(trial_terms["total"])
                        best_terms = trial_terms
        committed[k, opt] = current
        total_evals += evals
        # advance the committed state to keyframe k (windows k+1.. start there)
        if pchip and k >= 1:
            prefix = committed.copy()
            prefix[k + 1 :] = prefix[k]
            control = make_control(ctx, prefix)
            seg_traj = make_initial(ctx, prefix[0]) if checkpoint is None else traj
            checkpoint = ctx["search"].rollout(
                seg_traj, control, start, int(key_idx[k]), checkpoint, record=False
            )
        elif not pchip and k >= 1:
            control = make_control(ctx, committed)
            seg_traj = make_initial(ctx, committed[0]) if checkpoint is None else traj
            sim.rollout(seg_traj, control, start, int(key_idx[k]), initial_state=checkpoint)
            checkpoint = sim.capture_state()
        dt = time.perf_counter() - t0
        row = {
            "keyframe": k,
            "frame": int(key_idx[k]),
            "window": [start, end],
            "skipped": bool(skipped),
            "forecast_trials": start_count,
            "warm_loss": float(first["total"]),
            "contact_fingers": contact_fingers[k, opt].astype(int).tolist(),
            "best_loss": float(best_loss),
            "generations": gens,
            "evaluations": evals,
            "per_hand_evaluations": per_hand_evals,
            "closure": committed[k, opt].tolist(),
            "terms": {kk: float(v) for kk, v in best_terms.items()},
            "seconds": dt,
        }
        report_rows.append(row)
        windows.append(
            ShadowWindowResult(
                keyframe_index=int(key_idx[k]),
                best_loss=float(best_loss),
                iterations=gens,
                evaluations=evals,
            )
        )
        print(
            f"[kf] {k + 1}/{K} frame {int(key_idx[k])} [{start},{end}] loss {first['total']:.3f} -> {best_loss:.3f} "
            f"{'skip' if skipped else f'gens {gens} evals {evals}'} closure max|s| {np.abs(committed[k, opt]).max():.2f} ({dt:.1f}s, {(time.perf_counter() - started) / 60:.1f} min)",
            flush=True,
        )
    worker_crashes = [] if pool is None else pool.crashes
    if pool is not None:
        pool.close()

    execution_report = None
    if a.execution_scale != "off":
        from .execution import choose_scale

        committed, execution_report = choose_scale(ctx, a, committed, make_control, make_initial)
        for k, row in enumerate(report_rows):
            row["closure_before_execution_check"] = row["closure"]
            row["closure"] = committed[k, opt].tolist()

    # final rollout under nominal physics = the acceptance replay
    if a.replay_only:
        final_control, final_traj, trace = base, initial, base_trace
    else:
        final_control = make_control(ctx, committed)
        final_traj = make_initial(ctx, committed[0])
        trace = sim.rollout(final_traj, final_control, 0, T - 1)
    final_loss = window_loss(traj, trace, sim.contact_records, opt, weights, committed[:, opt])
    fallback = False
    optimised_loss = dict(final_loss)
    final_valid = abs(sim.data.time - (T - 1) / traj.fps) < 1.0e-7
    if a.validate_clock and not base_valid and not final_valid:
        raise RuntimeError("Both the raw and optimized trajectories reset the simulator.")
    if (a.validate_clock and not final_valid) or (
        a.fallback_to_base
        and not a.proposal_only
        and (base_valid or not a.validate_clock)
        and tracking_score(final_loss, weights) > tracking_score(base_loss, weights)
    ):
        # the receding-horizon result is judged on the same continuous rollout as the acceptance
        # replay, by the whole-trajectory tracking/contact terms (not the last-frame terminal
        # term or the residual priors); if it is worse than doing nothing, do nothing
        fallback = True
        committed = np.zeros_like(committed)
        final_control, final_traj = base, initial
        trace = sim.rollout(final_traj, final_control, 0, T - 1)
        final_loss = window_loss(traj, trace, sim.contact_records, opt, weights, committed[:, opt])
        print(
            f"[kf] {a.tag}: optimised rollout tracking score {tracking_score(optimised_loss, weights):.2f} > base {tracking_score(base_loss, weights):.2f}; falling back to the base trajectory",
            flush=True,
        )
    if a.validate_clock and abs(sim.data.time - (T - 1) / traj.fps) > 1.0e-7:
        raise RuntimeError("Returned controls reset MuJoCo during continuous playback")
    lib_loss = shadow_trajectory_loss(traj, trace, cfg.loss)
    substeps = int(round(traj.timestep / sim.model.opt.timestep))
    control_times = np.linspace(0.0, float(T - 1), (T - 1) * substeps + 1)
    samples = [final_control.evaluate(float(t)) for t in control_times]
    base_key = np.stack([base.evaluate(float(f)).actuator_control for f in key_idx])
    key_actuator = np.stack([final_control.evaluate(float(f)).actuator_control for f in key_idx]) - base_key
    key_rotation = committed[:, :, n_joints + 3 : n_joints + 6] * ctx["rot_bound"]
    key_translation = committed[:, :, n_joints : n_joints + 3] * ctx["trans_bound"]
    result = ShadowRefinementResult(
        keyframe_indices=key_idx,
        key_actuator_residual=key_actuator,
        key_rotation_residual=key_rotation,
        key_translation_residual=key_translation,
        optimized_hand_indices=opt.copy(),
        control_times=control_times,
        control_root_position=np.stack([s.root_position for s in samples]),
        control_root_quaternion=np.stack([s.root_quaternion for s in samples]),
        control_actuator=np.stack([s.actuator_control for s in samples]),
        trace=trace,
        loss=lib_loss,
        windows=tuple(windows),
    )
    variant = {
        "proposal_only": a.proposal_only,
        "offset_proposal": a.offset_proposal,
        "proposal_inactive": a.proposal_inactive,
        "proposal_sha256": ctx["forecast"].sha256 if a.offset_proposal else None,
        "proposal_inherit": a.proposal_inherit,
        "forecast_grasp": a.forecast_grasp,
        "forecast_seeds": a.forecast_seeds,
        "grasp_cma": a.grasp_cma,
        "distinct_opposition": a.distinct_opposition,
        "contact_cma_mm": a.contact_cma_mm,
        "support_warm": a.support_warm,
        "wrist_std_mm": a.wrist_std_mm,
        "substep_depth": a.substep_depth,
        "replay_only": a.replay_only,
        "initial_support_mm": a.initial_support_mm,
        "initial_support": support_report,
        "validate_clock": a.validate_clock,
        "baseline_clock_valid": bool(base_valid),
        "optimized_clock_valid": bool(final_valid),
        "returned_clock_valid": bool(abs(sim.data.time - (T - 1) / traj.fps) < 1.0e-7),
        "pivot_cma": a.pivot_cma,
        "condition_cma": a.condition_cma,
        "offset_interpolation": a.offset_interpolation,
        "native_steps": "search" in ctx,
        "param": "joints",
        "joint_bound_deg": a.joint_bound_deg,
        "root_trans_bound_cm": a.root_trans_bound_cm,
        "root_rot_bound_deg": a.root_rot_bound_deg,
        "hand_joint_physics": physics_applied,
        "kp": a.kp,
        "kv": a.kv,
        "friction": a.friction,
        "lookahead_s": a.lookahead_s,
        "population": a.population,
        "max_gens": a.max_gens,
        "patience": a.patience,
        "sigma": a.sigma,
        "skip_threshold": a.skip_threshold,
        "weights": weights,
        "contact_bounds": int(a.contact_bounds),
        "self_collision": int(a.self_collision),
        "self_collision_scheme": profile.self_collision_scheme,
        "hand_collision": hand_collision,
        "hand_coacd_threshold_m": hand_coacd_threshold_m,
        "workers": workers,
        "seed": a.seed,
        "per_hand_cma": bool(a.per_hand_cma),
        "per_hand_sweeps": int(a.per_hand_sweeps),
        "right_hand_xml": a.right_hand_xml,
        "left_hand_xml": a.left_hand_xml,
        # content hashes: the XHand replay XML path kept its name when its actuator forcerange
        # changed (uniform 1.25 -> per-joint URDF limits, 2026-09-09 17:48), so a path alone does
        # not identify the physics a result ran under
        "right_hand_xml_sha256": _file_sha256(a.right_hand_xml),
        "left_hand_xml_sha256": _file_sha256(a.left_hand_xml),
    }
    if execution_report is not None:
        execution_report["applied"] = not fallback
        variant["execution_scale"] = execution_report
    save_shadow_refinement_result(
        out / "replay.npz",
        result,
        metadata={
            "mode": "keyframe_closure",
            "input": a.input,
            "tag": a.tag,
            "variant": variant,
            "fallback_to_base": fallback,
            "initial_hand_qpos": final_traj.initial_hand_qpos.tolist(),
        },
    )
    metrics = evaluate_shadow_trajectory(
        traj, trace, symmetry_aware_rotation=cfg.loss.symmetry_aware_rotation
    )
    (out / "metrics.json").write_text(shadow_metrics_json(metrics))
    md = metrics.to_dict()
    report = {
        "base_metrics": base_metrics,
        "refined_metrics": md,
        "base_loss": base_loss,
        "final_loss": final_loss,
        "optimised_loss": optimised_loss,
        "fallback_to_base": fallback,
        "base_loss_library": base_loss_lib,
        "final_loss_library": lib_loss.to_dict(),
        "keyframes": report_rows,
        "closure": committed.tolist(),
        "param": "joints",
        "optimized_hand_indices": opt.tolist(),
        "keyframe_indices": key_idx.tolist(),
        "root_translation_residual_max_mm": float(np.abs(key_translation).max() * 1000.0),
        "root_rotation_residual_max_deg": float(np.degrees(np.abs(key_rotation).max())),
        "skipped_keyframes": int(sum(r["skipped"] for r in report_rows)),
        "total_evaluations": total_evals,
        "worker_crashes": worker_crashes,
        "elapsed_min": (time.perf_counter() - started) / 60.0,
        "variant": variant,
    }
    (out / "keyframe_report.json").write_text(json.dumps(report, indent=1))
    print(
        f"[kf] {a.tag}: base trans/rot {base_metrics['object_translation_mean_cm']:.2f} cm/{base_metrics['object_rotation_mean_deg']:.1f} deg recall {base_metrics['actual_contact_recall']:.2f} "
        f"-> refined {md['object_translation_mean_cm']:.2f} cm/{md['object_rotation_mean_deg']:.1f} deg recall {md['actual_contact_recall']:.2f}; loss {base_loss['total']:.2f} -> {final_loss['total']:.2f}; "
        f"skipped {report['skipped_keyframes']}/{K}, {total_evals} evaluations, {report['elapsed_min']:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
