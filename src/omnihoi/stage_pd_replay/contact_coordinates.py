"""Initial CMA covariance from the contact-link kinematics at a keyframe.

Draws remain Gaussian before projection to the original admissible joint and
wrist offsets. The center is the preceding solution. An extra millimeter of
motion on a marked link is less likely when the hand is already near a grasp.
No term is added to the rollout score. Everything here is in normalized
residual coordinates, not the physical PD control coordinates.
"""

from __future__ import annotations
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation


def cross_matrix(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def left_jacobian(w):
    """d(exp(w) p)/dw = -skew(exp(w) p) J_left(w)."""
    a2 = np.dot(w, w)
    W = cross_matrix(w)
    if a2 < 1.0e-8:
        return np.eye(3) + (0.5 - a2 / 24.0) * W + (1.0 / 6.0 - a2 / 120.0) * (W @ W)
    a = np.sqrt(a2)
    return np.eye(3) + ((1.0 - np.cos(a)) / a2) * W + ((a - np.sin(a)) / (a * a2)) * (W @ W)


def hand_anchors(ctx, frame, h, ref, cache):
    """Return link Jacobians only for the object marked as grasped."""
    sim = ctx["sim"]
    traj = ctx["traj"]
    jmap = ctx["jmap"]
    assigned = int(traj.hand_object_assignment[h])
    if assigned < 0 or not traj.object_dynamic[assigned]:
        return []
    wanted = traj.contact_object_index[frame, h] == assigned
    if not np.any(wanted):
        return []
    model = sim.model
    if "data" not in cache:
        cache["data"] = mj.MjData(model)
    d = cache["data"]
    q = traj.hand_qpos[frame, h].copy()
    q[jmap.qpos_index[h]] += ref[:-6] * ctx["joint_bound"]
    q[:3] += ref[-6:-3] * ctx["trans_bound"]
    w = ref[-3:] * ctx["rot_bound"]
    q[3:7] = np.roll((Rotation.from_rotvec(w) * Rotation.from_quat(np.roll(q[3:7], -1))).as_quat(), 1)
    sim._set_hand_qpos(d, int(h), q)
    mj.mj_kinematics(model, d)
    mj.mj_comPos(model, d)
    joint_dof = sim._joint_dof[h][jmap.qpos_index[h] - 7]
    ids = np.unique(sim._contact_body_ids[h][wanted])
    matrices = []
    jp = np.zeros((3, model.nv))
    for body in ids:
        # Use the link COM as a stable representative point.
        if body <= 0:
            continue
        p = d.xipos[body].copy()
        mj.mj_jac(model, d, jp, None, p, int(body))
        matrices.append(
            np.concatenate(
                (
                    jp[:, joint_dof] * ctx["joint_bound"],
                    np.eye(3) * ctx["trans_bound"],
                    -cross_matrix(p - q[:3]) @ left_jacobian(w) * ctx["rot_bound"],
                ),
                axis=1,
            )
        )
    return matrices


def precondition(jacobians, std, radius):
    """Scale a unit-normal proposal by (I + J'J / radius^2)^(-1/2)."""
    if not np.all(np.asarray(std) > 0) or radius <= 0:
        raise ValueError("nonpositive CMA scale")
    if not len(jacobians):
        return np.eye(len(std))
    B = np.vstack(jacobians) * std[None, :] / (radius * np.sqrt(len(jacobians)))
    lam, V = np.linalg.eigh(B.T @ B)
    W = (V / np.sqrt(1.0 + np.maximum(lam, 0.0))) @ V.T
    return std[:, None] * W / std[None, :]


def mapping(ctx, frame, hands, center, stddev, radius, lower, upper, cache):
    """Map normalized CMA deviations through the local inverse metric."""
    base = np.array(center, copy=True, dtype=float)
    H = len(hands)
    c = base.reshape(H, -1)
    s = np.asarray(stddev, dtype=float).reshape(H, -1)
    P = np.stack(
        [
            precondition(hand_anchors(ctx, frame, int(hand), ref, cache), std, radius)
            for hand, ref, std in zip(hands, c, s, strict=True)
        ]
    )

    def physical(value):
        change = (np.asarray(value, float) - base).reshape(H, -1)
        result = base + np.einsum("hij,hj->hi", P, change).reshape(base.shape)
        return np.clip(result, lower, upper)

    return physical
