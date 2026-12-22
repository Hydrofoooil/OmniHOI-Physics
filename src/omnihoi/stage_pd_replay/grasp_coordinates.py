"""Contact-aware covariance directions for the per-keyframe CMA-ES search.

No simulated pose is applied to an object. The rollout of the inherited offset
only supplies the direction of the tracking error, allowing the optimizer to
search both signs. A second direction transports the previous hand posture
through the reference change of object frame. This is useful during a grasp
when a keyframe detection changes suddenly. Both directions have zero mean.
"""

from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation


def warm_error(traj, trace, key):
    frames = trace.frame_indices
    use = (frames >= key) & (frames <= key + max(1, int(round(0.25 * traj.fps))))
    diff = trace.object_position[use] - traj.object_position[frames[use]]
    return np.median(diff, axis=0) if use.any() else np.zeros((traj.object_count, 3))


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1))


def capped(x, bound):
    return np.asarray(x) * min(1.0, bound / max(np.linalg.norm(x), 1.0e-12))


def displacement(ctx, h, f0, f1, ref, o):
    """Offset increment that would preserve the previous object-frame pose.

    The caller restricts this direction to nearby poses with continuing
    contact. The output is a vector in the original CMA search coordinates.
    """
    tr = ctx["traj"]
    t = ctx["trans_bound"]
    r = ctx["rot_bound"]
    j = ctx["joint_bound"]
    hand0 = tr.hand_qpos[f0, h]
    hand1 = tr.hand_qpos[f1, h]
    change = rotation(tr.object_quaternion[f1, o]) * rotation(tr.object_quaternion[f0, o]).inv()
    origin = tr.object_position[f0, o]
    delta = change.apply(hand0[:3] + t * ref[-6:-3] - origin) + tr.object_position[f1, o] - hand1[:3]
    turned = change * Rotation.from_rotvec(ref[-3:] * r) * rotation(hand0[3:7])
    twist = (turned * rotation(hand1[3:7]).inv()).as_rotvec()
    indices = ctx["jmap"].qpos_index[h]
    return np.r_[(hand0[indices] - hand1[indices]) / j, delta / t - ref[-6:-3], twist / r - ref[-3:]]


def directions(ctx, k, h, ref, errors):
    tr = ctx["traj"]
    jm = ctx["jmap"]
    o = int(tr.hand_object_assignment[h])
    if o < 0 or not tr.object_dynamic[o]:
        return []
    key = np.asarray(ctx["key_frames"], dtype=int)
    frame = key[k]
    hits = (tr.contact_object_index[:, h] == o).reshape(tr.frame_count, 5, -1)
    soon = hits[frame : frame + max(1, round(tr.fps * 0.18))].any(axis=(0, 2))
    if not soon.any():
        return []
    t = ctx["trans_bound"]
    r = ctx["rot_bound"]
    j = ctx["joint_bound"]
    dirs = []
    # Repositioning the entire grasp is intrinsically different from
    # closing the digits. Both signs of the drift mode are useful: move
    # towards a missed object or counter drift in a successful grasp.
    drift = np.zeros_like(ref)
    drift[-6:-3] = capped(errors[o], 0.017) * 0.70 / t
    dirs.append(drift)
    fingers = jm.finger[h]
    aperture = np.zeros_like(ref)
    aperture[:-6] = (soon[fingers] & jm.flexion[h]) * np.deg2rad(3.0) / j
    dirs.append(aperture)
    if k == 0:
        return dirs
    previous = key[k - 1]
    continuing = hits[previous].any(axis=1) & hits[frame].any(axis=1)
    if not continuing.any():
        return dirs
    dq = displacement(ctx, h, previous, frame, ref, o)
    if np.linalg.norm(dq[-6:-3]) * t > 0.08 or np.linalg.norm(dq[-3:]) * r > 0.85:
        return dirs
    dq[:-6] = np.clip(dq[:-6], -np.deg2rad(15.0) / j, np.deg2rad(15.0) / j)
    dq[:-6] *= np.where(continuing[fingers], 1.0, 0.25)
    dq[-6:-3] = capped(dq[-6:-3], 0.025 / t)
    dq[-3:] = capped(dq[-3:], np.deg2rad(12.0) / r)
    dirs.append(dq * 0.65)
    return dirs


def transform(std, dirs):
    """Return P for P diag(std^2) P.T = diag(std^2) + D.T D."""
    if np.any(std <= 0.0):
        raise ValueError("invalid proposal scale")
    if not dirs:
        return np.eye(len(std))
    b = np.stack(dirs) / std[None]
    lam, v = np.linalg.eigh(b.T @ b)
    p = (v * np.sqrt(1.0 + np.maximum(lam, 0.0))) @ v.T
    return std[:, None] * p / std[None, :]


def mapping(ctx, k, hands, center, stddev, errors, lower, upper, strength):
    base = np.asarray(center, dtype=float).copy()
    count = len(hands)
    c = base.reshape(count, -1)
    matrices = []
    for h, ref, std in zip(hands, c, stddev.reshape(count, -1), strict=True):
        modes = directions(ctx, k, int(h), ref, errors)
        matrices.append(transform(std, [strength * d for d in modes]))
    matrices = np.stack(matrices)

    def project(x):
        diff = (np.asarray(x) - base).reshape(count, -1)
        return np.clip(base + np.einsum("hij,hj->hi", matrices, diff).ravel(), lower, upper)

    return project
