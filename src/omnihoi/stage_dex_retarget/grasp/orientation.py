import itertools

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from .geometry import quat, wxyz


def norm(x):
    return np.linalg.norm(x, axis=-1)


def angle(a, b):
    return np.arccos(np.clip(0.5 * (np.einsum("...ij,...ij->...", a, b) - 1.0), -1.0, 1.0))


def axes(vertices):
    v = vertices - vertices.mean(0)
    vals, a = np.linalg.eigh(np.cov(v.T))
    if np.linalg.det(a) < 0:
        a[:, 1] *= -1.0
    return a


def symmetry_set(samples, base, normal, limit=0.18):
    A = axes(samples)
    ref = base.T @ normal
    if abs(A[:, 0] @ ref) > 0.9:
        x = A[:, 2] - ref * (ref @ A[:, 2])
        x /= norm(x)
        B = np.stack([ref, np.cross(x, ref), x], axis=1)
    else:
        B = A.copy()
    center = (np.quantile(samples @ A, 0.002, axis=0) + np.quantile(samples @ A, 0.998, axis=0)) @ A.T * 0.5
    v = samples - center
    tree = cKDTree(v)
    small = v[:: max(1, len(v) // 600)]
    extent = np.ptp(v @ A, axis=0)
    length = norm(extent)
    candidates = [np.eye(3)]
    costs = [0.0]
    for frame in (A, B, np.eye(3)):
        sizes = np.ptp(v @ frame, axis=0)
        for permutation in itertools.permutations(range(3)):
            if np.max(abs(sizes[list(permutation)] - sizes)) > 0.24 * length:
                continue
            for signs in itertools.product((1.0, -1.0), repeat=3):
                S = frame[:, permutation] * signs @ frame.T
                if np.linalg.det(S) < 0.5 or np.min(angle(S, np.array(candidates))) < np.deg2rad(10.0):
                    continue
                error = tree.query(small @ S.T)[0]
                quality = (np.mean(error) + np.quantile(error, 0.9)) * 0.5 / length
                if quality < limit:
                    candidates.append(S)
                    costs.append(float(quality))
    return (np.array(candidates), np.array(costs))


def hand_evidence(hand, position, contacts, owners, time):
    result = []
    for h in owners:
        x = hand[:, h, :3] - position
        touched = contacts[:, h]
        if not np.any(touched):
            continue
        d = np.minimum(
            1.0, np.minimum(0.6, 0.18 + np.quantile(norm(x[touched]), 0.5)) / np.maximum(0.01, norm(x))
        )
        nearby = np.clip((0.39 - norm(x)) / 0.115, 0.0, 1.0)
        conf = (
            nearby
            * (
                0.17
                + 0.83
                * np.exp(-0.5 * (np.min(abs(time[:, None] - time[touched][None]), axis=1) / 0.25) ** 2)
            )
            * d
        )
        result.append((x, quat(hand[:, h, 3:7]).as_matrix(), conf))
    return result


def resolve(pose, hand, contacts, owners, surface, time, normal):
    raw = quat(pose[:, 3:7]).as_matrix()
    n = len(raw)
    diff = angle(raw[1:], raw[:-1])
    largest = float(np.max(diff, initial=0.0))
    report = dict(max_before=np.degrees(largest), max_after=np.degrees(largest), changed=0, alternatives=0)
    out = pose.copy()
    if largest < 1.1 or n < 3:
        return (out, report)
    S, quality = symmetry_set(surface, raw[0], normal)
    m = len(S)
    if m < 2:
        return (out, report)
    rotations = raw[:, None] @ S
    obs = hand_evidence(hand, pose[:, :3], contacts, owners, time)
    dt = np.diff(time)
    geom = np.minimum(1.0, quality / 0.115)
    step_scale = np.clip(0.17 / np.maximum(dt, 1e-05), 0.45, 1.6)
    emission = geom**2 * 0.36 + 0.025 * (np.arange(m) > 0)
    links = angle(rotations[:-1, :, None], rotations[1:, None, :])
    cost = links**2 * step_scale[:, None, None] + 0.84 * (links > 1.52)
    cost += 0.11 * (np.eye(m) == 0)
    for x, w, conf in obs:
        object_frame = rotations.transpose(0, 1, 3, 2)
        pt = np.einsum("taij,tj->tai", object_frame, x)
        wrist = object_frame @ w[:, None]
        gap = norm(pt[:-1, :, None, :] - pt[1:, None, :, :])
        twist = angle(wrist[:-1, :, None], wrist[1:, None, :])
        weight = np.minimum(conf[1:], conf[:-1])
        cost += weight[:, None, None] * (
            np.minimum(9.0, (gap / 0.083) ** 1.65) + 0.39 * np.minimum(6.0, twist**2)
        )
    low = norm(np.diff(pose[:, :3], axis=0)) < 0.008
    cost[low] += 0.34 * links[low] ** 2
    dp = np.full((n, m), np.inf)
    dp[0, 0] = 0.0
    back = np.zeros((n, m), dtype=int)
    for k in range(1, n):
        values = dp[k - 1, :, None] + cost[k - 1]
        back[k] = values.argmin(axis=0)
        dp[k] = values.min(axis=0) + emission
    track = np.zeros(n, dtype=int)
    track[-1] = int(np.argmin(dp[-1]))
    for k in range(n - 1, 0, -1):
        track[k - 1] = back[k, track[k]]
    assert track[0] == 0
    trial = rotations[np.arange(n), track]
    jump = angle(trial[:-1], trial[1:])
    improvement = float(cost[:, 0, 0].sum() - dp[-1, track[-1]])
    count = int(np.sum(track > 0))
    report.update(alternatives=m, improvement=improvement)
    if (
        count
        and improvement > 1.1
        and (np.max(jump) < largest - 0.15 or np.sum(jump**2) < 0.91 * np.sum(diff**2))
    ):
        mask = track != 0
        out[mask, 3:7] = wxyz(Rotation.from_matrix(trial[mask]))
        report.update(
            max_after=np.degrees(np.max(jump)),
            changed=count,
            mode=track.tolist(),
            cost=float(quality[track].max()),
        )
    return (out, report)


def errors(pose, evidence, t):
    r = quat(pose[:, 3:7]).as_matrix()
    jump = angle(r[1:], r[:-1])
    cost = jump**2 * np.clip(0.17 / np.diff(t), 0.5, 1.5)
    for rel, w, conf in evidence:
        pt = (r.transpose(0, 2, 1) @ rel[:, :, None])[:, :, 0]
        wrist = r.transpose(0, 2, 1) @ w
        gap = norm(np.diff(pt, axis=0))
        twist = angle(wrist[1:], wrist[:-1])
        cost += np.minimum(conf[:-1], conf[1:]) * (
            np.minimum(9.0, (gap / 0.083) ** 1.65) + 0.39 * np.minimum(6.0, twist**2)
        )
    return (float(cost.sum()), float(jump.max(initial=0.0)))


def correct(pose, hand, contacts, owners, surface, t, normal):
    rigid = quat(pose[:, 3:7]).as_matrix()
    jump = angle(rigid[1:], rigid[:-1])
    cov = hand_evidence(hand, pose[:, :3], contacts, owners, t)
    initial, maximum = errors(pose, cov, t)
    report = dict(
        before=initial,
        after=initial,
        peak=float(np.degrees(maximum)),
        after_peak=float(np.degrees(maximum)),
        removed=[],
        corrected=0,
    )
    if maximum < 0.81 or len(pose) < 5:
        return (pose.copy(), report)
    ids = np.arange(len(t))
    options = [()]
    for thresh in (0.51, 0.3):
        runs = np.flatnonzero(np.diff(np.r_[False, jump > thresh, False])).reshape(-1, 2)
        out = []
        for i, j in runs:
            if j - i < 2 or np.sum(jump[i:j]) < 1.55:
                continue
            if t[j] - t[i] > 0.88:
                continue
            if angle(rigid[i], rigid[j]) < 0.88 and np.sum(jump[i:j]) < 2.3:
                continue
            out.extend(range(i + 1, j))
        if out and tuple(out) not in options:
            options.append(tuple(out))
    for offset in (0, 1):
        removes = set()
        for k in range(1 + offset, len(t) - 1, 2):
            if t[k + 1] - t[k - 1] > 0.51:
                continue
            if max(jump[k - 1], jump[k]) > 0.82 and jump[k - 1] + jump[k] > 1.33:
                removes.add(k)
        if removes:
            options.append(tuple(sorted(removes)))
    best = pose.copy()
    for removed in options:
        keep = np.delete(ids, removed)
        if len(keep) < 3:
            continue
        alternate, info = resolve(pose[keep], hand[keep], contacts[keep], owners, surface, t[keep], normal)
        if not info["changed"] and (not removed):
            continue
        trial = pose.copy()
        trial[keep, 3:7] = alternate[:, 3:7]
        if removed:
            idx = np.asarray(removed, dtype=int)
            trial[idx, 3:7] = wxyz(Slerp(t[keep], quat(alternate[:, 3:7]))(t[idx]))
        cost, peak = errors(trial, cov, t)
        corrected = int(np.sum(angle(quat(trial[:, 3:7]).as_matrix(), rigid) > 0.04))
        penalized = cost + 0.1 * len(removed) + 0.039 * corrected + 0.25 * info.get("cost", 0.0) * corrected
        if penalized + 0.8 < report["after"] and peak < maximum + 0.075:
            best = trial
            report.update(
                after=penalized,
                after_peak=float(np.degrees(peak)),
                removed=list(map(int, removed)),
                corrected=corrected,
            )
    np.testing.assert_array_equal(best[0], pose[0])
    np.testing.assert_array_equal(best[:, :3], pose[:, :3])
    return (best, report)


def stationary_start(obs, obj, local, normal, floor):
    q = obs["object_quaternion"][:, obj]
    rotations = quat(q)
    fps = float(obs["fps"])
    count = min(len(rotations), round(0.55 * fps))
    if count < 5:
        return rotations
    speed = (rotations[1:count] * rotations[: count - 1].inv()).magnitude() * fps
    if speed[0] < 4.5:
        return rotations
    slow = np.flatnonzero(speed < 0.25 * speed[0])
    if not len(slow):
        return rotations
    stop = int(slow[0])
    if (rotations[stop] * rotations[0].inv()).magnitude() < 1.25:
        return rotations
    position = obs["object_position"][:, obj]
    displacement = position[: stop + 1] - position[0]
    if norm(displacement).max() > 0.033 or np.max(displacement @ normal) > 0.014:
        return rotations
    touches = obs["contact_object_index"][: max(1, stop // 2)]
    if np.any(touches == obj):
        return rotations
    heights = rotations[: stop + 1].inv().apply(normal) @ local.T
    gap = position[: stop + 1] @ normal + np.quantile(heights, 0.01, axis=1) - floor
    if gap[0] > 0.02 or gap.min() > gap[0] - 0.006:
        return rotations
    q[stop:] = wxyz(rotations[stop:] * (rotations[stop].inv() * rotations[0]))
    q[:stop] = q[stop]
    position[1] = position[0]
    return quat(q)


def align_openings(scene, obs):
    from .geometry import samples

    n = scene.n
    floor = scene.traj.support_plane_offset
    for o in np.flatnonzero(obs["object_dynamic"]):
        local, _ = samples(scene, str(obs["object_names"][o]), 8500)
        rotations = stationary_start(obs, o, local, n, floor)
        world = rotations[0].apply(local)
        height = world @ n
        lo, hi = np.quantile(height, [0.01, 0.99])
        bottom = obs["object_position"][0, o] @ n + lo - floor
        if bottom > -0.009:
            continue
        planar = world - height[:, None] * n
        centered = planar - np.median(planar, axis=0)
        radial = norm(centered)
        radius = np.quantile(radial, 0.84)
        depth = hi - lo
        if not 0.016 <= depth <= 0.75 * radius:
            continue
        core = height[radial < 0.45 * radius]
        if len(core) < 55 or np.quantile(core, 0.2) < lo + 0.63 * depth:
            continue
        direction = np.linalg.eigh(np.cov(planar.T))[1][:, -1]
        axes = Rotation.from_rotvec(n * np.arange(24)[:, None] * np.pi / 24).apply(direction)
        tree = cKDTree(centered)

        def cost(u):
            p = centered[::8]
            deviation = tree.query(2 * (p @ u)[:, None] * u - p)[0]
            return np.mean(np.minimum(deviation, 0.012) ** 2)

        axis = min(axes, key=cost)
        flip = Rotation.from_rotvec(axis * np.pi)
        corrected = rotations * (rotations[0].inv() * flip * rotations[0])
        obs["object_quaternion"][:, o] = wxyz(corrected)
