from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import normalize, quat, samples, wxyz
from .lift import LiftProbe, improve, rollout
from .motion import norm, ramp
from .search import qmix, smoothstep, transform
from .sweep import descent
from .transport import horizontal, turn


def shaft(points, radius):
    axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    position = points @ axis
    low, high = np.quantile(position, [0.01, 0.99])
    if high - low < max(0.13, 4 * radius):
        return None

    def spread(section):
        return np.sqrt(np.var(np.cross(section, axis), axis=0).sum())

    first = spread(points[position < low + 0.03])
    last = spread(points[position > high - 0.03])
    if min(first, last) > 0.7 * radius:
        return None
    if first > last:
        position = -position
    edge = np.quantile(position, 0.003)
    tip = points[position < edge + 0.015].mean(0)
    distance = min(0.19, (high - low) * 0.75)
    section = points[(position > edge + 0.76 * distance) & (position < edge + distance)]
    if not len(section):
        return None
    direction = normalize(section.mean(0) - tip)
    tip += direction * (np.min(points @ direction) - tip @ direction)
    return tip, direction


def insert(goal, q, trace):
    s, h, o = goal.search, goal.hands[0], goal.o
    t, n = s.t, goal.n
    receiver = goal.handling.receiver
    if receiver is None or not receiver.insertion:
        return
    points = samples(s.scene, str(s.obs["object_names"][o]), 13500)[0]
    rod = shaft(points, receiver.radius)
    if rod is None:
        return
    a, b = goal.handling.window
    start = a - 0.29 * (b - a)
    if start < goal.start + 0.35 or b - a < 0.9:
        return
    k = max(goal.path["begin"], int(np.argmin(abs(t - start + 0.48))))
    actual = trace[s.keys[k] * 4, o]
    if actual[10] < 0.05 * goal.handling.weight[o]:
        return
    target = trace[s.keys[k] * 4 : s.keys[k] * 4 + 1]
    center, up = receiver.mouth(target[:, :, :3], target[:, :, 3:7])
    tip, direction = rod
    reference = quat(actual[3:7])
    pivot = actual[7:10]
    v = reference.apply(tip) + actual[:3] - pivot
    axis = reference.apply(direction)
    toward = normalize(horizontal(pivot - center[0], n))
    side = np.cross(toward, n)
    age = t - start
    reach = smoothstep(ramp(age, 0.08, a - start + 0.83))
    lift = smoothstep(ramp(age, -0.32, 0.75))
    turn_weight = smoothstep(ramp(age, 0.34, a - start + 1.13))
    height = 0.34 * norm(v)
    descent = smoothstep(ramp(t, a + 0.37 * (b - a), min(goal.end - 0.05, b + 0.34)))
    for twist, lean in ((0.0, 0.0), (-0.46, 0.04), (0.46, -0.04)):
        aim = normalize(up[0] + lean * side)
        rot = Rotation.from_rotvec(turn_weight[:, None] * turn(axis, aim))
        rot = Rotation.from_rotvec(turn_weight[:, None] * n * twist) * rot
        for depth in (0.71, 0.9, 0.5):
            above = 0.075
            tip_path = center[0] + aim * (above - (depth * receiver.depth + above) * descent[:, None])
            shift = tip_path - rot.apply(v) - pivot
            rise = np.clip(height, 0.085, 0.18) * lift * (1 - turn_weight)
            move = horizontal(shift, n) * reach[:, None] + n * ((shift @ n) * turn_weight + rise)[:, None]
            out = s.wait.copy()
            arm = out[:, h]
            arm[:, :3] = pivot + move + rot.apply(q[k, h, :3] - pivot)
            arm[:, 3:7] = wxyz(rot * quat(q[k, h, 3:7]))
            arm[:, 7:] = q[k, h, 7:]
            arm[: k + 1] = q[: k + 1, h]
            yield out


def rest_pose(probe):
    scene, n, o = probe.scene, probe.n, probe.object
    original = scene.traj
    pose = probe.start.copy()
    bottom = (quat(pose[3:7]).apply(probe.hull) + pose[:3]) @ n
    gap = bottom.min() - probe.floor
    if gap < 0.12:
        return None
    pose[:3] += n * (0.00025 - gap)
    positions = original.object_position.copy()
    rotations = original.object_quaternion.copy()
    positions[:3, o] = pose[:3]
    rotations[:3, o] = pose[3:7]
    try:
        scene.traj = replace(original, object_position=positions, object_quaternion=rotations)
        settled = scene.passive()
        if norm(settled[-1, o, 14:17]) > 0.015:
            settled = scene.passive(6.0)
    finally:
        scene.traj = original
    pose = settled[-1, o, :7].copy()
    if norm(settled[-1, o, 14:17]) > 0.015:
        return None
    bottom = (quat(pose[3:7]).apply(probe.hull) + pose[:3]) @ n
    pose[:3] += n * (probe.floor + 0.0002 - bottom.min())
    return pose


def approach(probe, controls, trace, fixed, rod, start):
    s, fit = probe.search, probe.fit
    h, o, n, t = probe.hand, probe.object, probe.n, s.t
    tip, axis = rod
    direction = quat(fixed[3:7]).apply(axis)
    pivot = quat(fixed[3:7]).apply(probe.hull).mean(0) + fixed[:3]
    closed = transform(controls[0, h], probe.start, fixed)
    s.pose_at(h, o, 0, fixed)
    links = tuple(probe.ids[i] for i in (0, 1, 3))
    lo, hi = fit.ranges[h].T
    base = controls[:, h]
    until = min(t[-1], start + 0.1)

    def make(p):
        rotation = Rotation.from_rotvec(direction * (0.4 * p[0]))
        arm = closed.copy()
        arm[:3] += p[1:4] * 0.0018
        arm[7:] = np.clip(arm[7:] + p[4:16] * 0.018, lo, hi)
        arm[:3] = pivot + rotation.apply(arm[:3] - pivot)
        arm[3:7] = wxyz(rotation * quat(arm[3:7]))
        opened = fit.spread(arm, o, links, 11.0 + p[16] * 7.0)
        opened[:3] += n * (0.003 + p[17] * 0.006)
        close = min(start - 1.0, 0.96 + p[18] * 0.46)
        before = close - t
        amount = smoothstep(ramp(before, 0.0, 0.24 + p[19] * 0.084))
        pose = qmix(np.broadcast_to(arm, base.shape), np.broadcast_to(opened, base.shape), amount)
        offset = n * (0.034 + 0.031 * p[20]) + p[21:24] * 0.012
        pose[:, :3] += smoothstep(ramp(before, 0.25, 0.71))[:, None] * offset
        times = (close + 0.07, min(start - 0.055, close + 1.48 + p[24] * 0.32))
        pose = qmix(pose, base, smoothstep(ramp(t, *times)))
        out = controls.copy()
        out[:, h] = s.fixed_height(h, pose, -0.00185)
        return out, times

    def evaluate(r, u):
        x = r[:, o]
        rise = (x[:, 7:10] - x[0, 7:10]) @ n
        load = x[:, 10] > 0.08 * probe.weight
        reference = trace[len(x) - 1, o]
        offset = x[-1, :3] - reference[:3]
        drift = offset + quat(x[-1, 3:7]).apply(tip) - quat(reference[3:7]).apply(tip)
        jam = ramp(u[:, h, 8], 420.0, 1200.0).mean()
        raised = (load & (rise > 0.04)).mean()
        score = 6 * np.exp(-norm(drift) / 0.025) + 4 * np.exp(-norm(offset) / 0.023)
        score += 4 * raised + 1.7 * np.max(np.clip(rise / 0.3, 0, 1) * load) - 14 * jam
        return score + 0.8 * (1 - load[:60].mean())

    grid = 2 * qmc.Sobol(25, seed=5458).random_base2(8) - 1
    grid[:32, :16] = 0
    grid[0] = 0
    elite = []
    for i, width in enumerate((1.0, 0.45, 0.32, 0.26, 0.18, 0.12, 0.08, 0.055)):
        for j, point in enumerate(grid[32 * i : 32 * (i + 1)]):
            p = width * point
            if i > 1 and elite:
                p += elite[j % min(len(elite), 7)][1]
            q, times = make(p)
            result = rollout(probe.scene, q, until)
            if result is None:
                continue
            value = evaluate(*result[:2])
            elite.append((value, p, q, times))
        elite.sort(key=lambda row: -row[0])
        del elite[15:]
        if elite and elite[0][0] > 5.9:
            break
    return elite[:4]


def recover_start(goal, controls, trace):
    s, o, h = goal.search, goal.o, goal.hands[0]
    scene, tr = s.scene, s.scene.traj
    receiver = goal.handling.receiver
    if not goal.path["held"] or receiver is None or not receiver.insertion:
        return
    a, b = goal.handling.window
    start = a - 0.29 * (b - a)
    if start < 2.2:
        return
    prefix = int(tr.fps * (start - 0.25))
    position = tr.object_position[:prefix, o]
    rotation = tr.object_quaternion[:prefix, o]
    if norm(position - position[:1]).max() > 1e-5 or np.abs(rotation @ rotation[0]).min() < 0.99999:
        return
    if (s.obs["contact_object_index"][:prefix, h] == o).any():
        return
    probe = LiftProbe(s, h, o)
    rod = shaft(samples(scene, str(s.obs["object_names"][o]), 13500)[0], receiver.radius)
    if rod is None:
        return
    fixed = rest_pose(probe)
    if fixed is None:
        return
    p, r = tr.object_position.copy(), tr.object_quaternion.copy()
    p[:3, o], r[:3, o] = fixed[:3], fixed[3:7]
    try:
        scene.traj = replace(tr, object_position=p, object_quaternion=r)
        for score, _, q, times in approach(probe, controls, trace, fixed, rod, start):
            if score < 3.0:
                continue
            sample = rollout(scene, q, start + 0.1)
            if sample is None:
                continue
            t = np.arange(prefix) / tr.fps
            path = qmix(
                np.tile(fixed, (prefix, 1)), np.tile(probe.start, (prefix, 1)), smoothstep(ramp(t, *times))
            )
            p[:prefix, o], r[:prefix, o] = path[:, :3], path[:, 3:7]
            for candidate in insert(goal, q, sample[0]):
                yield candidate, path, times[0]
    finally:
        scene.traj = tr


def soften_grasp(goal, q, trace, pairs):
    s, h, o = goal.search, goal.hands[0], goal.o
    if len(goal.hands) != 1 or not goal.path["release"] or goal.path["held"]:
        return
    reference = trace[:, o]
    weight = goal.handling.weight[o]
    held = (reference[:, 11] < 0.014) & (reference[:, 10] > 0.09 * weight)
    if np.count_nonzero(held) < 60 or np.mean(pairs[-58:, 0] > 0.025) < 0.8:
        return
    force = uniform_filter1d(reference[:, 10], 25)
    if np.percentile(force[held], 95) < max(180.0, 8 * weight):
        return
    start, end = goal.path["span"]
    gate = smoothstep(ramp(np.minimum(s.t - start, end - s.t), -0.18, 0.025))
    rotation = quat(q[:, h, 3:7])
    closure = q[:, h, 7:] - q[0, h, 7:]
    lo, hi = s.fitter.ranges[h].T

    def make(d):
        arm = q.copy()
        active = gate * (1.0 + 0.3 * d[3] * ramp(s.t, start, end))
        arm[:, h, :3] += active[:, None] * rotation.apply(0.003 * d[:3])
        offset = 0.028 * d[4:] + 0.042 * d[3] * closure
        arm[:, h, 7:] = np.clip(q[:, h, 7:] + active[:, None] * offset, lo, hi)
        return arm, None

    def quality(r, u, p):
        x = r[:, o]
        grip = (x[:, 11] < 0.014) & (x[:, 10] > 0.09 * weight)
        load = uniform_filter1d(x[:, 10], 25)
        median, high = np.percentile(load[held], [50, 95])
        error = norm(x[:, 7:10] - reference[:, 7:10])
        drop = descent(x, goal.n, weight)
        speed = norm(x[-58:, 14:17]).mean()
        supported = np.mean(p[-58:, 0] > 0.025)
        _, coverage, landing, _ = goal.handling.consistency(
            r[::4, :, :3], r[::4, :, 3:7], r[::4, :, 7:10], r[::4, :, 10], 60.0
        )
        return (
            9 * grip[held].mean()
            + 8 * ramp(supported, 0.32, 0.82)
            + 3 * coverage
            + 2 * landing
            - 6 * ramp(drop, 0.005, 0.033)
            - 4 * ramp(speed, 0.02, 0.11)
            - 6 * ramp(error[-58:].mean(), 0.01, 0.045)
            - 5 * ramp(np.percentile(error, 90), 0.014, 0.055)
            - 5 * np.mean(x[-58:, 10] > 0.1)
            - 6 * ramp(median, 22, 200)
            - 6 * ramp(high, 52, 420)
            - 6 * ramp(load.max(), 130, 820)
        )

    base = quality(trace, None, pairs)
    grid = 2 * qmc.Sobol(4 + closure.shape[1], seed=7193).random_base2(8) - 1
    widths = (1.0, 1.0, 0.64, 0.45, 0.29, 0.17, 0.102, 0.069, 0.042)
    best = improve(s.scene, grid, widths, 18, make, quality, 21.0, count=8, parents=6, bound=1.34)
    if best and best[0] > max(17.0, base + 1.0):
        yield best[1], float(best[0] - base)
