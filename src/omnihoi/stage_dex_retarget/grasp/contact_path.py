import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import normalize, quat, samples, wxyz
from .interaction import blend, bounded
from .motion import norm


def surface_offsets(goal, x, y):
    s = goal.search
    cloud, _ = samples(s.scene, str(s.obs["object_names"][goal.j]), 6500)
    tree = cKDTree(cloud)
    tool, base = quat(x[:, 3:7]), quat(y[:, 3:7])
    relative = base.inv() * tool
    origin = base.inv().apply(x[:, :3] - y[:, :3])
    points = goal.tool @ relative.as_matrix().transpose(0, 2, 1) + origin[:, None]
    distance, index = tree.query(points)
    delta = cloud[index] - points
    weights = np.exp((distance.min(1, keepdims=True) - distance) / 0.004)
    weights /= weights.sum(1, keepdims=True)
    return base.apply((weights[:, :, None] * delta).sum(1))


def contact_path(goal, q, r):
    if goal.mode != "stroke":
        return
    s, t, n = goal.search, goal.t, goal.n
    start, finish = goal.path["span"]
    if finish - start < 0.82:
        return
    trace = r[s.keys * 4]
    tool, base = trace[:, goal.o], trace[:, goal.j]
    delta = surface_offsets(goal, tool, base)
    age = (t - start) / (finish - start)
    working = (tool[:, 10] > 0.05) & (age > 0.08) & (age < 0.9)
    if not working.any():
        return

    def swept(pivot, pulse, shift, rot):
        candidate = q.copy()
        for h in goal.hands:
            arm = q[:, h]
            radius = arm[:, :3] - pivot
            candidate[:, h, :3] += pulse[:, None] * shift + rot.apply(radius) - radius
            candidate[:, h, 3:7] = (rot * quat(arm[:, 3:7])).as_quat(scalar_first=True)
            candidate[pulse == 0, h] = q[pulse == 0, h]
            candidate[:, h] = s.fixed_height(h, candidate[:, h])
        return candidate

    samples = qmc.Sobol(5, seed=204).random_base2(6)
    for center, duration, depth, side, tilt in samples:
        at = 0.14 + 0.68 * center
        width = 0.18 + 0.25 * duration
        cost = norm(delta) + 0.28 * abs(age - at)
        k = int(np.argmin(np.where(working, cost, np.inf)))
        at = np.clip(age[k], 0.14, 0.85)
        pulse = (
            blend((width - abs(age - at)) / (0.86 * width)) * blend(age / 0.13) * blend((1 - age) / 0.14)
        )
        lateral = normalize(np.cross(n, base[k, 7:10] - tool[k, 7:10]))
        shift = (
            delta[k] * 0.92
            + normalize(delta[k]) * (0.025 * depth - 0.010)
            + lateral * (0.028 * (side - 0.5))
        )
        rot = Rotation.from_rotvec(lateral * (tilt - 0.5) * 0.95 * pulse[:, None])
        yield swept(tool[:, 7:10], pulse, shift, rot)

    if goal.contact_score >= 0.85:
        return
    receiver = goal.handling.receiver
    center, _ = receiver.mouth(trace[:, :, :3], trace[:, :, 3:7])
    initial = quat(tool[:, 3:7])
    phase = (tool[:, 10] > 0.05) & (age > 0.07) & (age < 0.91)
    for c, d, dist, height, tilt, spin, yaw in qmc.Sobol(7, seed=10855).random_base2(7):
        k = int(np.argmin(np.where(phase, abs(age - (0.18 + 0.64 * c)), np.inf)))
        radial = tool[k, 7:10] - center[k]
        outward = normalize(radial - n * (radial @ n))
        side = normalize(np.cross(n, outward))
        radius = receiver.radius * (0.74 + 0.35 * dist)
        target = center[k] + radius * outward + n * (0.012 - 0.045 * height)
        turn = (tilt - 0.5) * 2.1 * side + (spin - 0.5) * 1.78 * outward + (yaw - 0.5) * 1.1 * n
        orientation = Rotation.from_rotvec(turn)
        mesh = (orientation * initial[k]).apply(goal.tool)
        view = -normalize(outward + n * max(0.1, 2 * (dist - 0.54)))
        z = mesh @ view
        tip = mesh[z > z.max() - 0.003].mean(0)
        shift = bounded(target - tool[k, :3] - tip, 0.15)
        width = 0.13 + 0.27 * d
        pulse = blend((width - abs(age - age[k])) / (width * 0.78))
        pulse *= blend(age / 0.15) * blend((1 - age) / 0.17)
        rot = Rotation.from_rotvec(orientation.as_rotvec() * pulse[:, None])
        yield swept(tool[:, :3], pulse, shift, rot)


def pour_path(goal, q, r):
    s, t, n = goal.search, goal.t, goal.n
    i = goal.o
    trace = r[s.keys * 4]
    x = trace[:, i]
    receiver = goal.handling.receiver
    center, _ = receiver.mouth(trace[:, :, :3], trace[:, :, 3:7])
    origin = x[:, 7:10]
    rel = center - origin
    xy = rel - (rel @ n)[:, None] * n
    rot = quat(x[:, 3:7])
    axis = (rot * rot[0].inv()).apply(n)
    tilt = np.arccos(np.clip(axis @ n, -1.0, 1.0))
    a, b = goal.path["span"]
    phase = (t - a) / (b - a)
    valid = (x[:, 10] > 0.06) & (phase > 0.12) & (phase < 0.83) & (((x[:, 7:10] - x[0, 7:10]) @ n) > 0.015)
    if not valid.any():
        return
    for when, slide, turn, high, span in qmc.Sobol(5, seed=650).random_base2(6):
        cost = norm(xy) + 0.31 * abs(phase - 0.17 - 0.62 * when) - 0.045 * tilt
        k = np.argmin(np.where(valid, cost, np.inf))
        pulse = (
            blend((0.17 + 0.22 * span - abs(phase - phase[k])) / 0.17)
            * blend(phase / 0.15)
            * blend((1 - phase) / 0.15)
        )
        proposed = np.clip((rel[k] @ n) + 0.035 + 0.08 * high, -0.017, 0.13)
        offset = bounded((0.36 + 0.62 * slide) * xy[k] + n * proposed, 0.205)
        angle = np.cross(n, normalize(xy[k]))
        rotation = Rotation.from_rotvec(angle * pulse[:, None] * (turn - 0.24) * 1.1)
        candidate = q.copy()
        for h in goal.hands:
            arm = q[:, h]
            radius = arm[:, :3] - origin
            candidate[:, h, :3] += pulse[:, None] * offset + rotation.apply(radius) - radius
            candidate[:, h, 3:7] = wxyz(rotation * quat(arm[:, 3:7]))
            candidate[:, h] = s.fixed_height(h, candidate[:, h])
            candidate[pulse == 0, h] = arm[pulse == 0]
        yield candidate
