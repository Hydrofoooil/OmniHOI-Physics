import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import association, normalize, quat, samples, wxyz
from .motion import norm, ramp
from .pinch import candidates, solve
from .search import clip_norm, qmix, smoothstep, transform
from .support import smooth


def regions(search, h, o):
    fit = search.fitter
    path = search.paths[o]
    start = path["initial"]
    n = search.n
    g = path["begin"]
    search.pose_at(h, o, g, start)
    hints = [p for _, _, p in search.hint_poses(h, o, 14)]
    if not hints:
        hints = [search.ready[g, h].copy(), search.sim.knots[g, h].copy()]
    pads = np.stack([fit.pad_centers(q) for q in hints])
    observed = np.median(pads[:, :3], axis=(0, 1))
    cloud = quat(start[3:]).apply(search.object_hull(o)) + start[:3]
    center = np.mean(cloud, axis=0)
    height = (cloud - center) @ n
    horizon = cloud - center - height[:, None] * n
    axis = np.linalg.eigh(np.cov(horizon.T))[1][:, -1]
    if axis @ (observed - center) < 0:
        axis *= -1
    side = normalize(np.cross(n, axis))
    width = np.ptp(horizon @ side)
    length = np.ptp(horizon @ axis)
    thin = np.ptp(height) < 0.029
    if length > 2.3 * width:
        offsets = [0.29, -0.22, 0.08, 0.39]
        goals = [center + axis * length * a for a in offsets]
    else:
        delta = observed - center
        tangent = normalize(delta - (delta @ n) * n)
        if norm(tangent) < 0.1:
            tangent = axis
        cross = np.cross(n, tangent)
        high = center + n * np.quantile(height, 0.87)
        goals = []
        for x, y in ((0.74, 0.0), (0.36, -0.85), (0.36, 0.85), (-0.58, 0.22)):
            d = normalize(x * tangent + y * cross)
            goals.append(high + 0.88 * np.quantile(horizon @ d, 0.88) * d)
    for k, goal in enumerate(goals):
        search.pose_at(h, o, g, start)
        poses = [q.copy() for q in hints]
        for q in poses:
            q[:3] += clip_norm(goal - observed, 0.16)
        choices, _ = candidates(
            fit, h, o, poses, search.support[h], number=86, seed=10855 + (k + 1) * 701, edge=thin
        )
        selected = []
        for _, _, _, q, links, _, _ in solve(fit, h, o, choices, 72):
            probe = search.hold_probe(h, o, q)
            score = (
                2.4 * probe["credible"]
                + 1.9 * probe["free"]
                + 0.68 * probe["opposition"]
                - 0.013 * probe["drift_mm"]
                - 1.2 * probe["turn_rad"]
                - 0.45 * np.log1p(probe["load95"] / 120)
            )
            selected.append((score, q, links))
        group = []
        for _, q, links in sorted(selected, key=lambda item: -item[0]):
            if all(association(q, x) > 0.008 for x, _ in group):
                group.append((q, links))
        yield group


def preshape(search, h, o, pose, links, mode):
    path = search.paths[o]
    g = path["begin"]
    n = search.n
    t = search.t
    search.pose_at(h, o, g, path["initial"])
    gap, advance, lower, side = (
        (0.007, 0, 0.0, 0.0),
        (0.016, 1, 0.002, 0.002),
        (0.01, 1, 0.0, -0.002),
        (0.021, 0, 0.004, 0.005),
    )[mode]
    k = g - int(g > 1 and advance)
    opened = search.fitter.spread(pose, o, links, gap * 1000.0)
    v = pose[:3] - path["initial"][:3]
    tangent = normalize(v - n * (n @ v))
    opened[:3] += n * lower + side * tangent
    before = t[k] - t
    after = t - t[path["end"]] if path["release"] else -np.ones_like(t)
    distance = np.maximum(before, after)
    width = np.clip(t[k] - t[k - 1], 0.057, 0.16) if k else 0.1
    closed = np.broadcast_to(pose, (len(t), len(pose)))
    q = qmix(closed, np.broadcast_to(opened, closed.shape), ramp(distance, 0.0, width))
    q[:, :3] += smoothstep(ramp(distance, width, 0.41))[:, None] * (n * 0.079 + tangent * 0.016)
    if k > 1:
        q[k - 1] = opened
        q[k - 2] = opened
        q[k - 2, :3] += 0.047 * n + 0.007 * tangent
    q = qmix(q, search.wait[:, h], smoothstep(ramp(distance, 0.36, 0.78)))
    return search.fixed_height(h, q)


def trial(search, h, o, q):
    path = search.paths[o]
    sim = search.sim
    t = search.t
    a, b = path["span"]
    height = smoothstep(ramp(t - a, 0.0, 0.42)) * smoothstep(ramp(b - t, 0.0, 0.46))
    test = search.wait.copy()
    test[:, h] = q
    test[:, h, :3] += (0.078 * height)[:, None] * search.n
    tr = sim.hand_trajectory(test)
    stop = round(min(a + 0.95, b) / sim.dt) + 1
    r, u, _ = sim.run(tr, sim.commands(tr)[:stop])
    x = r[:, o]
    active = np.arange(len(r)) * sim.dt > a + min(0.36, 0.35 * (b - a))
    if not active.any():
        return -1.0
    force = x[:, 10]
    load = search.obs["object_mass"][o] * 9.81
    grip = (force > 0.08 * load) & ((x[:, 13] > 0.1 * load) | (x[:, 12] > 0.25 * load))
    drift = x[:, 7:10] - x[0, 7:10]
    up = drift @ search.n
    straight = norm(drift - up[:, None] * search.n)
    angle = (quat(x[:, 3:7]) * quat(x[0, 3:7]).inv()).magnitude()
    follow = np.exp(-np.hypot(straight, 0.044 * angle) / 0.038)
    carried = grip * ramp(up, 0.015, 0.065)
    value = carried * (4.0 + 3.5 * follow + 1.6 * (x[:, 11] < 0.01)) + 0.45 * grip
    pressure = ramp(u[:, h, 8], 500.0, 1500.0)
    return float(value[active].mean() - 7.0 * pressure.mean())


def along_handle(search, h, o):
    t, n = search.t, search.n
    fit = search.fitter
    path = search.paths[o]
    g = path["begin"]
    start = path["initial"]
    cloud, _ = samples(search.scene, str(search.obs["object_names"][o]), 6000)
    v = quat(start[3:]).apply(cloud) + start[:3]
    axis = np.linalg.eigh(np.cov((v - (v @ n)[:, None] * n).T))[1][:, -1]
    side = np.cross(n, axis)
    levels = v @ axis
    hints = [p for _, _, p in search.hint_poses(h, o, 14)]
    if not hints:
        hints = [search.ready[g, h].copy()]
    search.pose_at(h, o, g, start)
    pads = np.stack([fit.pad_centers(q) for q in hints])
    observed = np.median(pads[:, :3], axis=(0, 1))
    regions = []
    for x in np.linspace(0.13, 0.87, 9):
        patch = v[np.abs(levels - levels.min() - np.ptp(levels) * x) < 0.012]
        if len(patch) < 15:
            continue
        center = np.mean(patch, axis=0)
        width = np.ptp(patch @ side)
        height = np.ptp(patch @ n)
        regions.append((width - 0.9 * height + 0.2 * norm(center - observed), x, center))
    chosen = []
    before = t[g] - t
    after = t - t[path["end"]]
    weight = smoothstep(ramp(np.maximum(before, after), 0.1, 0.46))
    for _, x, center in sorted(regions):
        if any(abs(x - y) < 0.23 for y in chosen):
            continue
        chosen.append(x)
        poses = np.stack(hints)
        poses[:, :3] += center - observed
        search.pose_at(h, o, g, start)
        choices, _ = candidates(
            fit, h, o, list(poses), search.support[h], number=64, seed=7498 + len(chosen), edge=True
        )
        best = []
        for _, _, _, q, links, _, _ in solve(fit, h, o, choices, 48):
            if any(association(q, old) < 0.008 for old in best):
                continue
            best.append(q)
            for mode in (0, 2, 1):
                arm = preshape(search, h, o, q, links, mode)
                for depth in (0.0026, 0.0013):
                    adjusted = arm.copy()
                    adjusted[:, :3] -= n * depth * (1.0 - weight[:, None])
                    yield adjusted, links
            if len(best) >= 13:
                break
        if len(chosen) >= 3:
            break


def pickups(search, h, o, narrow):
    if narrow:
        for arm, links in along_handle(search, h, o):
            yield ((arm, links),)
    else:
        for group in regions(search, h, o):
            for pose, links in group[:8]:
                yield ((preshape(search, h, o, pose, links, mode), links) for mode in range(4))


def pickup(search, h, o, narrow=False):
    path = search.paths[o]
    g, j = path["begin"], path["end"]
    if path["held"] or j - g < 4:
        return
    proposals = []
    for group in pickups(search, h, o, narrow):
        for q, links in group:
            try:
                value = trial(search, h, o, q)
            except (mj.FatalError, FloatingPointError):
                continue
            except RuntimeError as error:
                if not any(word in str(error) for word in ("clock diverged", "MuJoCo warning")):
                    raise
                continue
            if value > 1.3:
                proposals.append((value, q, links))
            if value > 8.3:
                break
        if sum(value > 7.6 for value, _, _ in proposals) >= 4:
            break
    chosen = []
    t = search.t
    a, b = path["span"]
    start = path["initial"]
    n = search.n
    w = smoothstep(ramp(t - a, 0.21, 0.95))
    rise = smoothstep(ramp(t - a, 0.0, 0.45))
    if path["release"]:
        w *= smoothstep(ramp(b - t, 0.19, 0.93))
        rise *= smoothstep(ramp(b - t, 0.0, 0.45))
    y = smooth(path["paths"][1], t, 0.25)
    shift = y[:, :3] - start[:3]
    dy = shift @ n
    height = np.maximum(0.078 * rise, (dy + 0.018) * w)
    pos = start[:3] + (shift - dy[:, None] * n) * w[:, None] + height[:, None] * n
    rotation = quat(y[:, 3:]) * quat(start[3:]).inv()
    for value, q, links in sorted(proposals, key=lambda item: -item[0]):
        if any(association(q[g], old) < 0.004 for old in chosen):
            continue
        chosen.append(q[g])
        for fraction in (0.78, 0.12):
            orient = Rotation.from_rotvec(rotation.as_rotvec() * (fraction * w[:, None])) * quat(start[3:])
            active = transform(q[g], start, np.column_stack((pos, wxyz(orient))))
            candidate = q.copy()
            candidate[g : j + 1] = active[g : j + 1]
            yield (
                search.fixed_height(h, candidate, -0.00185 if narrow else 0.00075),
                dict(anchors=links, score=value * 0.77, free=min(1.0, value / 8.0)),
            )
        if len(chosen) >= 6:
            break
