import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import normalize, quat, wxyz
from .interaction import blend, bounded
from .motion import norm
from .search import qmix, transform


def clear_path(search, controls, anchors, hands):
    for h in range(search.scene.hand_count):
        inactive = h not in anchors
        pressure = hands[:, h, 8]
        loaded = np.flatnonzero(pressure > 350.0)
        if not inactive or not len(loaded):
            continue
        times = loaded[::4] * search.scene.dt
        d = abs(search.t[:, None] - times).min(1)
        window = blend((0.56 - d) / 0.39)
        for clearance in (0.063, 0.135):
            q = controls.copy()
            q[:, h, :3] += search.n * (window * clearance)[:, None]
            yield q


def settle(goal, q, marks, r):
    s = goal.search
    t, n = s.t, s.n
    for h, o in s.owners:
        if h not in marks or not goal.handling.home.get(o):
            continue
        path = s.paths[o]
        g, j = path["begin"], path["end"]
        start = path["initial"]
        x = r[:, o]
        v = x[:, 7:10] @ n
        touch = x[:, 10] > max(0.04, 0.08 * goal.handling.weight[o])
        tail = round(0.24 / s.scene.dt)
        off = norm((x[-tail:, 7:10] - x[0, 7:10]).mean(0))
        moved = np.flatnonzero(touch & (v - v[0] > 0.021))
        if len(moved) < 40:
            continue
        near = np.arange(len(x)) * s.scene.dt > t[j] - 0.48
        detached = near & ~touch
        drop = np.max(np.maximum.accumulate(np.where(detached, v, -np.inf)) - v, initial=0)
        if off < 0.052 and touch[-tail:].mean() < 0.1 and drop < 0.021:
            continue
        if j >= len(t) - 1 or t[-1] - t[j] < 0.29:
            j = max(g + 2, int(np.searchsorted(t, t[-1] - 0.35)) - 1)
        if j >= len(t) - 1 or j - g < 4:
            continue
        last = moved[-1] * s.scene.dt
        contacts = marks[h]["anchors"]
        for approach in (0.63, 0.96, 1.25):
            begin = min(last - 0.18, t[j] - approach)
            k = max(g + 1, int(np.searchsorted(t, begin)) - 1)
            if k >= j - 2:
                continue
            a = x[s.keys[k] * 4]
            if a[10] < 0.03:
                continue
            dest = transform(q[k, h], a[:7], start)
            s.pose_at(h, o, g, start)
            opened = s.fitter.spread(dest, o, contacts, 13.0)
            age = t - t[k]
            clock = age / max(0.01, t[j] - t[k])
            travel = blend(clock / 0.81)
            lower = blend((clock - 0.42) / 0.58)
            lift = max(0.0, 0.06 - (a[:3] - start[:3]) @ n)
            horizontal = a[:3] - start[:3]
            horizontal -= n * (horizontal @ n)
            level = ((a[:3] - start[:3]) @ n + lift * blend(clock / 0.3)) * (1.0 - lower)
            orient = quat(a[3:7]) * quat(start[3:7]).inv()
            rot = Rotation.from_rotvec((1.0 - travel[:, None]) * orient.as_rotvec()) * quat(start[3:7])
            pos = start[:3] + horizontal * (1 - travel[:, None]) + n * level[:, None]
            motion = transform(dest, start, np.column_stack((pos, wxyz(rot))))
            after = t - t[j]
            for height in (0.001, -0.006, 0.008):
                arm = qmix(motion, np.broadcast_to(opened, motion.shape), blend(after / 0.11))
                arm[:, :3] += n * (height * lower + 0.095 * blend((after - 0.11) / 0.26))[:, None]
                arm = qmix(arm, s.wait[:, h], blend((after - 0.31) / 0.45))
                arm[: k + 1] = q[: k + 1, h]
                candidate = q.copy()
                candidate[:, h] = s.fixed_height(h, arm)
                yield candidate


def surface_motion(goal, q, r):
    if goal.mode != "stroke":
        return
    s = goal.search
    t, n = s.t, s.n
    x = r[s.keys * 4, goal.o]
    begin, end = goal.path["span"]
    duration = end - begin
    phase = (t - begin) / max(duration, 0.1)
    working = (phase > 0.21) & (phase < 0.79) & (x[:, 10] > 0.06)
    if working.sum() < 2:
        return
    planar, gap = goal.features(r)
    cost = norm(planar) + 0.24 * abs(gap) + 0.08 * abs(phase - 0.5)
    k = int(np.argmin(np.where(working, cost, np.inf)))
    width = min(0.97, 0.23 * duration)
    center = np.clip(t[k], begin + width + 0.31, end - width - 0.35)
    w = blend((width - abs(t - center)) / (width * 0.57))
    if w.sum() < 0.5:
        return
    side = normalize(np.cross(n, planar[k]))
    tangential = 0.028 * np.sin(np.pi * (t - center) / width)
    envelope = np.exp(-0.5 * ((t[:, None] - t) / 0.14) ** 2)
    envelope *= np.gradient(t) * working
    envelope /= np.maximum(envelope.sum(1, keepdims=True), 1.0e-10)
    offset = bounded(envelope @ planar, 0.21)
    height = np.clip(envelope @ gap, -0.03, 0.18)
    for scale in (0.78, 0.42, 1.0):
        for depth in (-0.006, 0.002, 0.01, 0.019, 0.034, 0.054):
            delta = offset * scale + side * tangential[:, None] - n * (height + depth)[:, None]
            candidate = q.copy()
            for h in goal.hands:
                candidate[:, h, :3] += delta * w[:, None]
                candidate[:, h] = s.fixed_height(h, candidate[:, h])
            yield candidate
