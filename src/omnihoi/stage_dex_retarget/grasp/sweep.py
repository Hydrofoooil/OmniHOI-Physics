import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from omnihoi.stage_pd_replay.execution import _descent

from .geometry import normalize, quat, wxyz
from .motion import norm, ramp
from .release import release, stress
from .search import smoothstep


def descent(x, normal, weight):
    height = (x[:, 7:10] - x[0, 7:10]) @ normal
    contact = (x[:, 10] > 0.08 * weight).astype(float)
    return _descent(height, x[:, 14:17] @ normal, uniform_filter1d(contact, 12), 240)


def sweep_score(goal, r, u, pairs):
    handling = goal.handling
    o = goal.o
    x = r[:, o]
    samples = r[::4]
    pos, rot = samples[:, :, :3], samples[:, :, 3:7]
    _, coverage, landing, entry = handling.consistency(
        pos, rot, samples[:, :, 7:10], samples[:, :, 10], 60.0
    )
    held = x[:, 10] > 0.08 * handling.weight[o]
    inside = (handling.receiver.engagement(pos, rot) * held[::4]).sum() / 60.0
    times = np.arange(len(r)) / 240
    start, end = handling.window
    touch = held & (pairs[:, 0] > 0.03) & (times > start) & (times < end)
    travel = np.minimum(0.5, pairs[touch, 1] / pairs[touch, 0]).sum() / 240
    stroke = handling.stroke(r[:, :, 10], pairs, 240)
    _, fall = release(goal, r)
    drop = descent(x, goal.n, handling.weight[o])
    distance = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
    pressure = ramp(u[:, goal.hands[0], 8], 520.0, 1600.0)
    return float(
        8 * coverage
        + 7.5 * landing
        + 4 * min(1.0, inside / 0.45)
        + 6 * stroke
        + 2 * min(1.0, travel / 0.02)
        + min(1.0, touch.sum() / (240 * 0.28))
        + 2 * (entry or 0.0)
        - 5 * ramp(fall, 0.01, 0.04)
        - 7 * ramp(drop, 0.01, 0.05)
        - 11 * ramp(stress(r, u), 0.027, 0.14)
        - (4.5 * held[-54:].mean() + 4 * ramp(distance, 0.09, 0.17)) * handling.home[o]
        - 3 * pressure.mean() * goal.t[-1]
    )


def sweep(goal, q, r, reach=0.12):
    s, t, n = goal.search, goal.t, goal.n
    h = goal.hands[0]
    a, b = goal.handling.window
    if b - a < 0.36 or len(goal.hands) != 1:
        return
    receiver = goal.handling.receiver
    radius = receiver.radius
    trace = r[s.keys * 4]
    x = trace[:, goal.o]
    center, _ = receiver.mouth(trace[:, :, :3], trace[:, :, 3:7])
    points = goal.tool @ quat(x[:, 3:7]).as_matrix().transpose(0, 2, 1) + x[:, None, :3]
    height = (points - center[:, None]) @ n
    low = height < height.min(1, keepdims=True) + 0.004
    rel = (points * low[:, :, None]).sum(1) / low.sum(1)[:, None] - center
    xy = rel - (rel @ n)[:, None] * n
    arm = q[:, h]
    handle = arm[:, :3] - x[:, 7:10]
    side = normalize(np.cross(n, handle))
    cost = 0.16 * norm(xy) + 0.18 * abs(rel @ n)
    working = (t >= a) & (t <= b)
    if not working.any():
        return

    def generate(p):
        at = (a + b) / 2 + p[0] * (b - a) * 0.42
        k = int(np.argmin(np.where(working, cost + 0.055 * abs(t - at), np.inf)))
        width = (0.34 + 0.30 * (1 + p[1])) * (0.68 + 0.38 * (b - a))
        pulse = smoothstep(ramp(width - abs(t - t[k]), 0, width * 0.82))
        pulse *= smoothstep(ramp(t - goal.start, 0.12, 0.5)) * smoothstep(ramp(goal.end - t, 0.08, 0.5))
        turn = side[k] * (0.67 * p[4] - 0.22) + n * p[5] * 0.48 + np.cross(n, side[k]) * p[6] * 0.28
        rot = Rotation.from_rotvec(turn * pulse[:, None])
        rotated = rot[k].apply(points[k] - x[k, 7:10])
        level = rotated @ n
        tip = rotated[level < level.min() + 0.005].mean(0)
        depth = receiver.depth * (0.38 + 0.4 * p[3])
        target = normalize(xy[k]) * (radius * (0.64 + 0.33 * p[2])) + n * (0.005 - depth)
        shift = target + center[k] - tip - x[k, 7:10]
        shift *= min(1.0, reach / max(1e-6, norm(shift)))
        candidate = q.copy()
        moved = candidate[:, h]
        extra = 0.014 * (t - t[k]) / max(0.25, width)
        offset = shift + extra[:, None] * (p[7] * n + p[8] * side[k])
        moved[:, :3] += rot.apply(handle) - handle + pulse[:, None] * offset
        moved[:, 3:7] = wxyz(rot * quat(arm[:, 3:7]))
        moved[pulse == 0] = arm[pulse == 0]
        candidate[:, h] = s.fixed_height(h, moved)
        return candidate

    grid = 2 * qmc.Sobol(9, seed=1395).random_base2(8) - 1.0
    elite = []
    for i, radius_scale in enumerate((1.0, 1.0, 0.76, 0.56, 0.42, 0.26, 0.15, 0.06)):
        directions = grid[32 * i : 32 * (i + 1)]
        size = len(directions) if i < 2 or len(elite) >= 6 else 1
        for first in range(0, len(directions), size):
            proposals = []
            for k in range(first, first + size):
                base = elite[k % min(6, len(elite))][1] if i > 1 and elite else 0.0
                proposals.append(np.clip(base + directions[k] * radius_scale, -1.25, 1.25))
            values = yield [generate(p) for p in proposals]
            elite.extend((v, p) for v, p in zip(values, proposals) if np.isfinite(v))
        elite.sort(key=lambda item: -item[0])
        del elite[6:]
        if elite and elite[0][0] > 22.0:
            return


def retrieve(goal, q, trace, wrists, pairs, reverse):
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import Slerp

    from .handling import sustained
    from .lift import improve, support
    from .transport import horizontal

    s, h, o, n = goal.search, goal.hands[0], goal.o, goal.n
    t, handling = goal.t, goal.handling
    receiver = handling.receiver
    a, b = handling.window
    start, end = goal.path["span"]
    time = np.arange(len(trace)) / 240
    active = (time > a) & (time < b)
    returning = (time > b - 0.3) & (time < end - 0.22)
    _, held, _, _ = support(goal, trace, o, goal.tool)
    hit = active & held & (pairs[:, 0] > 0.04)
    entry = receiver.engagement(trace[::4, :, :3], trace[::4, :, 3:7])
    inside = active[::4] & held[::4] & (entry > 0.21)
    if not returning.any() or not (hit.any() or inside.any()):
        return
    contact = min(time[hit].min(initial=b), time[::4][inside].min(initial=b) + 0.12)
    center = np.clip(contact, start + 0.38, end - 0.62)
    if not reverse and (not receiver.crossing or inside.sum() >= 12):
        return
    if center + 0.81 > t[-1] - 0.38:
        return
    axis = normalize(horizontal(trace[0, goal.j, 7:10] - trace[0, o, 7:10], n))
    side = np.cross(n, axis)
    tau = (t - center) / min(1.3, 0.64 * (end - center))
    phase = np.clip(tau, -1.0, 1.0)
    angle = quat(q[:, h, 3:7])
    if reverse:
        position = PchipInterpolator(t, q[:, h], axis=0)
        orientation = Slerp(t, angle)

    def make(d):
        on = center - 0.76 + 0.31 * d[0]
        off = end - 0.09 + 0.114 * d[1]
        mask = smoothstep(ramp(t - on, 0.0, 0.47 + 0.22 * d[2]))
        mask *= smoothstep(ramp(off - t, 0.0, 0.48 + 0.23 * d[3]))
        lift = smoothstep(ramp(tau, 0.32 + 0.24 * d[6], 0.92 + 0.21 * d[7]))
        height = -0.009 + 0.029 * d[4] if reverse else 0.007 + 0.048 * d[4]
        height = height + 0.014 * d[5] * phase + (0.031 + 0.034 * d[8]) * lift
        lateral = 0.045 * (d[9] + phase * 0.57 * d[10])
        forward = 0.035 * (d[11] + phase * 0.56 * d[12])
        shift = height[:, None] * n + lateral[:, None] * side + forward[:, None] * axis
        delta = 0.123 * d[13] * axis + 0.16 * d[14] * side + 0.142 * d[15] * n
        rotation = Rotation.from_rotvec(mask[:, None] * delta)
        out = q.copy()
        if not reverse:
            out[:, h, :3] += mask[:, None] * shift
            out[:, h, 3:7] = wxyz(rotation * angle)
            out[mask == 0, h] = q[mask == 0, h]
            return out, None
        stop = np.clip(end + 0.145 * d[16], center + 0.81, t[-1] - 0.38)
        turn = center - 0.19 + 0.12 * d[17]
        until = turn + 0.54 + 0.415 * d[18]
        progress = np.clip((t - until) / max(0.34, stop - until), 0.0, 1.0)
        query = np.minimum(t, turn) - progress * (turn - start) - np.maximum(t - stop, 0.0)
        query = np.clip(query, t[0], t[-1])
        after = t > center - 0.56
        out[after, h] = position(query[after])
        out[:, h, :3] += mask[:, None] * shift
        out[:, h, 3:7] = wxyz(rotation * orientation(query))
        out[t < on, h] = q[t < on, h]
        return out, None

    def score(r, u, p):
        x = r[:, o]
        load, firm, _, _ = support(goal, r, o, goal.tool)
        touch = active & firm & (p[:, 0] > 0.03)
        length = np.minimum(0.5, p[touch, 1] / p[touch, 0]).sum() / 240
        landing = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
        speed = norm(x[-54:, 14:17]).mean()
        drop = descent(x, n, handling.weight[o])
        inside = receiver.engagement(r[::4, :, :3], r[::4, :, 3:7])
        interior = (inside * firm[::4] * active[::4]).sum() / 60
        value = sweep_score(goal, r, u, p) + 5 * min(1.0, sustained(firm, 240) / (0.78 * (end - start)))
        value += 4 * min(1.0, touch.sum() / 55, length / 0.016) + 4 * min(1.0, interior / 0.64)
        value += 6 * firm[returning].mean()
        value -= 5 * load[-54:].mean() + 6 * ramp(landing, 0.035, 0.108) + 3 * ramp(speed, 0.02, 0.12)
        value -= (
            6 * ramp(drop, 0.007, 0.032)
            + 6 * ramp(stress(r, u), 0.03, 0.122)
            + 3 * ramp(x[:, 10], 300, 900).mean()
        )
        return value

    reference = score(trace, wrists, pairs)
    size, seed = (19, 2731) if reverse else (16, 1324)
    grid = qmc.Sobol(size, seed=seed).random_base2(8) * 2 - 1
    widths = (1.0, 1.0, 0.74, 0.51, 0.37, 0.25, 0.16, 0.11, 0.063, 0.043, 0.03)
    target = 42 if reverse else 47.8
    best = improve(s.scene, grid, widths, 20, make, score, target, count=11, parents=7, bound=1.23)
    if best and best[0] > max(reference + 0.5, 31.0):
        return best[1], float(best[0] - reference)


def return_stroke(goal, q, trace, wrists, pairs):
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import Slerp

    from .handling import sustained
    from .lift import improve, support
    from .transport import horizontal

    s, h, o, n = goal.search, goal.hands[0], goal.o, goal.n
    start, end = goal.start, goal.end
    path = goal.path
    handling = goal.handling
    span = end - start
    if span < 1.2 or path["held"] or not path["release"] or not handling.home[o]:
        return
    a, b = handling.window
    time = np.arange(len(trace)) / 240.0
    active = (time > a) & (time < b)
    tool = trace[:, o]
    contact, held, _, _ = support(goal, trace, o, goal.tool)
    if sustained(held, 240) < 0.21:
        return
    receiver = handling.receiver
    if receiver is not None and goal.j not in handling.moving:
        reverse = norm(tool[-54:, 7:10].mean(0) - tool[0, 7:10]) > 0.09
        if (reverse and receiver.insertion) or (not reverse and receiver.crossing):
            proposal = retrieve(goal, q, trace, wrists, pairs, reverse)
            if proposal is not None:
                yield proposal
                return
    if stress(trace, wrists) <= 0.11 and norm(tool[-54:, 7:10].mean(0) - tool[0, 7:10]) < 0.09:
        return
    press = (pairs[:, 0] > 0.04) & contact & (time >= a - 0.3)
    loaded = (tool[:, 10] > 750) & (time >= start)
    peak = min(time[press].min(initial=0.5 * (a + b)), time[loaded].min(initial=goal.t[-1]))
    peak = np.clip(peak, start + 0.21, end - 0.35)
    axis = normalize(horizontal(trace[0, goal.j, 7:10] - tool[0, 7:10], n))
    side = np.cross(n, axis)
    t = goal.t
    pose = PchipInterpolator(t, q[:, h], axis=0)
    rotation = Slerp(t, quat(q[:, h, 3:7]))
    limits = s.fitter.ranges[h].T
    curl = np.r_[1.0, 1.0, 2.0, 0.0, np.tile([0.5, 1.5], 4)]

    def make(p):
        center = start + span * (0.5 + 0.1 * p[0])
        width = (0.12 + 0.09 * p[1]) * span
        turn = np.clip(peak + 0.164 * p[2], start + 0.158, end - 0.15)
        elapsed = np.where(t <= center, t - start, end - t)
        duration = np.where(t <= center, center - width - start, end - center - width)
        phase = np.clip(elapsed / np.maximum(duration, 0.2), 0.0, 1.0)
        rest = np.minimum(elapsed, turn - start)
        blend = smoothstep(ramp(elapsed, 0.013, 0.356))
        clock = rest + blend * ((turn - start) * phase - rest)
        query = np.clip(start + np.where(elapsed < 0.22, elapsed, clock), t[0], t[-1])
        pulse = smoothstep(ramp(elapsed, 0.174, np.maximum(0.379, duration)))
        stroke = np.clip((t - center) / max(width, 0.08), -1.0, 1.0)
        lateral = p[3] * side * 0.043 + p[4] * axis * 0.028 + n * 0.013 * p[5]
        offset = n * (0.011 + 0.036 * p[6]) + axis * (0.038 * p[7] - 0.013) + side * 0.036 * p[8]
        angle = side * (0.24 * p[9]) + axis * (0.24 * p[10]) + n * (0.28 * p[11])
        rot = Rotation.from_rotvec(pulse[:, None] * angle)
        out = q.copy()
        out[:, h] = pose(query)
        out[:, h, :3] += pulse[:, None] * (offset + stroke[:, None] * lateral)
        out[:, h, 3:7] = wxyz(rot * rotation(query))
        delta = (0.018 + 0.032 * p[12]) * curl
        out[:, h, 7:] = np.clip(out[:, h, 7:] + pulse[:, None] * delta, *limits)
        out[t <= start + 0.129, h] = q[t <= start + 0.129, h]
        return out, None

    def score(r, u, p):
        x = r[:, o]
        contact, firm, _, _ = support(goal, r, o, goal.tool)
        touch = firm & active & (p[:, 0] > 0.03)
        length = np.minimum(0.5, p[touch, 1] / p[touch, 0]).sum() / 240
        drop = descent(x, n, handling.weight[o])
        value = sweep_score(goal, r, u, p)
        value += 5 * min(1.0, sustained(firm, 240) / (0.78 * span)) + 5 * min(
            1.0, touch.sum() / 36, length / 0.012
        )
        value -= 5 * contact[-54:].mean() + 5 * ramp(norm(x[-54:, 7:10].mean(0) - x[0, 7:10]), 0.058, 0.121)
        value -= 8 * ramp(stress(r, u), 0.03, 0.142) + 4 * ramp(drop, 0.008, 0.043)
        return value - 2 * ramp(x[:, 10], 470, 1430).mean() * t[-1]

    reference = score(trace, wrists, pairs)
    grid = qmc.Sobol(13, seed=4189).random_base2(9) * 2 - 1
    widths = (1.0, 1.0, 0.78, 0.64, 0.51, 0.32, 0.22, 0.15, 0.09, 0.054, 0.034, 0.02)
    result = improve(s.scene, grid, widths, 22, make, score, 36.9, count=15, bound=1.29, parents=7)
    if result is not None and result[0] > max(reference + 0.25, 23.0):
        yield result[1], float(result[0] - reference)
