import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import normalize, quat, wxyz
from .interaction import blend, bounded
from .motion import ramp, runs
from .search import qmix, transform


def release(goal, r):
    x = r[:, goal.o]
    high = (x[:, 7:10] - x[0, 7:10]) @ goal.n
    contact = x[:, 10] > max(0.04, 0.08 * goal.handling.weight[goal.o])
    lift = uniform_filter1d((contact & (high > 0.02)).astype(float), 31) > 0.65
    air = (x[:, 11] < 0.01) & ~contact & np.maximum.accumulate(lift)
    fall = 0.0
    for a, b in runs(air):
        if b - a >= 5:
            z = high[max(a - 2, 0) : b + 2]
            fall = max(fall, float(np.max(np.maximum.accumulate(z) - z)))
    finish = np.flatnonzero(lift)[-1] / 240 if lift.any() else 0.0
    if goal.path and finish > goal.path["span"][1] + 0.25:
        intervals = [(b - a, b) for a, b in runs(lift)]
        finish = (max(intervals)[1] - 1) / 240
    return float(finish), fall


def stress(r, u):
    force = np.maximum(u[:, :, 8].max(1), r[:, :, 10].max(1))
    heavy = uniform_filter1d((force > 1500).astype(float), 25) > 0.5
    return max((b - a for a, b in runs(heavy)), default=0) / 240


def stability(consistency, stroke, fall, overload):
    return consistency + 12 * stroke - 18 * ramp(fall, 0.018, 0.046) - 22 * ramp(overload, 0.04, 0.18)


def relieve(goal, q, u):
    s = goal.search
    t = s.t

    for h in range(q.shape[1]):
        loaded = np.flatnonzero(u[:, h, 8] > 700)
        if len(loaded) < 12:
            continue
        ts = loaded[::4] / 240.0
        offset = np.abs(t[:, None] - ts).min(1)

        for x, y, z, extend, depth in qmc.Sobol(5, seed=1132).random_base2(6):
            pulse = blend(1 - offset / (0.23 + 0.54 * extend))
            direction = normalize(np.array([x, y, z]) - 0.5)
            w = (0.004 + 0.046 * depth) * pulse
            candidate = q.copy()
            candidate[:, h, :3] += w[:, None] * direction
            candidate[:, h] = s.fixed_height(h, candidate[:, h])
            yield candidate


def lower(goal, q, r, finish):
    s = goal.search
    t, n = s.t, s.n
    x = r[:, goal.o]
    frame = x[s.keys * 4]
    floor = min(finish, goal.path["span"][1])

    tail = x[-48:, 7:10].mean(0) - x[0, 7:10]
    xy = tail - (tail @ n) * n
    home = goal.handling.home[goal.o]
    for slide, up, reach, turn, side, lead, late in qmc.Sobol(7, seed=6304).random_base2(6):
        at = floor + 0.32 * (late - 0.5)
        before = 0.36 + 0.76 * lead
        k = np.clip(np.searchsorted(t, at - 0.04), 0, len(t) - 1)

        e = bounded(xy * (0.54 + slide), 0.125) if home else 0.0
        delta = -e - n * (0.002 + 0.086 * up)
        if home:
            cross = normalize(np.cross(n, xy))
            delta += (side - 0.5) * 0.06 * cross
        orient = (quat(frame[k, 3:7]) * quat(frame[0, 3:7]).inv()).as_rotvec()
        w = blend((t - at + before) / before) * blend((at + 0.46 - t) / 0.38)
        w2 = blend((t - at + before * (0.2 + 0.8 * reach)) / (before * (0.2 + 0.8 * reach))) * blend(
            (at + 0.29 - t) / 0.3
        )
        rot = Rotation.from_rotvec(-orient * w[:, None] * (turn - 0.35) * 0.68)
        candidate = q.copy()
        for h in goal.hands:
            arm = q[:, h]
            rad = arm[:, :3] - frame[:, 7:10]
            candidate[:, h, :3] += (
                w[:, None] * (delta - (delta @ n) * n)
                + w2[:, None] * (delta @ n) * n
                + rot.apply(rad)
                - rad
            )
            candidate[:, h, 3:7] = wxyz(rot * quat(arm[:, 3:7]))
            candidate[:, h] = s.fixed_height(h, candidate[:, h])
            candidate[w == 0, h] = q[w == 0, h]
        yield candidate


def return_path(goal, q, r, tail):
    s = goal.search
    t, n = s.t, s.n
    path = goal.path
    g, j = path["begin"], path["end"]
    x = r[:, goal.o]
    j = min(j, len(t) - 3)

    start = path["initial"]
    frame = x[s.keys * 4]
    for lead, duration, tilt, release, slide, sweep in qmc.Sobol(6, seed=9479).random_base2(6):
        k = min(j - 3, np.searchsorted(t, tail - 0.08 - 1.68 * lead) - 1)
        if k < g + 2 or frame[k, 10] < 0.05:
            continue
        end = min(j, np.searchsorted(t, t[k] + 0.65 + duration * 1.15))
        if end - k < 3:
            continue
        p = frame[k, :7]
        clock = (t - t[k]) / (t[end] - t[k])
        move = blend(clock / 0.84)
        drop = blend((clock - 0.36) / 0.64)
        rise = blend(clock / 0.25)
        dz = (p[:3] - start[:3]) @ n
        xy = p[:3] - start[:3] - dz * n
        cross = normalize(np.cross(xy, n))
        center = start[:3] + xy * (1 - (0.75 + 0.35 * slide) * move[:, None])
        center += (
            n * ((dz + rise * max(0.0, 0.11 - dz)) * (1 - drop) + (0.018 * release - 0.009) * drop)[:, None]
        )
        center += cross * 0.075 * (sweep - 0.5) * np.sin(np.pi * move[:, None])
        rot = (quat(start[3:]) * quat(p[3:]).inv()).as_rotvec()
        orient = Rotation.from_rotvec(rot * move[:, None] * (0.55 + 0.5 * tilt)) * quat(p[3:])
        cand = q.copy()
        for h in goal.hands:
            arm = transform(q[k, h], p, np.column_stack((center, wxyz(orient))))
            after = t - t[end]
            opening = q[max(g - 1, 0), h, 7:]
            arm[:, 7:] += blend(after / 0.15)[:, None] * (opening - q[k, h, 7:])
            arm[:, :3] += n * 0.115 * blend((after - 0.08) / 0.35)[:, None]
            arm = qmix(arm, s.wait[:, h], blend((after - 0.36) / 0.52))
            cand[:, h] = s.fixed_height(h, arm)
            cand[: k + 1, h] = q[: k + 1, h]
        yield cand


def withdraw(goal, q, trace, wrists, pairs):
    from .handling import sustained
    from .lift import improve, support
    from .motion import norm
    from .search import smoothstep
    from .sweep import descent, sweep_score
    from .transport import horizontal

    path, s = goal.path, goal.search
    f, o, h = goal.handling, goal.o, goal.hands[0]
    n, t = goal.n, goal.t
    if not path["held"] or not path["release"] or f.receiver is None or f.receiver.insertion:
        return
    weight = f.weight[o]
    if descent(trace[:, o], n, weight) < 0.012 and (trace[-54:, o, 10] > 0.08 * weight).mean() < 0.1:
        return
    a, b = f.window
    time = np.arange(len(trace)) / 240
    active = (time > a) & (time < b)
    pos = trace[s.keys * 4, o]
    close = (pos[:, 10] > max(0.16, 0.3 * weight)) & (t > goal.start + 0.41) & (t < goal.end - 0.16)
    valid = np.flatnonzero(close & (t < t[-1] - 0.62))
    if not valid.size or not active.any():
        return
    arm = q[:, h]
    target = path["observed"][-1]
    basis = quat(target[3:])
    axis = basis.apply(np.linalg.eigh(np.cov(goal.tool.T))[1][:, -1])
    bottom = (basis.apply(goal.tool) @ n).min()
    dst = target[:3] + n * (f.floor - target[:3] @ n - bottom)
    direction = normalize(horizontal(dst - trace[s.keys[-1] * 4, goal.j, 7:10], n))
    side = np.cross(n, direction)
    curl = np.r_[[0.095, 0.061, 0.118, 0], np.tile([0.045, 0.142], 4)]

    def make(p):
        i = np.clip(round(0.5 * (1 + p[0]) * min(8, len(valid) - 1)), 0, len(valid) - 1)
        j = valid[-1 - i]
        end = max(t[j] + 0.56, min(goal.end + (-0.09 + 0.34 * p[1]), t[-1] - 0.65))
        tau = (t - t[j]) / (end - t[j])
        glide = smoothstep(ramp(tau, 0.11 + 0.12 * p[2], 0.82 + 0.125 * p[3]))
        drop = smoothstep(ramp(tau, 0.53 + 0.17 * p[4], 1.0 + 0.08 * p[5]))
        lift = smoothstep(ramp(tau, 0.013, 0.28))
        source = pos[j, :7]
        move = dst + side * 0.051 * p[6] + direction * (0.023 + 0.04 * p[7]) - source[:3]
        carry = (0.043 + 0.042 * p[8]) * lift
        carry += np.sin(np.clip(tau, 0.0, 1.0) * np.pi * 3) * 0.007 * p[9]
        z = carry * (1 - drop) + drop * (move @ n + 0.011 + 0.012 * p[10])
        position = source[:3] + glide[:, None] * horizontal(move, n) + z[:, None] * n
        rest = Rotation.from_rotvec(axis * p[22] * 2.6) * basis
        tilt = (rest * quat(source[3:]).inv()).as_rotvec()
        angle = (
            tilt * (0.94 + 0.15 * p[11])
            + p[12] * n * 0.26
            + side * 0.098 * p[13]
            + direction * 0.14 * p[14]
        )
        rotation = Rotation.from_rotvec(glide[:, None] * angle) * quat(source[3:])
        work = transform(arm[j], source, np.c_[position, wxyz(rotation)])
        opening = smoothstep(ramp(t - end, -0.105 + p[15] * 0.097, 0.115 + 0.064 * p[16]))
        opened = arm[-1, 7:] * np.clip(0.48 + 0.39 * p[23], 0, 1)
        work[:, 7:] += opening[:, None] * (opened - arm[j, 7:])
        retreat = smoothstep(ramp(t - end, 0.011 + 0.068 * p[17], 0.31))
        work[:, :3] += retreat[:, None] * (
            n * (0.13 + 0.035 * p[18]) + direction * 0.051 * p[19] + side * 0.067 * p[20]
        )
        tighten = smoothstep(ramp(t - t[j], 0.0, 0.271)) * (1.0 - opening)
        work[:, 7:] += tighten[:, None] * (curl * (0.8 + 0.86 * p[21]))
        work[:, 7:] = np.clip(work[:, 7:], *s.fitter.ranges[h].T)
        work = s.fixed_height(h, work, -0.00185)
        controls = q.copy()
        controls[j + 1 :, h] = work[j + 1 :]
        return controls, None

    def score(r, u, p):
        x = r[:, o]
        contact, held, high, _ = support(goal, r, o, goal.tool)
        speed = norm(x[-54:, 14:17]).mean()
        center = x[-54:, 7:10].mean(0)
        miss = norm(horizontal(center - dst, n))
        away = norm(horizontal(center - r[-54:, goal.j, 7:10].mean(0), n))
        touch = (p[-54:, 0] > 0.03).mean()
        value = sweep_score(goal, r, u, p) + 6 * min(1, held[active].mean() / 0.81)
        value += 5 * min(1, sustained(held, 240) / (b - a))
        value -= (
            3.5 * ramp(miss, 0.04, 0.138)
            + 4 * touch
            + 5 * contact[-86:].mean()
            + 4 * ramp(speed, 0.05, 0.165)
        )
        value += 5 * ramp(away, 0.095, 0.19) + 4 * (1 - ramp(high[-54:].mean(), 0.002, 0.027))
        rest = quat(x[-54:, 3:7]) * basis.inv()
        pitch = np.mean(np.abs(rest.apply(axis) @ n))
        height = abs((x[-54:, :3].mean(0) - dst) @ n)
        value -= 6 * ramp(height, 0.014, 0.079) + 5 * ramp(pitch, 0.18, 0.72)
        value -= 6 * np.mean(x[-54:, 10] > 0.04) + 2 * ramp(rest.magnitude().mean(), 0.42, 1.8)
        return value - 5 * ramp(descent(x, n, weight), 0.01, 0.038)

    baseline = score(trace, wrists, pairs)
    grid = 2 * qmc.Sobol(24, seed=7368).random_base2(9) - 1
    widths = (1.0, 1.0, 1.0, 0.78, 0.54, 0.37, 0.25, 0.16, 0.11, 0.065, 0.04, 0.02)
    best = improve(s.scene, grid, widths, 23, make, score, 45.0, explore=3, count=16, parents=7, bound=1.36)
    if best and best[0] > max(32.0, baseline + 0.25):
        yield best[1], float(best[0] - baseline)


def clear_receiver(goal, controls, trace, wrists, pairs):
    from .lift import improve, rollout, support
    from .motion import norm
    from .search import smoothstep
    from .sweep import descent
    from .transport import horizontal

    path, search = goal.path, goal.search
    handling, obj, hand = goal.handling, goal.o, goal.hands[0]
    if path["held"] or not path["release"] or goal.j is None:
        return
    if handling.obstruction(trace[:, :, :3], trace[:, :, 3:7], pairs[:, 0], 240) < 0.3:
        return
    n, t = goal.n, goal.t
    weight = handling.weight[obj]
    a, b = handling.window
    clock = np.arange(len(trace)) / 240.0
    active = (clock > a) & (clock < b)
    withdrawal = (clock > b - 0.5) & (clock < goal.end - 0.18)
    if not withdrawal.any() or not active.any():
        return
    arm = controls[:, hand]
    origin = path["initial"][:3]
    direction = normalize(horizontal(origin - trace[search.keys[-1] * 4, goal.j, 7:10], n))
    side = np.cross(n, direction)
    curl = np.r_[[0.095, 0.061, 0.118, 0], np.tile([0.045, 0.142], 4)]
    lo, hi = search.fitter.ranges[hand].T
    start, end = t[path["begin"]], t[path["end"]]
    opposed = uniform_filter1d(trace[:, obj, 13], 25) > 0.95 * weight
    sustained = clock[opposed & (clock < end - 0.32) & (clock > start + 0.2)]
    anchor = min(b, sustained[-1]) if sustained.size else b

    def make(p):
        begin = max(start + 0.35, anchor - 0.93 + 0.42 * p[0])
        lift = smoothstep(ramp(t, begin, begin + 0.28 + 0.132 * p[1]))
        opening = end - 0.139 + 0.119 * p[2]
        loosen = smoothstep(ramp(t, opening, opening + 0.212 + 0.125 * p[3]))
        reach = anchor + 0.052 + 0.23 * p[4]
        lower = max(reach + 0.09, end - 0.23 + 0.172 * p[5])
        carry = lift * (1.0 - smoothstep(ramp(t, reach, lower)))
        candidate = controls.copy()
        moved = candidate[:, hand]
        fingers = (0.064 + 0.238 * p[6]) * curl + 0.016 * p[7:19]
        moved[:, 7:] = np.clip(arm[:, 7:] + (lift * (1.0 - loosen))[:, None] * fingers, lo, hi)
        moved[:, :3] += carry[:, None] * (
            n * (0.016 + 0.023 * p[19]) + direction * 0.013 * p[20] + side * 0.017 * p[21]
        )
        place = smoothstep(ramp(t, end - 0.72 + 0.16 * p[22], end - 0.113 + 0.14 * p[23]))
        place *= 1.0 - smoothstep(ramp(t, end + 0.078, end + 0.39))
        moved[:, :3] += place[:, None] * (
            n * (0.003 + 0.014 * p[24]) + direction * 0.026 * p[25] + side * 0.035 * p[26]
        )
        moved[:] = search.fixed_height(hand, moved, -0.00185)
        unchanged = np.maximum(lift, place) == 0
        moved[unchanged] = arm[unchanged]
        return candidate, None

    def quality(r, u, p):
        x = r[:, obj]
        tail = x[-54:]
        grip = np.mean(tail[:, 10] > 0.07 * weight)
        rest = np.mean(tail[:, 11] > 0.015)
        edge = np.mean(p[-54:, 0] > 0.025)
        distance = norm(tail[:, 7:10].mean(0) - x[0, 7:10])
        top = (quat(tail[:, 3:7]).inv().apply(n) @ goal.tool.T).max(1) + tail[:, :3] @ n
        rise = top.mean() - x[0, :3] @ n - (quat(x[0, 3:7]).inv().apply(n) @ goal.tool.T).max()
        score, lift, pour = handling.measure(
            r[:, :, :3], r[:, :, 3:7], r[:, :, 7:10], r[:, :, 10], r[:, :, 11], r[:, :, 13], 240
        )
        pos, rotation = r[::4, :, :3], r[::4, :, 3:7]
        samples = pos, rotation, r[::4, :, 7:10], r[::4, :, 10], 60
        consistency = handling.consistency(*samples)[0]
        if goal.mode == "pour":
            interaction = 8 * min(1, pour / 0.42) + 9 * min(1, handling.over_opening(*samples) / 0.4)
        else:
            _, held, _, _ = support(goal, r, obj, goal.tool)
            entry = handling.receiver.engagement(pos, rotation) * held[::4] * active[::4]
            interaction = 9 * handling.stroke(r[:, :, 10], p, 240) + 8 * min(1, entry.sum() / 22)
        speed = max(norm(r[-54:, j, 14:17]).mean() for j in handling.moving)
        fall = max(descent(r[:, j], n, handling.weight[j]) for j in handling.moving)
        peak = uniform_filter1d(u[:, hand, 8], 18).max()
        firm = (x[:, 10] > 0.52 * weight) & ((x[:, 13] > 0.1 * weight) | (x[:, 11] < 0.01))
        retention = firm[withdrawal].mean()
        value = (
            0.6 * score
            + 0.6 * consistency
            + interaction
            + 17 * retention
            + 5 * min(1, min(lift.values()) / 0.74)
        )
        value -= (
            7 * (1 - rest + grip + edge)
            + 8 * ramp(rise, 0.009, 0.04)
            + 9 * ramp(distance, 0.022, 0.092)
            + 8 * ramp(speed, 0.022, 0.11)
        )
        value -= (
            22 * ramp(fall, 0.011, 0.051)
            + 7 * ramp(stress(r, u), 0.015, 0.085)
            + 2 * np.log1p(max(0, peak - 180) / 220)
        )
        return value

    grid = 2 * qmc.Sobol(27, seed=8491).random_base2(9) - 1
    widths = (
        1.0,
        1.0,
        1.0,
        0.63,
        0.51,
        0.36,
        0.212,
        0.138,
        0.092,
        0.067,
        0.044,
        0.024,
        0.014,
        0.009,
        0.0055,
        0.0033,
    )
    best = improve(
        search.scene, grid, widths, 21, make, quality, 61, explore=3, count=11, parents=7, bound=1.24
    )
    baseline = quality(trace, wrists, pairs)
    if not best or best[0] <= max(43, baseline + 0.5):
        return
    result = rollout(search.scene, best[1])
    if result is None:
        return
    r, u, p = result
    tail = r[-54:, obj]
    if np.mean((tail[:, 10] < 0.07 * weight) & (tail[:, 11] > 0.015) & (p[-54:, 0] < 0.025)) < 0.75:
        return
    if stress(r, u) > 0.085 or any(descent(r[:, j], n, handling.weight[j]) > 0.03 for j in handling.moving):
        return
    yield best[1], float(best[0] - baseline)
