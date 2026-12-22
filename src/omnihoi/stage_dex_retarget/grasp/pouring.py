import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import qmc

from .aperture import Handle, Hook, openings
from .balance import companion
from .geometry import normalize, quat, wxyz
from .handling import sustained
from .lift import improve, support
from .motion import norm, ramp
from .release import release, stress
from .search import smoothstep
from .side_grasp import RimGrasp
from .sweep import descent
from .transport import Transfer, horizontal


def rim_lifts(probe, choices):
    s, h, o, n = probe.search, probe.hand, probe.object, probe.n
    a, b = probe.path["span"]
    mid = np.minimum(s.t - s.t[probe.begin], s.t[probe.path["end"]] - s.t)
    rise = smoothstep(ramp(mid, 0.051, 0.52))
    picks = []
    for _, pose, opened, finger in choices:
        for variant in range(3):
            arm = probe.approach(pose, opened, advance=variant == 1)
            if variant == 2:
                arm[:, :3] -= n * 0.0022 * smoothstep(ramp(mid, -0.19, -0.06))[:, None]
            q = s.wait.copy()
            q[:, h] = arm
            q[:, h, :3] += rise[:, None] * n * 0.115
            score, r, u = probe.probe(q, a + 0.125, min(b, a + 1.25))
            if r is None:
                continue
            score -= 12 * ramp(stress(r, u), 0.04, 0.19) + 7 * ramp(
                descent(r[:, o], n, probe.weight), 0.012, 0.043
            )
            links = (probe.ids[0], probe.ids[finger])
            picks.append((score, arm, mid, links))
            if score > 7.1:
                break
        if sum(row[0] > 6.25 for row in picks) >= 6:
            break
    return sorted(picks, key=lambda row: -row[0])


class Pour:
    def __init__(self, goal):
        self.goal = goal
        self.search = goal.search
        self.o = goal.o
        self.h = goal.hands[0]
        self.n = goal.n
        self.partner = companion(goal)

    def score(self, r, u, pairs):
        goal, o, n = self.goal, self.o, self.n
        handling = goal.handling
        x = r[:, o]
        tilt = (quat(x[:, 3:7]) * quat(x[0, 3:7]).inv()).apply(n)
        angle = np.arccos(np.clip(tilt @ n, -1.0, 1.0))
        contact, held, _, _ = support(goal, r, o, goal.tool)
        if self.partner is not None:
            value = self.partner.assessment(r, u, pairs)
            value += 3 * min(1, ((angle > 0.99) & held).sum() / 78) + np.max(angle * held)
            return value - 3 * ramp(angle[-1], 0.17, 0.72)
        samples = (r[::4, :, :3], r[::4, :, 3:7], r[::4, :, 7:10], r[::4, :, 10], 60.0)
        _, coverage, landing, _ = handling.consistency(*samples)
        over = handling.over_opening(*samples)
        active = held & (x[:, 11] < 0.02)
        if handling.receiver is not None:
            height, radius = handling.receiver.distances(*samples[:2])
            clearance = np.hypot(height - 0.027, np.maximum(0.0, radius - 0.7 * handling.receiver.radius))
            approach = (1.0 - ramp(clearance.min(1), 0.018, 0.065)) * active[::4]
            close = (approach * ramp(angle[::4], 0.85, 1.1)).sum() / 60
            over = min(over, close)
        drop = max(release(goal, r)[1], descent(x, n, handling.weight[o]))
        distance = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
        value = (
            6 * coverage + 4 * landing + 10 * min(1, over / 0.43) + 6 * min(1, sustained(held, 240) / 1.5)
        )
        value += 6 * min(1, ((angle > 0.99) & active).sum() / 100) + 2 * np.max(angle * active)
        value -= 10 * ramp(drop, 0.0095, 0.04) + 12 * ramp(stress(r, u), 0.034, 0.155)
        value -= 4 * contact[-54:].mean() + 3 * ramp(distance, 0.06, 0.17)
        value -= 2 * ramp(angle[-1], 0.14, 0.56) + ramp(x[:, 10], 550.0, 1450.0).mean() * 4
        return float(value)

    def completion(self, r, u, pairs):
        value = self.score(r, u, pairs)
        if self.partner is None:
            return value
        handling = self.goal.handling
        for obj in (self.o, self.partner.object):
            if not handling.home[obj]:
                continue
            x = r[-54:, obj]
            speed = norm(x[:, 14:17]).mean()
            moving = norm(x[:, 7:10].mean(0) - r[0, obj, 7:10])
            contact = (x[:, 10] > 0.08 * handling.weight[obj]).mean()
            value -= 5 * contact + 6 * ramp(speed, 0.043, 0.146) + 4 * ramp(moving, 0.036, 0.103)
        return value

    def clearance(self, r):
        g, n, o = self.goal, self.n, self.o
        target = self.partner.object
        a, b = g.handling.window
        sample = r[::4]
        time = np.arange(len(sample)) / 60
        active = (time >= a) & (time <= b)
        for obj in (o, target):
            active &= sample[:, obj, 10] > 0.08 * g.handling.weight[obj]
        receiver = g.handling.receiver
        height, radius = receiver.distances(sample[:, :, :3], sample[:, :, 3:7])
        distance = np.hypot(height - 0.027, np.maximum(0.0, radius - 0.69 * receiver.radius)).min(1)
        x = sample[:, o]
        delta = sample[:, target, 7:10] - x[:, 7:10]
        axis = (quat(x[:, 3:7]) * quat(x[0, 3:7]).inv()).apply(n)
        tilt = np.arccos(np.clip(axis @ n, -1.0, 1.0))
        xy = delta - (delta @ n)[:, None] * n
        side = norm(xy)
        facing = (xy * axis).sum(1) / np.maximum(0.01, side)
        active &= (facing > 0.19) | (side < 0.057) | (tilt > 2.31)
        active &= delta @ n < -0.02
        weight = active * ramp(tilt, 0.52, min(1.0, g.handling.tilt))
        near = (1 - ramp(distance, 0.024, 0.075)) * weight
        return near.sum() / 60, weight, distance

    def ease_grip(self, q, trace, wrists, pairs):
        g, s, h, o = self.goal, self.search, self.h, self.o
        a, b = g.handling.window
        if b <= a or g.path["held"] or not g.handling.home[o]:
            return
        load = uniform_filter1d(trace[:, o, 10], 37)
        if sustained(load > max(180.0, 8 * g.handling.weight[o]), 240) < 0.23:
            return
        t, n = s.t, self.n
        start, end = g.path["span"]
        lo, hi = s.fitter.ranges[h].T
        axis = normalize(horizontal(trace[0, g.j, 7:10] - trace[0, o, 7:10], n))
        side = np.cross(n, axis)
        closure = q[:, h, 7:] - q[0, h, 7:]
        edge = np.minimum(t - start, end - t)
        lift = smoothstep(ramp(edge, 0.02, 0.48))
        active = smoothstep(ramp(edge, -0.06, 0.20))

        def make(d):
            middle = 0.5 * (a + b) + 0.27 * d[0]
            center = (t - middle) / (b - a)
            mask = smoothstep(ramp(0.62 + 0.31 * d[1] - abs(center), 0.0, 0.32)) * lift
            height = 0.033 + 0.033 * d[2] + 0.029 * d[3] * center
            offset = height[:, None] * n + 0.025 * d[4] * axis + 0.023 * d[5] * side
            controls = q.copy()
            controls[:, h, :3] += offset * mask[:, None]
            state = active * (0.23 + 0.28 * d[6] + 0.22 * d[7] * center)
            correction = closure * (state[:, None] + 0.26 * d[8:] * active[:, None])
            controls[:, h, 7:] = np.clip(q[:, h, 7:] - correction, lo, hi)
            return controls, None

        def score(r, u, p):
            x = r[:, o]
            force = uniform_filter1d(x[:, 10], 37)
            over = g.handling.over_opening(
                r[::4, :, :3], r[::4, :, 3:7], r[::4, :, 7:10], r[::4, :, 10], 60.0
            )
            drop = descent(x, n, g.handling.weight[o])
            error = norm(x[:, 7:10] - trace[:, o, 7:10])
            value = self.completion(r, u, p)
            value += (
                1.6 * min(1.0, over / 0.68)
                - 4 * ramp(drop, 0.005, 0.025)
                - 2 * ramp(norm(x[-54:, 14:17]).mean(), 0.024, 0.128)
            )
            value -= (
                13 * ramp(force, 80, 592).mean()
                + 4 * ramp(np.percentile(force, 90), 110, 651)
                + 7 * ramp(force.max(), 209, 1230)
                + 2 * ramp(force.max(), 1180, 1720)
            )
            return value - 3 * ramp(np.quantile(error, 0.90), 0.04, 0.13)

        grid = 2 * qmc.Sobol(8 + closure.shape[1], seed=4302).random_base2(8) - 1
        widths = (1.0, 1.0, 0.76, 0.52, 0.35, 0.20, 0.12, 0.078, 0.054, 0.033)
        ref = score(trace, wrists, pairs)
        best = improve(s.scene, grid, widths, 19, make, score, 35.0, count=10, parents=7, bound=1.3)
        if best and best[0] > ref + 1.0:
            yield best[1], float(best[0] - ref)

    def retrace(self, q, trace):
        g, s, pair = self.goal, self.search, self.partner
        h, o, path, t = self.h, self.o, g.path, s.t
        if pair is None or path["held"] or not path["release"] or not g.handling.home[o]:
            return
        start, end = path["begin"], path["end"]
        if start < 1 or t[end] - t[start] < 1.65 or end >= len(t) - 1:
            return
        mid = np.minimum(t - t[start], t[end] - t)
        arm = q[:, h].copy()
        back = np.maximum(t[0], t[start] + (t[end] - t[end + 1 :]))
        arm[end + 1 :] = PchipInterpolator(t, q[:, h], axis=0)(back)
        arm[end + 1 :, 3:7] = wxyz(Slerp(t, quat(q[:, h, 3:7]))(back))
        arm[start : end + 1] = arm[start]
        picks = []
        close = smoothstep(ramp(mid, -0.166, 0.03))
        for depth in (0.0, -0.002, 0.002, -0.004, 0.004):
            grasp = arm.copy()
            grasp[:, :3] += close[:, None] * depth * self.n
            picks.append((1.0, grasp, mid, None))
        surfaces = [(1.0, q[:, pair.hand], Transfer(g, trace).receiver)]
        result = self.turn(RimGrasp(s, h, o), picks, surfaces, q)
        if result is not None:
            yield result[1]

    def lower_rim(self, q, trace, wrists, pairs):
        g, s = self.goal, self.search
        h, n, t = self.h, self.n, s.t
        if self.partner is None or g.handling.receiver is None:
            return
        close, weight, distance = self.clearance(trace)
        active = weight > 0.36
        if close > 0.32 or weight.sum() < 13 or not np.any(active):
            return
        center = np.average(np.arange(len(weight)) / 60, weights=weight)
        width = np.clip(weight.sum() / 120, 0.25, 0.81)
        gap = np.clip(np.quantile(distance[active], 0.43), 0.023, 0.152)
        planar, _ = g.features(trace)
        edge = smoothstep(ramp(np.minimum(t - g.start, g.end - t), 0.18, 0.66))

        def make(d):
            at = center + 0.25 * d[0]
            pulse = (
                smoothstep(ramp(width + 0.55 + 0.22 * d[1] - abs(t - at), 0.0, 0.51 + 0.17 * d[2])) * edge
            )
            down = gap * (0.76 + 0.37 * d[3]) + 0.021 * d[4] * (t - at)
            shift = planar * (0.21 + 0.28 * d[5]) + 0.014 * d[6:9] - n * down[:, None]
            controls = q.copy()
            controls[:, h, :3] += shift * pulse[:, None]
            return controls, None

        def score(r, u, p):
            near, weight, _ = self.clearance(r)
            value = self.completion(r, u, p) + 12 * min(1.0, near / 0.56) + 3 * min(1.0, weight.sum() / 48)
            return value - 1.6 * ramp(stress(r, u), 0.01, 0.11)

        ref = score(trace, wrists, pairs)
        grid = 2 * qmc.Sobol(9, seed=5821).random_base2(7) - 1
        widths = (1.0, 1.0, 0.67, 0.51, 0.34, 0.21, 0.14)
        best = improve(s.scene, grid, widths, 18, make, score, ref + 12.1, parents=7, count=10)
        if best is not None and best[0] > ref + 1.0:
            yield best[1], float(best[0] - ref)

    def plan(self, controls, trace, marks):
        s, h, o = self.search, self.h, self.o
        path = self.goal.path
        a, b = path["span"]
        if b - a < 1.65 or not path["release"] or path["held"]:
            return
        grip = RimGrasp(s, h, o)
        if not grip.tall:
            return
        pair = self.partner
        if pair is None:
            surfaces = [(0.0, None, Transfer(self.goal, trace).receiver)]
        else:
            surfaces = pair.surfaces(controls, marks.get(pair.hand))
            if not surfaces:
                return
        s.pose_at(h, o, grip.begin, grip.start)
        if pair is None and self.goal.handling.receiver is not None:
            handle_slot = max(openings(grip, vertical=True), key=lambda row: row[0], default=None)
            if handle_slot is not None:
                for direction in (-1, 1):
                    handle = Handle(grip, handle_slot, direction)
                    picks = handle.lifts(controls)
                    if not picks or picks[0][0] < 4.0:
                        continue
                    result = self.turn_handle(handle, picks, surfaces[0][2], controls)
                    if result is not None:
                        value, q, links = result
                        yield q, {**marks, h: {"anchors": links, "score": value}}
                        if value > 37.0:
                            return
        slot = max(openings(grip), key=lambda row: row[0], default=None)
        if slot is not None:
            picks = Hook(grip, slot).lifts(controls)
            if picks and picks[0][0] > 3.4:
                result = self.turn(grip, picks, surfaces, controls)
                if result is not None:
                    value, q, links = result
                    yield q, {**marks, h: {"anchors": links, "score": value}}
                    if value > (53.3 if pair else 32.0):
                        return
        for direction in (-1, 1):
            choices = grip.grasps(direction)
            picks = rim_lifts(grip, choices)
            if not picks or picks[0][0] < 3.4:
                continue
            result = self.turn(grip, picks, surfaces, controls)
            if result is None:
                continue
            value, q, links = result
            yield q, {**marks, h: {"anchors": links, "score": value}}
            if value > (53.3 if pair else 32.0):
                break

    def turn_handle(self, handle, picks, target, controls):
        grip = handle.probe
        goal, n, h = self.goal, self.n, self.h
        t = self.search.t
        vector = horizontal(np.median(target, axis=0) - grip.com, n)
        axis, distance = normalize(vector), norm(vector)
        side = np.cross(n, axis)
        finish = t - t[grip.path["end"]]
        release = smoothstep(ramp(finish, -0.89, -0.35)) * smoothstep(ramp(-finish, -0.22, 0.006))
        retreat = smoothstep(ramp(finish, -0.34, 0.068))
        receiver = goal.handling.receiver

        def make(p):
            index = int(np.clip(round((p[0] + 1) * 2.5), 0, min(11, len(picks) - 1)))
            _, arm, mid, links = picks[index]
            q = controls.copy()
            q[:, h] = arm
            q[:, h, :3] += smoothstep(ramp(mid, 0.052, 0.57))[:, None] * n * 0.105
            carry = smoothstep(ramp(mid, 0.35 + p[1] * 0.12, 1.26 + p[2] * 0.20))
            turn = smoothstep(ramp(mid, 0.62 + p[3] * 0.15, 1.36 + p[4] * 0.22))
            lift = smoothstep(ramp(mid, 0.35, 1.04))
            angle = side * (1.14 + 0.53 * p[5]) + n * (0.2 + 0.45 * p[6]) + axis * 0.42 * p[7]
            curl = side * (-0.29 + 0.25 * p[8]) * release[:, None]
            rot = Rotation.from_rotvec(turn[:, None] * angle + curl)
            shift = axis * (distance - 0.031 + 0.089 * p[9]) + side * 0.056 * p[10]
            level = 0.022 + 0.058 * p[11]
            offset = arm[:, :3] - handle.origin
            delta = (
                carry[:, None] * shift
                + lift[:, None] * level * n
                - turn[:, None] * (0.043 + 0.051 * p[12]) * n
            )
            delta += release[:, None] * (
                axis * (0.019 + 0.064 * p[13]) + n * (0.023 + 0.032 * p[14]) + side * (p[15] * 0.04)
            )
            across = np.sign(grip.local(arm[0, :3])[1]) * grip.side
            delta += retreat[:, None] * (
                grip.axis * (0.035 + 0.065 * p[16])
                + n * (0.012 + 0.044 * p[17])
                + across * (0.061 + p[18] * 0.05)
            )
            moving = mid >= 0.21
            q[moving, h, :3] += (delta + rot.apply(offset) - offset)[moving]
            q[moving, h, 3:7] = wxyz(rot * quat(arm[:, 3:7]))[moving]
            return q, links

        def evaluate(r, u, pairs):
            x = r[:, self.o]
            _, held, _, _ = support(goal, r, self.o, grip.hull)
            tilt = (quat(x[:, 3:7]) * quat(x[0, 3:7]).inv()).apply(n)
            angle = np.arccos(np.clip(tilt @ n, -1.0, 1.0))
            height, radius = receiver.distances(r[::4, :, :3], r[::4, :, 3:7])
            dist = np.hypot(np.maximum(radius - 0.68 * receiver.radius, 0.0), height - 0.028).min(1)
            good = held[::4] * ramp(angle[::4], 0.65, 1.12)
            close = ((1 - ramp(dist, 0.022, 0.129)) * good).sum() / 60
            times = np.arange(len(x)) / 240
            a, b = goal.handling.window
            active = (times >= a) & (times <= b)
            score = (
                self.score(r, u, pairs)
                + 3.1 * min(1.0, close / 0.51)
                + 3.1 * np.max(np.exp(-dist / 0.096) * good)
            )
            if active.any():
                score += 1.45 * min(1.0, held[active].mean() / 0.8)
            score -= (
                1.5 * ramp(norm(x[-41:, 14:17]).mean(), 0.06, 0.18)
                + 1.4 * ramp(u[:, h, 8], 500, 1550).mean()
            )
            return score

        grid = 2 * qmc.Sobol(19, seed=6723).random_base2(9) - 1.0
        scales = (1.0, 1.0, 1.0, 0.68, 0.55, 0.42, 0.3, 0.187, 0.125, 0.083, 0.052, 0.025, 0.013)
        return improve(grip.scene, grid, scales, 32, make, evaluate, 40.0, explore=3, count=9, bound=1.45)

    def turn(self, grip, picks, surfaces, controls):
        n, h, pair = self.n, self.h, self.partner

        def make(v):
            q = controls.copy()
            if pair is not None:
                j = int(np.clip(round((v[13] + 1) * 0.5 * min(len(surfaces) - 1, 7)), 0, len(surfaces) - 1))
                _, q[:, pair.hand], target = surfaces[j]
                index = round((v[12] + 1) * 0.5 * min(len(picks) - 1, 7))
            else:
                target = surfaces[0][2]
                index = round((v[12] + 1) * 5)
            _, arm, mid, links = picks[int(np.clip(index, 0, len(picks) - 1))]
            basis = normalize(horizontal(np.median(target, axis=0) - grip.com, n))
            cross = np.cross(n, basis)
            if pair is not None:
                lift = smoothstep(ramp(mid, 0.051 + v[0] * 0.04, 0.486 + 0.09 * v[1]))
                carry = smoothstep(ramp(mid, 0.22 + v[2] * 0.09, 0.91 + 0.16 * v[3]))
                pitch = smoothstep(ramp(mid, 0.41 + 0.15 * v[4], 1.03 + 0.205 * v[5]))
                level = lift * (0.183 + 0.072 * v[6]) + pitch * 0.061
                angle = (1.03 + 0.52 * v[7]) * cross + 0.39 * v[8] * basis + 0.47 * v[9] * n
                reach = 0.087 + 0.071 * v[10]
                width = 0.045
            else:
                lift = smoothstep(ramp(mid, 0.055 + v[0] * 0.05, 0.521 + 0.115 * v[1]))
                carry = smoothstep(ramp(mid, 0.31 + v[2] * 0.09, 1.29 + 0.21 * v[3]))
                pitch = smoothstep(ramp(mid, 0.60 + 0.22 * v[4], 1.48 + 0.29 * v[5]))
                level = lift * (0.158 + 0.064 * v[6]) + pitch * 0.063
                angle = (1.09 + 0.51 * v[7]) * cross + 0.41 * v[8] * basis + 0.45 * v[9] * n
                reach = 0.063 + 0.071 * v[10]
                width = 0.043
            rot = Rotation.from_rotvec(pitch[:, None] * angle)
            delta = carry[:, None] * (
                horizontal(target - grip.com, n) - reach * basis + v[11] * width * cross
            )
            delta += level[:, None] * n
            q[:, h] = arm
            q[:, h, :3] += delta + rot.apply(arm[:, :3] - grip.com) - (arm[:, :3] - grip.com)
            q[:, h, 3:7] = wxyz(rot * quat(arm[:, 3:7]))
            return q, links

        if pair is not None:
            grid = 2 * qmc.Sobol(14, seed=9823).random_base2(9) - 1
            scales = (1.0, 1.0, 0.75, 0.52, 0.37, 0.21, 0.14, 0.085, 0.042)
            return improve(grip.scene, grid, scales, 36, make, self.score, 53.3, count=9, bound=1.22)
        grid = 2 * qmc.Sobol(13, seed=3693).random_base2(9) - 1
        scales = (1.0, 1.0, 0.78, 0.55, 0.38, 0.21, 0.13, 0.085, 0.043, 0.021)
        return improve(grip.scene, grid, scales, 35, make, self.score, 32.0, count=9)


def balance_grip(goal, q, trace, wrists, pairs):
    from .lift import rollout

    s, t, o, n = goal.search, goal.t, goal.o, goal.n
    handling, hands = goal.handling, goal.hands
    if not hands or goal.path["held"] or not goal.path["release"] or not handling.home[o]:
        return
    if handling.moving != {o} or handling.receiver is None:
        return
    weight = handling.weight[o]
    x0 = trace[:, o]
    pickup = (x0[:, 10] > 0.15 * weight) & (x0[:, 11] < 0.015)
    force = uniform_filter1d(x0[:, 10], 33)
    if sustained(pickup & (force > 140), 240) < 0.2:
        return
    a, b = goal.path["span"]
    edge = np.minimum(t - a, b - t)
    steps = s.keys * 4
    levels = ramp(force[steps], 26, 148)
    grip = smoothstep(ramp(edge, -0.085, 0.138))
    rise = smoothstep(ramp(t, a + 0.06, a + 0.63))
    state = []
    for index, h in enumerate(hands):
        arm = q[:, h]
        target = x0[steps, 7:10] if len(hands) == 1 else q[:, hands[1 - index], :3]
        offset = arm[:, :3] - target
        direction = offset / np.maximum(0.04 if len(hands) == 1 else 0.06, norm(offset))[:, None]
        state.append((h, quat(arm[:, 3:7]), direction, s.fitter.ranges[h].T))

    def make(p):
        width = grip * (0.73 + 0.36 * p[0] + (0.37 + 0.34 * p[1]) * levels)
        middle = smoothstep(ramp(edge, 0.08 + 0.093 * p[2], 0.475 + 0.17 * p[3]))
        pressure = grip * (0.51 + 0.42 * p[4] + rise * 0.28)
        trial = q.copy()
        for (h, rot, direction, limits), d in zip(state, p[5:-1].reshape(-1, 18)):
            scale = 1.0 if len(hands) == 1 else 0.66
            depth = scale * (0.012 * d[0] + 0.009 * d[1] * levels)
            lift = middle * (0.008 + 0.013 * d[2])
            displacement = direction * depth[:, None] + rot.apply(d[3:6] * 0.004 * scale)
            trial[:, h, :3] += width[:, None] * displacement + n * lift[:, None]
            closure = q[:, h, 7:] - q[0, h, 7:]
            relax = pressure[:, None] * ((0.044 + 0.12 * p[-1]) * closure)
            trial[:, h, 7:] = np.clip(q[:, h, 7:] - relax + width[:, None] * 0.061 * d[6:], *limits)
            trial[:, h] = s.fixed_height(h, trial[:, h], -0.00185)
            trial[grip == 0, h] = q[grip == 0, h]
        return trial, None

    start, end = handling.window
    clock = np.arange(len(trace)) / 240.0
    active = (clock >= start) & (clock <= end)

    def measures(r):
        x = r[:, o]
        held = x[:, 10] > 0.25 * weight
        if not held.any():
            return None
        load = np.quantile(uniform_filter1d(x[:, 10], 32)[held], [0.5, 0.95, 1.0])
        lifted = held & (x[:, 11] < 0.015) & ((x[:, 7:10] - x[0, 7:10]) @ n > 0.022)
        axis = (quat(x[:, 3:7]) * quat(x[0, 3:7]).inv()).apply(n)
        tilt = np.arccos(np.clip(axis @ n, -1, 1))[lifted & active].max(initial=0.0)
        samples = r[::4, :, :3], r[::4, :, 3:7], r[::4, :, 7:10], r[::4, :, 10], 60.0
        _, coverage, landing, _ = handling.consistency(*samples)
        over = handling.over_opening(*samples)
        return load, sustained(lifted, 240), over, tilt, coverage, landing, held[-54:].mean()

    base = measures(trace)
    if base is None or base[1] < 0.5 or base[2] < 0.22:
        return
    load0, duration, reach, angle = base[:4]

    def score(r, u, p):
        data = measures(r)
        if data is None:
            return -np.inf
        (median, high, peak), age, over, tilt, coverage, landing, touch = data
        x = r[:, o]
        flying = (x[pickup, 10] > 0.09 * weight) & (x[pickup, 11] < 0.015)
        value = (
            6 * min(1.0, age / max(0.6, 0.94 * duration))
            + 8 * flying.mean()
            + 6 * min(1.0, over / max(0.22, 0.9 * reach))
            + 3 * coverage
            + 4 * landing
            + 3 * min(1.0, tilt / max(np.deg2rad(35), 0.97 * angle))
        )
        if len(hands) > 1:
            time, overlap = handling.shared_grasp(u[:, :, 10], x[:, 11], 240)
            value += 6 * min(1.0, time / 1.43) + 4 * overlap
        delta = np.quantile(norm(x[:, 7:10] - x0[:, 7:10]), 0.9)
        rot = (quat(x[::4, 3:7]) * quat(x0[::4, 3:7]).inv()).magnitude()
        value -= 3 * ramp(delta, 0.021, 0.074) + 3 * ramp(np.quantile(rot, 0.9), 0.11, 0.55)
        value -= (
            5 * ramp(descent(x, n, weight), 0.006, 0.025)
            + 4 * ramp(norm(x[-54:, 7:10].mean(0) - x[0, 7:10]), 0.02, 0.075)
            + 4 * ramp(norm(x[-54:, 14:17]).mean(), 0.02, 0.11)
            + 5 * touch
            + 3 * (1 - np.mean(x[-54:, 11] > 0.015))
            + 7 * ramp(stress(r, u), 0.04, 0.15)
        )
        return (
            value
            - 6 * np.log1p(max(0, median - 28) / 95)
            - 5 * np.log1p(max(0, high - 63) / 205)
            - 3 * np.log1p(max(0, peak - 130) / 400)
        )

    grid = 2 * qmc.Sobol(6 + 18 * len(hands), seed=3112).random_base2(9) - 1
    widths = (1.0, 1.0, 0.62, 0.39, 0.24, 0.134, 0.082, 0.045, 0.024, 0.013, 0.008, 0.004, 0.002, 0.001)
    best = improve(s.scene, grid, widths, 19, make, score, 40.0, count=10, parents=6, bound=1.32)
    baseline = score(trace, wrists, pairs)
    if best is None or best[0] < baseline + 1:
        return
    out = rollout(s.scene, best[1])
    if out is None:
        return
    r, u, _ = out
    load, age, over, tilt, coverage, landing, touch = measures(r)
    if np.any(load[:2] > 0.85 * load0[:2]) or load[2] > load0[2] or age < 0.9 * duration:
        return
    if over < 0.86 * reach or tilt < 0.91 * angle or min(coverage, landing) < 0.85 or touch > 0.14:
        return
    if stress(r, u) < 0.08 and descent(r[:, o], n, weight) < 0.015:
        yield best[1], float(best[0] - baseline)
