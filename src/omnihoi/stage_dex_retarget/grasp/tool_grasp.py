from copy import copy

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import normalize, quat, samples, wxyz
from .handling import sustained
from .lift import improve, rollout, rollouts, support
from .motion import norm, ramp
from .release import stress
from .search import qmix, smoothstep, transform
from .side_grasp import SideGrasp
from .support import smooth
from .sweep import descent, sweep_score
from .transport import Transfer, horizontal


def fit_rim(v, n):
    e = np.eye(3)[np.argmin(abs(n))]
    u = normalize(np.cross(n, e))
    w = np.cross(n, u)
    xy = v @ np.stack([u, w]).T
    z = v @ n
    bottom = np.quantile(z, 0.009)
    near = xy[z < bottom + 0.009]
    if len(near) < 25:
        return
    center = np.mean(np.quantile(near, [0.035, 0.965], axis=0), axis=0)
    for _ in range(4):
        count = 48
        rel = xy - center
        d = norm(rel)
        angle = np.floor((np.arctan2(rel[:, 1], rel[:, 0]) / np.pi + 1) * count / 2).astype(int) % count
        tall = np.full(count, -np.inf)
        np.maximum.at(tall, angle, z)
        top = np.median(tall)
        if not np.isfinite(top):
            return
        mask = (z > top - 0.007) & (z < top + 0.006)
        if mask.sum() < 60:
            return
        extremes = np.zeros(count)
        np.maximum.at(extremes, angle[mask], d[mask])
        radius = np.median(extremes)
        if radius < 0.015:
            return
        delta = np.arange(count) * 2 * np.pi / count + np.pi / count - np.pi
        x = np.column_stack([np.cos(delta), np.sin(delta)])
        center += 2 * (np.clip(extremes - radius, -0.018, 0.018) @ x) / count
    core = z[d < 0.5 * radius]
    if len(core) < 40:
        return
    depth = top - np.quantile(core, 0.75)
    return u * center[0] + w * center[1] + n * top, radius, depth, np.median(abs(extremes - radius))


class ToolGrasp(SideGrasp):
    seed = 4252
    fingers = (2, 3, 1)

    def __init__(self, goal):
        super().__init__(goal.search, goal.hands[0], goal.o)
        self.goal = goal
        self.points = self.local(self.cloud)
        low, high = np.quantile(self.points[:, 0], [0.003, 0.997])
        self.low = low
        self.length = high - low

    def locate(self):
        if self.length < 0.12 or self.local(self.mark)[0] < self.low + 0.5 * self.length:
            return False
        part = (self.points[:, 0] - self.low) / self.length
        head = self.points[part < 0.31, 1]
        handle = self.points[part > 0.68, 1]
        if min(len(head), len(handle)) < 24:
            return False
        width = np.ptp(np.quantile(handle, [0.03, 0.97]))
        if width > 0.046 or np.ptp(np.quantile(head, [0.03, 0.97])) < width * 1.37:
            return False
        self.origin = self.scene.model.body_ipos[self.scene.layout["object_ids"][self.object]]
        self.direction = quat(self.start[3:7]).inv().apply(self.axis)
        names = self.search.obs["object_names"]
        self.contact_points = samples(self.scene, str(names[self.object]), 384)[0]
        self.locations = self.relative(self.contact_points)
        self.surface = cKDTree(samples(self.scene, str(names[self.goal.j]), 4200)[0])
        return True

    def relative(self, points):
        return ((points - self.origin) @ self.direction - self.low) / self.length

    def sections(self, direction):
        for fraction in np.linspace(0.55, 0.94, 45):
            x = self.low + fraction * self.length
            section = self.points[abs(self.points[:, 0] - x) < 0.006]
            if len(section) < 7:
                continue
            left, right = np.quantile(section[:, 1], [0.03, 0.97])
            if 0.007 <= right - left <= 0.046:
                yield x, left, right, np.mean(np.quantile(section[:, 2], [0.04, 0.96]))

    def elevation(self, radius, height, rng):
        return np.maximum(radius - 0.0018, height) + rng.uniform(-0.002, 0.001, len(height))

    def grip(self, q, trace, wrists):
        x = trace[:, self.object]
        steps = self.search.keys * 4
        held = np.flatnonzero((x[steps, 10] > 0.1 * self.weight) & (x[steps, 11] < 0.02))
        if not len(held):
            return None
        indices = np.linspace(0, len(held) - 1, min(len(held), 8)).astype(int)
        positions = []
        for i in held[indices]:
            k = steps[i]
            pose = q[i, self.hand].copy()
            pose[:7] = wrists[k, self.hand, :7]
            pads = self.fit.pad_centers(pose)
            local = quat(x[k, 3:7]).inv().apply(pads - x[k, :3])
            distance = norm(local[:, None] - self.contact_points[None])
            nearest = np.argsort(distance.min(1) - self.radii)[:2]
            positions.append(self.locations[distance.argmin(1)[nearest]])
        return float(np.median(positions))

    def contact(self, trace, pairs):
        goal = self.goal
        start, end = goal.handling.window
        times = np.arange(len(trace)) / 240
        held = trace[:, self.object, 10] > 0.08 * self.weight
        touch = held & (pairs[:, 0] > 0.03) & (times >= start) & (times <= end)
        ids = np.flatnonzero(touch)
        if not len(ids):
            return 0.0, 0.0, None
        selected = np.linspace(0, len(ids) - 1, min(len(ids), 22)).astype(int)
        x = trace[ids[selected], self.object]
        y = trace[ids[selected], goal.j]
        inverse = quat(y[:, 3:7]).inv()
        displacement = inverse.apply(x[:, :3] - y[:, :3])
        rotation = (inverse * quat(x[:, 3:7])).as_matrix()
        points = self.contact_points @ rotation.transpose(0, 2, 1) + displacement[:, None]
        distance = self.surface.query(points)[0]
        weight = np.exp(-(distance - distance.min(1)[:, None]) / 0.0025)
        positions = weight @ self.locations / weight.sum(1)
        location = np.interp(np.arange(len(ids)), selected, positions)
        head = ramp(0.58 - location, 0.02, 0.22)
        speed = np.minimum(0.48, pairs[touch, 1] / pairs[touch, 0])
        return head.sum() / 240, head @ speed / 240, float(np.median(location))

    def quality(self, r, u, pairs):
        goal = self.goal
        o, j = self.object, goal.j
        contact, held, _, _ = support(goal, r, o, self.hull)
        duration = sustained(held, 240)
        a, b = goal.handling.window
        times = np.arange(len(r)) / 240
        window = (times > a) & (times < b)
        touch, slide, _ = self.contact(r, pairs)
        distance = norm(r[-54:, o, 7:10].mean(0) - r[0, o, 7:10])
        speed = norm(r[-54:, o, 14:17]).mean()
        fall = descent(r[:, o], self.n, self.weight)
        score = sweep_score(goal, r, u, pairs)
        score += 7 * min(1.0, touch / 0.26) + 5 * min(1.0, slide / 0.014) + 4 * min(1.0, touch / 0.48)
        score += 4 * min(1.0, duration / max((b - a) * 0.96, 0.45)) + 3 * held[window].mean()
        score -= 4 * contact[-54:].mean() + 3 * ramp(speed, 0.03, 0.12) + 4 * ramp(distance, 0.05, 0.135)
        score -= 4 * ramp(fall, 0.01, 0.027) + 5 * ramp(stress(r, u), 0.025, 0.07)
        if j in goal.handling.moving:
            x = r[:, j]
            _, partner, _, _ = support(goal, r, j, goal.base)
            drop = descent(x, self.n, goal.handling.weight[j])
            shift = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
            shared = sustained(partner & held, 240)
            score += 5 * min(1.0, shared / 0.83) + 5 * partner[window].mean()
            score -= 5 * ramp(drop, 0.012, 0.035) + 5 * ramp(shift, 0.04, 0.11)
            score -= 4 * ramp(norm(x[-54:, 14:17]).mean(), 0.02, 0.12) + 3 * np.mean(x[-54:, 11] < 0.02)
        return score + 9.0 * min(1.0, self.engagement(r) / 0.5)

    def opening(self):
        goal = self.goal
        s, j = self.search, self.goal.j
        current = goal.handling.receiver
        base = quat(s.scene.traj.object_quaternion[0, j])
        points = samples(self.scene, str(s.obs["object_names"][j]), 13500)[0]
        fit = fit_rim(base.apply(points), self.n)
        if fit is None:
            return None
        origin, radius, depth, deviation = fit
        shift = norm(origin - base.apply(current.origin))
        if deviation > 0.16 * radius or depth < 0.026 or shift < 0.41 * current.radius:
            return None
        rim = copy(current)
        rim.origin = base.inv().apply(origin)
        rim.radius = radius * 0.93
        rim.depth = depth
        rim.bottom = -depth - 0.008
        rim.hollow = rim.crossing = True
        rim.points = current.points[self.relative(current.points) < 0.45]
        return rim if len(rim.points) else None

    def engagement(self, trace):
        if self.rim_fit is None:
            return 0.0
        x = trace[::4]
        active = x[:, self.object, 10] > 0.08 * self.weight
        inside = self.rim_fit.engagement(x[:, :, :3], x[:, :, 3:7])
        return (active * inside).sum() / 60

    def plan(self, controls, trace, pool):
        goal, s, h = self.goal, self.search, self.hand
        g, j = self.begin, self.path["end"]
        t, n = s.t, self.n
        transfer = Transfer(goal, trace)
        a, b = goal.handling.window
        ranked = []
        for (value, poses, finger), result in zip(pool, rollouts(self.scene, [item[1] for item in pool])):
            if value < 2 or result is None:
                continue
            _, held, _, _ = support(goal, result[0], self.object, self.hull)
            duration = sustained(held, 240)
            if duration < 0.34:
                continue
            score = self.quality(*result) + 2 * min(1.0, duration / (b - a))
            ranked.append((score, poses[:, h], finger))
        if not ranked:
            return None
        ranked.sort(key=lambda row: -row[0])
        edge = np.minimum(transfer.rise, transfer.fall)
        base = quat(self.start[3:7])
        tool = base.apply(self.hull) + self.start[:3] - self.com
        head = tool[self.relative(self.hull) < 0.36]
        if not len(head):
            return None
        receiver = goal.handling.receiver
        if self.rim_fit is not None:
            receiver = self.rim_fit
            target = smooth(trace[s.keys * 4, goal.j, :7], t, 0.15)
            transfer.receiver = target[:, :3] + quat(target[:, 3:7]).apply(receiver.origin)
            transfer.radius = receiver.radius
            transfer.waypoints()
        center = transfer.receiver - self.com
        yaw = np.clip((quat(transfer.reference[:, 3:7]) * base.inv()).as_rotvec() @ n, -1.3, 1.3)
        lateral = np.cross(n, self.axis)
        rest = horizontal(transfer.rest - self.start[:3], n)
        lo, hi = self.fit.ranges[h].T
        working = (t > a) & (t < b)
        radius = transfer.radius
        depth = min(0.082, max(0, receiver.depth)) if receiver.hollow and receiver.crossing else 0.0
        intended = horizontal(np.median(center[working], axis=0), n)
        target_yaw = np.clip(np.arctan2(-intended @ lateral, -intended @ self.axis), -1.4, 1.4)

        def make(p):
            rank = int(np.clip(np.rint((p[0] + 1) * 0.5 * (len(ranked) - 1)), 0, len(ranked) - 1))
            _, arm, finger = ranked[rank]
            peak = (a + b) / 2 + 0.28 * p[2] * (b - a)
            width = transfer.span * (0.19 + 0.09 * p[3])
            pulse = smoothstep(ramp(width - abs(t - peak), 0, width * 0.64))
            lift = smoothstep(ramp(edge, 0.05, 0.53 + 0.11 * p[8]))
            carry = smoothstep(
                ramp(edge, 0.235 + 0.05 * p[8], min(1.19 + 0.25 * p[9], 0.39 * transfer.span))
            )
            pitch = 0.35 + 0.27 * p[1]
            tilt = Rotation.from_rotvec(carry[:, None] * np.cross(self.axis, n) * pitch)
            angles = carry * (0.53 * yaw + 0.31 * target_yaw + 0.72 * p[4])
            rot = Rotation.from_rotvec(angles[:, None] * n) * tilt
            height = rot.inv().apply(n) @ head.T
            bottom = height[np.argmin(abs(t - peak))]
            tip = head[bottom < bottom.min() + 0.012].mean(0)
            gap = (0.046 + 0.018 * p[5]) - (0.055 + 0.044 * p[6] + 0.35 * depth) * pulse
            delta = transfer.receiver + (1.0 + 0.72 * p[7]) * transfer.sweep
            delta += (p[10] * 0.54 * radius * self.axis + p[11] * 0.59 * radius * lateral)[None]
            dest = horizontal(delta - self.com - rot.apply(tip), n)
            up = np.maximum(center @ n + gap - height.min(1), 0.049 * (1 - carry))
            shift = dest * carry[:, None] + (up * lift)[:, None] * n
            shift += (
                rest
                * smoothstep(ramp(transfer.rise / transfer.span, 0.21, 0.77))[:, None]
                * (1 - carry[:, None])
            )
            trial = controls.copy()
            moved = trial[:, h]
            moved[:, :3] = self.com + shift + rot.apply(arm[g, :3] - self.com)
            moved[:, 3:7] = wxyz(rot * quat(arm[g, 3:7]))
            moved[:, 7:] = np.clip(arm[g, 7:] + lift[:, None] * p[12:] * 0.005, lo, hi)
            moved[: g + 1] = arm[: g + 1]
            moved[j:] = arm[j:]
            trial[:, h] = s.fixed_height(h, moved, -0.00185)
            return trial, finger

        target = 61 if goal.j in goal.handling.moving else 53
        if self.rim_fit is not None:
            target += 8
        grid = qmc.Sobol(24, seed=3914).random_base2(9) * 2 - 1
        widths = (
            1.0,
            1.0,
            1.0,
            1.0,
            0.67,
            0.45,
            0.30,
            0.22,
            0.15,
            0.10,
            0.068,
            0.042,
            0.026,
            0.014,
            0.007,
            0.003,
        )
        return improve(
            self.scene,
            grid,
            widths,
            22,
            make,
            self.quality,
            target,
            explore=4,
            count=8,
            parents=6,
            bound=1.25,
        )

    def ready(self, trace, wrists, pairs):
        goal = self.goal
        obj = self.object
        active, held, _, _ = support(goal, trace, obj, self.hull)
        start, end = goal.handling.window
        t = np.arange(len(trace)) / 240
        window = (t > start) & (t < end)
        if held[window].mean() < 0.7 or active[-54:].mean() > 0.15:
            return False
        x = trace[:, obj]
        if descent(x, self.n, self.weight) > 0.02 or stress(trace, wrists) > 0.065:
            return False
        if norm(x[-54:, 7:10].mean(0) - x[0, 7:10]) > 0.075 or norm(x[-54:, 14:17]).mean() > 0.08:
            return False
        if self.rim_fit is not None and self.engagement(trace) < 0.26:
            return False
        if goal.j in goal.handling.moving:
            y = trace[:, goal.j]
            _, partner, _, _ = support(goal, trace, goal.j, goal.base)
            if (
                sustained(partner & held, 240) < 0.55
                or descent(y, self.n, goal.handling.weight[goal.j]) > 0.025
            ):
                return False
            if norm(y[-54:, 14:17]).mean() > 0.085 or np.mean(y[-54:, 11] > 0.02) < 0.64:
                return False
        return True


def grasp_handle(goal, controls, marks, trace, wrists, pairs):
    if goal.path["held"] or not goal.path["release"] or not goal.handling.home[goal.o]:
        return
    if goal.handling.receiver is None or goal.end - goal.start < 1.2:
        return
    a, b = goal.handling.window
    if not np.any((goal.t > a) & (goal.t < b)):
        return
    probe = ToolGrasp(goal)
    if not probe.locate():
        return
    grip = probe.grip(controls, trace, wrists)
    _, _, contact = probe.contact(trace, pairs)
    if grip is None or contact is None or contact - grip < 0.10:
        return
    probe.rim_fit = probe.opening()
    choices = probe.grasps()
    if not choices:
        return
    pool = probe.selections(controls, choices)
    if not pool:
        return
    best = probe.plan(controls, trace, pool)
    if best is None:
        return
    _, q, finger = best
    out = rollout(probe.scene, q)
    if out is None or not probe.ready(*out):
        return
    r, u, p = out
    location = probe.grip(q, r, u)
    touch, slide, tip = probe.contact(r, p)
    if location is None or tip is None or location - tip < 0.14 or touch < 0.15 or slide < 0.006:
        return
    gain = probe.quality(*out) - probe.quality(trace, wrists, pairs)
    gain += 8 * (location - tip - grip + contact)
    if gain > 0:
        anchors = marks.copy()
        anchors[probe.hand] = {"anchors": (probe.ids[0], probe.ids[finger]), "score": float(best[0])}
        yield q, anchors, float(gain)


class ReceiverGrasp(ToolGrasp):
    def __init__(self, partner):
        goal = copy(partner.goal)
        goal.hands = [partner.hand]
        goal.o, goal.j = partner.object, goal.o
        super().__init__(goal)
        self.partner = partner

    def misplaced(self, q, trace, wrists):
        if not self.locate():
            return False
        location = self.grip(q, trace, wrists)
        if location is None:
            return False
        width = np.ptp(np.quantile(self.points[:, 1], [0.03, 0.97]))
        for fraction in np.arange(0.22, 0.83, 0.015):
            x = self.low + fraction * self.length
            patch = self.points[abs(self.points[:, 0] - x) < 0.009]
            if len(patch) < 12:
                continue
            size = np.ptp(np.quantile(patch[:, 1:], [0.035, 0.965], axis=0), axis=0)
            if size.max() < 0.056 and size[0] < 0.405 * width:
                self.neck = x
                return self.low + location * self.length < x - 0.01 and self.local(self.mark)[0] > x + 0.025
        return False

    def sections(self, direction):
        end = self.local(self.mark)[0] + 0.028
        for x in np.linspace(max(self.neck + 0.022, end - 0.055), end, 37):
            section = self.points[abs(self.points[:, 0] - x) < 0.007]
            if len(section) < 10:
                continue
            left, right = np.quantile(section[:, 1], [0.024, 0.976])
            if 0.007 < right - left < 0.046:
                yield x, left, right, np.mean(np.quantile(section[:, 2], [0.03, 0.97]))

    def coordinate(self, controls, trace, wrists, pairs, tool, pool):
        from .coordination import Coordination

        plan = Coordination(self.partner)
        goal = self.partner.goal
        s, h, o, n = self.search, self.hand, self.object, self.n
        t = s.t
        a, b = self.path["span"]
        lower, upper = s.fitter.ranges[h].T
        begin = smoothstep(ramp(a - t, -0.002, 0.184))
        edge = np.minimum(t - a, b - t)
        lift = smoothstep(ramp(edge, 0.053, 0.472))
        follow = smoothstep(ramp(edge, 0.149, 0.719))
        pose = trace[s.keys * 4, o]
        delta = pose[:, 7:10] - pose[0, 7:10]
        turn = (quat(pose[:, 3:7]) * quat(pose[0, 3:7]).inv()).as_rotvec()
        opening = s.passive[np.minimum(len(s.passive) - 1, s.keys * 4), o, :7].copy()
        opening[t >= a] = self.start
        arms = []
        for _, closed, opened, _ in pool:
            approach = transform(opened, self.start, opening)
            arms.append(qmix(np.broadcast_to(closed, approach.shape), approach, begin))

        def make(v):
            index = int(np.clip(np.rint((v[0] + 1) * (len(pool) - 1) * 0.5), 0, len(pool) - 1))
            after = smoothstep(ramp(t - b, -0.016 + 0.078 * v[1], 0.135 + 0.084 * v[2]))
            arm = qmix(arms[index], np.broadcast_to(pool[index][2], arms[index].shape), after)
            rot = Rotation.from_rotvec(
                turn * follow[:, None] * (0.74 + 0.58 * v[3])
                + lift[:, None]
                * (self.axis * v[4] * 0.15 + self.side * (0.18 * v[5] - 0.112) + n * 0.129 * v[6])
            )
            shift = lift[:, None] * n * (0.052 + 0.024 * v[7])
            shift += follow[:, None] * (
                horizontal(delta, n) * (0.87 + 0.69 * v[8])
                + self.axis * 0.027 * v[9]
                + self.side * 0.031 * v[10]
            )
            offset = arm[:, :3] - self.com
            arm[:, :3] += rot.apply(offset) - offset + shift
            arm[:, 3:7] = wxyz(rot * quat(arm[:, 3:7]))
            leave = smoothstep(ramp(t - b, 0.142 + 0.066 * v[11], 0.44 + 0.11 * v[12]))
            arm[:, :3] += leave[:, None] * n * 0.081 + after[:, None] * (
                v[13] * self.axis * 0.034 + v[14] * self.side * 0.041 + v[15] * n * 0.016
            )
            arm[:, 7:] = np.clip(arm[:, 7:] * (1 - after[:, None] * (0.26 + 0.25 * v[16])), lower, upper)
            q = controls.copy()
            q[:, h] = s.fixed_height(h, arm, -0.00186)
            return q, pool[index][3]

        times = np.arange(len(trace)) / 240
        first, last = goal.handling.window
        window = (times > first) & (times < last)
        if not window.any():
            return

        def score(r, u, p):
            x = r[:, o]
            grip, held, _, _ = support(goal, r, o, self.partner.mesh)
            _, high, _, _ = support(goal, r, goal.o, goal.tool)
            overlap = (held & high)[window]
            touch, slide, _ = tool.contact(r, p)
            inside = tool.engagement(r) if tool.rim_fit is not None else 0.0
            distance = norm(x[window, 7:10] - trace[window, o, 7:10]).mean()
            displacement = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
            twist = quat(x[-54:, 3:7]) * quat(x[0, 3:7]).inv()
            tilt = np.arccos(np.clip(twist.apply(n) @ n, -1, 1)).mean()
            angle = (quat(x[window, 3:7]) * quat(trace[window, o, 3:7]).inv()).magnitude().mean()
            load = np.max(uniform_filter1d(x[:, 10], 17))
            return (
                plan.quality(r, u, p)
                + 8 * min(1, touch / 0.34)
                + 5 * min(1, slide / 0.016)
                + 6 * min(1, inside / 0.38)
                + 11 * overlap.mean()
                + 6 * min(1, sustained(overlap, 240) / 1.33)
                + 6 * (x[-54:, 11] > 0.02).mean()
                - 7 * grip[-54:].mean()
                - 4 * ramp(displacement, 0.04, 0.092)
                - 7 * ramp(tilt, 0.16, 0.9)
                - 5 * ramp(stress(r, u), 0.029, 0.09)
                - 4 * np.log1p(max(0, load - 156) / 182)
                - 5 * angle
                - 53 * distance
                - 5 * ramp(x[0, 10], 6, 52)
            )

        reference = score(trace, wrists, pairs)
        population, explore = 24, 4
        half = population // 2
        grid = 2 * qmc.Sobol(17, seed=7648).random_base2(9) - 1
        grid[:population] = 0
        indices = np.arange(population) % min(len(pool), half)
        grid[:population, 0] = indices / max(1, len(pool) - 1) * 2 - 1
        grid[half:population, [7, 3, 8]] = [-0.57, -0.36, 0.3]
        grid[population * explore :: 2, 0] = 0
        widths = (1.0,) * explore + (0.77, 0.54, 0.34, 0.22, 0.15, 0.109, 0.072)
        widths += (0.041, 0.031, 0.023, 0.014, 0.009, 0.005, 0.003, 0.0017)
        best = improve(
            self.scene,
            grid,
            widths,
            population,
            make,
            score,
            reference + 2,
            explore=explore,
            count=14,
            parents=6,
            bound=1.18,
        )
        if not best or best[0] <= reference:
            return
        value, q, finger = best
        out = rollout(self.scene, q)
        if out is None or not plan.ready(*out) or not tool.ready(*out):
            return
        location = self.grip(q, *out[:2])
        if location is None or self.low + location * self.length <= self.neck + 0.01:
            return
        if out[0][0, o, 10] > self.weight or np.mean(out[0][-54:, o, 10] > 0.08 * self.weight) > 0.15:
            return
        mark = {"anchors": (self.ids[0], self.ids[finger]), "score": float(value)}
        yield q, mark, float(value - reference)


def grasp_receiver(goal, controls, marks, trace, wrists, pairs):
    from .balance import companion

    partner = companion(goal)
    if partner is None or goal.handling.receiver is None:
        return
    if any(path["held"] or not path["release"] for path in (goal.path, partner.path)):
        return
    if not all(goal.handling.home[o] for o in (goal.o, partner.object)):
        return
    tool = ToolGrasp(goal)
    if not tool.locate():
        return
    tool.rim_fit = tool.opening()
    probe = ReceiverGrasp(partner)
    if not probe.misplaced(controls, trace, wrists):
        return
    pool = probe.grasps()
    if not pool:
        return
    for q, mark, gain in probe.coordinate(controls, trace, wrists, pairs, tool, pool):
        yield q, {**marks, partner.hand: mark}, gain
