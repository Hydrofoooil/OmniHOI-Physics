import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .cooperative import directions
from .geometry import normalize, quat, wxyz
from .handling import sustained
from .lift import LiftProbe, improve, rollout, rollouts, support
from .motion import norm, ramp
from .pinch import frame, samples
from .release import release, stress
from .search import smoothstep
from .support import smooth
from .sweep import descent, sweep_score
from .transport import Transfer, horizontal


class SideGrasp(LiftProbe):
    rim = False
    fingers = (2, 3)
    compression = (0.0008, 0.0026)
    seed = 6890
    clearance = -0.0033

    def sections(self, direction):
        cloud = self.local(self.cloud)
        low, high = np.quantile(cloud[:, 0], [0.01, 0.99])
        for x in np.linspace(max(0.24 * low, low + 0.026), high - 0.018, 55):
            section = cloud[abs(cloud[:, 0] - x) < 0.009]
            if len(section) < 22:
                continue
            left, right = np.quantile(section[:, 1], [0.012, 0.988])
            if 0.008 <= right - left <= 0.069:
                yield x, left, right, np.quantile(section[:, 2], 0.95)

    def opposing(self, pose, fingers):
        contact = self.fit.geometry(pose)
        normals = []
        for body in fingers:
            hits = np.flatnonzero((contact["bodies"] == body) & (contact["objects"] == self.object))
            if not len(hits):
                return False
            index = hits[0]
            gap = contact["dist"][index] - contact["margin"][index]
            normal = contact["normal"][index]
            if abs(gap) > 0.007 or abs(normal @ self.side) < 0.42:
                return False
            normals.append(normal)
        return normals[0] @ normals[1] <= -0.13

    def elevation(self, radius, height, rng):
        return radius + rng.uniform(-0.003, 0.001, len(height))

    def poses(self, rng, sections, poses, pads, finger):
        count = 100000
        x, left, right, height = sections[rng.integers(0, len(sections), count)].T
        sign = np.sign(rng.uniform(-1, 1, count))
        thumb = np.stack(
            [
                x + rng.uniform(-0.009, 0.009, count),
                np.where(sign > 0, right, left) + sign * (self.radii[0] - 0.001),
                self.elevation(self.radii[0], height, rng),
            ],
            axis=1,
        )
        other = np.stack(
            [
                x,
                np.where(sign > 0, left, right) - sign * (self.radii[finger] - 0.001),
                self.elevation(self.radii[finger], height, rng),
            ],
            axis=1,
        )
        size = norm(thumb - other)
        thumb = thumb @ self.basis + self.center
        other = other @ self.basis + self.center
        spread = norm(pads[:, 0] - pads[:, finger])
        order = np.argsort(spread)
        lo = np.searchsorted(spread[order], size - 0.005)
        hi = np.searchsorted(spread[order], size + 0.005)
        picked = rng.integers(lo, np.maximum(hi, lo + 1))
        ids = order[np.minimum(picked, len(order) - 1)]
        center = (pads[ids, 0] + pads[ids, finger]) * 0.5
        base = frame(pads[ids, 0] - pads[ids, finger], -center)
        axis = normalize(thumb - other)
        angle = rng.uniform(-1.23, 1.23, count)
        target = frame(axis, self.n + (0.1 if self.rim else 0.25) * self.axis)
        roll = Rotation.from_rotvec(axis * angle[:, None]).as_matrix()
        matrices = roll @ target @ base.transpose(0, 2, 1)
        pos = 0.5 * (thumb + other) - np.einsum("ijk,ik->ij", matrices, center)
        points = pads[ids] @ matrices.transpose(0, 2, 1) + pos[:, None]
        ground = points @ self.n - self.floor - self.radii
        ground[:, [0, finger]] = 0.03
        clearance = 0.023 if self.rim else 0.006
        valid = (hi > lo) & (ground.min(1) > clearance) & (pos @ self.n > self.floor + 0.053)
        location, center_weight, prior = (0.15, 0.35, 0.16) if self.rim else (0.32, 0.14, 0.24)
        score = (
            0.16 * norm(pos - np.median(self.hints, 0)[:3])
            + prior * abs(x - location * self.local(self.mark)[0])
            + center_weight * abs(x)
            + 0.001 * abs(angle)
            - 2.8 * height
            + 0.6 * abs(spread[ids] - size)
            + np.maximum(0.008 - ground.min(1), 0)
        )
        pool = np.flatnonzero(valid)
        chosen = []
        fingers = (self.ids[0], self.ids[finger])
        for i in pool[np.argsort(score[pool])[:1500]]:
            if len(chosen) >= (45 if self.rim else 72):
                break
            pose = poses[ids[i]].copy()
            pose[:3] = pos[i]
            pose[3:7] = wxyz(Rotation.from_matrix(matrices[i]))
            if any(norm(pose[:3] - q[:3]) < 0.009 and norm(pose[7:] - q[7:]) < 0.43 for q in chosen):
                continue
            pose = self.clear(pose)
            if self.opposing(pose, fingers):
                chosen.append(pose)
                yield pose, fingers

    def grasps(self, direction=1):
        sections = np.array(list(self.sections(direction)))
        if not len(sections):
            return []
        rng = np.random.default_rng(self.seed)
        shapes, pads = samples(self.fit, self.hand, self.hints, 8400, rng)
        choices = []
        for finger in self.fingers:
            for pose, links in self.poses(rng, sections, shapes, pads, finger):
                for depth in self.compression:
                    closed, loss = self.fit.approach(
                        pose, self.object, links, compression=depth, iterations=9
                    )
                    if loss > 4e-5:
                        continue
                    closed[:3] -= (0.0012 if self.rim else 0.0039) * self.n
                    closed = self.clear(closed)
                    for opening in (7, 15):
                        opened = self.fit.spread(closed, self.object, links, opening)
                        opened[:3] += self.clearance * self.n
                        opened = self.clear(opened)
                        value = self.trial(closed, opened)
                        choices.append((value, closed, opened, finger))
                        if value > 6.9:
                            break
        return sorted(choices, key=lambda item: -item[0])[:28]

    def selections(self, q, choices):
        t, n, h = self.search.t, self.n, self.hand
        a, b = self.path["span"]
        move = smoothstep(ramp(t - a, 0.045, 0.41)) * smoothstep(ramp(b - t, 0.04, 0.49))
        pool = []
        for _, closed, opened, finger in choices:
            for variant in range(3):
                arm = self.approach(closed, opened, advance=variant == 1)
                arm[:, :3] += move[:, None] * n * 0.098
                if variant == 2:
                    lower = smoothstep(ramp(t - a, -0.31, -0.09)) * smoothstep(ramp(b - t, -0.24, -0.04))
                    arm[:, :3] -= lower[:, None] * n * 0.0015
                    arm = self.search.fixed_height(h, arm, -0.002)
                controls = q.copy()
                controls[:, h] = arm
                value, _, _ = self.probe(controls, a + 0.2, a + 1.21)
                pool.append((value, controls, finger))
                if value > 6.6:
                    break
            if sum(row[0] > 6.4 for row in pool) >= 5:
                break
        return sorted(pool, key=lambda row: -row[0])[:10]

    def transport(self, goal, q, trace, choices):
        s, n, t, h = self.search, self.n, self.search.t, self.hand
        g, j = self.begin, self.path["end"]
        tr = Transfer(goal, trace)
        span = self.path["span"][1] - self.path["span"][0]
        active = goal.handling.window

        def score(r, u, pairs):
            value = sweep_score(goal, r, u, pairs)
            contact, held, _, _ = support(goal, r, goal.o, self.hull)
            age = sustained(held, 240)
            times = np.arange(len(r)) / 240
            window = (times > active[0]) & (times < active[1])
            touch = contact & (pairs[:, 0] > 0.03) & window
            travel = np.minimum(0.5, pairs[touch, 1] / pairs[touch, 0]).sum() / 240
            value += 4 * min(1, touch.sum() / (240 * 0.23)) + 3 * min(1, travel / 0.012)
            value += 2 * min(1, 1.52 * age / span) + 2 * ramp(age / span, 0.5, 0.9)
            value -= 2 * max(0.0, contact[-54:].mean() - 0.05)
            if goal.j in goal.handling.moving:
                x = r[:, goal.j]
                _, partner, _, _ = support(goal, r, goal.j, goal.base)
                shift = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
                drop = descent(x, n, goal.handling.weight[goal.j])
                value += 6 * min(1.0, sustained(partner, 240) / 0.43) + 3 * partner[window].mean()
                value -= 7 * ramp(drop, 0.01, 0.04) + 3 * ramp(shift, 0.08, 0.17)
            return value

        ranked = []
        for value, controls, finger in self.selections(q, choices):
            if value < 2:
                break
            output = rollout(self.scene, controls)
            if output is not None:
                ranked.append((score(*output), controls[:, h], finger))
        if not ranked:
            return None
        ranked.sort(key=lambda row: -row[0])
        rise = t - t[g]
        edge = np.minimum(rise, t[j] - t)
        base = quat(self.start[3:7])
        tool = base.apply(self.hull) + self.start[:3] - self.com
        diff = tr.receiver - self.com
        center = np.median(diff[edge > 0.82], axis=0) if max(edge) > 0.82 else np.median(diff, axis=0)
        yaw = np.clip((quat(tr.reference[:, 3:7]) * base.inv()).as_rotvec() @ n, -0.85, 0.85)
        toward = self.axis if self.axis @ center < 0 else -self.axis
        lateral = normalize(np.cross(n, toward))
        rest = horizontal(tr.rest - self.start[:3], n)
        lo, hi = self.fit.ranges[h].T

        def make(p):
            rank = int(np.clip(np.rint((p[0] + 1) * 0.5 * (len(ranked) - 1)), 0, len(ranked) - 1))
            _, arm, finger = ranked[rank]
            sign = 1 if p[2] > -0.51 else -1
            incline = 0.37 + p[1] * 0.34
            peak = t[g] + tr.span * (0.50 + 0.12 * p[3])
            width = tr.span * (0.225 + 0.09 * p[4])
            touch = smoothstep(ramp(width - abs(t - peak), 0.0, 0.87 * width))
            lift = smoothstep(ramp(edge, 0.03, 0.525 + 0.12 * p[8]))
            carry = smoothstep(ramp(edge, 0.235 + 0.084 * p[8], min(1.25 + 0.28 * p[9], 0.42 * tr.span)))
            tilt = Rotation.from_rotvec(carry[:, None] * np.cross(toward * sign, n) * incline)
            turn = Rotation.from_rotvec(carry[:, None] * n * (0.48 * yaw + 0.42 * p[10])[:, None])
            rot = tilt * turn
            height = tool @ rot.as_matrix().transpose(0, 2, 1) @ n
            bottom = height[np.argmin(abs(t - peak))]
            target = tool[bottom < bottom.min() + 0.006].mean(0)
            gap = (0.047 + p[6] * 0.021) - (0.057 + p[7] * 0.039) * touch
            receiver = tr.receiver + (0.52 + 0.74 * p[11]) * tr.sweep
            offset = (0.014 + p[5] * 0.39 * tr.radius) * toward + p[12] * 0.56 * tr.radius * lateral
            dest = receiver + offset - self.com - rot.apply(target)
            delta = (
                horizontal(dest, n) * carry[:, None]
                + ((diff @ n + gap - height.min(1)) * lift)[:, None] * n
            )
            delta += rest * smoothstep(ramp(rise / tr.span, 0.21, 0.77))[:, None] * (1.0 - carry[:, None])
            out = q.copy()
            moved = out[:, h]
            moved[:, :3] = self.com + delta + rot.apply(arm[g, :3] - self.com)
            moved[:, 3:7] = wxyz(rot * quat(arm[g, 3:7]))
            moved[:, 7:] = np.clip(arm[g, 7:] + lift[:, None] * p[13:] * 0.005, lo, hi)
            moved[: g + 1] = arm[: g + 1]
            moved[j:] = arm[j:]
            out[:, h] = s.fixed_height(h, moved, -0.00185)
            return out, finger

        grid = qmc.Sobol(25, seed=3390).random_base2(9) * 2 - 1
        widths = (1.0, 1.0, 1.0, 0.72, 0.46, 0.32, 0.21, 0.135, 0.09, 0.055, 0.037)
        target = 42 if goal.j in goal.handling.moving else 33
        return improve(self.scene, grid, widths, 32, make, score, target, explore=3, count=7, bound=1.2)

    def pairs(self, q, choices):
        s, h, o = self.search, self.hand, self.object
        t, n, axis = s.t, self.n, self.axis
        reflect, joint, signs = directions(s, o)
        ends = self.cloud @ axis
        center = self.center + axis * ((ends.max() + ends.min()) * 0.5 - self.center @ axis)
        flip = np.eye(3) - 2.0 * np.outer(axis, axis)

        def mirror(pose):
            other = pose.copy()
            other[:3] = center + flip @ (pose[:3] - center)
            other[3:7] = wxyz(Rotation.from_matrix(flip @ quat(pose[3:7]).as_matrix() @ reflect))
            other[7:] = joint[1 - h] + signs * (pose[7:] - joint[h])
            return other

        s.pose_at(h, o, self.begin, self.start)
        first = t[self.begin]
        lift = smoothstep(ramp(t - first, 0.03, 0.5))
        pool = []
        for _, closed, opened, finger in choices:
            pads = self.fit.pad_centers(closed)[[0, finger]]
            for distance in (0.086, 0.054, 0.112, 0.136):
                shift = axis * (distance - (pads.mean(0) - center) @ axis)
                pose, pre = closed.copy(), opened.copy()
                pose[:3] += shift
                pre[:3] += shift
                controls = q.copy()
                controls[:, h] = self.approach(pose, pre)
                controls[:, 1 - h] = self.approach(mirror(pose), mirror(pre))
                trial = controls.copy()
                trial[:, :, :3] += lift[:, None, None] * n * 0.075
                value, r, u = self.probe(trial, first + 0.15, first + 0.96)
                if r is None:
                    continue
                shared = np.all(u[:, :, 10] > 0.11, 1) & (r[:, o, 11] < 0.01)
                pool.append((value + 2.6 * shared.mean(), controls, finger))
            if sum(row[0] > 9 for row in pool) > 3:
                break
        return sorted(pool, key=lambda row: -row[0])[:5]

    def together(self, goal, q, trace, choices):
        t, n, h, o = self.search.t, self.n, self.hand, self.object
        pool = self.pairs(q, choices)
        if not pool:
            return None
        g, j = self.begin, self.path["end"]
        edge = np.minimum(t - t[g], t[j] - t)
        toward = horizontal(trace[0, goal.j, 7:10] - self.com, n)
        observed = quat(self.path["observed"][:, 3:7])
        yaw = np.median((observed * observed[0].inv()).as_rotvec() @ n)
        a, b = goal.handling.window

        def make(p):
            rank = int(np.clip(np.rint((p[0] + 1) * 2.0), 0, len(pool) - 1))
            _, controls, finger = pool[rank]
            out = controls.copy()
            lift = smoothstep(ramp(edge, 0.03, 0.5))
            travel = smoothstep(ramp(edge, 0.22 + 0.16 * p[4], 1.06 + 0.29 * p[5]))
            pivot = smoothstep(ramp(edge, 0.31 + 0.24 * p[6], 1.22 + 0.34 * p[7]))
            angle = (0.61 + 0.64 * p[2]) * pivot * (1 if yaw >= 0 else -1)
            delta = (
                travel[:, None]
                * ((0.66 + p[1] * 0.36) * toward + 0.042 * p[3] * np.cross(n, normalize(toward)))
                + lift[:, None] * (0.074 + 0.016 * p[8]) * n
            )
            rot = Rotation.from_rotvec(angle[:, None] * n)
            for hand in (h, 1 - h):
                offset = controls[g, hand, :3] - self.com
                sign = 1 if hand == h else -1
                tension = (self.axis * p[9] + n * p[10] + self.side * p[11]) * 0.002 * sign
                out[:, hand, :3] += delta + rot.apply(offset) - offset + tension * lift[:, None]
                out[:, hand, 3:7] = wxyz(rot * quat(controls[:, hand, 3:7]))
            out[: g + 1] = controls[: g + 1]
            out[j:] = controls[j:]
            return out, finger

        def score(r, u, pairs):
            x = r[:, o]
            times = np.arange(len(r)) / 240
            active = (times > a) & (times < b)
            axis = (quat(x[:, 3:7]) * quat(x[0, 3:7]).inv()).as_rotvec() @ n
            dual = np.all(u[:, :, 10] > 0.10, 1) & (x[:, 11] < 0.04)
            travel = x[:, 7:10] - x[0, 7:10]
            forward = travel @ normalize(toward)
            movement = ramp(forward, 0.008, 0.068) * ramp(0.113 - travel @ n, 0.0, 0.05)
            both = dual[active].mean()
            action = (dual[active] * movement[active]).mean()
            turn = (dual[active] * np.abs(axis[active]).clip(0, 1.32)).mean() / 1.32
            _, coverage, landing, _ = goal.handling.consistency(
                r[::4, :, :3], r[::4, :, 3:7], r[::4, :, 7:10], r[::4, :, 10], 60
            )
            contact, held, _, _ = support(goal, r, o, self.hull)
            fall = max(release(goal, r)[1], descent(x, n, self.weight))
            return (
                9 * both
                + 5 * action
                + 3 * turn
                + 5 * coverage
                + 5 * landing
                + 2.3 * min(1, sustained(held, 240) / 2.6)
                + 2.6 * min(1, dual.sum() / 480)
                - 10 * ramp(fall, 0.015, 0.045)
                - 12 * ramp(stress(r, u), 0.03, 0.17)
                - 4 * contact[-54:].mean()
            )

        grid = 2 * qmc.Sobol(12, seed=2348).random_base2(9) - 1
        widths = (1.0, 1.0, 0.69, 0.54, 0.32, 0.22, 0.15, 0.09, 0.05, 0.03)
        return improve(self.scene, grid, widths, 28, make, score, 30)


class RimGrasp(SideGrasp):
    rim = True
    fingers = (1, 2)
    compression = (0.00145, 0.00349)
    seed = 4765

    def __init__(self, search, h, o):
        super().__init__(search, h, o)
        self.tall = np.ptp(self.cloud @ self.n) > 0.06
        self.clearance = 0.014

    def elevation(self, radius, height, rng):
        z = height - 0.019 if self.tall else 0.72 * height
        return np.maximum(radius + 0.002, z) + rng.uniform(-0.004, 0.002, len(height))

    def sections(self, direction):
        points = self.local(self.cloud)
        low, high = np.quantile(points[:, 0], [0.01, 0.99])
        extent = direction * points[:, 1]
        limit = np.quantile(extent, 0.98)
        width = 0.3 * (high - low)
        for x in np.linspace(-width, width, 45):
            section = abs(points[:, 0] - x) < 0.012
            outside = section & (extent > 0.72 * limit)
            if outside.sum() < 5:
                continue
            height = np.quantile(points[outside, 2], 0.94)
            top = points[section & (extent > 0.67 * limit) & (points[:, 2] > 0.64 * height)]
            if len(top) < 5:
                continue
            left, right = np.quantile(top[:, 1], [0.035, 0.965])
            if right - left <= (0.053 if self.tall else 0.038):
                yield x, left, right, height


def side_grasp(goal, q, trace, anchors, max_height=0.045):
    s, o = goal.search, goal.o
    if goal.j is None or o not in s.paths:
        return
    path = s.paths[o]
    if path["span"][1] - path["span"][0] < 1.2 or not path["release"]:
        return
    start = path["initial"]
    cloud = quat(start[3:]).apply(s.object_hull(o))
    if np.ptp(cloud @ s.n) > max_height:
        return
    hands = [h for h, i in s.owners if i == o]
    if not hands:
        return
    grasp = SideGrasp(s, hands[0], o)
    choices = grasp.grasps()
    if not choices:
        return
    move = grasp.together if s.scene.cooperative else grasp.transport
    result = move(goal, q, trace, choices)
    if result is None:
        return
    value, controls, finger = result
    marks = anchors.copy()
    for hand in hands:
        pads = list(s.fitter.pads[hand].values())
        links = (int(pads[0][0]), int(pads[finger][0]))
        marks[hand] = {"anchors": links, "score": value}
    yield controls, marks


def steady_receiver(goal, q, trace, wrists, pairs, anchors):
    f, s, o, j = goal.handling, goal.search, goal.o, goal.j
    receiver = f.receiver
    if j is None or j in f.moving or receiver is None:
        return
    if goal.path["held"] or not goal.path["release"] or not f.home[o]:
        return

    def tilt(r):
        normal = quat(r[::4, j, 3:7]).apply(receiver.axis)
        return float(np.quantile(1.0 - normal @ goal.n, 0.9))

    time = np.arange(len(trace)) / 240
    active = (time > f.window[0]) & (time < f.window[1])
    if not active.any():
        return

    def control(r):
        _, held, _, _ = support(goal, r, o, goal.tool)
        return float(held[active].mean())

    def compression(r):
        load = uniform_filter1d(r[:, o, 10], 31)
        return float(ramp(load, 180, 680).sum() / 240)

    if tilt(trace) < 0.12 and control(trace) > 0.41 and compression(trace) < 0.28:
        return

    def score(r, u, p):
        x = r[:, o]
        speed = norm(x[-54:, 14:17]).mean()
        displacement = norm(r[:, j, 7:10] - r[0, j, 7:10])
        return (
            sweep_score(goal, r, u, p)
            + 7 * ramp(control(r), 0.18, 0.76)
            - 5 * compression(r)
            - 9 * ramp(tilt(r), 0.05, 0.32)
            - 4 * ramp(np.quantile(displacement, 0.8), 0.028, 0.095)
            - 4 * ramp(speed, 0.035, 0.12)
        )

    reference = score(trace, wrists, pairs)
    for candidate, marks in side_grasp(goal, q, s.passive, anchors, max_height=0.09):
        result = rollout(s.scene, candidate)
        if result is None:
            continue
        value = score(*result)
        if value > reference and tilt(result[0]) < 0.12 and control(result[0]) > 0.45:
            yield candidate, marks, float(value - reference)


def opposed_carry(goal, controls, trace, anchors):
    s, o, path = goal.search, goal.o, goal.path
    if path is None or path["held"] or not path["release"] or not goal.handling.home[o]:
        return
    hands = [h for h, target in s.owners if target == o]
    if len(hands) != 1:
        return
    h = hands[0]
    hull = s.object_hull(o)
    weight = goal.handling.weight[o]
    a, b = goal.handling.window
    t = np.arange(len(trace)) / 240
    active = (t > a) & (t < b)
    if not active.any():
        return
    _, held, _, rise = support(goal, trace, o, hull)
    if held[active].mean() < 0.75 or np.mean(trace[held, o, 13] > 0.08 * weight) >= 0.6:
        return
    grasp = SideGrasp(s, h, o)
    pool = [item for item in grasp.selections(controls, grasp.grasps()) if item[0] >= 2]
    if not pool:
        return
    start, end = path["span"]
    blend = smoothstep(ramp(np.minimum(s.t - start, end - s.t), 0.08, 0.47))
    reference = trace[:, o, 7:10]
    keys = s.keys * 4
    motion = np.column_stack([reference[keys] - reference[0], trace[keys, o, 3:7]])
    offset = horizontal(smooth(motion, s.t, 0.14)[:, :3], goal.n)
    offset += max(0.0, np.quantile(rise[held], 0.85) - 0.1) * goal.n
    trials = []
    for _, seed, finger in pool:
        q = seed.copy()
        q[:, h, :3] += offset * blend[:, None]
        trials.append((q, finger))
    best = None
    for (q, finger), result in zip(trials, rollouts(s.scene, [q for q, _ in trials])):
        if result is None:
            continue
        r, u, _ = result
        x = r[:, o]
        grip, carry, _, _ = support(goal, r, o, hull)
        opposed = carry & (x[:, 13] > 0.08 * weight)
        error = norm(x[:, 7:10] - reference)
        rest = norm(x[-48:, 7:10].mean(0) - reference[0])
        if opposed[active].mean() < 0.85 or error[active].mean() > 0.04 or rest > 0.035:
            continue
        if grip[-48:].mean() > 0.1 or norm(x[-48:, 14:17]).mean() > 0.04:
            continue
        if descent(x, goal.n, weight) > 0.018 or stress(r, u) > 0.045:
            continue
        score = 10 * opposed[active].mean() + 2 * opposed.sum() / 240
        score += 5 * np.exp(-error[active] / 0.056).mean() - 4 * rest / 0.045
        score -= 0.02 * np.quantile(x[active, 10], 0.85)
        if best is None or score > best[0]:
            best = score, q, finger
    if best is not None and best[0] > 0:
        score, q, finger = best
        marks = anchors.copy()
        marks[h] = {"anchors": (grasp.ids[0], grasp.ids[finger]), "score": float(score)}
        yield q, marks, float(score)


def pass_over(goal, trace, wrists):
    s, f, n = goal.search, goal.handling, goal.n
    o, j = goal.o, goal.j
    path = goal.path
    if j is None or j in f.moving or path is None or path["held"] or not path["release"] or not f.home[o]:
        return
    start, end = path["span"]
    hands = [h for h, k in s.owners if k == o]
    if len(hands) != 1 or end - start < 1.35:
        return
    h, t = hands[0], s.t
    receiver, item = trace[0, j], trace[0, o]
    hull, base = s.object_hull(o), s.object_hull(j)
    if np.ptp(quat(item[3:7]).apply(hull) @ n) > 0.045:
        return
    roof = receiver[:3] @ n + (quat(receiver[3:7]).apply(base) @ n).max() - f.floor
    delta = horizontal(receiver[7:10] - item[7:10], n)
    observed = path["observed"][:, :3]
    reach = norm(horizontal(observed - receiver[7:10], n))
    radius = np.max(norm(horizontal(quat(receiver[3:7]).apply(base), n)))
    approach = np.minimum(0.74 * norm(delta), radius + 0.06)
    if norm(delta) < 0.065 or not np.any((reach < approach) & (observed @ n > f.floor + roof - 0.032)):
        return
    axis = normalize(delta)
    side = np.cross(n, axis)
    a, b = f.window
    time = np.arange(len(trace)) / 240
    active = (time > a) & (time < b)
    if not active.any():
        return
    edge = np.minimum(t - start, end - t)

    def score(r, u, pairs):
        x, z = r[:, o], r[:, j]
        contact, held, bottom, _ = support(goal, r, o, hull)
        height = z[:, :3] @ n + (quat(z[:, 3:7]).inv().apply(n) @ base.T).max(1) - f.floor
        radial = norm(horizontal(x[:, 7:10] - z[:, 7:10], n))
        alignment = (1 - ramp(radial, 0.014, 0.078)) * (
            1 - ramp(abs(bottom - height - 0.016), 0.011, 0.074)
        )
        near = (alignment * held)[active]
        drop = descent(x, n, f.weight[o])
        landing = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
        slide = norm(z[:, 7:10] - z[0, 7:10]).max()
        value = 7 * held[active].mean() + 4 * min(1.0, sustained(held, 240) / (0.82 * (end - start)))
        value += 11 * near.mean() + 4 * min(1.0, near.sum() / 100)
        value -= 6 * ramp(drop, 0.009, 0.034) + 7 * ramp(landing, 0.032, 0.099)
        value -= 4 * contact[-54:].mean() + 7 * ramp(stress(r, u), 0.028, 0.147)
        value -= 4 * ramp(slide, 0.015, 0.049) + 4 * ramp(norm(x[-54:, 14:17]).mean(), 0.046, 0.156)
        return value

    reference = score(trace, wrists, None)
    if reference >= 21:
        return
    for reverse in (False, True):
        grasp = SideGrasp(s, h, o, reverse=reverse)
        arms = grasp.selections(s.idle, grasp.grasps())[:3]
        if arms and arms[0][0] >= 3:
            break
    else:
        return

    def make(p):
        index = int(np.clip(np.rint((p[0] + 1) * (len(arms) - 1) * 0.5), 0, len(arms) - 1))
        _, controls, finger = arms[index]
        move = smoothstep(ramp(t - start, 0.193 + 0.095 * p[1], 0.867 + 0.246 * p[2]))
        move *= smoothstep(ramp(end - t, 0.177 + 0.102 * p[3], 0.924 + 0.216 * p[4]))
        rise = roof + 0.042 + 0.021 * p[5] - 0.098
        travel = move[:, None] * (delta + 0.022 * p[6] * axis + 0.043 * p[7] * side)
        lift = smoothstep(ramp(edge, 0.091, 0.41)) * (rise + 0.006 * p[8]) - move * (0.025 + 0.018 * p[9])
        pulse = np.clip((t - 0.5 * (a + b)) / (b - a), -1.0, 1.0) * move
        travel += pulse[:, None] * (0.042 * p[10] * side + 0.025 * p[11] * axis)
        out = controls.copy()
        out[:, h, :3] += travel + lift[:, None] * n
        return out, finger

    grid = qmc.Sobol(12, seed=4582).random_base2(8) * 2 - 1
    widths = (1.0, 1.0, 0.71, 0.46, 0.34, 0.214, 0.128, 0.079, 0.055, 0.031)
    result = improve(s.scene, grid, widths, 18, make, score, 22.0, count=6, bound=1.26, parents=6)
    if result and result[0] > max(16.0, reference + 0.25):
        value, q, finger = result
        links = int(grasp.ids[0]), int(grasp.ids[finger])
        yield q, {h: {"anchors": links, "score": value}}, float(value - reference)
