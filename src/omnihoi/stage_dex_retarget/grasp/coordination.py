import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import qmc

from .geometry import normalize, quat, wxyz
from .handling import sustained
from .lift import improve, rollout, rollouts, support
from .motion import norm, ramp
from .release import stress
from .search import clip_norm, qmix, smoothstep
from .sweep import descent, sweep, sweep_score
from .transport import horizontal


class Coordination:
    def __init__(self, pair):
        self.pair = pair
        self.goal = goal = pair.goal
        self.search = pair.search
        self.scene = pair.scene
        self.hand = goal.hands[0]
        self.best = None

    def quality(self, r, u, p):
        g, pair = self.goal, self.pair
        h = g.handling
        receiver = h.receiver
        score = pair.assessment(r, u, p)
        t = np.arange(len(r)) / 240
        a, b = h.window
        win = (t > a) & (t < b)
        _, high, _, _ = support(g, r, g.o, g.tool)
        _, held, _, _ = support(g, r, pair.object, pair.mesh)
        touch = high & win & (p[:, 0] > 0.03)
        length = np.minimum(0.5, p[touch, 1] / p[touch, 0]).sum() / 240
        stroke = min(1.0, touch.sum() / 27, length / 0.008)
        entry = 0.0
        if receiver is not None:
            level, distance = receiver.distances(r[::4, :, :3], r[::4, :, 3:7])
            active = (high & win)[::4]
            gap = np.hypot(np.maximum(distance - 0.8 * receiver.radius, 0.0), level)
            proximity = (np.exp(-gap.min(1) / 0.046) * active).sum() / 60
            score += 2.4 * min(1.0, proximity / 0.44)
            if receiver.insertion:
                near = ramp(0.88 * receiver.radius - distance, 0, 0.35 * receiver.radius)
                zone = near * ramp(-level, 0.004, 0.035) * ramp(level - receiver.bottom, -0.002, 0.003)
                inside = zone.max(1) * active
                entry = min(1.0, inside.sum() / 18)
                score += 12 * entry + 4 * min(1, (inside * touch[::4]).sum() / 8)
        x = r[:, pair.object]
        simultaneous = sustained(held & high, 240)
        overlap = min(1.0, simultaneous / 0.36, (held & win).sum() / max(1, 0.38 * win.sum()))
        score += 5 * stroke + 5 * overlap + 5 * min(overlap, max(stroke, entry))
        score -= 7 * ramp(descent(x, pair.n, pair.weight), 0.014, 0.043)
        score -= 4 * ramp(norm(r[-52:, g.o, 14:17]).mean(), 0.08, 0.19)
        if g.path["release"] and h.home[g.o]:
            score -= 10 * ramp(norm(r[-52:, g.o, 7:10].mean(0) - r[0, g.o, 7:10]), 0.068, 0.155)
        return float(score)

    def ready(self, r, u, p):
        g, pair = self.goal, self.pair
        _, high, _, _ = support(g, r, g.o, g.tool)
        _, held, _, _ = support(g, r, pair.object, pair.mesh)
        a, b = g.handling.window
        t = np.arange(len(r)) / 240
        win = (t > a) & (t < b)
        if not win.any() or sustained(held & high, 240) < 0.28 or held[win].mean() < 0.32:
            return False
        for obj in (g.o, pair.object):
            x = r[:, obj]
            if norm(x[-52:, 14:17]).mean() > 0.12 or descent(x, pair.n, g.handling.weight[obj]) > 0.032:
                return False
        if g.path["release"] and g.handling.home[g.o]:
            tool = r[:, g.o]
            near = norm(tool[-54:, 7:10].mean(0) - tool[0, 7:10])
            if near > 0.088 or (tool[-54:, 10] > 0.08 * g.handling.weight[g.o]).mean() > 0.14:
                return False
        if stress(r, u) > 0.12:
            return False
        receiver = g.handling.receiver
        if receiver is not None and receiver.insertion:
            engagement = receiver.engagement(r[::4, :, :3], r[::4, :, 3:7])
            duration = engagement * (high & win)[::4]
            if duration.sum() / 60 > 0.22:
                return True
            if np.count_nonzero(duration > 0.04) / 60 < 0.18:
                return False
        touch = high & (p[:, 0] > 0.03) & win
        length = np.minimum(0.5, p[touch, 1] / p[touch, 0]).sum() / 240
        return touch.sum() >= 25 and length > 0.006

    def rank(self, params, make):
        batch = [make(p) for p in params]
        results = rollouts(self.scene, [q for q, _ in batch])
        return [(self.accept(q, mark, trace), p) for p, (q, mark), trace in zip(params, batch, results)]

    def accept(self, q, mark, out):
        if out is None:
            return -np.inf
        value = self.quality(*out)
        if np.isfinite(value) and (self.best is None or value > self.best[0]):
            self.best = value, q, mark, out
        return value

    def solved(self):
        return self.best is not None and self.best[0] > 58.0 and self.ready(*self.best[-1])

    def match(self, q, trace, arms, flat=False):
        pair, s, t, g = self.pair, self.search, self.search.t, self.goal
        h, o = pair.hand, pair.object
        a, _ = g.handling.window
        start, end = s.paths[g.o]["span"]
        begin, _ = pair.path["span"]
        travel = smoothstep(ramp(t, start + 0.11, min(start + 0.57, a))) * smoothstep(
            ramp(end - t, 0.04, 0.48)
        )
        origin = trace[s.keys * 4, o]
        offsets = []
        for _, arm, mark in arms[:16]:
            base = q.copy()
            base[:, h] = arm
            result = rollout(self.scene, base)
            if result is None:
                continue
            value = self.quality(*result)
            if not np.isfinite(value):
                continue
            if self.best is None or value > self.best[0]:
                self.best = value, base, mark, result
            other = result[0][s.keys * 4, o]
            rot = quat(other[:, 3:7]) * quat(origin[:, 3:7]).inv()
            delta = clip_norm(other[:, 7:10] - origin[:, 7:10], 0.108)
            offsets.append((value, arm, mark, delta, clip_norm(rot.as_rotvec(), 0.76)))
        if not offsets or self.solved():
            return
        offsets.sort(key=lambda row: -row[0])
        off = q[:, self.hand, :3] - origin[:, 7:10]

        def make(params):
            i = int(np.clip(np.rint((params[0] + 1) * (len(offsets) - 1) * 0.5), 0, len(offsets) - 1))
            _, arm, mark, delta, rv = offsets[i]
            out = q.copy()
            out[:, h] = arm
            reach = travel * smoothstep(
                ramp(t, begin - 0.39 + params[1] * 0.27, begin + 0.35 + params[1] * 0.3)
            )
            turn = (0.35 + params[2] * 0.36) * reach
            rot = Rotation.from_rotvec(turn[:, None] * rv)
            shift = (1.0 + 0.47 * params[3]) * delta + params[4:7] * [0.026, 0.026, 0.03]
            out[:, self.hand, :3] += reach[:, None] * shift + rot.apply(off) - off
            out[:, self.hand, 3:7] = wxyz(rot * quat(q[:, self.hand, 3:7]))
            out[reach == 0, self.hand] = q[reach == 0, self.hand]
            out[:, self.hand] = s.fixed_height(self.hand, out[:, self.hand], -0.00185)
            return out, mark

        grid = 2 * qmc.Sobol(7, seed=1903 if flat else 1901).random_base2(8) - 1
        elite = []
        for i, width in enumerate((1.0, 1.0, 0.7, 0.53, 0.37, 0.24, 0.15, 0.07)):
            params = [
                np.clip((0 if i < 2 else elite[j % 6][1]) + x * width, -1.35, 1.35)
                for j, x in enumerate(grid[i * 32 : (i + 1) * 32])
            ]
            elite.extend(self.rank(params, make))
            elite.sort(key=lambda row: -row[0])
            del elite[12:]
            if flat and (i >= 3 or i >= 1 and self.best[0] > 42):
                break
            if self.solved() or i >= 2 and self.best[0] > 44 and self.best[0] - elite[-1][0] < 0.09:
                break

    def interact(self):
        if self.best is None or self.solved():
            return
        for distance in (0.27, 0.14):
            _, controls, mark, out = self.best
            sampler = sweep(self.goal, controls, out[0], reach=distance)
            scores = None
            while True:
                try:
                    batch = sampler.send(scores)
                except StopIteration:
                    break
                scores = []
                for q, trace in zip(batch, rollouts(self.scene, batch)):
                    scores.append(0.25 * self.accept(q, mark, trace))
                    if self.solved():
                        return
        self.maintain_contact()

    def maintain_contact(self):
        if self.best is None or self.solved():
            return
        _, controls, mark, (r, _, p) = self.best
        g, pair = self.goal, self.pair
        _, high, _, _ = support(g, r, g.o, g.tool)
        _, held, _, _ = support(g, r, pair.object, pair.mesh)
        a, b = g.handling.window
        time = np.arange(len(r)) / 240.0
        t = self.search.t
        active = (time >= a) & (time <= b) & high & held
        if sustained(active, 240) < 0.23:
            return
        hit = active & (p[:, 0] > 0.03)
        if hit.any():
            anchor = time[hit].mean()
        else:
            receiver = g.handling.receiver
            trace = r[self.search.keys * 4]
            height, radius = receiver.distances(trace[:, :, :3], trace[:, :, 3:7])
            gap = np.hypot(np.maximum(radius - 0.85 * receiver.radius, 0.0), height).min(1)
            gap = np.where(active[self.search.keys * 4], gap, np.inf)
            if gap.min() > 0.035:
                return
            anchor = t[np.argmin(gap)]
        edge = smoothstep(ramp(np.minimum(t - g.start, g.end - t), 0.11, 0.38))

        def make(params):
            center = anchor + 0.17 * params[0]
            width = 0.38 + 0.19 * params[1]
            pulse = smoothstep(ramp(width - abs(t - center), 0.0, 0.81 * width)) * edge
            shift = 0.012 * params[2:5] - g.n * 0.005
            slope = 0.016 * params[5:8]
            q = controls.copy()
            offset = (t - center) / width
            q[:, self.hand, :3] += pulse[:, None] * (shift + offset[:, None] * slope)
            return q

        grid = 2 * qmc.Sobol(8, seed=1067).random_base2(8) - 1.0
        elite = []
        for i, width in enumerate((1.0, 1.0, 0.73, 0.56, 0.41, 0.27, 0.18, 0.115, 0.067)):
            params = [
                d if i < 2 else np.clip(elite[j % 6][1] + width * d, -1.4, 1.4)
                for j, d in enumerate(grid[24 * i : 24 * (i + 1)])
            ]
            elite.extend(self.rank(params, lambda p: (make(p), mark)))
            elite.sort(key=lambda row: -row[0])
            del elite[10:]
            if self.solved():
                break

    def reach(self, q, trace, arms):
        pair, s, t, g = self.pair, self.search, self.search.t, self.goal
        h, o = pair.hand, pair.object
        n = g.n
        hand = self.hand
        a, b = g.handling.window
        start, end = s.paths[g.o]["span"]
        i, j = s.paths[g.o]["begin"], s.paths[g.o]["end"]
        tipref = trace[s.keys * 4, g.o]
        center, _ = g.handling.receiver.mouth(trace[s.keys * 4, :, :3], trace[s.keys * 4, :, 3:7])
        ref0 = np.median(center[(t > a) & (t < b)], axis=0)
        axis = normalize(horizontal(ref0 - tipref[i, 7:10], n))
        side = np.cross(n, axis)
        bodies = []
        for _, arm, mark in arms[:13]:
            tmp = s.wait.copy()
            tmp[:, h] = arm
            out = rollout(self.scene, tmp)
            if out is None:
                continue
            r, u, p = out
            contact, held, _, _ = support(g, r, o, pair.mesh)
            if held.mean() < 0.05:
                continue
            new, _ = g.handling.receiver.mouth(r[s.keys * 4, :, :3], r[s.keys * 4, :, 3:7])
            base = q.copy()
            base[:, h] = arm
            quality = (
                4 * held.mean()
                + min(1.0, held.sum() / 210)
                - 4 * ramp(np.max(norm(r[-30:, o, 14:17])), 0.07, 0.21)
                - 3 * ramp(stress(r, u), 0.06, 0.18)
            )
            delta = clip_norm(new - center, 0.157)
            self.accept(base, mark, rollout(self.scene, base))
            bodies.append((quality, base, mark, delta))
        bodies.sort(key=lambda z: -z[0])
        if not bodies:
            return
        t0 = t[i]
        t1 = t[j]
        edge = np.minimum(t - t0, t1 - t)

        def candidate(p):
            z = int(np.clip(round((p[0] + 1) * min(4, len(bodies) - 1) * 0.5), 0, len(bodies) - 1))
            _, base, mark, delta = bodies[z]
            w = base.copy()
            root = base[:, hand, :3]
            anchor = base[i, hand, :3]
            t_rise = ramp(t - t0, 0.014 + 0.068 * p[1], 0.312 + 0.135 * p[2])
            t_drop = ramp(t1 - t, 0.03 + 0.053 * p[3], 0.39 + 0.16 * p[4])
            rise = smoothstep(t_rise) * smoothstep(t_drop)
            through = smoothstep(ramp(edge, 0.185 + 0.065 * p[5], 0.67 + 0.148 * p[6]))
            envelope = smoothstep(ramp(np.minimum(t - a, b - t), -0.22, 0.44))
            wait = horizontal(root - anchor, n) * (1.0 - through)[:, None]
            position = root - wait * rise[:, None] * (0.48 + 0.47 * p[7])
            adjust = (
                rise * (0.097 + 0.074 * p[8])
                - through * (0.061 + 0.065 * p[9])
                - envelope * (0.041 + 0.046 * p[10])
            )
            position += adjust[:, None] * n + through[:, None] * (
                (1.0 + p[11] * 0.48) * delta + p[12] * axis * 0.038 + p[13] * side * 0.044
            )
            turn = Rotation.from_rotvec(
                through[:, None] * (p[14] * 0.35 * side + p[15] * 0.36 * axis + p[16] * 0.27 * n)
            )
            rel = root - tipref[:, 7:10]
            w[:, hand, :3] = position + turn.apply(rel) - rel
            w[:, hand, 3:7] = wxyz(turn * quat(q[:, hand, 3:7]))
            w[:, hand] = s.fixed_height(hand, w[:, hand], -0.00185)
            w[edge < 0.07, hand] = base[edge < 0.07, hand]
            return w, mark

        grid = 2 * qmc.Sobol(17, seed=8834).random_base2(9) - 1
        elite = []
        for j0, scale in enumerate(
            [1.0, 1.0, 0.73, 0.61, 0.45, 0.35, 0.27, 0.18, 0.11, 0.08, 0.046, 0.023]
        ):
            params = [
                w if j0 < 2 else np.clip(elite[k % 9][1] + scale * w, -1.33, 1.33)
                for k, w in enumerate(grid[j0 * 32 : 32 * (j0 + 1)])
            ]
            elite.extend(self.rank(params, candidate))
            elite.sort(key=lambda row: -row[0])
            del elite[14:]
            if self.solved():
                return

    def follow_lift(self):
        if self.best is None or self.ready(*self.best[-1]):
            return
        _, controls, mark, (trace, u, p) = self.best
        g, pair, s = self.goal, self.pair, self.search
        t, h, o, n = s.t, self.hand, pair.object, pair.n
        a, b = g.handling.window
        time = np.arange(len(trace)) / 240
        active = (time > a) & (time < b)
        touch = (p[:, 0] > 0.03) & active
        if not touch.any() or descent(trace[:, o], n, pair.weight) < 0.018:
            return
        single = controls.copy()
        single[:, h, :3] = [3.0, 3.0, 3.0]
        isolated = rollout(self.scene, single)
        if isolated is None:
            return
        _, held, _, rise = support(g, isolated[0], o, pair.mesh)
        if sustained(held & active, 240) < 0.32:
            return
        height = np.clip(rise[s.keys * 4], 0.0, 0.16)
        anchor = time[touch].mean()
        edge = smoothstep(ramp(np.minimum(t - g.start, g.end - t), 0.08, 0.38))

        def make(d):
            tau = t - (anchor + 0.122 * d[0])
            duration = np.where(tau < 0, 0.54 + 0.24 * d[1], 0.61 + 0.23 * d[2])
            reach = smoothstep(ramp(duration - abs(tau), 0, duration * (0.72 + 0.22 * d[3]))) * edge
            amount = (0.81 + 0.34 * d[4]) * height + 0.016 * d[5]
            delta = n * amount[:, None] + 0.019 * d[6:9] + tau[:, None] * (0.042 * d[9:12])
            q = controls.copy()
            q[:, h, :3] += reach[:, None] * delta
            return q, mark

        def evaluate(r, wrists, pairs):
            _, high, _, _ = support(g, r, g.o, g.tool)
            _, held, _, _ = support(g, r, o, pair.mesh)
            use = held & high & active
            hit = use & (pairs[:, 0] > 0.03)
            length = np.minimum(0.45, pairs[hit, 1] / pairs[hit, 0]).sum()
            stroke = min(1.0, hit.sum() / 34, length / 2.2)
            speed = norm(r[-52:, o, 14:17]).mean()
            drop = descent(r[:, o], n, pair.weight)
            value = self.quality(r, wrists, pairs) + 6 * stroke + 3 * use[active].mean()
            value -= 3 * ramp(drop, 0.008, 0.04) + 5 * ramp(speed, 0.025, 0.115)
            return value + 8 * self.ready(r, wrists, pairs)

        grid = 2 * qmc.Sobol(12, seed=8673).random_base2(8) - 1
        grid[:10] = 0.0
        grid[:10, 4] = (np.arange(10) - 4) * 0.2
        widths = (1.0, 1.0, 1.0, 0.68, 0.47, 0.31, 0.19, 0.117, 0.075, 0.041)
        best = improve(
            self.scene, grid, widths, 24, make, evaluate, 81, explore=3, count=10, parents=7, bound=1.34
        )
        if best is None or best[0] <= evaluate(trace, u, p):
            return
        result = rollout(self.scene, best[1])
        if result is not None and self.ready(*result):
            self.accept(best[1], mark, result)

    def follow_surface(self, q, trace, refine):
        g, pair, s = self.goal, self.pair, self.search
        receiver = g.handling.receiver
        if receiver is None or receiver.insertion:
            return
        a, b = g.handling.window
        _, tool, _, _ = support(g, trace, g.o, g.tool)
        _, held, _, _ = support(g, trace, pair.object, pair.mesh)
        steps = s.keys * 4
        t = s.t
        use = (t > a - 0.14) & (t < b + 0.14) & (held & tool)[steps]
        if use.sum() < 3:
            return
        x = trace[steps]
        pos, rot = x[:, :, :3], x[:, :, 3:7]
        mouth, axis = receiver.mouth(pos, rot)
        level, radius = receiver.distances(pos, rot)
        gap = level + np.maximum(radius - 0.78 * receiver.radius, 0.0) * 1.6
        tip = quat(rot[:, g.o]).apply(receiver.points[gap.argmin(1)]) + pos[:, g.o]
        delta = mouth - tip
        height = -np.sum(delta * axis, axis=1)
        lateral = delta + axis * height[:, None]
        dist = norm(lateral)
        reach = np.hypot(height, np.maximum(dist - 0.72 * receiver.radius, 0.0))
        reach = np.where(use & (dist < 1.04 * receiver.radius), reach, np.inf)
        if reach.min() > 0.036:
            return
        when = np.arange(len(trace)) / 240
        window = (when > a) & (when < b)
        anchor = t[reach.argmin()] if refine else t[reach < 0.05].mean()
        edge = smoothstep(ramp(np.minimum(t - g.start, g.end - t), 0.10, 0.44))
        depth = np.clip(max(receiver.depth, 0.42 * np.ptp(g.base @ receiver.axis)), 0.005, 0.055)
        drag = lateral * np.clip(1 - 0.65 * receiver.radius / np.maximum(1e-6, dist), 0, 0.47)[:, None]
        tangent = np.cross(axis, lateral) / np.maximum(0.01, dist)[:, None]

        def make(d):
            center = anchor + 0.29 * d[0]
            width = 0.75 + 0.34 * d[1]
            influence = smoothstep(ramp(width - abs(t - center), 0.0, 0.68 * width)) * edge
            speed = (t - center) / width
            down = (
                (0.80 + 0.42 * d[2]) * height
                + (0.91 + 0.65 * d[3]) * depth
                + 0.016 * d[4]
                + 0.024 * d[5] * speed
            )
            adjust = drag * (1.0 + 0.56 * d[6]) + 0.014 * (d[7] + d[8] * speed)[:, None] * tangent
            offset = adjust - axis * np.clip(down, -0.016, 0.069)[:, None]
            controls = q.copy()
            controls[:, self.hand, :3] += influence[:, None] * offset
            return controls, None

        def score(r, u, p):
            _, high, _, _ = support(g, r, g.o, g.tool)
            _, held, _, _ = support(g, r, pair.object, pair.mesh)
            active = high & held & window
            touch = active & (p[:, 0] > 0.035)
            distance = np.minimum(0.5, p[touch, 1] / p[touch, 0]).sum() / 240
            stroke = min(1.0, touch.sum() / 50, distance / 0.017)
            height, radius = receiver.distances(r[::4, :, :3], r[::4, :, 3:7])
            interior = receiver.interior(height, radius)
            inside = np.sum(interior.max(1) * active[::4]) / 60
            depth = (np.clip(-height, 0.0, 0.05) * interior).max(1)
            reach = np.sum(depth * active[::4]) / 60
            fall = descent(r[:, g.o], g.n, g.handling.weight[g.o])
            value = self.quality(r, u, p) + 10.0 * stroke + 3.0 * min(1.0, inside / 0.61)
            value += 4.0 * min(1.0, reach / 0.018) + 5.0 * self.ready(r, u, p)
            value += 0.8 * sweep_score(g, r, u, p)
            return value - 8 * ramp(fall, 0.009, 0.03) - 6 * ramp(stress(r, u), 0.02, 0.09)

        params = qmc.Sobol(9, seed=821).random_base2(8) * 2 - 1
        widths = (1.0, 1.0, 0.72, 0.51, 0.38, 0.24, 0.17, 0.10, 0.065, 0.043)
        best = improve(s.scene, params, widths, 21, make, score, 106.0, count=10, parents=6)
        if best is not None:
            return best[1]

    def settle(self, candidate, gain):
        out = rollout(self.scene, candidate)
        if out is None:
            return
        if self.ready(*out):
            yield candidate, float(gain)
            return
        initial = self.quality(*out)
        for refine in (False, True):
            updated = self.follow_surface(candidate, out[0], refine)
            if updated is None:
                return
            result = rollout(self.scene, updated)
            if result is None or self.quality(*result) <= self.quality(*out):
                return
            candidate, out = updated, result
            if self.ready(*out):
                yield candidate, float(gain + self.quality(*out) - initial)
                return

    def return_to_support(self, q, trace, u, p):
        g, pair, s = self.goal, self.pair, self.search
        t, h, o, n = s.t, pair.hand, pair.object, pair.n
        _, finish = g.handling.window
        if not g.handling.home[o] or t[-1] - finish < 0.4:
            return
        options = np.flatnonzero((t > finish - 0.11) & (t < t[-1] - 0.36))
        if not len(options):
            return
        pos = trace[s.keys * 4, o]
        low = pos[:, :3] @ n + (quat(pos[:, 3:7]).inv().apply(n) @ pair.mesh.T).min(1) - g.handling.floor
        k = options[np.argmin(abs(low[options] - 0.004) + 0.11 * abs(t[options] - (t[-1] - 0.57)))]
        center = pos[k, 7:10]
        arm = q[:, h]
        axis = normalize(horizontal(arm[k, :3] - center, n))
        side = np.cross(n, axis)
        lo, hi = s.fitter.ranges[h].T
        delta = horizontal(pos[0, 7:10] - center, n)
        start = pair.path["span"][0]
        path = PchipInterpolator(t, arm, axis=0)
        orient = Slerp(t, quat(arm[:, 3:7]))
        curl = np.r_[0.12, 0.34, 0.45, 0.0, np.tile([0.41, 0.54], 4)]

        def make(d):
            end = np.clip(t[k] + 0.16 * d[0], finish - 0.08, t[-1] - 0.389)
            tau = t - end
            blend = smoothstep(ramp(tau, -0.41 + 0.17 * d[1], 0.05 + 0.11 * d[2]))
            retreat = smoothstep(ramp(tau, 0.031 + 0.106 * d[3], 0.355 + 0.082 * d[4]))
            relax = smoothstep(ramp(tau, -0.15 + 0.094 * d[5], 0.115 + 0.127 * d[6]))
            ref = np.clip(start - (1.0 + 0.38 * d[7]) * tau, t[0], t[-1])
            target = path(ref)
            target[:, 3:7] = wxyz(orient(ref))
            target[:, :3] += 0.011 * d[8:11] - (0.56 + 0.48 * d[11]) * delta
            x = qmix(arm, target, blend)
            x[:, :3] += retreat[:, None] * (
                axis * (0.048 + 0.041 * d[12]) + side * 0.065 * d[13] + n * (0.043 + 0.043 * d[14])
            )
            gap = curl * (0.81 + 0.68 * d[15]) + 0.24 * d[16:]
            x[:, 7:] = np.clip(x[:, 7:] - relax[:, None] * gap, lo, hi)
            x = s.fixed_height(h, x, -0.00185)
            x[blend == 0] = arm[blend == 0]
            out = q.copy()
            out[:, h] = x
            return out, None

        def score(r, u, p):
            x = r[:, o]
            speed = norm(x[-54:, 14:17]).mean()
            load = (x[-54:, 10] > 0.08 * pair.weight).mean()
            drop = descent(x, n, pair.weight)
            dist = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
            value = (
                self.quality(r, u, p)
                - 6 * load
                - 6 * ramp(speed, 0.015, 0.115)
                - 6 * ramp(drop, 0.007, 0.035)
            )
            value -= 4 * ramp(dist, 0.028, 0.106) + 7 * ramp(stress(r, u), 0.04, 0.14)
            value -= 3 * ramp(x[-134:, 10], 120, 530).mean() + 1.2 * ramp(x[-134:, 10].max(), 285, 1250)
            return value

        grid = 2 * qmc.Sobol(28, seed=673).random_base2(8) - 1
        widths = (1.0, 1.0, 0.76, 0.59, 0.43, 0.27, 0.19, 0.115, 0.082, 0.052)
        best = improve(s.scene, grid, widths, 19, make, score, 64, count=12, parents=7)
        if best is None or best[0] < score(trace, u, p) + 0.5:
            return
        yield from self.settle(best[1], best[0] - score(trace, u, p))

    def set_down(self, q, trace, u, p):
        g, pair = self.goal, self.pair
        s, t, h = self.search, self.search.t, pair.hand
        o, n = pair.object, pair.n
        end = pair.path["end"]
        finish = int(240 * g.handling.window[1])
        if descent(trace[:, o], n, pair.weight) > 0.026:
            return
        if norm(trace[-52:, o, 14:17]).mean() < 0.1 and stress(trace[finish:], u[finish:]) < 0.06:
            return
        _, tool, _, _ = support(g, trace, g.o, g.tool)
        _, held, _, _ = support(g, trace, o, pair.mesh)
        if sustained(tool & held, 240) < 0.32:
            return
        if not pair.path["release"] or end >= len(t) - 1:
            yield from self.return_to_support(q, trace, u, p)
            return
        arm = q[:, h]
        direction = normalize(horizontal(arm[end, :3] - trace[s.keys[end] * 4, o, 7:10], n))
        side = np.cross(n, direction)
        lo, hi = s.fitter.ranges[h].T
        tau = t - t[end]
        curl = np.r_[0.09, 0.37, 0.24, 0.0, np.tile([0.34, 0.42], 4)]

        def make(d):
            near = smoothstep(ramp(tau, -0.47 + 0.18 * d[0], -0.02 + 0.12 * d[1]))
            leave = smoothstep(ramp(tau, -0.093 + 0.132 * d[2], 0.322 + 0.121 * d[3]))
            relax = smoothstep(ramp(tau, -0.153 + 0.127 * d[4], 0.078 + 0.112 * d[5]))
            shift = n * (0.009 + 0.014 * d[6]) + (0.012 * d[7]) * direction + 0.015 * d[8] * side
            drift = direction * (0.041 + 0.044 * d[9]) + n * (0.013 + 0.027 * d[10]) + 0.043 * d[11] * side
            controls = q.copy()
            out = controls[:, h]
            out[:, :3] += near[:, None] * shift + leave[:, None] * drift
            opening = curl * (0.86 + 0.67 * d[12]) + 0.205 * d[13:25]
            out[:, 7:] = np.clip(out[:, 7:] - relax[:, None] * opening * 0.63, lo, hi)
            out[:] = s.fixed_height(h, out, -0.0019)
            out[near == 0] = arm[near == 0]
            return controls, None

        def score(r, u, p):
            x = r[:, o]
            speed = norm(x[-54:, 14:17]).mean()
            load = (x[-54:, 10] > 0.08 * pair.weight).mean()
            drop = descent(x, n, pair.weight)
            distance = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
            cost = 6 * load + 5 * ramp(speed, 0.015, 0.13) + 4 * ramp(distance, 0.037, 0.119)
            cost += 6 * ramp(drop, 0.008, 0.032)
            cost += 5 * ramp(stress(r, u), 0.025, 0.13) + 3 * ramp(x[-155:, 10], 145, 560).mean()
            return self.quality(r, u, p) - cost

        grid = qmc.Sobol(25, seed=9433).random_base2(8) * 2 - 1
        widths = (1.0, 1.0, 0.67, 0.43, 0.28, 0.185, 0.12, 0.09, 0.057, 0.035)
        best = improve(s.scene, grid, widths, 18, make, score, 62, count=9, parents=7, bound=1.29)
        if best is None or best[0] < score(trace, u, p) + 0.5:
            return
        yield from self.settle(best[1], best[0] - score(trace, u, p))

    def lift_alone(self, choices):
        pair, s = self.pair, self.search
        h, o = pair.hand, pair.object
        a, b = self.goal.handling.window
        batch = []
        for _, arm, _ in choices:
            q = s.wait.copy()
            q[:, h] = arm
            batch.append(q)
        best = None
        for q, (_, _, mark), result in zip(batch, choices, rollouts(self.scene, batch)):
            if result is None:
                continue
            r, u, _ = result
            t = np.arange(len(r)) / 240
            working = (t >= a) & (t <= b)
            if not working.any():
                continue
            _, held, _, _ = support(self.goal, r, o, pair.mesh)
            duration = sustained(held, 240)
            x = r[:, o]
            fall = descent(x, pair.n, pair.weight)
            speed = norm(x[-48:, 14:17]).mean()
            distance = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
            score = 6 * held[working].mean() + 2 * min(1, duration / 0.65) + min(2, duration / 1.3)
            score -= 3 * ramp(fall, 0.015, 0.04) + 3 * ramp(stress(r, u), 0.035, 0.11)
            score -= 2 * ramp(speed, 0.04, 0.12) + 2 * ramp(distance, 0.075, 0.18)
            if np.isfinite(score) and (best is None or score > best[0]):
                best = score, q, mark, r
        return best

    def lift_first(self, choices, reference):
        from .side_grasp import side_grasp

        first = self.lift_alone(choices)
        if first is None:
            return
        adjusted = self.pair.adjust(first[1], first[2], seed=6404)
        refined = self.lift_alone(adjusted[:16]) if adjusted else None
        best = refined if refined and refined[0] > first[0] else first
        if best[0] < 1.0:
            return
        _, q, mark, r = best
        for candidate, anchors in side_grasp(self.goal, q, r, {self.pair.hand: mark}):
            self.accept(candidate, anchors, rollout(self.scene, candidate))
            self.maintain_contact()
            self.interact()
        if self.best is None:
            return
        score, candidate, anchors, out = self.best
        if not self.ready(*out):
            for settled, _ in self.set_down(candidate, *out):
                self.accept(settled, anchors, rollout(self.scene, settled))
            score, candidate, anchors, out = self.best
        if score > reference and self.ready(*out):
            yield candidate, anchors, float(score - reference)

    def plan(self, q, trace, marks):
        from .rim import edge_grasps, finger_grasps

        pair = self.pair
        obj = pair.object
        path = pair.path
        points = quat(path["initial"][3:]).apply(self.search.object_hull(obj))
        height = np.ptp(points @ pair.n)
        width = np.max(np.ptp(horizontal(points, pair.n), axis=0))
        mark = marks.get(pair.hand)
        if mark is not None:
            if height < 0.024:
                choices = pair.regrip(q, mark)
                if choices and choices[0][0] > 6.8:
                    self.match(q, trace, choices)
            else:
                choices = pair.adjust(q, mark, seed=6404)
                if choices and choices[0][0] > 4.5:
                    self.match(q, trace, choices)
            if self.best is not None:
                self.interact()
                if self.solved():
                    return
        if width > 0.125 and height < max(0.05, 0.38 * width):
            for direction in (-1, 1):
                choices = finger_grasps(pair, q, direction)
                if not choices or choices[0][0] < 4.5:
                    continue
                if len(choices) > 1 and choices[1][0] > 4.5:
                    self.match(q, trace, choices, flat=height < 0.18 * width)
                    self.interact()
                if self.solved():
                    return
                self.reach(q, trace, choices)
                self.interact()
                if self.solved():
                    return
        choices = edge_grasps(pair, q)
        if choices and choices[0][0] > 3.3:
            self.match(q, trace, choices)
            self.interact()
            if not self.solved():
                self.reach(q, trace, choices)
                self.interact()


def coordinate(goal, controls, marks, trace, wrists, pairs, pool):
    from .balance import companion

    pair = companion(goal)
    if pair is None or len(goal.hands) != 1 or goal.handling.receiver is None:
        return
    if min(np.ptp(pair.path["span"]), np.ptp(goal.path["span"])) < 0.65:
        return
    solver = Coordination(pair)
    ready = solver.ready(trace, wrists, pairs)
    if ready and not (pair.path["release"] and goal.handling.home[pair.object]):
        return
    for candidate, gain in solver.set_down(controls, trace, wrists, pairs):
        yield candidate, marks, gain
        return
    if ready:
        return
    reference = solver.quality(trace, wrists, pairs)
    solver.plan(controls, trace, marks)
    solver.follow_lift()
    if solver.best is None:
        if pair.hand not in marks and pool.get(pair.hand) and pair.path["release"]:
            yield from solver.lift_first(pool[pair.hand], reference)
        return
    score, candidate, mark, result = solver.best
    if not solver.ready(*result):
        for settled, _ in solver.set_down(candidate, *result):
            solver.accept(settled, mark, rollout(solver.scene, settled))
        score, candidate, mark, result = solver.best
    if score <= reference or mark is None:
        return
    anchors = {**marks, pair.hand: mark}
    if not goal.path["held"] and goal.path["release"] and not solver.ready(*result):
        from .side_grasp import side_grasp

        r, _, p = result
        if goal.handling.obstruction(r[:, :, :3], r[:, :, 3:7], p[:, 0], 240) >= 0.3:
            for q, updated in side_grasp(goal, candidate, r, anchors):
                retry = Coordination(pair)
                retry.accept(q, updated, rollout(solver.scene, q))
                retry.maintain_contact()
                if retry.solved() and retry.best[0] > score:
                    score, candidate, anchors, _ = retry.best
    yield candidate, anchors, float(score - reference)


def release_partner(goal, q, trace, wrists, pairs):
    from .balance import companion

    pair = companion(goal)
    if pair is None or not pair.path["release"] or not goal.handling.home[pair.object]:
        return
    s, n, o, h = goal.search, pair.n, pair.object, pair.hand
    end = pair.path["end"]
    tail = trace[-54:, o]
    if end >= len(s.t) - 1 or np.mean(tail[:, 10] > 0.08 * pair.weight) < 0.6:
        return
    if np.mean(tail[:, 11] > 0.015) > 0.3:
        return
    solver = Coordination(pair)
    if not solver.ready(trace, wrists, pairs):
        return
    arm = q[:, h]
    tool_weight = goal.handling.weight[goal.o]
    home = goal.path["release"] and goal.handling.home[goal.o]
    center = trace[s.keys[end] * 4, o, 7:10]
    outward = normalize(horizontal(arm[end, :3] - center, n))
    side = np.cross(n, outward)
    lo, hi = s.fitter.ranges[h].T
    start = s.keys[max(0, end - 7)] * 4

    def make(v):
        tau = s.t - (s.t[end] - 0.095 + 0.144 * v[0])
        settle = smoothstep(ramp(tau, -0.36 + 0.13 * v[1], 0.012 + 0.105 * v[2]))
        opening = smoothstep(ramp(tau, -0.185 + 0.1 * v[3], 0.053 + 0.11 * v[4]))
        retreat = smoothstep(ramp(tau, 0.009 + 0.095 * v[5], 0.291 + 0.127 * v[6]))
        angle = v[7] * outward * 0.131 + v[8] * side * 0.081 + v[9] * n * 0.19
        rotation = Rotation.from_rotvec(angle * settle[:, None])
        shift = 0.022 * v[10] * outward + 0.018 * v[11] * side - 0.013 * v[12] * n
        leave = outward * (0.051 + 0.069 * v[13]) + side * 0.08 * v[14] + (0.039 + 0.041 * v[15]) * n
        controls = q.copy()
        moved = controls[:, h]
        offset = arm[:, :3] - center
        moved[:, :3] += rotation.apply(offset) - offset + settle[:, None] * shift + retreat[:, None] * leave
        moved[:, 3:7] = wxyz(rotation * quat(arm[:, 3:7]))
        fraction = np.clip(0.40 + 0.38 * v[16] + 0.28 * v[17:], 0.025, 0.97)
        moved[:, 7:] = np.clip(arm[:, 7:] * (1.0 - opening[:, None] * fraction), lo, hi)
        moved[:] = s.fixed_height(h, moved, -0.002)
        unchanged = np.maximum(settle, opening) == 0
        moved[unchanged] = arm[unchanged]
        return controls, None

    def quality(r, u, p):
        x = r[:, o]
        last = x[-54:]
        tool = r[:, goal.o]
        speed = max(norm(last[:, 14:17]).mean(), norm(tool[-54:, 14:17]).mean())
        drop = max(descent(x, n, pair.weight), descent(tool, n, tool_weight))
        grip = np.mean(last[:, 10] > 0.08 * pair.weight)
        distance = 0.0
        if home:
            grip += np.mean(tool[-54:, 10] > 0.08 * tool_weight)
            distance = norm(tool[-54:, 7:10].mean(0) - tool[0, 7:10])
        delta = last[:, 7:10].mean(0) - x[0, 7:10]
        peak = max(uniform_filter1d(obj[start:, 10], 19).max() for obj in (x, tool))
        upright = (quat(last[:, 3:7]) * quat(x[0, 3:7]).inv()).apply(n) @ n
        tilt = np.arccos(np.clip(upright, -1, 1)).mean()
        return (
            4.5 * solver.ready(r, u, p)
            - 6 * ramp(distance, 0.054, 0.087)
            + 0.42 * solver.quality(r, u, p)
            + 7 * np.mean(last[:, 11] > 0.015)
            - 8 * grip
            - 6 * ramp(drop, 0.008, 0.033)
            - 7 * ramp(speed, 0.023, 0.111)
            - 4 * ramp(norm(delta), 0.03, 0.09)
            - 3.7 * np.log1p(max(0.0, peak - 120) / 230)
            - 4 * ramp(tilt, 0.05, 0.46)
            - 5 * ramp(abs(delta @ n), 0.003, 0.032)
            - 4 * ramp(last[:, 10].mean(), 0.067, 21)
        )

    grid = 2 * qmc.Sobol(17 + len(lo), seed=6172).random_base2(9) - 1
    widths = (1.0, 1.0, 0.73, 0.54, 0.33, 0.231, 0.125, 0.083, 0.06, 0.041)
    widths += (0.048, 0.033, 0.021, 0.014, 0.009, 0.006, 0.0035, 0.0022, 0.0014, 0.00091)
    best = improve(s.scene, grid, widths, 21, make, quality, 38, count=11, parents=7, bound=1.275)
    baseline = quality(trace, wrists, pairs)
    if not best or best[0] <= max(23, baseline + 1):
        return
    out = rollout(s.scene, best[1])
    if out is not None and solver.ready(*out):
        last = out[0][-54:, o]
        if np.mean((last[:, 10] < 0.08 * pair.weight) & (last[:, 11] > 0.015)) > 0.7:
            yield best[1], float(best[0] - baseline)
