import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import normalize, quat, wxyz
from .handling import sustained
from .lift import rollout, rollouts, support
from .motion import norm, ramp
from .release import release, stress
from .search import smoothstep
from .sweep import descent
from .transport import Transfer


def companion(goal):
    if goal.j is None or goal.j not in goal.handling.moving or goal.search.scene.cooperative:
        return None
    for hand, obj in goal.search.owners:
        if obj == goal.j:
            return Balance(goal, hand)
    return None


class Balance:
    def __init__(self, goal, hand):
        self.goal = goal
        self.search = goal.search
        self.hand = hand
        self.object = goal.j
        self.n = goal.n
        self.mesh = goal.base
        self.weight = goal.handling.weight[goal.j]
        self.floor = goal.handling.floor
        self.path = self.search.paths[self.object]
        self.scene = self.search.scene

    def lift_quality(self, q, first, end):
        return self.lift_score(rollout(self.scene, q, end), first)

    def lift_score(self, result, first):
        if result is None:
            return -np.inf
        r, u, _ = result
        x = r[round(first * 240) :: 3, self.object]
        if len(x) < 5:
            return -np.inf
        p = x[:, 7:10] - r[0, self.object, 7:10]
        up = p @ self.n
        z = x[:, :3] @ self.n + (quat(x[:, 3:7]).inv().apply(self.n) @ self.mesh.T).min(1) - self.floor
        grip = (x[:, 10] > 0.08 * self.weight) & (
            (x[:, 13] > 0.08 * self.weight) | (x[:, 12] > 0.24 * self.weight) | (x[:, 11] < 0.012)
        )
        gain = grip * ramp(up, 0.005, 0.044)
        value = 0.9 * grip + gain * (
            1.25 + 1.1 * (x[:, 11] < 0.01) + 1.5 * ramp(z, 0.001, 0.005) + 1.35 * ramp(z, 0.002, 0.022)
        )
        value += gain * np.exp(-norm(p - up[:, None] * self.n) / 0.068)
        overload = ramp(u[:, self.hand, 8], 520, 1300)
        return float(
            0.64 * value.mean()
            + 0.36 * value[-26:].mean()
            - 23 * overload.mean()
            - 4 * np.mean(ramp(x[:, 18], 0.005, 0.015))
        )

    def adjust(self, controls, mark, seed=6391):
        s, h, o, t, n = self.search, self.hand, self.object, self.search.t, self.n
        a, b = self.path["span"]
        g = self.path["begin"]
        start = self.path["initial"]
        arm = controls[:, h]
        end = (round(min(b, a + 1.65) * 240) + 1) / 240
        blend = smoothstep(ramp(t - a, -0.24, 0)) * smoothstep(ramp(b - t, -0.26, 0.02))
        move = smoothstep(ramp(t - a, 0.05, 0.48)) * smoothstep(ramp(b - t, 0.03, 0.51))
        s.pose_at(h, o, g, start)
        pads = s.fitter.pad_centers(arm[g])
        loc = pads[np.argsort(norm(pads - start[:3]))[:3]].mean(0)
        offset = quat(arm[:, 3:7]).apply(quat(arm[g, 3:7]).inv().apply(loc - arm[g, :3]))
        axis = normalize(np.cross(n, loc - start[:3]))
        lo, hi = s.fitter.ranges[h].T

        def propose(point, scale):
            q = arm.copy()
            tilt = Rotation.from_rotvec(
                move[:, None] * (axis * point[18] * 0.42 + n * point[19] * 0.17)
                + blend[:, None] * point[3:6] * 0.045 * scale
            )
            q[:, :3] += (
                offset
                - tilt.apply(offset)
                + blend[:, None] * point[:3] * 0.0036 * scale
                + n * move[:, None] * (point[20] + 0.48) * 0.046
            )
            q[:, 3:7] = wxyz(tilt * quat(arm[:, 3:7]))
            q[:, 7:] = np.clip(q[:, 7:] + blend[:, None] * point[6:18] * 0.056 * scale, lo, hi)
            q = s.fixed_height(h, q, -0.00185)
            q[blend == 0] = arm[blend == 0]
            return q

        grid = 2 * qmc.Sobol(21, seed=seed).random_base2(9) - 1
        elite = []
        for j, radius in enumerate(
            (1.0, 1.0, 1.0, 0.83, 0.68, 0.53, 0.38, 0.26, 0.16, 0.078, 0.037, 0.017)
        ):
            batch = []
            for k, d in enumerate(grid[40 * j : 40 * (j + 1)]):
                if j < 3:
                    scale = (0.7, 1.65, 2.8)[j]
                    point = d
                else:
                    _, base, scale, _ = elite[k % 10]
                    point = np.clip(base + d * radius, -1.8, 1.8)
                q = controls.copy()
                q[:, h] = propose(point, scale)
                batch.append((q, point, scale))
            results = rollouts(self.scene, [q for q, _, _ in batch], end)
            for (q, point, scale), result in zip(batch, results):
                elite.append((self.lift_score(result, a + 0.22), point, scale, q[:, h].copy()))
            elite.sort(key=lambda row: -row[0])
            del elite[32:]
            if j >= 2 and elite[0][0] > 6.23 and elite[6][0] > 5.34:
                break
        return [(v, arm, mark) for v, _, _, arm in elite if np.isfinite(v)]

    def assessment(self, r, u, pairs):
        g, n = self.goal, self.n
        handling = g.handling
        a, b = handling.window
        t = np.arange(len(r)) / 240
        win = (t > a) & (t < b)
        if not win.any():
            return -np.inf
        grip, high, _, _ = support(g, r, g.o, g.tool)
        contact, held, _, _ = support(g, r, self.object, self.mesh)
        together = high & held
        x = r[:, self.object]
        pos, rot = r[::4, :, :3], r[::4, :, 3:7]
        samples = (pos, rot, r[::4, :, 7:10], r[::4, :, 10], 60)
        _, coverage, landing, _ = handling.consistency(*samples)
        travel = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
        score = 7 * coverage + 5 * landing + 4 * high[win].mean() + 5 * min(1, sustained(high, 240) / 0.55)
        if g.mode == "stroke":
            touch = high & (pairs[:, 0] > 0.03) & win
            length = np.minimum(0.5, pairs[touch, 1] / pairs[touch, 0]).sum() / 240
            if handling.receiver is not None:
                inside = handling.receiver.engagement(pos, rot)
                engage = (inside * high[::4] * win[::4]).sum() / 60
                score += 4 * min(1, engage / 0.34)
            score += 5 * min(1, touch.sum() / 50) + 3 * min(1, length / 0.014)
        if g.mode == "pour":
            score += 12 * min(1, handling.over_opening(*samples) / 0.37)
        score += (
            5 * min(1, sustained(held, 240) / 0.45)
            + 4 * held[win].mean()
            + 4 * together[win].mean()
            + 6 * min(1, sustained(together, 240) / 0.45)
        )
        fall = max(
            descent(x, n, self.weight), descent(r[:, g.o], n, handling.weight[g.o]), release(g, r)[1]
        )
        score -= 10 * ramp(fall, 0.011, 0.043) + 13 * ramp(stress(r, u), 0.032, 0.17)
        if handling.home[self.object]:
            score -= 3 * ramp(travel, 0.067, 0.17) + 1.4 * contact[-54:].mean()
        if handling.home[g.o]:
            score -= 3 * grip[-54:].mean()
        score -= 7 * ramp(norm(x[-48:, 14:17]).mean(), 0.07, 0.18)
        return float(score)

    def surfaces(self, q, mark):
        choices = self.adjust(q, mark)
        arms = [q[:, self.hand], *(arm for _, arm, _ in choices[:14])]
        ranked = []
        for arm in arms:
            controls = self.search.wait.copy()
            controls[:, self.hand] = arm
            result = rollout(self.scene, controls)
            if result is None:
                continue
            r, u, _ = result
            x = r[:, self.object]
            contact, held, _, _ = support(self.goal, r, self.object, self.mesh)
            value = 3 * min(1, sustained(held, 240) / 0.65) + 5 * held.mean()
            value -= 1.7 * contact[-54:].mean() + 6 * ramp(descent(x, self.n, self.weight), 0.013, 0.053)
            value -= 4 * ramp(norm(x[-48:, 7:10].mean(0) - x[0, 7:10]), 0.064, 0.16) + 14 * ramp(
                stress(r, u), 0.04, 0.18
            )
            ranked.append((value, arm, Transfer(self.goal, r).receiver))
        return sorted(ranked, key=lambda row: -row[0])

    def regrip(self, controls, mark):
        from .lift import LiftProbe
        from .transport import horizontal

        s, h, o, t, n = self.search, self.hand, self.object, self.search.t, self.n
        probe = LiftProbe(s, h, o)
        a, b = self.path["span"]
        g = probe.begin
        k = int(np.argmin(abs(t - a - 0.18)))
        lo, hi = probe.fit.ranges[h].T
        arm = controls[:, h].copy()
        edge = np.minimum(t - a, b - t)
        closing = smoothstep(ramp(edge, -0.035, 0.18))
        arm[:, 7:] = np.clip(arm[:, 7:] + closing[:, None] * (arm[k, 7:] - arm[:, 7:]), lo, hi)
        pads = probe.fit.pad_centers(arm[g])
        loc = pads[np.argsort(norm(pads - probe.start[:3]))[:3]].mean(0)
        pivot = quat(arm[g, 3:7]).inv().apply(loc - arm[g, :3])
        offset = quat(arm[:, 3:7]).apply(pivot)
        axis = normalize(horizontal(loc - probe.com, n))
        side = np.cross(n, axis)
        reach = smoothstep(ramp(edge, -0.31, -0.016))
        lift = smoothstep(ramp(edge, 0.03, 0.64))
        relax = smoothstep(ramp(edge, 0.008, 0.39))

        def pose(p):
            x = arm.copy()
            scale = 2.37
            angle = ((p[18] + 0.27) * 0.45) * side + n * p[19] * 0.17 + axis * p[21] * 0.28
            tilt = Rotation.from_rotvec(relax[:, None] * angle + reach[:, None] * p[3:6] * 0.057 * scale)
            x[:, :3] += offset - tilt.apply(offset) + reach[:, None] * p[:3] * 0.0045 * scale
            x[:, :3] += lift[:, None] * (
                (p[20] * 0.052 + 0.047) * n + p[22] * 0.017 * axis + p[23] * 0.017 * side
            )
            x[:, 3:7] = wxyz(tilt * quat(x[:, 3:7]))
            x[:, 7:] = np.clip(x[:, 7:] + p[6:18] * reach[:, None] * 0.064 * scale, lo, hi)
            x = s.fixed_height(h, x, -0.00185)
            x[reach == 0] = arm[reach == 0]
            return x

        def evaluate(out):
            if out is None:
                return -np.inf
            r, u, _ = out
            x = r[:, o]
            contact, held, bottom, rise = support(self.goal, r, o, probe.hull)
            active = contact & (
                (x[:, 13] > 0.07 * self.weight) | (x[:, 12] > 0.24 * self.weight) | (x[:, 11] < 0.01)
            )
            delta = norm(horizontal(x[:, 7:10] - x[0, 7:10], n))
            stable = active * ramp(rise, 0.002, 0.055)
            value = active * 0.75 + stable * (
                1.55
                + 1.09 * (x[:, 11] < 0.01)
                + 1.4 * ramp(bottom, 0.0006, 0.004)
                + 1.5 * ramp(bottom, 0.002, 0.033)
            )
            value += 0.94 * stable * np.exp(-delta / 0.089) + 1.52 * held
            value = value[round((a + 0.21) * 240) :]
            if not len(value):
                return -np.inf
            force = ramp(u[:, h, 8], 380.0, 960.0).mean()
            slip = descent(x, n, self.weight)
            return 0.6 * value.mean() + 0.4 * value[-54:].mean() - 24 * force - 8 * ramp(slip, 0.012, 0.045)

        grid = qmc.Sobol(24, seed=10254).random_base2(9) * 2 - 1
        elite = []
        for i, width in enumerate(
            (1.0, 0.97, 0.65, 0.51, 0.39, 0.26, 0.17, 0.13, 0.09, 0.047, 0.028, 0.015)
        ):
            batch = []
            for j, row in enumerate(grid[i * 40 : (i + 1) * 40]):
                p = row.copy() if i < 2 else np.clip(elite[j % 9][1] + width * row, -1.9, 1.9)
                if i == 0 and j < 18:
                    p[:18] *= 0.035 if j < 9 else 0.34
                q = s.wait.copy()
                q[:, h] = pose(p)
                batch.append((p, q))
            results = rollouts(self.scene, [q for _, q in batch], min(b - 0.03, a + 1.94))
            for (p, q), result in zip(batch, results):
                elite.append((evaluate(result), p, q[:, h].copy()))
            elite.sort(key=lambda row: -row[0])
            del elite[26:]
            if elite[0][0] > 7.44 and elite[5][0] > 6.3:
                break
        return [(score, trial, mark) for score, _, trial in elite if score >= 3.5]
