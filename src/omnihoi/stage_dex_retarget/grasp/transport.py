import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import normalize, quat, wxyz
from .motion import norm, ramp
from .search import smoothstep, transform
from .support import smooth


def horizontal(v, n):
    return v - np.asarray(v @ n)[..., None] * n


def turn(a, b):
    axis = np.cross(a, b)
    return normalize(axis) * np.arctan2(norm(axis), a @ b)


class Transfer:
    def __init__(self, goal, r):
        self.goal = goal
        s = self.search = goal.search
        self.t, self.n = s.t, s.n
        self.path = path = goal.path
        self.start = path["initial"]
        self.g = path["begin"]
        self.j = path["end"]
        self.tool = goal.tool
        self.base = goal.base
        self.reference = smooth(path["observed"], s.t, 0.18)
        self.receiver = self.surface(r)
        self.span = s.t[self.j] - s.t[self.g]
        self.rise = s.t - s.t[self.g]
        self.fall = s.t[self.j] - s.t
        self.rest = self.start[:3].copy()
        if path["release"] and not path["returned"]:
            self.rest += horizontal(self.reference[-1, :3] - self.start[:3], s.n)
        self.waypoints()

    def surface(self, r):
        s = self.search
        n = s.n
        target = r[np.minimum(len(r) - 1, s.keys * 4), self.goal.j, :7]
        target = smooth(target, s.t, 0.15)
        q = quat(target[:, 3:7])
        cloud = q[0].apply(self.base)
        center = np.median(cloud, axis=0)
        for _ in range(3):
            radial = norm(horizontal(cloud - center, n))
            subset = cloud[radial <= np.quantile(radial, 0.87)]
            center = (subset.min(0) + subset.max(0)) * 0.5
        self.radius = float(np.quantile(norm(horizontal(subset - center, n)), 0.78))
        center += n * np.quantile((subset - center) @ n, 0.95)
        return target[:, :3] + q.apply(q[0].inv().apply(center))

    def waypoints(self):
        n, span = self.n, self.span
        delta = self.reference[:, :3] - self.receiver
        distance = norm(horizontal(delta, n))
        active = (self.rise > 0.15 * span) & (self.fall > 0.15 * span)
        w = np.exp(-distance / 0.046) * active * np.gradient(self.t)
        center = self.rise @ w / max(w.sum(), 1.0e-8)
        center = np.clip(center, span * 0.38, span * 0.62)
        self.lift = self.window(0.0, min(0.48, span * 0.22))
        self.carry = self.window(min(0.27, span * 0.11), min(1.1, span * 0.36))
        self.touch = smoothstep(ramp(0.24 * span - abs(self.rise - center), 0.0, min(0.44, 0.15 * span)))
        self.touch *= self.window(min(0.56, span * 0.29), min(1.28, span * 0.44))
        diff = horizontal(delta - np.average(delta, axis=0, weights=w + 1e-9), n)
        radius = np.clip(0.48 * self.radius, 0.015, 0.049)
        self.sweep = diff * np.minimum(1.0, radius / np.maximum(1.0e-6, norm(diff)))[:, None]

    def window(self, start, finish):
        return smoothstep(ramp(np.minimum(self.rise, self.fall), start, finish))

    def rotation(self, h, controls, incline):
        start, n = self.start, self.n
        base = quat(start[3:7])
        mesh = base.apply(self.tool)
        vectors = np.linalg.eigh(np.cov(mesh.T))[1]
        sizes = np.ptp(mesh @ vectors, axis=0)
        axis = vectors[:, -1]
        wrist = controls[self.g, h, :3] - start[:3]
        if axis @ wrist < 0:
            axis = -axis
        if self.goal.mode == "pour":
            toward = normalize(horizontal(np.median(self.receiver, axis=0) - start[:3], n))
            if norm(toward) < 0.1:
                toward = -normalize(horizontal(wrist, n))
            tilt = np.clip(self.goal.handling.tilt * incline, 0.84, 1.79)
            rotation = np.cross(n, toward) * tilt
            w = self.window(min(0.48, 0.2 * self.span), min(1.48, 0.46 * self.span))
        else:
            if sizes[-1] < 1.45 * sizes[-2]:
                axis = normalize(wrist)
            flat = normalize(horizontal(axis, n))
            desired = normalize(flat * np.cos(incline) + n * np.sin(incline))
            rotation = turn(axis, desired)
            w = self.carry
        return Rotation.from_rotvec(w[:, None] * rotation) * base

    def trajectory(self, h, controls, incline, depth):
        s, n, start = self.search, self.n, self.start
        rot = self.rotation(h, controls, incline)
        heights = rot.inv().apply(n) @ self.tool.T
        bottom = heights.min(1)
        sweep = self.sweep
        if self.goal.mode == "pour":
            toward = horizontal(self.receiver - start[:3], n)
            shift = np.clip(0.46 * np.ptp(self.tool, axis=0).max(), 0.03, 0.1)
            target = self.receiver - shift * normalize(toward)
            gap = depth + 0.045 * (1.0 - self.carry)
        else:
            anchor = self.tool[
                heights[int(np.argmax(self.touch))] < np.min(heights[np.argmax(self.touch)]) + 0.009
            ]
            target = self.receiver + sweep - rot.apply(anchor.mean(0))
            gap = 0.047 - (0.047 + depth) * self.touch
        rest = start[:3] + smoothstep(ramp(self.rise / self.span, 0.25, 0.75))[:, None] * (
            self.rest - start[:3]
        )
        p = rest + self.carry[:, None] * horizontal(target - rest, n)
        z = (self.receiver - p) @ n + gap - bottom
        p += (z * self.lift)[:, None] * n
        plan = np.column_stack((p, wxyz(rot)))
        q = controls.copy()
        for hand, o in s.owners:
            if o != self.goal.o:
                continue
            x = transform(controls[self.g, hand], start, plan)
            x[: self.g + 1] = controls[: self.g + 1, hand]
            if self.path["release"]:
                x[self.j + 1 :] = controls[self.j + 1 :, hand]
            q[:, hand] = s.fixed_height(hand, x)
        return q

    def variants(self, pool, current, anchors):
        if self.span < 0.8:
            return
        for h in self.goal.hands:
            seeds = []
            if h in anchors:
                seeds.append((current[:, h], anchors[h]))
            options = sorted(
                pool.get(h, ()), key=lambda row: -row[2]["score"] - 1.1 * row[2]["free"] - 0.14 * row[0]
            )
            for _, hand, mark in options:
                if any(norm(hand[self.g, :3] - x[self.g, :3]) < 0.009 for x, _ in seeds):
                    continue
                seeds.append((hand, mark))
                if len(seeds) >= 5:
                    break
            if self.goal.mode == "pour":
                settings = ((1.0, 0.041), (1.25, 0.018), (0.85, 0.064))
            else:
                settings = ((0.74, -0.012), (0.48, 0.009), (0.94, 0.019), (0.65, 0.038))
            for hand, mark in seeds:
                q = current.copy()
                q[:, h] = hand
                for incline, depth in settings:
                    yield self.trajectory(h, q, incline, depth), {**anchors, h: mark}
