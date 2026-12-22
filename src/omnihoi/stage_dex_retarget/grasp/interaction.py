import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation

from .handling import Handling
from .intent import infer
from .motion import norm, ramp, runs


def blend(value):
    x = np.clip(value, 0, 1)
    return x * x * (3.0 - 2.0 * x)


def bounded(v, limit):
    return v * np.minimum(1.0, limit / np.maximum(norm(v), 1e-8))[..., None]


class Interaction:
    def __init__(self, search):
        self.search = search
        self.o = o = search.tool
        self.n = search.n
        self.t = search.t
        self.mode, self.j = infer(search.scene.traj, o)
        self.handling = Handling(search.scene.traj, o, self.j, self.mode)
        self.path = search.paths.get(o)
        if self.path is None or self.mode == "carry":
            self.mode = None
            return
        self.hands = [h for h, k in search.owners if k == o]
        self.tool = search.object_hull(o)
        self.base = search.object_hull(self.j)
        self.start, self.end = self.path["span"]

    def features(self, r):
        ids = np.minimum(len(r) - 1, self.search.keys * 4)
        tool = r[ids, self.o]
        base = r[ids, self.j]
        n = self.n
        rotation = Rotation.from_quat(tool[:, 3:7], scalar_first=True)
        up = rotation.inv().apply(n)
        levels = up @ self.tool.T
        point = self.tool[levels.argmin(1)]
        tip = rotation.apply(point) + tool[:, :3]
        rim = Rotation.from_quat(base[:, 3:7], scalar_first=True).inv().apply(n) @ self.base.T
        gap = tip @ n - base[:, :3] @ n - rim.max(1)
        center = base[:, 7:10] - (tool[:, 7:10] if self.mode in ("hold", "pour", "place") else tip)
        planar = center - (center @ n)[:, None] * n
        return planar, gap

    def evidence(self, r, pairs):
        value, lift, pouring = self.handling.measure(
            r[:, :, :3], r[:, :, 3:7], r[:, :, 7:10], r[:, :, 10], r[:, :, 11], r[:, :, 13], 240
        )
        held = {}
        time = np.arange(len(r)) * self.search.scene.dt
        for o, path in self.search.paths.items():
            x = r[:, o]
            begin, end = path["span"]
            active = (time >= begin + 0.12) & (time <= end - 0.12)
            load = self.search.obs["object_mass"][o] * 9.81
            contact = (x[:, 10] > 0.08 * load) & (x[:, 10] < 1600.0)
            controlled = active & contact & ((x[:, 13] > 0.05 * load) | (x[:, 12] > 0.15 * load))
            height = (x[:, 7:10] - x[0, 7:10]) @ self.n
            lifted = path["held"] or np.max(height[controlled], initial=0.0) > 0.014
            if o in lift:
                lifted = lift[o] > 0.21
            held[str(o)] = bool(lifted and controlled.sum() > 0.45 * max(1, active.sum()))
        if not self.mode or not held.get(str(self.o), False):
            return held, False, value
        x = r[:, self.o]
        active = (time > self.start + 0.1) & (time < self.end - 0.12) & (x[:, 10] > 0.05)
        if self.mode == "stroke":
            use = active & (pairs[:, 0] > 0.03)
            slide = np.minimum(0.45, pairs[use, 1] / pairs[use, 0]).sum() / 240
            return held, bool(use.sum() > 48 and slide > 0.009), value
        if self.mode == "pour":
            return held, pouring > 0.32, value
        return held, False, value

    def score(self, r, u, pairs):
        hand = np.maximum(u[:, :, 8].max(1), r[:, :, 10].max(1))
        peak = uniform_filter1d((hand > 1600).astype(float), size=21)
        sustained = max((b - a for a, b in runs(peak > 0.5)), default=0) / 240
        value = -13.0 * ramp(sustained, 0.03, 0.2) - 6.0 * ramp(np.mean(peak), 0.02, 0.16)
        if self.path is None:
            return value
        x = r[:, self.o]
        t = np.arange(len(x)) / 240
        load = self.search.obs["object_mass"][self.o] * 9.81
        grip = (x[:, 10] > 0.08 * load) & ((x[:, 13] > 0.06 * load) | (x[:, 12] > 0.18 * load))
        active = (t > self.path["span"][0] + 0.16) & (t < self.path["span"][1] - 0.16)
        value += 3.6 * float((grip & active).sum() / max(1, active.sum()))
        speed = norm(x[-55:, 14:17]).mean()
        if (self.path["release"] or self.handling.home[self.o]) and self.mode != "hold":
            settled = np.mean((x[-55:, 10] < 0.05) & (x[-55:, 11] > 0.01))
            value += 4.0 * settled * (1.0 - ramp(speed, 0.04, 0.22))
            vertical = x[:, 7:10] @ self.n
            free = (x[:, 11] < 0.02) & (x[:, 10] < 0.08 * load)
            freefall = max((vertical[a] - vertical[b - 1] for a, b in runs(free)), default=0.0)
            unloaded = uniform_filter1d((x[:, 10] < 0.04 * load).astype(float), 13) > 0.8
            released = np.maximum.accumulate(grip) & unloaded
            descent = max(
                (
                    np.max(np.maximum.accumulate(vertical[a:b]) - vertical[a:b])
                    for a, b in runs(released)
                    if b - a > 10
                ),
                default=0.0,
            )
            value -= 9.0 * ramp(max(descent, freefall), 0.023, 0.055)
            if self.handling.home[self.o]:
                value -= 4.5 * ramp(norm(x[-48:, 7:10].mean(0) - x[0, 7:10]), 0.056, 0.14)
        if not self.mode:
            return value
        planar, gap = self.features(r)
        dist = norm(planar)
        ids = np.minimum(self.search.keys * 4, len(x) - 1)
        held = grip[ids]
        if self.mode == "stroke":
            use = active & grip & (pairs[:, 0] > 0.025)
            middle = use & (t < self.end - 0.29 * (self.end - self.start))
            travel = np.sum(np.minimum(0.48, pairs[middle, 1] / pairs[middle, 0])) / 240
            value += 6.2 * ramp(use.sum() / 240, 0.006, 0.16) + 6.5 * ramp(travel, 0.0005, 0.008)
            value += 3.8 * ramp(use.sum() / 240, 0.11, 1.3)
            inside = held & (dist < 0.069) & (gap < -0.008)
            value += 1.35 * min(1.0, np.gradient(self.t)[inside].sum() / 0.35)
        elif self.mode == "hold":
            near = held * ramp(0.135 - dist, 0, 0.095) * ramp(0.08 - abs(gap - 0.014), 0, 0.06)
            value += 3.0 * near.mean() + 5.0 * near[-3:].mean() - ramp(speed, 0.06, 0.18)
        elif self.mode == "pour":
            rot = Rotation.from_quat(x[ids, 3:7], scalar_first=True)
            tilt = 1.0 - (rot * rot[0].inv()).apply(self.n) @ self.n
            alignment = held * ramp(tilt, 0.11, 0.63) * ramp(0.17 - dist, 0, 0.11)
            value += 3.6 * min(1.0, np.gradient(self.t) @ alignment / 0.55)
        elif self.mode == "place":
            value += 3.0 * ramp(0.12 - dist[-3:].mean(), 0, 0.085) + 2.0 * np.mean(pairs[-55:, 0] > 0.02)
        return float(value)

    def unload(self, q, r):
        if self.path is None or not self.path["release"] or self.mode == "hold":
            return
        t, n = self.t, self.n
        end = self.path["span"][1]
        x = r[:, self.o]
        window = (np.arange(len(x)) / 240 > end - 0.34) & (x[:, 10] > 0.05)
        if not window.any():
            return
        z = x[:, 7:10] @ n
        high = max(0.0, np.quantile(z[window], 0.82) - np.median(z[-48:]))
        touch = np.mean(x[-48:, 10] > 0.05)
        if high < 0.016 and touch < 0.2 and np.mean(x[-48:, 11] > 0.02) > 0.65:
            return
        approach = blend((t - end + 0.54) / 0.47)
        withdrawal = blend((t - end - 0.045) / 0.38)
        for down, pull in (
            (0.009, 0.02),
            (0.019, 0.025),
            (0.032, 0.028),
            (0.044, 0.035),
            (0.056, 0.04),
            (0.0, 0.058),
        ):
            controls = q.copy()
            for h, o in self.search.owners:
                if o != self.o:
                    continue
                delta = -down * approach * (1.0 - withdrawal) + pull * withdrawal
                controls[:, h, :3] += delta[:, None] * n
                controls[:, h] = self.search.fixed_height(h, controls[:, h])
            yield controls

    def adjustments(self, q, r):
        if not self.mode:
            return
        t, n = self.t, self.n
        planar, gap = self.features(r)
        dt = max(0.01, np.median(np.diff(t)))
        x = r[np.minimum(len(r) - 1, self.search.keys * 4), self.o]
        use = (x[:, 10] > 0.04) & (t > self.start + 0.17) & (t < self.end - 0.12)
        if not use.any():
            return

        def move(delta):
            z = q.copy()
            for h in self.hands:
                z[:, h, :3] += delta
                z[:, h] = self.search.fixed_height(h, z[:, h])
            return z

        elapsed = t - self.start
        if self.mode in ("hold", "place"):
            near = self.end - self.start
            w = blend((elapsed / near - 0.22) / 0.48)
            w *= blend((0.095 - gap) / 0.088) if self.mode == "place" else blend((gap + 0.07) / 0.072)
            offset = bounded(gaussian_filter1d(planar, 0.26 / dt, axis=0), 0.22)
            for scale, dz in ((0.94, 0.012), (0.78, 0.025), (1.0, 0.004), (0.62, 0.016)):
                height = np.clip(dz - gap, -0.048, 0.052)
                yield move(w[:, None] * (scale * offset + height[:, None] * n))
            return
        strength = blend((elapsed - 0.09) / 0.35) * blend((self.end - t - 0.18) / 0.38)
        if self.mode == "pour":
            high = (x[:, 7:10] - x[0, 7:10]) @ n
            strength *= blend((high - 0.014) / 0.07)
            offset = bounded(gaussian_filter1d(planar, 0.29 / dt, axis=0), 0.135)
            for scale in (0.35, 0.65, 0.89):
                yield move(strength[:, None] * (offset * scale + 0.014 * n))
            return
        cost = norm(planar) + 0.42 * np.abs(gap)
        center = t[np.argmin(np.where(use, cost, np.inf))]
        center = np.clip(center, self.start + 0.56, self.end - 0.62)
        duration = np.clip((self.end - self.start) * 0.27, 0.41, 0.99)
        envelope = strength * blend((duration + 0.28 - abs(t - center)) / 0.43)
        delta = bounded(gaussian_filter1d(planar, 0.23 / dt, axis=0), 0.105)
        depth = gaussian_filter1d(np.clip(gap, -0.01, 0.126), 0.115 / dt)
        for shift in (0.0, 0.54, 0.92):
            for margin in (0.004, 0.007, 0.011, 0.015, 0.021, 0.035, 0.052, 0.078, 0.105):
                down = np.clip(depth + margin, 0, 0.149)
                yield move(envelope[:, None] * (shift * delta - down[:, None] * n))
