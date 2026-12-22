from copy import copy

import mujoco as mj
import numpy as np
from scipy.ndimage import binary_opening
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import normalize, quat, wxyz
from .lift import improve, rollout, rollouts
from .motion import norm, ramp
from .search import smoothstep


class HandClearance:
    def __init__(self, scene):
        self.scene = scene
        m = self.model = copy(scene.model)
        owners = scene.layout["hands"]
        shapes = (m.geom_contype & 1) != 0
        m.geom_contype[:] = m.geom_conaffinity[:] = 0
        m.body_contype[:] = m.body_conaffinity[:] = 0
        m.geom_margin[:] = m.geom_gap[:] = 0
        for h in range(2):
            mask = shapes & (owners == h)
            bodies = m.geom_bodyid[mask]
            m.geom_contype[mask] = m.body_contype[bodies] = 1 << h
            m.geom_conaffinity[mask] = m.body_conaffinity[bodies] = 1 << (1 - h)
        self.data = mj.MjData(m)
        self.root = scene.layout["hand_address"][:, None] + np.arange(7)
        self.joints = scene.layout["joint_address"]

    def depth(self, q):
        m, d = self.model, self.data
        d.qpos[self.root] = q[:, :7]
        d.qpos[self.joints] = q[:, 7:]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_collision(m, d)
        return -d.contact.dist.min(initial=0.0)

    def penalty(self, q, wrists):
        held = np.all(wrists[self.scene.keys * 4, :, 10] > 0.06, axis=1)
        if not held.any():
            return 0.0
        deep = np.maximum(0.0, np.array([self.depth(x) for x in q[held]]) - 0.002)
        return 70.0 * deep.max() + 410.0 * deep.mean()

    def sample(self, q):
        motion = self.scene.hand_trajectory(q).hand_qpos[::3]
        return motion, np.array([self.depth(x) for x in motion])

    def extent(self, q, h, rays):
        self.depth(q)
        d = self.data
        clouds = [[], []]
        for hand, body, xyz in self.scene.executor.plane.links:
            clouds[hand].append(xyz @ d.xmat[body].reshape(3, 3).T + d.xpos[body])
        return (np.vstack(clouds[1 - h]) @ rays.T).max(0) - (np.vstack(clouds[h]) @ rays.T).min(0)

    def shifts(self, goal, q, motion, hit, load):
        n, t = goal.n, goal.t
        axis = normalize(np.cross(n, np.eye(3)[np.argmin(abs(n))]))
        angle = np.arange(40) * np.pi / 20
        circle = np.outer(np.cos(angle), axis) + np.outer(np.sin(angle), np.cross(n, axis))
        rays = np.vstack(
            [np.cos(a) * circle + np.sin(a) * n for a in (0, 0.17, 0.34, 0.6, 0.94, 1.23)] + [n]
        )
        for block in np.split(hit, np.flatnonzero(np.diff(hit) > 13) + 1):
            start, stop = block[[0, -1]] / 20
            active = load[max(0, int((start - 0.135) * 240)) : int((stop + 0.135) * 240) + 1].mean(0)
            for h in np.argsort(active + 0.002 * load.mean(0)):
                if active[h] > 0.67:
                    continue
                indices = block[::2]
                space = np.maximum(0, [self.extent(motion[i], h, rays) for i in indices])
                cost = (space.max(0) + 0.8 * space.mean(0)) * (1 + 0.27 * (rays @ n))
                dt = abs(t[:, None] - indices[None] / 20)
                window = smoothstep(ramp(-dt, -0.53, -0.16))
                locked = np.flatnonzero(binary_opening(load[:, h], np.ones(8)))
                if len(locked) > 0.81 * 240:
                    gap = abs(t[:, None] - locked[None] / 240).min(1)
                    window *= smoothstep(ramp(gap, 0.09, 0.36))[:, None]
                used = []
                for i in np.argsort(cost):
                    direction = rays[i]
                    if any(direction @ v > 0.913 for v in used):
                        continue
                    used.append(direction)
                    for pad in (0.006, 0.017):
                        distance = ((space[:, i] + pad) * window).max(1)
                        if not 0.001 < distance.max() < 0.132:
                            continue
                        moved = q.copy()
                        moved[:, h, :3] += distance[:, None] * direction
                        yield moved
                    if len(used) >= 4:
                        break

    def restore(self, goal, q, trace, wrists, pairs, r):
        from .release import release
        from .sweep import sweep_score

        h = goal.hands[0]
        a, b = goal.handling.window
        times = np.arange(len(trace)) / 240
        hit = (pairs[:, 0] > 0.03) & (wrists[:, h, 10] > 0.06) & (times > a) & (times < b)
        if hit.sum() < 4:
            return
        mid = np.median(times[hit])
        o, j = goal.o, goal.j
        before = trace[hit, o, 7:10] - trace[hit, j, 7:10]
        after = r[hit, o, 7:10] - r[hit, j, 7:10]
        offset = (before - after).mean(0)

        def make(v):
            trial = q.copy()
            distance = np.abs(goal.t - mid - 0.21 * v[3])
            pulse = smoothstep(ramp(-distance, -0.48 - 0.15 * v[4], -0.055))
            trial[:, h, :3] += pulse[:, None] * (v[:3] * 0.015 + offset * 0.64)
            return trial, None

        def score(r, u, p):
            drift = norm(r[:, :, 7:10] - trace[:, :, 7:10])
            finish, _ = release(goal, r)
            return sweep_score(goal, r, u, p) + finish - 26 * drift.max() - 134 * drift.mean()

        grid = qmc.Sobol(5, seed=3666).random_base2(9) * 2 - 1
        grid[:7] = 0
        grid[1:7, :3] = np.vstack([np.eye(3), -np.eye(3)]) * 0.53
        widths = (1.0,) * 3 + (
            0.74,
            0.58,
            0.41,
            0.28,
            0.2,
            0.14,
            0.104,
            0.08,
            0.055,
            0.035,
            0.021,
            0.011,
            0.006,
        )
        best = improve(
            self.scene, grid, widths, 20, make, score, np.inf, explore=3, count=8, parents=6, bound=1.22
        )
        return best[1] if best else None

    def clear(self, goal, q, trace, wrists, pairs):
        def overlap(depth):
            return (
                800 * depth.max()
                + 30 * np.mean(depth > 0.002)
                + 27000 * np.maximum(depth - 0.002, 0).mean()
            )

        def change(candidate, gaps):
            delta = norm(candidate[:, :, :3] - previous[:, :, :3])
            return overlap(gaps) + 3 * delta.max() + 5 * delta.mean()

        def deviation(r):
            drift = norm(r[:, :, 7:10] - trace[:, :, 7:10])
            if drift.max() > 0.046 or drift.mean() > 0.009:
                return np.inf
            rotation = quat(r[:, :, 3:7].reshape(-1, 4))
            angle = (rotation * reference.inv()).magnitude()
            if angle.mean() > 0.31:
                return np.inf
            return 110 * drift.mean() + 42 * drift.max() + 1.4 * angle.mean() + 0.43 * angle.max()

        motion, depth = self.sample(q)
        if depth.max() < 0.005 and np.sum(depth > 0.002) < 2:
            return
        original = cost = overlap(depth)
        load = wrists[:, :, 8] > 0.06
        previous = q
        reference = quat(trace[:, :, 3:7].reshape(-1, 4))
        minimum_stroke = 0.0
        if goal.mode == "stroke" and len(goal.hands) == 1 and goal.handling.receiver is not None:
            minimum_stroke = max(0.0, goal.handling.stroke(trace[:, :, 10], pairs, 240) - 0.15)
        for _ in range(3):
            if depth.max() < 0.0018:
                return
            pool = []
            for candidate in self.shifts(goal, q, motion, np.flatnonzero(depth > 0.0004), load):
                path, gaps = self.sample(candidate)
                value = change(candidate, gaps)
                if value < cost:
                    pool.append((value, candidate, path, gaps))
            if not pool:
                return
            pool.sort(key=lambda entry: entry[0])
            best = None
            recovery = None
            for start in range(0, min(len(pool), 16), 8):
                batch = pool[start : start + 8]
                for item, out in zip(batch, rollouts(self.scene, [entry[1] for entry in batch])):
                    if out is None:
                        continue
                    value, trial, path, gaps = item
                    r, _, p = out
                    loss = deviation(r)
                    if not np.isfinite(loss) or value + loss >= cost - 0.1:
                        continue
                    if minimum_stroke and goal.handling.stroke(r[:, :, 10], p, 240) < minimum_stroke:
                        if recovery is None or value + loss < recovery[0]:
                            recovery = value + loss, trial, r
                        continue
                    cost = value + loss
                    best = trial, path, gaps, out
                if best is not None:
                    break
            if best is None and recovery is not None:
                trial = self.restore(goal, recovery[1], trace, wrists, pairs, recovery[2])
                if trial is None:
                    return
                out = rollout(self.scene, trial)
                if out is None or goal.handling.stroke(out[0][:, :, 10], out[2], 240) < minimum_stroke:
                    return
                path, gaps = self.sample(trial)
                value = change(trial, gaps) + deviation(out[0])
                if value < cost - 0.1:
                    cost = value
                    best = trial, path, gaps, out
            if best is None:
                return
            q, motion, depth, out = best
            yield q, out, original - cost

    def turn(self, goal, q, trace, wrists, pairs):
        from .tool_grasp import ToolGrasp

        if goal.mode != "stroke" or goal.j not in goal.handling.moving or len(goal.hands) != 1:
            return
        t = goal.t
        keys = self.scene.keys * 4
        held = (wrists[::12, :, 8] > 0.06).all(1)
        if not held.any():
            return
        _, depth = self.sample(q)
        conflict = np.flatnonzero(held & (depth > 0.002)) / 20
        if len(conflict) < 4 or goal.handling.receiver is None:
            return
        tool = ToolGrasp(goal)
        if not tool.locate() or not np.any(tool.locations < 0.23):
            return
        tool.rim_fit = tool.opening()
        h, n = tool.hand, goal.n
        close = abs(t[:, None] - conflict[None]).min(1) < 0.14
        if not close.any():
            return
        axis = normalize((q[close, h, :3] - q[close, 1 - h, :3]).mean(0))
        axis = normalize(axis - n * (axis @ n))
        basis = np.stack((axis, np.cross(n, axis), n))
        x = trace[keys, goal.o]
        head = tool.contact_points[tool.locations < 0.23].mean(0)
        pivot = x[:, :3] + quat(x[:, 3:7]).apply(head)
        offset = q[:, h, :3] - pivot
        weight = smoothstep(ramp(np.minimum(t - conflict[0], conflict[-1] - t), -0.55, -0.1))

        def make(v):
            v = v * np.array([0.25, 0.28, 0.33, 0.025, 0.027, 0.015])
            rotation = Rotation.from_rotvec(np.outer(weight, v[:3] @ basis))
            trial = q.copy()
            trial[:, h, :3] += rotation.apply(offset) - offset + np.outer(weight, v[3:] @ basis)
            trial[:, h, 3:7] = wxyz(rotation * quat(q[:, h, 3:7]))
            return trial, None

        def score(r, u, p):
            touch, slide, _ = tool.contact(r, p)
            shift = norm(r[:, :, 7:10] - trace[:, :, 7:10])
            end = norm(r[-54:, :, 7:10].mean(0) - r[0, :, 7:10])
            poses = q[close].copy()
            poses[:, :, :7] = u[keys[close], :, :7]
            overlap = np.array([self.depth(row) for row in poses])
            return (
                tool.quality(r, u, p)
                + 4 * min(1, touch / 0.28)
                + 5 * min(1, slide / 0.019)
                + 5 * tool.ready(r, u, p)
                - 940 * overlap.max()
                - 1430 * overlap.mean()
                - 11 * (overlap > 0.002).mean()
                - 53 * shift.mean()
                - 22 * shift.max()
                - 43 * end.sum()
            )

        baseline = score(trace, wrists, pairs)
        grid = qmc.Sobol(6, seed=1761).random_base2(9) * 2 - 1
        grid[:8] = 0
        grid[:4, 0] = [0.3, 0.5, -0.4, -0.8]
        grid[4:8, 1] = [0.4, 0.75, -0.4, -0.75]
        widths = (1.0,) * 4 + (0.74, 0.67, 0.48, 0.38, 0.32, 0.25, 0.21, 0.17, 0.13, 0.105, 0.084)
        best = improve(
            self.scene, grid, widths, 24, make, score, np.inf, explore=4, count=12, parents=7, bound=1.28
        )
        if not best or best[0] <= baseline:
            return
        value, candidate, _ = best
        if self.sample(candidate)[1][held].max() > 0.002:
            return
        out = rollout(self.scene, candidate)
        if out is None or not tool.ready(*out):
            return
        touch, slide, location = tool.contact(out[0], out[2])
        if touch >= 0.15 and slide >= 0.006 and location is not None and location < 0.45:
            yield candidate, out, float(value - baseline)
