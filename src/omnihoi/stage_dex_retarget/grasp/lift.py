from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from threading import local

import mujoco as mj
import numpy as np

from .geometry import quat, samples
from .motion import norm, ramp
from .search import qmix, smoothstep


class LiftProbe:
    def __init__(self, search, h, o, reverse=False):
        self.search = search
        self.scene = search.scene
        self.hand, self.object = h, o
        self.fit = search.fitter
        self.path = search.paths[o]
        self.start = start = self.path["initial"]
        self.begin = g = self.path["begin"]
        self.weight = search.obs["object_mass"][o] * 9.81
        search.pose_at(h, o, g, start)
        self.hints = [q for _, _, q in search.hint_poses(h, o, 14)] or [search.ready[g, h].copy()]
        pads = np.median([self.fit.pad_centers(q) for q in self.hints], axis=0)
        self.mark = pads[:3].mean(0)
        self.n = n = search.n
        self.floor = self.scene.traj.support_plane_offset
        self.ids = [int(x[0]) for x in self.fit.pads[h].values()]
        self.radii = np.array([x[2] for x in self.fit.pads[h].values()])
        v = samples(self.scene, str(search.obs["object_names"][o]), 13500)[0]
        self.cloud = quat(start[3:]).apply(v) + start[:3]
        self.hull = search.object_hull(o)
        local = self.scene.model.body_ipos[self.scene.layout["object_ids"][o]]
        self.com = start[:3] + quat(start[3:]).apply(local)
        axis = np.linalg.eigh(np.cov(np.cross(n, np.cross(self.cloud, n)).T))[1][:, -1]
        self.axis = axis if (self.mark - self.com) @ axis >= 0 else -axis
        if reverse:
            self.axis = -self.axis
        self.side = np.cross(n, self.axis)
        self.basis = np.stack((self.axis, self.side, n))
        self.center = self.com + n * (self.floor - self.com @ n)
        times = np.arange(171) / 240
        self.raise_hand = smoothstep(ramp(times, 0.225, 0.54))
        self.close_hand = smoothstep(ramp(times, 0.08, 0.2))
        tr = self.scene.traj
        self.motion = np.broadcast_to(tr.hand_qpos[0], (len(times), *tr.hand_qpos.shape[1:])).copy()
        for i in range(tr.hand_count):
            self.motion[:, i, :3] = [3.0, 3.0 + i, 3.0]
        self.initial = replace(
            tr,
            hand_qpos=tr.hand_qpos.copy(),
            object_position=tr.object_position.copy(),
            object_quaternion=tr.object_quaternion.copy(),
        )
        self.initial.object_position[:3, o] = start[:3]
        self.initial.object_quaternion[:3, o] = start[3:7]

    def evaluate(self, r, u):
        x, n = r[:, self.object], self.n
        grip = (x[:, 10] > 0.08 * self.weight) & (
            (x[:, 13] > 0.08 * self.weight) | (x[:, 12] > 0.18 * self.weight) | (x[:, 11] < 0.01)
        )
        step = x[:, 7:10] - x[0, 7:10]
        delta = norm(np.cross(step, n))
        rot = quat(x[:, 3:7])
        bottom = x[:, :3] @ n + (rot.inv().apply(n) @ self.hull.T).min(1) - self.floor
        free = x[:, 11] < 0.01
        gain = grip * ramp(step @ n, 0.0015, 0.052)
        lift = grip * (1.2 + 0.6 * free) + gain * (
            2.0 + 1.1 * free + 1.5 * ramp(bottom, 0.001, 0.009) + 2.0 * ramp(bottom, 0.002, 0.042)
        )
        lift += gain * np.exp(-delta / 0.058)
        turn = (rot * rot[0].inv()).magnitude()
        lift += gain * 0.85 * np.exp(-turn / 0.51)
        pressure = ramp(np.maximum(u[:, self.hand, 8], x[:, 10]), 460, 1600)
        penetration = ramp(u[:, self.hand, 7], 0.002, 0.005)
        return float(
            0.43 * lift.mean()
            + 0.57 * lift[-30:].mean()
            - 23 * pressure.mean()
            - 5 * penetration.mean()
            - 4 * ramp(x[:, 18], 0.003, 0.009).mean()
        )

    def trial(self, close, opened, height=0.067):
        arm = self.motion[:, self.hand]
        arm[:] = qmix(
            np.broadcast_to(opened, arm.shape), np.broadcast_to(close, arm.shape), self.close_hand
        )
        arm[:, :3] += self.raise_hand[:, None] * self.n * height
        self.initial.hand_qpos[:3] = self.motion[0]
        initial = replace(self.initial, initial_hand_qpos=self.motion[0])
        result = simulate(self.scene, initial, self.motion)
        if result is None:
            return -np.inf
        r, u, _ = result
        return self.evaluate(r[54:], u[54:])

    def probe(self, q, begin, end):
        output = rollout(self.scene, q, end)
        if output is None:
            return -np.inf, None, None
        r, u, _ = output
        first = int(begin * 240)
        if len(r) <= first:
            return -np.inf, None, None
        return self.evaluate(r[first:], u[first:]), r, u

    def local(self, x):
        return (x - self.center) @ self.basis.T

    def clear(self, pose):
        return self.search.fixed_height(self.hand, pose[None], pad=-0.00185)[0]

    def approach(self, pose, opened, advance=False):
        t = self.search.t
        rest = t[self.begin - int(advance and self.begin > 0)] - t
        if self.path["release"]:
            rest = np.maximum(rest, t - t[self.path["end"]])
        shape = (len(t), len(pose))
        arm = qmix(np.broadcast_to(pose, shape), np.broadcast_to(opened, shape), ramp(rest, 0, 0.117))
        arm[:, :3] += 0.081 * smoothstep(ramp(rest, 0.164, 0.46))[:, None] * self.n
        return arm


def support(goal, r, o, hull):
    x = r[:, o]
    n = goal.n
    weight = goal.handling.weight[o]
    bottom = x[:, :3] @ n + (quat(x[:, 3:7]).inv().apply(n) @ hull.T).min(1) - goal.handling.floor
    rise = (x[:, 7:10] - x[0, 7:10]) @ n
    contact = x[:, 10] > 0.08 * weight
    firm = contact & ((x[:, 13] > 0.08 * weight) | (x[:, 12] > 0.25 * weight) | (x[:, 11] < 0.01))
    held = firm & (bottom > 0.002) & ((rise > 0.018) | (bottom[0] > 0.03))
    return contact, held, bottom, rise


def trajectory(scene, controls, end):
    tr = scene.hand_trajectory(controls)
    commands = scene.commands(tr)
    if end is not None:
        commands = commands[: int(end * 240)]
    return tr, commands


def rollout(scene, controls, end=None):
    return simulate(scene, *trajectory(scene, controls, end))


def shared_steps(batch):
    first, commands = batch[0]
    length = len(commands)
    for tr, motion in batch[1:]:
        if not np.array_equal(first.hand_qpos[:2], tr.hand_qpos[:2]):
            return 0
        changed = np.flatnonzero(np.any(commands[:length] != motion[:length], axis=(1, 2)))
        if len(changed):
            length = int(changed[0])
        if length < 48:
            return 0
    return length


def rollouts(scene, controls, end=None):
    if len(controls) < 2:
        return [rollout(scene, q, end) for q in controls]
    worker = local()

    def clone():
        state = copy(scene)
        state.executor = copy(scene.executor)
        state.executor.sim = copy(scene.executor.sim)
        state.executor.sim.data = state.data = mj.MjData(scene.model)
        return state

    def run(args):
        tr, commands = args
        if not hasattr(worker, "scene"):
            worker.scene = clone()
        trace = simulate(worker.scene, tr, commands[steps:], checkpoint)
        if checkpoint is None or trace is None:
            return trace
        return tuple(np.concatenate(parts) for parts in zip(prefix, trace))

    with ThreadPoolExecutor(max_workers=4) as pool:
        batch = list(pool.map(lambda q: trajectory(scene, q, end), controls))
        steps = shared_steps(batch)
        checkpoint = None
        if steps:
            state = clone()
            tr, commands = batch[0]
            prefix = simulate(state, tr, commands[:steps])
            if prefix is None:
                return [None] * len(batch)
            if steps == len(commands):
                return [tuple(a.copy() for a in prefix) for _ in batch]
            checkpoint = state.data
        return list(pool.map(run, batch))


def simulate(scene, tr, commands, checkpoint=None):
    try:
        return scene.run(tr, commands, checkpoint)
    except (mj.FatalError, FloatingPointError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and not any(
            key in str(exc) for key in ("clock diverged", "MuJoCo warning")
        ):
            raise
        return None


def improve(
    scene, grid, widths, population, make, evaluate, target, *, explore=2, count=6, bound=1.25, parents=None
):
    elite = []
    for step, width in enumerate(widths):
        points = grid[step * population : (step + 1) * population]
        first = 0
        while first < len(points):
            size = min(len(elite), parents) if parents is not None else len(elite)
            independent = step < explore or size == parents
            last = len(points) if independent else min(len(points), max(first + 1, size))
            batch = []
            for k in range(first, last):
                center = elite[k % size][1] if step >= explore and size else 0.0
                params = np.clip(center + width * points[k], -bound, bound)
                batch.append((params, *make(params)))
            results = rollouts(scene, [item[1] for item in batch])
            for (params, controls, mark), trace in zip(batch, results):
                if trace is None:
                    continue
                score = evaluate(*trace)
                if np.isfinite(score):
                    elite.append((score, params, controls, mark))
            first = last
        elite.sort(key=lambda row: -row[0])
        del elite[count:]
        if elite and elite[0][0] > target:
            break
    if elite:
        score, _, controls, mark = elite[0]
        return score, controls, mark
    return None
