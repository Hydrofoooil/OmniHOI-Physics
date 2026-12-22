import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import quat, wxyz
from .lift import improve, support
from .motion import norm, ramp
from .release import stress
from .search import smoothstep
from .sweep import descent


def steady_hold(goal, controls, trace, wrists):
    s, o, n = goal.search, goal.o, goal.n
    h = goal.hands[0]
    t = s.t
    a, b = goal.handling.window
    weight = goal.handling.weight[o]
    x = trace[s.keys * 4, o]
    available = np.flatnonzero((x[:, 10] > 0.17 * weight) & (t > a) & (t < b))
    if not len(available):
        return
    planar, height = goal.features(trace)
    costs = abs(height - 0.045) + 0.19 * norm(planar)
    indices = available[np.argsort(costs[available], kind="stable")[:14]]
    arm = controls[:, h]
    rotation = quat(arm[:, 3:7])

    def make(p):
        j = int(np.clip(round(0.5 * (p[0] + 1) * (len(indices) - 1)), 0, len(indices) - 1))
        k = indices[j]
        travel = smoothstep(ramp(t - t[k], 0.0, 0.92 + 0.43 * p[1]))
        blend = smoothstep(ramp(t - t[k], 0.0, 0.38 + 0.16 * p[2]))
        offset = planar[k] * (0.96 + 0.26 * p[3]) + p[4:7] * 0.028
        level = 0.038 + 0.034 * p[7] - height[k]
        turn = Rotation.from_rotvec(travel[:, None] * p[8:11] * 0.08)
        center = x[k, 7:10]
        target = center + turn.apply(arm[k, :3] - center) + travel[:, None] * (offset + n * level)
        q = controls.copy()
        q[:, h, :3] += blend[:, None] * (target - arm[:, :3])
        goal_rot = turn * quat(arm[k, 3:7])
        change = (goal_rot * rotation.inv()).as_rotvec() * blend[:, None]
        q[:, h, 3:7] = wxyz(Rotation.from_rotvec(change) * rotation)
        q[:, h, 7:] += blend[:, None] * (arm[k, 7:] - arm[:, 7:])
        q[: k + 1, h] = arm[: k + 1]
        return q, None

    def score(r, u, pairs):
        body = r[:, o]
        _, held, _, _ = support(goal, r, o, goal.tool)
        time = np.arange(len(r)) / 240
        active = (time > a) & (time < b)
        if not active.any():
            return -np.inf
        xy, gap = goal.features(r)
        distance = norm(xy)
        speed = norm(body[-56:, 14:17]).mean()
        aligned = (1.0 - ramp(abs(gap - 0.022), 0.007, 0.092)) * (1.0 - ramp(distance, 0.018, 0.132))
        value = 9 * held[active].mean() + 6 * held[-56:].mean()
        value += (
            5 * aligned[t > b - 0.65].mean()
            + 5 * aligned[-3:].mean()
            + 2 * np.exp(-distance[-3:].mean() / 0.044)
        )
        value -= 5 * ramp(speed, 0.037, 0.159) + 9 * ramp(stress(r, u), 0.031, 0.15)
        return value - 8 * ramp(descent(body, n, weight), 0.008, 0.038)

    reference = score(trace, wrists, None)
    if reference > 24.0:
        return
    grid = qmc.Sobol(11, seed=6281).random_base2(8) * 2 - 1
    scales = (1.0, 1.0, 1.0, 0.68, 0.52, 0.34, 0.21, 0.14, 0.09, 0.058, 0.032, 0.02)
    result = improve(s.scene, grid, scales, 18, make, score, 25.0, explore=3, count=5, bound=1.35)
    if result is not None and result[0] > max(reference + 0.25, 17.0):
        yield result[1], float(result[0] - reference)
