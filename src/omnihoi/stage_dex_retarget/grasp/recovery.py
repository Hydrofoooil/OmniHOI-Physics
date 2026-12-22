from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import quat, wxyz
from .motion import ramp
from .search import smoothstep, transform


def lift_path(search, h, o, control, parameters):
    path = search.paths[o]
    start = path["initial"]
    g, j = path["begin"], path["end"]
    stride = search.t - search.t[g]
    remaining = search.t[j] - search.t
    n = search.n
    x = control.copy()
    shift = parameters[:3] * 0.0025
    pose = x[g].copy()
    pose[:3] += shift
    pose[3:7] = wxyz(Rotation.from_rotvec(parameters[3:6] * 0.024) * quat(pose[3:7]))
    lo, hi = search.fitter.ranges[h].T
    close = parameters[6:] * 0.025
    pose[7:] = np.clip(pose[7:] + close, lo, hi)
    path_pose = path["paths"][1].copy()
    progress = smoothstep(ramp(stride, 0.035, 0.56))
    if path["release"]:
        progress *= smoothstep(ramp(remaining, 0.04, 0.55))
    relative = quat(path_pose[:, 3:7]) * quat(start[3:7]).inv()
    path_pose[:, 3:7] = wxyz(
        Rotation.from_rotvec(relative.as_rotvec() * (0.7 * progress[:, None])) * quat(start[3:7])
    )
    move = path_pose[:, :3] - start[:3]
    height = move @ n
    tangent = move - height[:, None] * n
    lift = smoothstep(ramp(stride, 0.0, 0.32))
    if path["release"]:
        lift *= smoothstep(ramp(remaining, 0.0, 0.4))
    path_pose[:, :3] = (
        start[:3]
        + tangent * smoothstep(ramp(stride, 0.08, 0.45))[:, None]
        + (np.maximum(height, 0.068 * lift) + 0.017 * progress)[:, None] * n
    )
    active = transform(pose, start, path_pose)
    x[g : j + 1] = active[g : j + 1]
    x[g] = pose
    before = smoothstep(ramp(stride, -0.32, 0.0))
    x[:g, :3] += before[:g, None] * shift
    x[:g, 7:] = np.clip(x[:g, 7:] + before[:g, None] * close, lo, hi)
    return search.fixed_height(h, x)


def recover(search, pool, current, anchors, held):
    for h, o in search.owners:
        if held.get(str(o)) or not pool.get(h):
            continue
        paths = sorted(pool[h], key=lambda row: -row[0])
        selected = []
        for _, q, mark in paths:
            if all(np.linalg.norm(q[:, :3] - pose[:, :3]) > 0.045 for pose, _ in selected):
                selected.append((q, mark))
            if len(selected) == 3:
                break
        for initial, mark in selected:
            directions = qmc.Sobol(18, scramble=True, seed=10855).random_base2(6)
            center = np.zeros(18)
            top = None
            for step, radius in enumerate((1.35, 0.84, 0.48, 0.23)):
                points = center + radius * (2 * directions[16 * step : 16 * (step + 1)] - 1)
                if not step:
                    points[0] = center
                for point in np.clip(points, -2.5, 2.5):
                    proposal = lift_path(search, h, o, initial, point)
                    try:
                        trial = search.short_test(h, o, proposal)
                    except (mj.FatalError, FloatingPointError):
                        continue
                    except RuntimeError as error:
                        if not any(key in str(error) for key in ("clock diverged", "MuJoCo warning")):
                            raise
                        continue
                    score = (
                        trial["score"]
                        + 0.85 * trial["free"]
                        + 0.6 * trial["grip"]
                        - 0.004 * float(point @ point)
                    )
                    if np.isfinite(score) and (top is None or score > top[0]):
                        top = score, proposal
                        center = point
                if top and top[0] > 7.3:
                    break
            if top is None:
                continue
            _, x = top
            controls = current.copy()
            controls[:, h] = x
            yield controls, {**anchors, h: mark}
            if top[0] > 5.0:
                controls = controls.copy()
                g = search.paths[o]["begin"]
                w = smoothstep(ramp(search.t - search.t[g], 0.38, 0.88))
                restored = initial.copy()
                restored[:, :3] += x[g, :3] - initial[g, :3]
                controls[:, h, :3] += w[:, None] * (restored[:, :3] - x[:, :3])
                controls[:, h] = search.fixed_height(h, controls[:, h])
                yield controls, {**anchors, h: mark}
