import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import association, normalize, quat, wxyz
from .lift import rollout
from .motion import norm, ramp
from .pickup import preshape
from .pinch import candidates, solve
from .search import clip_norm, smoothstep
from .side_grasp import RimGrasp
from .support import smooth


def finger_grasps(pair, controls, direction):
    s, h, o, n = pair.search, pair.hand, pair.object, pair.n
    probe = RimGrasp(s, h, o)
    a, _ = pair.path["span"]
    t = s.t
    edge = np.minimum(t - t[probe.begin], t[pair.path["end"]] - t)
    rise = smoothstep(ramp(edge, 0.065, 0.59))
    follow = smoothstep(ramp(edge, 0.32, 1.11))
    ref = smooth(pair.path["observed"], t, 0.215)[:, :3] - probe.start[:3]
    up = ref @ n
    xy = clip_norm(ref - up[:, None] * n, 0.09)
    choices = []
    for _, pose, opened, finger in probe.grasps(direction):
        for variant in range(4):
            relief = 0.4 if variant % 2 else 0.22
            arm = probe.approach(pose, opened, advance=variant == 3)
            arm[:, :3] += rise[:, None] * n * (0.082 if variant < 2 else 0.101)
            arm[:, :3] += follow[:, None] * (relief * xy + n * np.maximum(0.0, up[:, None] - 0.081) * 0.52)
            if variant == 1:
                arm[:, :3] -= n * 0.0015 * smoothstep(ramp(edge, -0.18, -0.04))[:, None]
            if variant == 2:
                d = normalize(probe.fit.pad_centers(pose)[[0, finger]].mean(0) - probe.com)
                axis = normalize(np.cross(n, d))
                turn = Rotation.from_rotvec(rise[:, None] * axis * 0.27)
                arm[:, :3] += turn.apply(pose[:3] - probe.com) - (pose[:3] - probe.com)
                arm[:, 3:7] = wxyz(turn * quat(arm[:, 3:7]))
            arm = s.fixed_height(h, arm, -0.0018)
            q = controls.copy()
            q[:, h] = arm
            score = pair.lift_quality(q, a + 0.18, a + 1.53)
            if np.isfinite(score):
                links = (probe.ids[0], probe.ids[finger])
                choices.append((score, arm, {"anchors": links, "score": score}))
            if score > 5.72:
                break
        if sum(row[0] > 5.47 for row in choices) >= 8:
            break
    return sorted(choices, key=lambda row: -row[0])


def edge_quality(pair, arm):
    s, h, o, n = pair.search, pair.hand, pair.object, pair.n
    a, b = pair.path["span"]
    q = s.wait.copy()
    q[:, h] = arm
    result = rollout(pair.scene, q, min(a + 1.36, b) + pair.scene.dt)
    if result is None:
        return -np.inf
    r, u, _ = result
    x = r[round((a + 0.24) * 240) :: 4, o]
    if len(x) < 6:
        return -np.inf
    up = (x[:, 7:10] - r[0, o, 7:10]) @ n
    gap = x[:, :3] @ n + (quat(x[:, 3:7]).inv().apply(n) @ pair.mesh.T).min(1) - pair.floor
    grip = (x[:, 10] > 0.08 * pair.weight) & (
        (x[:, 13] > 0.07 * pair.weight) | (x[:, 12] > 0.2 * pair.weight) | (x[:, 11] < 0.01)
    )
    value = (
        grip
        * ramp(up, 0.004, 0.045)
        * (2.4 + 1.35 * (x[:, 11] < 0.01) + 2.6 * ramp(gap, 0.001, 0.005) + 2.6 * ramp(gap, 0.001, 0.036))
    )
    return float(0.6 * value.mean() + 0.4 * value[-18:].mean() - 13 * ramp(u[:, h, 8], 450, 1350).mean())


def edge_grasps(pair, controls):
    s, h, o, n, path = pair.search, pair.hand, pair.object, pair.n, pair.path
    a, b = path["span"]
    t, fit, g, start = s.t, s.fitter, path["begin"], path["initial"]
    s.pose_at(h, o, g, start)
    hints = [p for _, _, p in s.hint_poses(h, o, 14)] or [s.ready[g, h].copy()]
    pads = np.stack([fit.pad_centers(q) for q in hints])
    observed = np.median(pads[:, :3], axis=(0, 1))
    points = quat(start[3:]).apply(s.object_hull(o)) + start[:3]
    center = points.mean(0)
    tangent = normalize(np.cross(n, np.cross(observed - center, n)))
    if norm(tangent) < 0.5:
        return []
    flat = np.ptp(points @ n) < 0.05
    age = t - a
    remaining = b - t
    lift = smoothstep(ramp(age, 0.0, 0.48)) * smoothstep(ramp(remaining, 0.0, 0.53))
    follow = smoothstep(ramp(age, 0.26, 0.88)) * smoothstep(ramp(remaining, 0.25, 0.95))
    delta = smooth(path["paths"][1], t, 0.24)[:, :3] - start[:3]
    up = delta @ n
    xy = clip_norm(delta - up[:, None] * n, 0.12)
    move = lift[:, None] * n * 0.058 + follow[:, None] * (
        0.45 * xy + n * np.maximum(0.0, up[:, None] - 0.055)
    )
    close = 1.0 - smoothstep(ramp(np.maximum(-age, -remaining), 0.065, 0.29))
    arms = []
    for index, angle in enumerate((0.0, 0.77, -0.88, 1.39, -1.53)):
        direction = Rotation.from_rotvec(n * angle).apply(tangent)
        projection = (points - center) @ direction
        edge = points[projection > np.quantile(projection, 0.89)]
        if not len(edge):
            continue
        poses = np.stack(hints)
        poses[:, :3] += edge.mean(0) - observed
        s.pose_at(h, o, g, start)
        choices, _ = candidates(
            fit, h, o, list(poses), s.support[h], number=88, seed=2249 + index, edge=flat, rim=True
        )
        seen = []
        ranked = []
        for _, _, _, pose, links, _, _ in solve(fit, h, o, choices, 64):
            if any(association(pose, other) < 0.008 for other in seen):
                continue
            seen.append(pose)
            for mode in (0, 1, 2):
                arm = preshape(s, h, o, pose, links, mode)
                for depth in (0.0005, 0.00255):
                    trial = arm.copy()
                    trial[:, :3] += move
                    trial[:, :3] -= n * depth * close[:, None]
                    trial = s.fixed_height(h, trial, -0.00185)
                    value = edge_quality(pair, trial)
                    if value > -0.5:
                        ranked.append((value, trial, links))
                    if value > 6.8:
                        break
            if len(seen) >= 9:
                break
        for _, arm, links in sorted(ranked, key=lambda row: -row[0])[:6]:
            q = controls.copy()
            q[:, h] = arm
            value = pair.lift_quality(q, a + 0.22, min(b, a + 1.65) + pair.scene.dt)
            if np.isfinite(value):
                arms.append((value, arm, {"anchors": links, "score": value}))
        if sum(v > 5.8 for v, _, _ in arms) >= 5:
            break
    return sorted(arms, key=lambda row: -row[0])
