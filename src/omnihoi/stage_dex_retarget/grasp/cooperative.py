from itertools import batched, islice

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import association, normalize, quat, samples, wxyz
from .handling import sustained
from .lift import rollouts
from .motion import norm, ramp
from .pickup import preshape
from .search import qmix, smoothstep, transform
from .support import smooth
from .sweep import descent


def shared_span(scene, obs):
    if scene.hand_count != 2:
        return False
    o = scene.tool
    if not obs["object_dynamic"][o]:
        return False
    cloud = scene.mesh(str(obs["object_names"][o])).reshape(-1, 3)
    axes = np.linalg.eigh(np.cov(cloud.T))[1]
    thin, width, length = np.sort(np.ptp(cloud @ axes, axis=0))
    if length < 0.26 or length < 4.35 * width or thin > 0.039:
        return False
    center = obs["object_position"][:, o]
    hands = obs["hand_qpos"][:, :, :3]
    near = norm(hands - center[:, None]) < 0.18 + 0.37 * length
    separation = norm(hands[:, 0] - hands[:, 1])
    return bool(np.mean(near.all(1) & (separation > 0.45 * length)) > 0.16)


def directions(search, o):
    path = search.paths[o]
    fit = search.fitter
    reflect = np.diag([1.0, -1.0, 1.0])
    joint = np.asarray(fit.ranges).mean(2)
    signs = np.ones(joint.shape[1])

    def samples(h, shape):
        search.pose_at(h, o, path["begin"], path["initial"])
        return fit.pad_centers(np.r_[np.zeros(3), 1.0, 0.0, 0.0, 0.0, shape])

    for i, delta in enumerate(np.eye(len(signs)) * 0.04):
        target = samples(0, joint[0] + delta) @ reflect
        errors = [norm(target - samples(1, joint[1] + sign * delta)).sum() for sign in (1, -1)]
        signs[i] = 1 if errors[0] < errors[1] else -1
    return reflect, joint, signs


def seat(fit, h, q, fingers, cloud, axis, n, floor):
    loc = fit.pad_centers(q)[fingers]
    side = np.cross(n, axis)
    section = np.mean(loc @ axis)
    part = cloud[abs(cloud @ axis - section) < 0.018]
    if len(part) < 12:
        return q
    lateral = part @ side
    centers = []
    for i, digit in enumerate(fingers):
        direction = 1 if loc[i] @ side > np.mean(loc @ side) else -1
        edge = part[direction * lateral >= np.quantile(direction * lateral, 0.88)]
        radius = fit.pads[h][digit][2]
        center = np.median(edge, axis=0) + side * direction * (radius + 0.0005)
        center += axis * (section - center @ axis)
        center += n * max(0.0, floor + radius + 0.0009 - center @ n)
        centers.append(center)
    pose, loss = fit.aim(q, tuple(fingers), np.asarray(centers), iterations=21)
    return pose if loss < 0.00055 else q


def coordinated(search, pool, edges=False):
    s = search
    fit = s.fitter
    o, t, n = s.tool, s.t, s.n
    path = s.paths[o]
    start = path["initial"]
    g, j = path["begin"], path["end"]
    if j <= g + 2:
        return
    reflect, joint, signs = directions(s, o)
    cloud = quat(start[3:]).apply(s.object_hull(o)) + start[:3]
    axis = np.linalg.eigh(np.cov(cloud.T))[1][:, -1]
    axis = normalize(axis - n * (n @ axis))
    width = np.cross(n, axis)
    basis = np.stack([axis, width, n], axis=1)
    projected = cloud @ basis
    center = basis @ ((projected.min(0) + projected.max(0)) * 0.5)
    length = np.ptp(projected[:, 0])
    flip = np.eye(3) - 2.0 * np.outer(axis, axis)
    observed = smooth(path["observed"], t, 0.19)
    move = observed[:, :3] - observed[0, :3]
    up = move @ n
    u = np.minimum(t - t[g], t[j] - t)
    lift = smoothstep(ramp(u, 0.04, 0.48))
    carry = smoothstep(ramp(u, 0.21, 0.89))
    delta = (move - up[:, None] * n) * carry[:, None]
    delta += np.maximum(up * carry + 0.009 * lift, 0.068 * lift)[:, None] * n
    turn = (quat(observed[:, 3:]) * quat(observed[0, 3:]).inv()).as_rotvec() @ n
    angle = carry * np.clip(turn, -0.6, 0.6)
    orientation = Rotation.from_rotvec(angle[:, None] * n) * quat(start[3:])
    y = np.column_stack((start[:3] + delta, wxyz(orientation)))
    if edges:
        points, _ = samples(s.scene, str(s.obs["object_names"][o]), 5400)
        surface = quat(start[3:]).apply(points) + start[:3]
    for h in sorted(pool):
        visited = []
        for _, motion, mark in sorted(pool[h], key=lambda row: -row[0]):
            raw = motion[g].copy()
            if any(norm(raw[:3] - q[:3]) < 0.012 for q in visited):
                continue
            visited.append(raw)
            if len(visited) > 6:
                break
            s.pose_at(h, o, g, start)
            fingers = [i for i, p in fit.pads[h].items() if p[0] in mark["anchors"]]
            if len(fingers) < 2:
                continue
            if edges:
                fingers = fingers[:2]
            midpoint = fit.pad_centers(raw)[fingers].mean(0)
            sign = 1.0 if (raw[:3] - center) @ axis > 0 else -1.0
            for offset, compression in ((0.28, 0.0022), (0.36, 0.0027), (0.21, 0.0015)):
                pose = raw.copy()
                pose[:3] += axis * (sign * length * offset - (midpoint - center) @ axis)
                other = pose.copy()
                other[:3] = center + flip @ (pose[:3] - center)
                other[3:7] = wxyz(Rotation.from_matrix(flip @ quat(pose[3:7]).as_matrix() @ reflect))
                other[7:] = joint[1 - h] + signs * (pose[7:] - joint[h])
                hands = {}
                for side, q in ((h, pose), (1 - h, other)):
                    s.pose_at(side, o, g, start)
                    links = [fit.pads[side][i][0] for i in fingers]
                    if edges:
                        q = seat(fit, side, q, fingers, surface, axis, n, s.scene.traj.support_plane_offset)
                    x, loss = fit.approach(q, o, links, compression=compression, iterations=21)
                    if loss > 0.00012:
                        break
                    hands[side] = (x, links)
                if len(hands) != 2:
                    continue
                for mode in (0, 1, 2):
                    result = s.wait.copy()
                    marks = {}
                    for side, (q, links) in hands.items():
                        arm = preshape(s, side, o, q, links, mode)
                        arm[g : j + 1] = transform(q, start, y[g : j + 1])
                        if edges:
                            arm[:, :3] -= 0.004 * n * smoothstep(ramp(u, -0.27, -0.05))[:, None]
                            arm = s.fixed_height(side, arm, -0.00185)
                        else:
                            arm = s.fixed_height(side, arm)
                        result[:, side] = arm
                        marks[side] = dict(anchors=links)
                    yield result, marks


def support_candidates(goal, q, trace, h, clearance):
    s, o, t = goal.search, goal.o, goal.t
    a, b = goal.handling.window
    keys = np.flatnonzero((t > a) & (t < b))
    if not len(keys):
        return
    pivot = int(keys[len(keys) // 2])
    x = trace[s.keys * 4, o, :7]
    pose = x[pivot]
    points = samples(s.scene, str(s.obs["object_names"][o]), 3800)[0]
    points = quat(pose[3:]).apply(points) + pose[:3]
    center = points.mean(0)
    hints = [transform(s.ready[i, h], s.poses_at_keys[i, o], pose) for i in keys]
    start = np.median([row[:3] for row in hints], axis=0)
    toward = normalize(start - center)
    other = q[pivot, 1 - h]
    fit = s.fitter
    s.pose_at(1 - h, o, pivot, pose)
    busy = cKDTree(fit.pad_centers(other))
    s.pose_at(h, o, pivot, pose)
    normal = np.linalg.eigh(np.cov(points.T))[1][:, 0]
    away = normalize(toward - normal * (toward @ normal))
    side = np.cross(away, normal)
    tip, _, radius, _ = fit.pads[h][1]
    choices = []
    for v in qmc.Sobol(8, seed=8918).random_base2(9) * 2 - 1:
        finger = hints[int((v[0] + 1) * 0.5 * len(hints))].copy()
        finger[10:13] = [0.15 * v[1], 0.18 + 0.29 * v[2], 0.29 + 0.31 * v[3]]
        finger[7:10] = [0.87 + 0.52 * v[1], 0.9 + 0.65 * v[2], 1.25 + 0.46 * v[3]]
        finger[13:] = np.clip(finger[13:], 0.9, 1.74)
        finger[7:] = np.clip(finger[7:], *fit.ranges[h].T)
        orientation = quat(finger[3:7])
        reach = orientation.inv().apply(fit.pad_centers(finger)[1] - finger[:3])
        ray = normalize(away + v[4] * 1.7 * side + v[5] * 0.98 * normal)
        point = points[np.argmax(points @ ray)]
        if busy.query(point)[0] < 0.029:
            continue
        approach = normalize((1 - 0.28 * abs(v[6])) * toward + 0.66 * v[6] * normal + 0.66 * v[7] * side)
        original = normalize(orientation.apply(reach))
        axis = normalize(np.cross(original, -approach))
        swing = Rotation.from_rotvec(axis * np.arccos(np.clip(-original @ approach, -1, 1)))
        rotation = Rotation.from_rotvec(approach * (np.pi * v[0])) * swing * orientation
        finger[3:7] = wxyz(rotation)
        finger[:3] = point + ray * (radius + 0.001) - rotation.apply(reach)
        hands = q[pivot].copy()
        hands[h] = finger
        if norm(finger[:3] - other[:3]) < 0.156 or clearance.depth(hands) > 0.001:
            continue
        sol, loss = fit.approach(finger, o, [tip], 0.00024, 10)
        if loss > 1.5e-6:
            continue
        geom = fit.geometry(sol)
        match = (geom["objects"] == o) & (geom["bodies"] == tip)
        if not match.any():
            continue
        direction = geom["normal"][match][0]
        if direction @ approach < 0.1:
            continue
        distance = busy.query(fit.pad_centers(sol))[0].min()
        if distance < 0.024 or any(association(sol, entry[1]) < 0.012 for entry in choices):
            continue
        cost = norm(sol[:3] - start) + 0.032 * (quat(sol[3:7]) * orientation.inv()).magnitude()
        choices.append((cost - distance * 0.69 + 12 * loss, sol, direction))
    choices.sort(key=lambda row: row[0])
    dt = np.minimum(t - a, b - t)
    weight = smoothstep(ramp(dt, -0.6, -0.1))
    contact = smoothstep(ramp(dt, -0.06, 0.21))
    rotation = quat(x[:, 3:7]) * quat(pose[3:7]).inv()
    for cost, sol, direction in choices[:90]:
        move = normalize(sol[:3] - center)
        aligned = transform(sol, pose, x)
        for slack in (0.0008, 0.0025, -0.00025):
            path = aligned.copy()
            path[:, :3] += rotation.apply(
                (1 - contact[:, None]) * (0.055 * move + 0.028 * direction) + direction * slack
            )
            trial = q.copy()
            trial[:, h] = s.fixed_height(h, qmix(q[:, h], path, weight), -0.00185)
            if clearance.sample(trial)[1].max() <= 0.0018:
                yield trial, cost


def assist(goal, q, marks, trace, wrists, clearance):
    s, o = goal.search, goal.o
    if goal.mode is not None or s.scene.cooperative or goal.handling.moving != {o}:
        return
    owners = [h for h, obj in s.owners if obj == o]
    if len(owners) != 1:
        return
    h = 1 - owners[0]
    if h in marks or (s.obs["contact_object_index"][:, h] == o).any(1).sum() < 6:
        return
    a, b = goal.handling.window
    time = np.arange(len(trace)) / 240
    window = (time > a) & (time < b)
    if (window & (wrists[:, h, 10] > 0.06)).sum() > 0.25 * 240:
        return
    weight = goal.handling.weight[o]
    options = list(islice(support_candidates(goal, q, trace, h, clearance), 90))
    best = None
    for batch in batched(options, 20):
        for (trial, cost), out in zip(batch, rollouts(s.scene, [v[0] for v in batch])):
            if out is None:
                continue
            r, u, _ = out
            x = r[:, o]
            together = window & (x[:, 11] < 0.02) & (u[:, h, 10] > 0.06) & (u[:, 1 - h, 10] > 0.06)
            length, hold = together.sum() / 240, sustained(together, 240)
            force = uniform_filter1d(u[:, h, 8], 13).max()
            shift = norm(x[:, 7:10] - trace[:, o, 7:10])
            fall = descent(x, goal.n, weight)
            if hold < 0.24 or shift.max() > 0.018 or force > 28 or fall > 0.012:
                continue
            angle = (quat(x[:, 3:7]) * quat(trace[:, o, 3:7]).inv()).magnitude()
            tail = norm(x[-54:, 7:10].mean(0) - x[0, 7:10])
            value = (
                6 * min(1, length / 0.88)
                + 5 * min(1, hold / 0.4)
                - 8 * cost
                - 4 * np.log1p(force / 20)
                - 100 * shift.mean()
                - 44 * shift.max()
                - 8 * angle.mean()
                - 85 * tail
                - 300 * fall
            )
            if value > 0 and (best is None or value > best[0]):
                best = value, trial, out, together[::4]
    if best is not None:
        score, trial, out, active = best
        mark = {"anchors": (s.fitter.pads[h][1][0],), "object": o, "active": active}
        yield trial, {**marks, h: mark}, out, float(score)
