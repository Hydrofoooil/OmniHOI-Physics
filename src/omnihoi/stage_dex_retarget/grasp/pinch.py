import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

from .geometry import association, normalize, quat, wxyz


def norm(x):
    return np.linalg.norm(x, axis=-1)


def frame(axis, up):
    x = normalize(axis)
    y = normalize(up - x * np.sum(x * up, axis=-1, keepdims=True))
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def contact_bands(s, o, origin, com, plane, rng, edge=False, rim=False):
    x, n = s.cloud(o)
    nup = s.obs["support_plane_normal"]
    if len(x) < 10:
        return []
    if rim:
        allowed = (x - plane + 0.009 * n) @ nup > -0.001
    else:
        allowed = (x - plane + 0.0105 * n) @ nup > (0.001 if edge else 0.006)
    from_hint = norm(x - origin)
    valid = np.flatnonzero(allowed & (from_hint < 0.193))
    if len(valid) < 8:
        return []
    if len(valid) > 2600:
        valid = np.sort(rng.choice(valid, 2600, replace=False))
    depth = np.geomspace(0.0035, 0.121, 24)
    query = x[valid, None] - n[valid, None] * depth[None, :, None]
    d, k = cKDTree(x).query(query.reshape(-1, 3))
    i = np.repeat(valid, len(depth))
    min_gap = norm(x[i] - x[k])
    line = normalize(x[i] - x[k])
    mu = np.minimum(np.sum(n[i] * line, 1), -np.sum(n[k] * line, 1))
    opp = -np.sum(n[i] * n[k], 1)
    ok = (mu > 0.47) & (opp > 0.37) & (min_gap > 0.0025) & (min_gap < 0.122) & allowed[k]
    if edge:
        ok &= abs(line @ nup) > 0.32 if rim else abs(line @ nup) < 0.57
    if not np.any(ok):
        return []
    i = i[ok]
    k = k[ok]
    mu = mu[ok]
    opp = opp[ok]
    lever = norm(np.cross(line[ok], x[i] - com))
    score = (
        0.61 * norm((x[i] + x[k]) * 0.5 - origin)
        + 0.15 * lever
        + 0.038 * (1.0 - mu)
        + 0.019 * (1.0 - opp)
        + 0.008 * abs(line[ok] @ nup)
        + 0.13 * min_gap[ok]
    )
    order = np.argsort(score)
    coords = np.rint(np.column_stack([x[i[order]], x[k[order]]]) / 0.009).astype(int)
    _, keep = np.unique(coords, axis=0, return_index=True)
    sel = order[np.sort(keep)[:750]]
    first = np.r_[i[sel], k[sel]]
    second = np.r_[k[sel], i[sel]]
    return (x[first], x[second], n[first], n[second], np.tile(score[sel], 2))


def samples(s, h, hints, limit, rng):
    q = np.asarray(hints)[rng.integers(0, len(hints), limit)].copy()
    q[:, :3] = 0.0
    q[:, 3:7] = [1.0, 0.0, 0.0, 0.0]
    lo, hi = s.ranges[h].T
    scale = np.r_[0.42, 0.34, 0.48, 0.11, 0.5, 0.53, 0.43, 0.5, 0.44, 0.55, 0.44, 0.54]
    perturb = rng.normal(0.0, scale, size=(len(q), 12))
    noise = rng.uniform(0.35, 1.3, size=(len(q), 1))
    q[:, 7:] = np.clip(q[:, 7:] + noise * perturb, lo, hi)
    withdraw = rng.random((len(q), 3)) < 0.4
    for j in range(3):
        mask = withdraw[:, j]
        q[mask, 13 + 2 * j : 15 + 2 * j] = np.minimum(
            hi[6 + j * 2 : 8 + j * 2], rng.uniform(1.29, 1.94, size=(np.sum(mask), 2))
        )
    ids = np.array([x[0] for x in s.pads[h].values()])
    centers = np.stack([x[1] for x in s.pads[h].values()])
    wrist = int(s.layout["hand_address"][h])
    joints = s.layout["joint_address"][h]
    m = s.m
    d = s.d
    d.qpos[wrist : wrist + 7] = q[0, :7]
    out = []
    for sample in q:
        d.qpos[joints] = sample[7:]
        mj.mj_kinematics(m, d)
        out.append(d.xpos[ids] + np.einsum("bij,bj->bi", d.xmat[ids].reshape(-1, 3, 3), centers))
    return (q, np.stack(out))


def candidates(s, h, o, hints, support, number=56, seed=10855, balance=0.0, edge=False, rim=False):
    if not hints:
        return ([], {})
    rng = np.random.default_rng(seed)
    n = s.obs["support_plane_normal"]
    m = s.m
    d = s.d
    wrist = np.stack(hints)[:, :3]
    ori = quat(np.stack(hints)[:, 3:7]).as_matrix()
    observed = np.stack([s.pad_centers(q) for q in hints])
    center = np.median(observed[:, :3], axis=(0, 1))
    com = d.xipos[s.layout["object_ids"][o]].copy()
    plane = d.geom_xpos[int(s.layout["table"])].copy()
    center = (1.0 - balance) * center + balance * com
    bands = contact_bands(s, o, center, com, plane, rng, edge, rim)
    if not bands:
        return ([], dict(bands=0))
    a, b, na, nb, prior = bands
    shape, pads = samples(s, h, hints, 1500, rng)
    radius = np.array([x[2] for x in s.pads[h].values()])
    elite = []
    direction = normalize(
        np.array(
            [
                [i, j, k]
                for i in (-1.0, 0.0, 1.0)
                for j in (-1.0, 0.0, 1.0)
                for k in (-1.0, 0.0, 1.0)
                if i or j or k
            ]
        )
    )
    vertices = [(int(key), v[np.unique(np.argmax(v @ direction.T, axis=0))]) for key, v in support]
    hits = 0
    for f in (1, 2, 3):
        p0 = a + (radius[0] + 0.0011) * na
        p1 = b + (radius[f] + 0.0011) * nb
        p0 += np.maximum(0.0, radius[0] + 0.0009 - (p0 - plane) @ n)[:, None] * n
        p1 += np.maximum(0.0, radius[f] + 0.0009 - (p1 - plane) @ n)[:, None] * n
        span = norm(p0 - p1)
        opening = norm(pads[:, 0] - pads[:, f])
        order = np.argsort(opening)
        msize = min(78000, max(19000, 59 * len(a)))
        pairs = rng.integers(0, len(a), msize)
        lo = np.searchsorted(opening[order], span[pairs] - 0.013)
        hi = np.searchsorted(opening[order], span[pairs] + 0.013)
        valid = hi > lo
        pairs = pairs[valid]
        if not len(pairs):
            continue
        posture = order[rng.integers(lo[valid], hi[valid])]
        source = 0.5 * (pads[posture, 0] + pads[posture, f])
        target = 0.5 * (p0[pairs] + p1[pairs])
        basis = frame(pads[posture, 0] - pads[posture, f], -source)
        axis = normalize(p0[pairs] - p1[pairs])
        up = n + np.tile(np.median(wrist, axis=0) - center, (len(target), 1)) * 3.5
        normbasis = frame(axis, up)
        twist = rng.uniform(-1.22, 1.22, len(target))
        rot = Rot.from_rotvec(twist[:, None] * axis).as_matrix() @ normbasis @ basis.transpose(0, 2, 1)
        delta = target - np.einsum("kij,kj->ki", rot, source)
        dest = pads[posture] @ rot.transpose(0, 2, 1) + delta[:, None]
        depth = (dest - plane) @ n - radius
        direction_cost = 1.0 - np.clip((np.einsum("aij,bij->ab", rot, ori).max(1) - 1.0) * 0.5, -1.0, 1.0)
        offset = cKDTree(wrist).query(delta)[0]
        cost = (
            prior[pairs]
            + 0.45 * offset
            + 0.021 * direction_cost
            + 0.16 * abs(opening[posture] - span[pairs])
        )
        cost += np.maximum(0.0, -0.001 - depth.min(1)) * 3.6 + 0.13 * norm(delta - np.median(wrist, axis=0))
        cost += 0.005 * (f - 1)
        accept = (depth.min(1) > -0.012) & ((delta - plane) @ n > 0.034) & (offset < 0.23)
        accept &= np.linalg.det(rot) > 0.96
        ids = np.flatnonzero(accept)
        rank = ids[np.argsort(cost[ids])[:650]]
        hits += len(rank)
        chosen = []
        for t in rank:
            k = pairs[t]
            q = shape[posture[t]].copy()
            q[:3] = delta[t]
            q[3:7] = wxyz(Rot.from_matrix(rot[t]))
            if any((norm(v[:3] - q[:3]) < 0.013 and norm(v[7:] - q[7:]) < 0.6 for v in chosen)):
                continue
            d.qpos[s.addr : s.addr + 7] = q[:7]
            d.qpos[s.joints] = q[7:]
            mj.mj_kinematics(m, d)
            z = min(
                (
                    float((d.xpos[key] - plane) @ n + (v @ (n @ d.xmat[key].reshape(3, 3))).min())
                    for key, v in vertices
                )
            )
            if z < -0.014:
                continue
            chosen.append(q)
            if len(chosen) >= 160:
                break
            loss = cost[t] + 2.6 * max(0.0, -z)
            elite.append((loss, f, q, np.array([p0[k], p1[k]])))
    elite.sort(key=lambda x: x[0])
    poses = []
    dedup = []
    checked = 0
    for price, f, q, target in elite[:185]:
        if any((association(q, x) < 0.014 for x in dedup)):
            continue
        dedup.append(q)
        checked += 1
        g = s.geometry(q)
        obj = g["objects"] == o
        inseam = np.maximum(0.0, g["margin"] - g["dist"])
        crossing = inseam.max(initial=0.0)
        if crossing > 0.034:
            continue
        links = tuple((int(s.pads[h][k][0]) for k in (0, f)))
        gap = 0.0
        for b1 in links:
            gap += np.min(np.abs(g["dist"][obj & (g["bodies"] == b1)] - 0.001), initial=0.022)
        c = s.d.contact
        own = (s.hands[c.geom] == h).all(1)
        self_depth = max(0.0, -float(c.dist[own].min(initial=0.0)))
        if self_depth > 0.016:
            continue
        val = price + 3.4 * crossing + 0.7 * gap + 3.5 * self_depth
        poses.append((val, f, q, target, links))
    poses.sort(key=lambda x: x[0])
    return (
        poses[:number],
        dict(bands=len(a), hits=hits, fit=len(elite), checked=checked, usable=len(poses)),
    )


def solve(s, h, o, poses, number=30):
    results = []
    for k, (price, f, q, target, links) in enumerate(poses[:number]):
        aim, cost = s.aim(q, (0, f), target, iterations=14)
        if cost > 0.0012:
            continue
        for mm in (1.5, 2.6):
            x, loss = s.approach(aim, o, links, compression=mm * 0.001, iterations=14)
            if loss > 6e-06:
                continue
            stat = s.summarize(x, o)
            if stat["other_mm"] > 3.8 or stat["compressed_mm"] > 4.2:
                continue
            if any((association(x, v[3]) < 0.0027 for v in results)):
                continue
            results.append((float(stat["closure"] - price), "pads", int(k), x, links, stat, float(mm)))
    return results
