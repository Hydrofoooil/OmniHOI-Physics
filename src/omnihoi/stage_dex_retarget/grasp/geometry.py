from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from ..bounded_step import box_solve


def quat(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def wxyz(r):
    return np.roll(r.as_quat(), 1, axis=-1)


def digit(name):
    for i, part in enumerate(("thumb", "index", "mid", "ring", "pinky")):
        if "_" + part + "_" in name:
            return i
    return 5


class ContactFit:
    def __init__(self, root, obs, reach=0.013, preload=0.00035):
        self.layout = L = root.layout
        self.obs = obs
        self.reach = reach
        self.preload = preload
        m = self.m = root.geometry
        m.geom_margin[:] = root.margins
        geom = L["hands"]
        self.objects = L["objects"].copy()
        self.objects[L["table"]] = -2
        self.hands = geom
        self.physical = (geom >= 0) & (m.geom_contype & 1 > 0)
        self.original_margin = m.geom_margin.copy()
        m.geom_conaffinity[self.physical] |= 8
        m.body_conaffinity[np.unique(m.geom_bodyid[self.physical])] |= 8
        self.d = mj.MjData(m)
        self.labels = np.array([digit(m.body(int(b)).name) for b in m.geom_bodyid])
        ji = {p: j for j, p in enumerate(m.jnt_qposadr)}
        self.dofs = []
        self.ranges = []
        for a, j in zip(L["hand_address"], L["joint_address"], strict=True):
            idx = [ji[t] for t in j]
            self.dofs.append(np.r_[m.jnt_dofadr[ji[a]] + np.arange(6), m.jnt_dofadr[idx]])
            self.ranges.append(m.jnt_range[idx])
        assert all((len(i) == 18 for i in self.dofs))
        self.six = np.empty((3, m.nv))
        self._h = -1

    def place(self, i, h):
        m, d, L = (self.m, self.d, self.layout)
        self.i = i
        if self._h != h:
            m.geom_margin[:] = self.original_margin
            m.geom_margin[self.physical & (self.hands == h)] = self.reach
            self._h = h
        for j, a in enumerate(L["hand_address"]):
            if j != h:
                d.qpos[a : a + 3] = np.array([3.0, 3.0 + j, 3.0])
        for j, a in enumerate(L["object_address"]):
            if a < 0:
                continue
            d.qpos[a : a + 3] = self.obs["object_position"][i, j]
            d.qpos[a + 3 : a + 7] = self.obs["object_quaternion"][i, j]
        self.h = h
        self.addr = L["hand_address"][h]
        self.joints = L["joint_address"][h]
        self.assign = int(self.obs["hand_object_assignment"][h])
        self.marks = self.obs["contact_object_index"][i, h].reshape(5, -1)

    def put(self, q):
        m, d = (self.m, self.d)
        d.qpos[self.addr : self.addr + 7] = q[:7]
        d.qpos[self.joints] = q[7:]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_collision(m, d)
        if any((w.number for w in d.warning)):
            raise RuntimeError("MuJoCo warning during scratch contact query")

    def geometry(self, q):
        self.put(q)
        d, m = (self.d, self.m)
        c = d.contact
        ids = np.flatnonzero((c.geom >= 0).all(axis=1))
        a, b = c.geom[ids].T
        flip = self.hands[a] != self.h
        hand = np.where(flip, b, a)
        other = np.where(flip, a, b)
        obj = self.objects[other]
        ok = (self.hands[hand] == self.h) & self.physical[hand] & (obj != -1)
        ids, hand, obj, flip, other = [v[ok] for v in (ids, hand, obj, flip, other)]
        bodies = m.geom_bodyid[hand]
        keys = (obj + 2) * m.nbody + bodies
        order = np.lexsort((c.dist[ids], keys))
        take = order[np.unique(keys[order], return_index=True)[1]]
        p = ids[take]
        normal = c.frame[p, :3].copy()
        normal[~flip[take]] *= -1.0
        clearance = self.original_margin[hand[take]] + self.original_margin[other[take]]
        return dict(
            ids=p,
            bodies=bodies[take],
            objects=obj[take],
            fingers=self.labels[hand[take]],
            dist=c.dist[p],
            normal=normal,
            margin=clearance,
            point=c.pos[p].copy(),
        )

    def choose(self, g):
        anchors = {}
        for o in np.unique(self.marks):
            if o < 0:
                continue
            for f in np.flatnonzero((self.marks == o).any(1)):
                rows = np.flatnonzero((g["objects"] == o) & (g["fingers"] == f))
                if not len(rows):
                    continue
                r = rows[np.argmin(g["dist"][rows])]
                if g["dist"][r] <= self.reach:
                    anchors[int(o), int(f)] = int(g["bodies"][r])
        return anchors

    def rows(self, g, anchors, details=False):
        obj = g["objects"]
        dist = g["dist"]
        allowed = g["margin"].copy()
        allowed[obj == -2] = 0.0005
        w = np.ones(len(obj))
        active = []
        missing = 0.0
        for (o, f), body in anchors.items():
            hit = np.flatnonzero((obj == o) & (g["bodies"] == body))
            if not len(hit):
                missing += 0.5 * self.reach
                continue
            r = int(hit[0])
            active.append(r)
            allowed[r] -= self.preload if self.obs["object_dynamic"][o] else 6e-05
        residual = allowed - dist
        w[residual < 0.0] = 0.0
        if len(active):
            active = np.array(active)
            w[active] = np.where(residual[active] < 0.0, 0.48, 1.0)
        r = residual * w
        score = float(np.abs(r).sum()) + missing
        if not details:
            return score
        ids = np.flatnonzero(w > 0.0)
        jac = np.empty((len(ids), 18))
        for j, k in enumerate(ids):
            mj.mj_jac(self.m, self.d, self.six, None, g["point"][k], int(g["bodies"][k]))
            jac[j] = w[k] * (g["normal"][k] @ self.six[:, self.dofs[self.h]])
        return (score, jac, r[ids])

    def step(self, q, dq):
        result = q.copy()
        result[:3] += dq[:3]
        result[3:7] = wxyz(quat(q[3:7]) * Rotation.from_rotvec(dq[3:6]))
        result[7:] += dq[6:]
        return result

    def fit(self, q0, iterations=25, transported=None):
        jmin, jmax = self.ranges[self.h].T
        q = np.asarray(q0, dtype=float).copy()
        q[7:] = np.clip(q[7:], jmin, jmax)
        g = self.geometry(q)
        anchors = self.choose(g)
        score = self.rows(g, anchors)
        initial = score
        anchor_total = len(anchors)
        peak = lambda e: float(max(0.0, -np.min(e["dist"], initial=0.0)))
        initial_depth = peak(g)
        limits = np.r_[np.full(3, 0.011), np.full(3, 0.09), np.full(12, 0.19)]
        caps = np.r_[np.full(3, 0.1), np.full(3, 0.55), np.full(12, 0.67)]
        metric = np.r_[np.ones(3), np.full(3, 0.059), np.full(12, 0.033)]
        used = False
        if transported is not None and score > 1e-05:
            angle = quat(q0[3:7]).inv() * quat(transported[3:7])
            delta = np.r_[transported[:3] - q0[:3], angle.as_rotvec(), transported[7:] - q0[7:]]
            if np.max(np.abs(delta) / caps) <= 1.0:
                tg = self.geometry(transported)
                value = self.rows(tg, anchors)
                if value + 1e-05 < score and peak(tg) <= peak(g) + 0.0001:
                    q = transported.copy()
                    score = value
                    g = tg
                    used = True
                else:
                    self.put(q)
        count = 0
        for _ in range(iterations):
            if score <= 1e-05:
                break
            _, J, r = self.rows(g, anchors, True)
            if not len(r):
                break
            angles = (quat(q0[3:7]).inv() * quat(q[3:7])).as_rotvec()
            delta = np.r_[q[:3] - q0[:3], angles, q[7:] - q0[7:]]
            lo = np.maximum(-limits, -caps - delta)
            hi = np.minimum(limits, caps - delta)
            lo[6:] = np.maximum(lo[6:], jmin - q[7:])
            hi[6:] = np.minimum(hi[6:], jmax - q[7:])
            if np.any(lo > hi + 1e-09):
                break
            step = box_solve(J.T @ J + np.diag(0.027 * metric**2), J.T @ r, np.minimum(lo, hi), hi)
            if np.max(np.abs(metric * step)) < 1e-06:
                break
            for rate in (1.0, 0.5, 0.25, 0.125, 0.0625):
                trial = self.step(q, rate * step)
                tg = self.geometry(trial)
                value = self.rows(tg, anchors)
                if value < score - 1e-07 and peak(tg) < peak(g) + 0.0002:
                    q, score, g = (trial, value, tg)
                    count += 1
                    break
            else:
                break
        return (
            q,
            dict(
                anchor_count=anchor_total,
                steps=count,
                seed=used,
                start_depth=initial_depth,
                end_depth=peak(g),
                start=initial,
                end=score,
                droot=np.linalg.norm(q[:3] - q0[:3]),
            ),
        )


def pair_ranks(g, o, reach=0.024):
    use = np.flatnonzero((g["objects"] == o) & (g["dist"] < reach))
    if len(use) < 2:
        return []
    f = g["fingers"][use]
    d = g["dist"][use]
    nearest = np.array([np.min(d[f == j], initial=1.0) for j in range(6)])
    keep = d - nearest[f] < 0.01
    use = use[keep]
    i, j = np.triu_indices(len(use), 1)
    u, v = (use[i], use[j])
    p = g["point"][u] - g["point"][v]
    length = np.linalg.norm(p, axis=1)
    p /= np.maximum(length, 1e-09)[:, None]
    opp = -np.einsum("ij,ij->i", g["normal"][u], g["normal"][v])
    x = np.einsum("ij,ij->i", g["normal"][u], p)
    y = -np.einsum("ij,ij->i", g["normal"][v], p)
    gaps = np.abs(g["dist"][u] - 0.0017) + np.abs(g["dist"][v] - 0.0017)
    a, b = (g["fingers"][u], g["fingers"][v])
    score = (
        1.7 * opp
        + 1.6 * np.minimum(x, y)
        + 0.45 * (x + y)
        + 0.28 * ((a == 0) | (b == 0))
        - 0.15 * ((a == 5) | (b == 5))
        - 49 * gaps
    )
    ok = (a != b) & (length > 0.006) & (opp > -0.25) & (np.minimum(x, y) > -0.4)
    ranking = []
    for z in np.argsort(-score):
        if not ok[z]:
            continue
        ranking.append((float(score[z]), (int(u[z]), int(v[z])), float(opp[z]), float(min(x[z], y[z]))))
    return ranking


def association(q, other):
    d = np.linalg.norm(q[:3] - other[:3])
    angle = (quat(q[3:7]) * quat(other[3:7]).inv()).magnitude()
    finger = np.linalg.norm(q[7:] - other[7:])
    return np.sqrt(d * d + (0.05 * angle) ** 2 + (0.016 * finger) ** 2)


class PhaseFit(ContactFit):
    def objective(self, g, o, anchors, goals, details=False):
        selected = g["objects"] == o
        gap = g["dist"]
        target = g["margin"].copy()
        target[~selected] += 0.00045
        target[g["objects"] == -2] = 0.0023
        target[selected] -= 6e-05
        w = np.ones(len(gap))
        missing = 0.0
        for b, goal in zip(anchors, goals, strict=True):
            ids = np.flatnonzero(selected & (g["bodies"] == b))
            if not len(ids):
                missing += (self.reach * 0.95) ** 2
                continue
            i = int(ids[0])
            target[i] -= goal
            w[i] = 1.15 if gap[i] >= target[i] else 1.35
        r = target - gap
        w[(r < 0) & (w == 1)] = 0.0
        w[(r > 0) & ~selected] *= 1.7
        cost = float(missing + w * r @ (w * r))
        if not details:
            return cost
        ids = np.flatnonzero(w > 0.0)
        jac = np.empty((len(ids), 18))
        for j, k in enumerate(ids):
            from mujoco import mj_jac

            mj_jac(self.m, self.d, self.six, None, g["point"][k], int(g["bodies"][k]))
            jac[j] = w[k] * (g["normal"][k] @ self.six[:, self.dofs[self.h]])
        return (cost, jac, w[ids] * r[ids])

    def approach(self, q0, o, anchors, compression=0.00045, iterations=16, extra=()):
        jmin, jmax = self.ranges[self.h].T
        q0 = q0.copy()
        q0[7:] = np.clip(q0[7:], jmin, jmax)
        q = q0.copy()
        goals = [compression - 6e-05] * len(anchors) + [compression * 0.48 - 6e-05] * len(extra)
        bodies = tuple(anchors) + tuple(extra)

        def assess(q, details=False):
            g = self.geometry(q)
            return self.objective(g, o, bodies, goals, details)

        caps = np.r_[np.full(3, 0.042), np.full(3, 0.43), np.full(12, 0.68)]
        metric = np.r_[np.ones(3), np.full(3, 0.056), np.full(12, 0.029)]
        step = np.r_[np.full(3, 0.008), np.full(3, 0.085), np.full(12, 0.18)]
        loss = assess(q)
        for i in range(iterations):
            if loss < 2.5e-10:
                break
            _, J, r = assess(q, True)
            if not len(J):
                break
            delta = np.r_[q[:3] - q0[:3], (quat(q0[3:7]).inv() * quat(q[3:7])).as_rotvec(), q[7:] - q0[7:]]
            lo = np.maximum(-step, -caps - delta)
            hi = np.minimum(step, caps - delta)
            lo[6:] = np.maximum(lo[6:], jmin - q[7:])
            hi[6:] = np.minimum(hi[6:], jmax - q[7:])
            if np.any(lo > hi + 1e-07):
                break
            dq = box_solve(J.T @ J + np.diag(0.012 * metric**2), J.T @ r, np.minimum(lo, hi), hi)
            if np.max(abs(metric * dq)) < 1e-06:
                break
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                trial = self.step(q, alpha * dq)
                val = assess(trial)
                if val < loss - 1e-13:
                    q = trial
                    loss = val
                    break
            else:
                break
        return (q, loss)

    def summarize(self, q, o):
        g = self.geometry(q)
        ranks = pair_ranks(g, o, 0.00225)
        active = g["objects"] == o
        score, pair, opposition, mu = ranks[0] if ranks else (0.0, (), 0.0, 0.0)
        need = (g["margin"] - g["dist"]) * 1000.0
        groups = g["fingers"][active & (need > 0.0)]
        return dict(
            closure=score,
            opp=opposition,
            cone=mu,
            groups=len(np.unique(groups)),
            compressed_mm=float(need[active].max(initial=0.0)),
            other_mm=float(need[~active].max(initial=0.0)),
            clearance_mm=float(1000.0 * g["dist"][g["objects"] == -2].min(initial=0.02)),
        )


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def samples(scene, name, count=3500):
    p = scene.mesh(name)
    u = p[:, 1] - p[:, 0]
    v = p[:, 2] - p[:, 0]
    n = np.cross(u, v)
    areas = np.linalg.norm(n, axis=1)
    rng = np.random.default_rng(10855)
    indices = rng.choice(len(areas), count, p=areas / areas.sum())
    uv = rng.random((count, 2))
    mask = uv.sum(1) > 1.0
    uv[mask] = 1.0 - uv[mask]
    x = p[indices, 0] + uv[:, :1] * u[indices] + uv[:, 1:] * v[indices]
    n = normalize(n[indices])
    dist, near = cKDTree(x).query(x, k=9)
    w = np.exp(-0.5 * (dist / 0.0045) ** 2) * np.maximum(0.0, np.sum(n[:, None] * n[near], axis=2))
    return (x, normalize(np.sum(n[near] * w[:, :, None], axis=1)))


def pad(m, physical, b):
    pts = []
    for g in np.flatnonzero(physical & (m.geom_bodyid == b)):
        i = m.geom_dataid[g]
        start = m.mesh_vertadr[i]
        v = m.mesh_vert[start : start + m.mesh_vertnum[i]].astype(float)
        pts.append(quat(m.geom_quat[g]).apply(v) + m.geom_pos[g])
    v = np.unique(np.vstack(pts), axis=0)
    start = m.jnt_pos[m.body_jntadr[b]]
    _, _, basis = np.linalg.svd(v - v.mean(0), full_matrices=False)
    direction = basis[0]
    if direction @ (v.mean(0) - start) < 0.0:
        direction = -direction
    axial = (v - start) @ direction
    h = axial.max() - 0.01
    ids = np.flatnonzero(abs(axial - h) < 0.005)
    if len(ids) < 8:
        ids = np.argsort(abs(axial - h))[: max(8, len(v) // 6)]
    xy = v[ids] @ basis[1:].T
    center = (xy.max(0) + xy.min(0)) * 0.5 @ basis[1:] + direction * (h + direction @ start)
    r = np.clip(np.median(np.linalg.norm(xy - center @ basis[1:].T, axis=1)), 0.0065, 0.013)
    return (center, float(r), v)


class SurfaceFit(PhaseFit):
    def __init__(self, scene, obs):
        super().__init__(scene, obs, reach=0.019)
        self.scene = scene
        self.pads = {}
        m = self.m
        for h in range(len(obs["hand_sides"])):
            hand = {}
            for f in range(5):
                links = np.unique(m.geom_bodyid[self.physical & (self.hands == h) & (self.labels == f)])
                b = int(max(links))
                hand[f] = (b, *pad(m, self.physical, b))
            self.pads[h] = hand
        self.clouds = {}

    def pad_centers(self, q):
        self.put(q)
        d = self.d
        return np.array(
            [d.xpos[b] + d.xmat[b].reshape(3, 3) @ c for b, c, r, v in self.pads[self.h].values()]
        )

    def aim(self, q0, digits, target, iterations=19):
        h = self.h

        def rows(q, derivative=False):
            g = self.geometry(q)
            d = self.d
            terms = []
            J = []

            def append(value, b, x, n=None):
                terms.extend(np.atleast_1d(value))
                if not derivative:
                    return
                mj.mj_jac(self.m, self.d, self.six, None, x, b)
                jac = self.six[:, self.dofs[h]]
                if n is None:
                    J.extend(jac)
                else:
                    J.append(n @ jac)

            for f, p in zip(digits, target, strict=True):
                b, c, r, v = self.pads[h][f]
                x = d.xpos[b] + d.xmat[b].reshape(3, 3) @ c
                append(p - x, b, x)
            margin = g["margin"].copy()
            margin[g["objects"] == -2] = 0.002
            residual = margin - g["dist"]
            for k in np.flatnonzero(residual > 0):
                w = 2.4 if g["objects"][k] != self.assign else 1.6
                append(residual[k] * w, int(g["bodies"][k]), g["point"][k], w * g["normal"][k])
            r = np.array(terms)
            if derivative:
                return (np.array(J), r)
            return r @ r

        jmin, jmax = self.ranges[h].T
        q = q0.copy()
        q[7:] = np.clip(q[7:], jmin, jmax)
        q0 = q.copy()
        scale = np.r_[np.full(3, 1.0), np.full(3, 0.065), np.full(12, 0.033)]
        step = np.r_[np.full(3, 0.012), np.full(3, 0.15), np.full(12, 0.24)]
        bound = np.r_[np.full(3, 0.08), np.full(3, 0.8), np.full(12, 1.22)]
        damp = np.diag(0.022 * scale**2)

        def diff(q):
            return np.r_[q[:3] - q0[:3], (quat(q0[3:7]).inv() * quat(q[3:7])).as_rotvec(), q[7:] - q0[7:]]

        def score(q):
            dx = diff(q) * scale
            return rows(q) + 0.005 * (dx @ dx)

        value = score(q)
        for _ in range(iterations):
            J, r = rows(q, True)
            if np.linalg.norm(r) < 0.00035:
                break
            dx = diff(q)
            lo = np.maximum(-step, -bound - dx)
            hi = np.minimum(step, bound - dx)
            lo[6:] = np.maximum(lo[6:], jmin - q[7:])
            hi[6:] = np.minimum(hi[6:], jmax - q[7:])
            if np.any(lo > hi + 1e-06):
                break
            dq = box_solve(J.T @ J + damp, J.T @ r - 0.005 * scale**2 * dx, np.minimum(lo, hi), hi)
            for rate in (1.0, 0.5, 0.25, 0.125, 0.0625):
                q1 = self.step(q, rate * dq)
                new = score(q1)
                if new < value - 1e-12:
                    q = q1
                    value = new
                    break
            else:
                break
        return (q, float(value))


def colliders(model, ids, count=13000):
    rng = np.random.default_rng(10855)
    surfaces = []
    equations = []
    for k in ids:
        m = model
        data = int(m.geom_dataid[k])
        if data < 0 or m.geom_type[k] != mj.mjtGeom.mjGEOM_MESH:
            continue
        j = m.mesh_vertadr[data]
        raw = m.mesh_vert[j : j + m.mesh_vertnum[data]].astype(float)
        v = quat(m.geom_quat[k]).apply(raw) + m.geom_pos[k]
        hull = ConvexHull(v)
        surfaces.append(v[hull.simplices])
        equations.append((hull.equations, v.min(0), v.max(0)))
    if not surfaces:
        raise ValueError("missing object collision mesh")
    f = np.concatenate(surfaces)
    A = np.concatenate([item[0][:, :3] for item in equations])
    a = f[:, 0]
    u = f[:, 1] - a
    v = f[:, 2] - a
    areas = np.linalg.norm(np.cross(u, v), axis=1)
    ids = rng.choice(len(a), count, p=areas / areas.sum())
    bary = rng.uniform(size=(count, 2))
    mask = bary.sum(axis=1) > 1.0
    bary[mask] = 1.0 - bary[mask]
    x = a[ids] + u[ids] * bary[:, :1] + v[ids] * bary[:, 1:]
    n = A[ids]
    centres = x + 0.009 * n
    keep = np.ones(len(x), bool)
    for planes, lower, upper in equations:
        rows = np.flatnonzero(keep & np.all((x > lower - 0.02) & (x < upper + 0.02), axis=1))
        if not len(rows):
            continue
        M = planes[:, :3].T
        b = planes[:, 3]
        below = np.max(x[rows] @ M + b, axis=1) < -0.0002
        blocked = np.max(centres[rows] @ M + b, axis=1) < 0.007
        keep[rows[below | blocked]] = False
    return (x[keep], n[keep])


class BandFit(SurfaceFit):
    clearance_goal = 0.0

    def cloud(self, o):
        if o not in self.clouds:
            mask = (self.layout["objects"] == o) & (self.m.geom_contype != 0)
            self.clouds[o] = colliders(self.m, np.flatnonzero(mask))
        a = int(self.layout["object_address"][o])
        q = self.d.qpos[a : a + 7]
        R = quat(q[3:])
        x, n = self.clouds[o]
        return (R.apply(x) + q[:3], R.apply(n))

    def objective(self, g, o, anchors, goals, details=False):
        if self.clearance_goal > 0.0:
            g = g.copy()
            margin = g["margin"].copy()
            mask = g["objects"] == o
            margin[mask & ~np.isin(g["bodies"], anchors)] += self.clearance_goal
            g["margin"] = margin
        return super().objective(g, o, anchors, goals, details)

    def spread(self, closed, o, links, mm):
        self.clearance_goal = 0.001 * min(mm * 0.54, 6.5)
        try:
            return self.approach(closed, o, links, -mm * 0.001, iterations=13)[0]
        finally:
            self.clearance_goal = 0.0
