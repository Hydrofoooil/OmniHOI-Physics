from itertools import product

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from omnihoi.stage_pd_replay.plane_clearance import hulls

from .geometry import BandFit, association, quat, samples, wxyz
from .motion import Motion, Quality, average, norm, ramp
from .orientation import correct, resolve
from .pinch import candidates, solve
from .support import GravityTest, fit, pad_plane, smooth


def transform(q, old, new):
    change = quat(new[..., 3:7]) * quat(old[..., 3:7]).inv()
    out = np.broadcast_to(q, (*new.shape[:-1], len(q))).copy()
    out[..., :3] = change.apply(q[:3] - old[:3]) + new[..., :3]
    out[..., 3:7] = wxyz(change * quat(q[3:7]))
    return out


def clip_norm(x, limit):
    return x / np.maximum(1.0, norm(x) / limit)[..., None]


def stationary_tilt(q, start, n, weight=1.0):
    D = quat(q) * quat(start).inv()
    v = D.apply(n)
    a = np.cross(v, n)
    if np.linalg.norm(a) < 1e-07:
        return q.copy()
    turn = Rot.from_rotvec(a / np.linalg.norm(a) * np.arccos(np.clip(n @ v, -1.0, 1.0)) * weight)
    return wxyz(turn * quat(q))


def qmix(a, b, w):
    return interpolate(a, b, np.broadcast_to(np.asarray(w), len(a)))


def softlimit(q, t, max_v=0.96, max_spin=4.8):
    q = q.copy()
    if len(q) < 3:
        return q
    for passes in range(2):
        for direction in (1, -1):
            indices = range(1, len(t) - 1) if direction > 0 else range(len(t) - 2, 0, -1)
            for k in indices:
                a = k - direction
                dt = abs(t[k] - t[a])
                x = q[k, :3] - q[a, :3]
                q[k, :3] = q[a, :3] + clip_norm(x, max_v * dt)
                d = quat(q[k, 3:7]) * quat(q[a, 3:7]).inv()
                da = clip_norm(d.as_rotvec(), max_spin * dt)
                q[k, 3:7] = wxyz(Rot.from_rotvec(da) * quat(q[a, 3:7]))
    return q


def smoothstep(x):
    return x * x * (3.0 - 2.0 * x)


class GraspSearch:
    def __init__(self, scene, obs, kf):
        self.sim = self.scene = scene
        self.obs = obs
        self.keys = scene.keys
        self.t = scene.times
        self.total = scene.total
        self.n = scene.n
        self.tool = scene.tool
        self.ready = fit(scene, obs, kf)
        self.fitter = s = BandFit(scene, obs)
        self.probe = GravityTest(scene, s, 63)
        self.idle = np.stack(
            [smooth(self.ready[:, h], self.t, 0.11) for h in range(scene.hand_count)], axis=1
        )
        self.idle = pad_plane(s, self.idle, self.keys, 0.0024)
        self.passive = scene.passive()
        self.poses = np.concatenate([obs["object_position"], obs["object_quaternion"]], axis=2)
        self.poses_at_keys = self.poses[self.keys]
        self.paths = {}
        self.corrected = {}
        self.owners = []
        self.attempt = 0
        for h, o in enumerate(obs["hand_object_assignment"]):
            if o < 0 or not obs["object_dynamic"][o]:
                continue
            if o not in self.paths:
                self.paths[int(o)] = self.path(int(o))
            self.owners.append((h, int(o)))
        trial = {**obs, "object_quaternion": obs["object_quaternion"].copy()}
        for o, q in self.corrected.items():
            trial["object_quaternion"][:, o] = q
        self.quality = Quality(trial, self.tool)
        self.profile = {
            o: next((m for m in [self.quality.path, *self.quality.others] if m.o == o), Motion(trial, o))
            for o in self.paths
        }
        self.support = {}
        for h, b, v in hulls(s.m, s.hands):
            self.support.setdefault(h, []).append((b, v))
        self.wait = self.idle.copy()
        for h in range(scene.hand_count):
            pos = self.wait[:, h, :3]
            distance = norm(pos[:, None] - self.poses_at_keys[:, :, :3]).min(1)
            pos += self.n * (0.022 + 0.062 * ramp(0.36 - distance, 0.04, 0.17))[:, None]
        for h in range(scene.hand_count):
            q = self.wait[:, h].copy()
            for k, frame in enumerate(self.keys):
                s.place(frame, h)
                g = s.geometry(q[k])
                use = g["objects"] >= 0
                if not np.any(use):
                    continue
                if (g["margin"] - g["dist"])[use].max() < 0.0008:
                    continue
                obj = int(g["objects"][np.flatnonzero(use)[np.argmin(g["dist"][use])]])
                x, loss = s.approach(q[k], obj, (), iterations=12)
                if loss > 1e-06:
                    for t in range(1, 10):
                        z = q[k].copy()
                        z[:3] += self.n * 0.011 * t
                        e = s.geometry(z)
                        if np.max(e["margin"] - e["dist"], initial=0.0) < 0.0008:
                            x = z
                            break
                q[k] = x
            self.wait[:, h] = self.fixed_height(h, q)
        self.idle = self.wait.copy()

    def object_hull(self, o):
        m = self.sim.model
        data = self.sim.data
        bid = int(self.sim.layout["object_ids"][o])
        items = []
        for g in np.flatnonzero(self.sim.layout["objects"] == o):
            k = m.geom_dataid[g]
            a = m.mesh_vertadr[k]
            v = m.mesh_vert[a : a + m.mesh_vertnum[k]].astype(float)
            w = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            items.append((w - data.xpos[bid]) @ data.xmat[bid].reshape(3, 3))

        v = np.vstack(items)
        try:
            v = v[ConvexHull(v).vertices]
        except QhullError:
            return v
        return v

    def pose_at(self, h, o, k, object_pose):
        s = self.fitter
        s.place(self.keys[k], h)
        for j, a in enumerate(s.layout["object_address"]):
            if a < 0 or j == o:
                continue
            if k <= self.paths[o]["begin"]:
                st = min(len(self.passive) - 1, int(round(self.t[k] / self.sim.dt)))
                s.d.qpos[a : a + 7] = self.passive[st, j, :7]
        s.d.qpos[int(s.layout["object_address"][o]) : int(s.layout["object_address"][o]) + 7] = object_pose

    def reference_path(self, o):
        ks = self.keys
        t = self.t
        obs = self.obs
        n = self.n
        name = str(obs["object_names"][o])
        v, _ = samples(self.scene, name, 4300)
        hands = np.flatnonzero(obs["hand_object_assignment"] == o)
        hits = (obs["contact_object_index"][ks] == o).any(2)
        k0 = self.poses_at_keys[:, o].copy()
        rigid, info = resolve(k0, obs["hand_qpos"][ks], hits, hands, v, t, n)
        dense = obs["object_quaternion"][:, o].copy()
        if info["changed"]:
            dense = wxyz(Slerp(ks, quat(rigid[:, 3:7]))(np.arange(self.total)))
            self.corrected[o] = dense
        corrected = {**obs, "object_quaternion": obs["object_quaternion"].copy()}
        corrected["object_quaternion"][:, o] = dense
        profile = Motion(corrected, o)
        wait = profile.begin
        goal = profile.end
        recent = self.passive[:, o, :7]
        settled = recent[min(len(recent) - 1, int(0.59 / self.sim.dt))]
        unstable = (
            float((rigid[0, :3] - settled[:3]) @ n) > 0.035 or norm(rigid[0, :3] - settled[:3]) > 0.08
        )
        present = hits[:, hands].any(1)
        ix = np.flatnonzero(present & (t < 0.65 * t[-1]))
        if len(ix):
            k0 = int(ix[0])
            if t[k0] > wait + 0.28:
                observed = norm(rigid[k0, :3] - rigid[0, :3])
                if observed < 0.55 * profile.scale:
                    wait = min(t[k0], 0.41 * t[-1])
                else:
                    wait = min(t[k0], wait + 0.28)
        g = max(0, int(np.searchsorted(t, wait + 0.01)) - 1)
        if not unstable and g <= 1 and (len(t) > 6):
            early = np.flatnonzero(t <= min(0.34, 0.21 * t[-1]))
            g = int(early[-1])
        if unstable:
            g = 0
        r = min(len(t) - 1, max(g + 2, int(np.searchsorted(t, goal + 0.025))))
        z = profile.dz
        active_end = z[-1] > 0.055 and z[-1] > 0.65 * z.max() and (profile.end_marked > 0.6)
        if t[-1] - goal < 0.16 or active_end:
            r = len(t) - 1
        elif t[-1] - t[r] < 0.3 and r > g + 3:
            r = max(g + 3, int(np.searchsorted(t, t[-1] - 0.32)) - 1)
        start = recent[min(len(recent) - 1, round(t[g] / self.sim.dt))].copy()
        final = rigid[-1].copy()
        support = t[-1] - t[r] > 0.18
        returned = bool(
            support and (not unstable) and (norm(final[:3] - start[:3]) < max(0.073, 0.58 * profile.scale))
        )
        if returned:
            final[3:7] = stationary_tilt(final[3:7], start[3:7], n)
            if (quat(final[3:7]) * quat(start[3:7]).inv()).magnitude() > 1.95:
                final[3:7] = start[3:7].copy()
            final[:3] += n * (n @ (start[:3] - final[:3]) + 0.002)
        hull = self.object_hull(o)
        plane = self.sim.data.geom_xpos[self.sim._table_geom_id]
        floor = n @ plane

        def protect(y, margin):
            b = n @ quat(y[:, 3:7]).as_matrix() @ hull.T
            dz = floor + margin - b.min(1) - y[:, :3] @ n
            y[:, :3] += np.maximum(0.0, dz[:, None]) * n

        paths = []
        for width, weight, boost in [(0.115, 1.0, 0.008), (0.164, 0.84, 0.023), (0.08, 1.0, 0.015)]:
            y = smooth(rigid, t, width)
            if weight < 1.0:
                ang = quat(y[:, 3:7]) * quat(start[3:7]).inv()
                y[:, 3:7] = wxyz(Rot.from_rotvec(ang.as_rotvec() * weight) * quat(start[3:7]))
            f = ramp(t - t[g], 0.0, 0.27)
            if support:
                f *= ramp(t[r] - t, 0.0, 0.23)
            y[:, :3] += n * (boost * f)[:, None]
            y[: g + 1] = start
            if support:
                y[r:] = final
            y[g : r + 1] = softlimit(y[g : r + 1], t[g : r + 1])
            protect(y, 0.002 + 0.004 * f)
            y[: g + 1] = start
            paths.append(y)
        return dict(
            begin=g,
            end=r,
            held=bool(unstable),
            release=bool(support),
            initial=start,
            paths=paths,
            span=[round(float(t[g]), 4), round(float(t[r]), 4)],
            scale=profile.scale,
            observed=rigid,
            corrected=dense,
            returned=returned,
        )

    def hint_poses(self, h, o, limit):
        s = self.fitter
        b = self.paths[o]
        i = b["begin"]
        j = b["end"]
        start = b["initial"]
        self.pose_at(h, o, i, start)
        poses = []
        mark = (self.obs["contact_object_index"][self.keys, h] == o).any(1)
        cloud, _ = s.cloud(o)
        tree = cKDTree(cloud)
        for k in range(max(0, i - 1), min(len(self.t), j + 1)):
            for a, x in enumerate((self.ready[k, h], self.sim.knots[k, h])):
                target = transform(x, b["observed"][k], start)
                if norm(target[:3] - start[:3]) > 0.54:
                    continue
                target[7:] = np.clip(target[7:], *s.ranges[h].T)
                pads = s.pad_centers(target)
                ds, near = tree.query(pads)
                x1 = np.argsort(ds[1:])[:2] + 1
                ids = np.r_[0, x1]
                vec = np.mean(cloud[near[ids]] - pads[ids], axis=0)
                gap = float(0.32 * ds[0] + 0.68 * ds[x1].mean())
                if gap > 0.19:
                    continue
                if gap > 0.039:
                    target[:3] += clip_norm(vec, 0.103) * 0.84
                priority = gap + 0.012 * a - 0.017 * mark[k] + 0.019 * min(1.0, abs(self.t[k] - self.t[i]))
                poses.append((priority, k, target))
        chosen = []
        for d, k, q in sorted(poses, key=lambda r: r[0]):
            if any((association(q, item[2]) < 0.022 for item in chosen)):
                continue
            chosen.append((d, k, q))
            if len(chosen) >= limit:
                break
        return chosen

    def hold_probe(self, h, o, pose):
        s = self.fitter
        start = self.paths[o]["initial"]
        probe_obs = s.obs.copy()
        probe_obs["object_position"] = s.obs["object_position"].copy()
        probe_obs["object_quaternion"] = s.obs["object_quaternion"].copy()
        dz = self.n * 0.52
        probe_obs["object_position"][0, o] = start[:3] + dz
        probe_obs["object_quaternion"][0, o] = start[3:7]
        q = pose.copy()
        q[:3] += dz
        prev = s.obs
        try:
            s.obs = probe_obs
            return self.probe.test(h, o, 0, q)
        finally:
            s.obs = prev

    def grips(self, h, o, count):
        s = self.fitter
        b = self.paths[o]
        self.pose_at(h, o, b["begin"], b["initial"])
        hints = [q for cost, k, q in self.hint_poses(h, o, 13)]
        poses, _ = candidates(
            s, h, o, hints, self.support[h], seed=10855 + 101 * self.attempt, balance=0.6 * self.attempt
        )
        solved = solve(s, h, o, poses, 46)
        choice = []
        for a in solved:
            probe = self.hold_probe(h, o, a[3])
            score = (
                probe["credible"]
                - 0.006 * probe["drift_mm"]
                + 0.36 * probe["free"]
                - 0.07 * probe["turn_rad"]
                - 0.6 * self.attempt * ramp(probe["load95"], 180.0, 1100.0)
            )
            choice.append((float(score), *a[1:5], probe, a[6]))
        choice.sort(key=lambda x: -x[0])
        return choice[:count]

    def path(self, o):
        obs = self.obs
        k = self.keys
        v, _ = samples(self.scene, str(obs["object_names"][o]), 4300)
        raw = self.poses_at_keys[:, o].copy()
        moving = obs["hand_qpos"][k]
        hits = (obs["contact_object_index"][k] == o).any(axis=-1)
        owners = np.flatnonzero(obs["hand_object_assignment"] == o)
        update, report = correct(raw, moving, hits, owners, v, self.t, self.n)
        saved = obs["object_quaternion"][:, o].copy()
        try:
            if report["corrected"]:
                dense = wxyz(Slerp(k, quat(update[:, 3:]))(np.arange(self.total)))
                self.poses_at_keys[:, o] = update
                obs["object_quaternion"][:, o] = dense
                self.corrected[o] = dense
            out = self.reference_path(o)
        finally:
            self.poses_at_keys[:, o] = raw
            obs["object_quaternion"][:, o] = saved
        return out

    def fixed_height(self, h, q, pad=0.00075):
        s = self.fitter
        m = s.m
        d = s.d
        links = self.support[h]
        ids = np.array([b for b, v in links])
        n = self.n
        base = m.geom_pos[int(s.layout["table"])]
        addr = int(s.layout["hand_address"][h])
        j = s.layout["joint_address"][h]
        Rm = np.empty((len(q), len(ids), 3))
        z = np.empty((len(q), len(ids)))
        for k, a in enumerate(q):
            d.qpos[addr : addr + 7] = a[:7]
            d.qpos[j] = a[7:]
            mj.mj_kinematics(m, d)
            Rm[k] = n @ d.xmat[ids].reshape(-1, 3, 3)
            z[k] = (d.xpos[ids] - base) @ n
        for i, (b, v) in enumerate(links):
            z[:, i] += (Rm[:, i] @ v.T).min(1)
        fix = np.maximum(0.0, pad - z.min(1))
        out = q.copy()
        out[:, :3] += n * fix[:, None]
        return out

    def hand_goal(self, h, o, seed, mode, shift=None):
        b = self.paths[o]
        s = self.fitter
        n = self.n
        t = self.t
        g = b["begin"]
        j = b["end"]
        start = b["initial"]
        index, gap, seat, delta, earlier, withdraw = mode
        self.pose_at(h, o, g, start)
        k = max(0, g - earlier) if g > 1 else g
        y = b["paths"][index].copy()
        close = seed[3].copy()
        if delta:
            close, _ = s.approach(
                close, o, seed[4], compression=0.001 * np.clip(seed[6] + delta, 0.5, 3.1), iterations=11
            )
        pre = s.spread(close, o, seed[4], gap) if gap > 0 else close
        if seat and j - g > 5 and (not b["held"]):
            y[g + 1] = start
            z = y[g + 2, :3] - start[:3]
            tangent = z - n * (n @ z)
            y[g + 2, :3] -= 0.42 * tangent
            y[g + 2, :3] += n * np.clip(0.019 - z @ n, 0.0, 0.023)
            y[g + 1 : j + 1] = softlimit(y[g + 1 : j + 1], t[g + 1 : j + 1], 0.89, 3.7)
        if shift is not None:
            y[:, :3] += np.broadcast_to(shift, y[:, :3].shape)
        closed = transform(close, start, y)
        opened = transform(pre, start, y)
        before = t[k] - t if k else np.full_like(t, -1.0)
        after = t - t[j] if b["release"] else np.full_like(t, -1.0)
        pre_duration = max(0.065, min(0.18, t[k] - t[k - 1])) if k else 0.12
        post_duration = max(0.08, min(0.165, t[j + 1] - t[j])) if j < len(t) - 1 else 0.12
        reach = np.maximum(before, after)
        wide = np.maximum(ramp(before, 0.0, pre_duration), ramp(after, 0.0, post_duration))
        hand = qmix(closed, opened, wide)
        dist = hand[:, :3] - y[:, :3]
        dist -= n * (dist @ n)[:, None]
        dist /= np.maximum(0.086, norm(dist))[:, None]
        lift = ramp(before, pre_duration, 0.43) + ramp(after, post_duration, 0.39)
        hand[:, :3] += lift[:, None] * (n * 0.061 + withdraw * 0.001 * dist)
        wait = self.wait[:, h]
        hand = qmix(hand, wait, smoothstep(ramp(reach, 0.315, 0.76)))
        hand[:, 7:] = np.clip(hand[:, 7:], *s.ranges[h].T)
        return self.fixed_height(h, hand)

    def short_test(self, h, o, hand):
        sim = self.sim
        path = self.paths[o]
        g = path["begin"]
        t0 = self.t[g]
        t1 = min(self.t[-1], t0 + 0.74)
        i = int(round(240 * t0))
        j = int(round(240 * t1))
        controls = self.wait.copy()
        controls[:, h] = hand
        tr = sim.hand_trajectory(controls)
        r, u, _ = sim.run(tr, sim.commands(tr)[: j + 1])
        step = np.arange(len(r)) / 240.0
        x = r[:, o]
        w = self.obs["object_mass"][o] * 9.81
        a = x[:, 10] > max(0.02, 0.07 * w)
        pressure = a & (x[:, 13] > 0.08 * w)
        support = a & (x[:, 12] > 0.22 * w)
        free = a & (x[:, 11] < 0.01)
        gain = x[:, 7:10] - x[0, 7:10]
        lift = gain @ self.n
        dur = ramp(step - t0, -0.02, max(0.12, min(0.41, t1 - t0)))
        profile = self.profile[o]
        err = norm(x[:, :3] - profile.p[np.minimum((step * 60).round().astype(int), len(profile.p) - 1)])
        track = np.exp(-err / 0.064)
        controlled = a & (pressure | support | free)
        score = average(
            0.83 * pressure
            + 0.56 * support
            + 1.83 * free
            + 1.15 * track
            + 2.26 * controlled * (0.34 + 0.66 * ramp(lift, 0.002, 0.041))
            + 0.72 * track * free,
            dur,
        )
        penalty = 1.1 * np.mean(ramp(x[:, 18], 0.003, 0.011)) + 0.8 * np.mean(
            ramp(u[:, h, 7], 0.002, 0.013)
        )
        sustained = average(ramp(x[:, 10], 650.0, 1750.0), dur)
        penalty += 5.0 * ramp(sustained, 0.06, 0.48)
        if (norm(x[:, 14:17]) > 3.5).any():
            penalty += 2.6
        return dict(
            score=float(score - penalty),
            free=float(free[i:].mean()),
            tracking=float(average(track, dur)),
            grip=float(average(controlled, dur)),
            rise_mm=float(1000.0 * np.max(lift * controlled)),
        )

    def sequence(self, h, o, seed, kind, change):
        b = self.paths[o]
        g = b["begin"]
        j = b["end"]
        t = self.t
        n = self.n
        modes = [
            (0, 8.0, 1, 0.0, 0, 18.0),
            (1, 5.0, 0, 0.5, 1, 4.0),
            (0, 3.0, 1, 0.48, 0, 0.0),
            (1, 12.0, 1, 0.89, 1, 11.0),
            (2, 7.0, 0, 0.26, 0, 24.0),
            (1, 8.0, 1, 1.24, 0, 0.0),
        ]
        q = self.hand_goal(h, o, seed, modes[kind])
        if change:
            if change & 1 and g and (not b["held"]):
                at = g - 1
                start = b["initial"]
                s = self.fitter
                self.pose_at(h, o, g, start)
                z = s.spread(seed[3], o, seed[4], 5.3)
                q[at] = z
                if at > 0:
                    z = z.copy()
                    z[:3] += n * 0.041
                    q[at - 1] = qmix(q[at - 1 : at], z[None], 0.87)[0]
            if change & 2 and j > g + 3 and (not b["held"]):
                k = g + 1
                step = min(0.029, 0.18 * (t[k] - t[g]))
                q[k] = q[g].copy()
                q[k, :3] += n * step
                if k + 1 < j:
                    delta = q[k + 1, :3] - q[k, :3]
                    q[k + 1, :3] = q[k, :3] + clip_norm(delta, 0.68 * (t[k + 1] - t[k]))
            if change & 4 and g and (g <= 2) and (not b["held"]):
                early = (self.obs["contact_object_index"][: min(8, self.total), h] == o).any()
                if early and t[g] < 0.56:
                    for k in range(g):
                        r = min(len(self.passive) - 1, round(t[k] * 240))
                        q[k] = transform(q[g], b["initial"], self.passive[r, o, :7])
            q = self.fixed_height(h, q)
        return q

    def seat(self, h, o, seed, q, change):
        b = self.paths[o]
        g = b["begin"]
        j = b["end"]
        if g == 0:
            return q
        s = self.fitter
        self.pose_at(h, o, g, b["initial"])
        closed = seed[3].copy()
        opened = s.spread(closed, o, seed[4], (8.0, 5.0, 13.0, 2.0)[change % 4])
        q[g] = closed
        times = self.t
        for k in range(g):
            dt = times[g] - times[k]
            if dt > 0.87:
                continue
            z = opened.copy()
            z[:3] += self.n * np.minimum(
                (0.105, 0.086, 0.167, 0.068)[change % 4],
                np.maximum(0.0, dt - (times[g] - times[g - 1])) * 0.48,
            )
            a = float(smoothstep(ramp(dt, 0.44, 0.87)))
            q[k] = qmix(z[None], self.wait[k : k + 1, h], np.array([a]))[0]
        if j > g + 3:
            rise = (0.009, 0.002, 0.015, 0.006)[change % 4]
            q[g + 1] = q[g].copy()
            q[g + 1, :3] += rise * self.n
            q[g + 2, :3] = q[g, :3] + clip_norm(
                q[g + 2, :3] - q[g, :3], min(0.045, 0.34 * (times[g + 2] - times[g]))
            )
            q[g + 2, :3] += self.n * max(0.0, 0.024 - self.n @ (q[g + 2, :3] - q[g, :3]))
        return self.fixed_height(h, q)

    def approach_path(self, h, o, seed, variant):
        path = self.paths[o]
        g, end = path["begin"], path["end"]
        initial = path["initial"]
        s = self.fitter
        self.pose_at(h, o, g, initial)
        gap = (1.0, 2.0, 4.0, 7.0, 1.5, 3.0)[variant]
        pressure = (1.5, 2.7, 2.4, 1.4, 3.3, 1.8)[variant]
        close, _ = s.approach(seed[3], o, seed[4], compression=pressure * 0.001, iterations=12)
        opened = s.spread(close, o, seed[4], gap)
        t, n = self.t, self.n
        anchor = max(1, g - 1) if variant in (2, 4) else g
        y = path["paths"][variant % 2].copy()
        y[: g + 1] = initial
        target = transform(close, initial, y)
        before = t[anchor] - t
        after = t - t[end]
        if not path["release"]:
            after = np.full_like(t, -1.0)
        reach = np.maximum(before, after)
        approach = transform(opened, initial, y)
        width = max(0.05, t[anchor] - t[anchor - 1])
        lift = ramp(before, width, width + 0.29)
        release = ramp(after, 0.095, 0.42)
        approach[:, :3] += n * (lift * (0.077 + 0.013 * variant) + release * 0.098)[:, None]
        q = qmix(target, approach, smoothstep(np.maximum(ramp(before, 0.0, width), ramp(after, 0.0, 0.12))))
        q = qmix(q, self.wait[:, h], smoothstep(ramp(reach, 0.42, 0.88)))
        if end - g >= 4:
            weight = smoothstep(ramp(t - t[g], 0.0, 0.58))
            if path["release"]:
                weight *= smoothstep(ramp(t[end] - t, 0.0, 0.62))
            correction = q[g, :3] + 0.065 * n - q[:, :3]
            q[g + 1 : end, :3] += (
                n * (weight[g + 1 : end] * np.maximum(0.0, correction[g + 1 : end] @ n))[:, None]
            )
            if variant in (1, 2, 4):
                rot = quat(y[:, 3:7]) * quat(initial[3:7]).inv()
                y[:, 3:7] = wxyz(
                    Rot.from_rotvec(rot.as_rotvec() * (1.0 - 0.63 * weight[:, None])) * quat(initial[3:7])
                )
                partial = transform(close, initial, y)
                q[g + 1 : end, 3:7] = partial[g + 1 : end, 3:7]
            q[g + 1] = close
            q[g + 1, :3] += n * (0.018 if variant % 2 else 0.009)
            q[g + 2, :3] = q[g, :3] + clip_norm(q[g + 2, :3] - q[g, :3], 0.061)
        return self.fixed_height(h, q)

    def search_hand(self, h, o, count, extra):
        g = self.paths[o]["begin"]
        seeds = self.grips(h, o, count)
        if not seeds:
            return []
        rows = []
        tried = set()

        def evaluate(idx, kind, change, adjust=None):
            token = (idx, kind, change, str(adjust))
            if token in tried:
                return
            tried.add(token)
            seed = seeds[idx]
            if change >= 12:
                q = self.approach_path(h, o, seed, change - 12)
            else:
                q = self.sequence(h, o, seed, kind, change if change < 8 else 0)
                if change >= 8:
                    q = self.seat(h, o, seed, q, change)
            if adjust is not None:
                t = self.t
                end = self.paths[o]["end"]
                w = ramp(t - t[g], -0.31, -0.07) * ramp(t[end] - t, 0.08, 0.35)
                plus = np.array(adjust) * 0.001
                q[:, :3] += w[:, None] * plus
                q = self.fixed_height(h, q)
            try:
                test = self.short_test(h, o, q)
            except (mj.FatalError, FloatingPointError):
                return
            except RuntimeError as error:
                if not any(key in str(error) for key in ("clock diverged", "MuJoCo warning")):
                    raise
                return
            e = dict(
                bank=seed[1],
                rank=int(seed[2]),
                candidate=idx,
                mode=kind,
                anchors=seed[4],
                change=change,
                adjust_mm=adjust,
                **test,
            )
            rows.append((float(test["score"]), q, e))

        initial = (self.obs["contact_object_index"][: min(8, self.total), h] == o).any()
        for i in range(len(seeds)):
            evaluate(i, 0, 0)
            evaluate(i, 1, 0)
            if g and (not self.paths[o]["held"]):
                evaluate(i, 2, 3)
                if g <= 2 and initial:
                    evaluate(i, 0, 6)

        def ordered():
            return sorted(rows, key=lambda x: -x[0])

        if not rows:
            return []
        choices = []
        for value, q, e in ordered():
            if e["candidate"] not in choices:
                choices.append(e["candidate"])
        for idx in choices[: min(5, extra)]:
            evaluate(idx, 3, 3)
            evaluate(idx, 4, 1)
            evaluate(idx, 5, 2)
        if rows and ordered()[0][0] < 5.0:
            top = ordered()[:2]
            for value, q, e in top:
                for shift in (
                    (2.0, 0.0, 0.0),
                    (-2.0, 0.0, 0.0),
                    (0.0, 2.0, 0.0),
                    (0.0, -2.0, 0.0),
                    (0.0, 0.0, 2.0),
                ):
                    evaluate(e["candidate"], e["mode"], e["change"], shift)
        if g and ordered()[0][0] < 5.5:
            for i in range(len(seeds)):
                evaluate(i, 0, 8)
                evaluate(i, 1, 9)
                evaluate(i, 2, 10)
                evaluate(i, 0, 11)
        if self.attempt and g and ordered()[0][0] < 5.4:
            for i in range(len(seeds)):
                for variant in range(6):
                    evaluate(i, 0, 12 + variant)
        used = {}
        ranked = []
        for value, q, e in ordered():
            idx = e["candidate"]
            if used.get(idx, 0) >= 3:
                continue
            rank = value - 0.62 * used.get(idx, 0)
            used[idx] = used.get(idx, 0) + 1
            ranked.append((rank, q, e))
        ranked.sort(key=lambda item: -item[0])
        return ranked[:extra]

    def proposals(self, count, extra):
        if not self.attempt:
            yield (self.idle.copy(), {})
        grouped = {}
        for h, o in self.owners:
            if self.attempt and h in self.retained:
                group = self.retained[h]
            else:
                group = self.search_hand(h, o, count, extra)
            grouped[h] = []
            for value, x, e in group:
                q = self.wait.copy()
                q[:, h] = x
                self.last = {}
                yield (q, {h: e})
                if o in self.last:
                    grouped[h].append((self.last[o], x, e))
            grouped[h].sort(key=lambda x: -x[0])
        if len(grouped) == 2 and all(grouped.values()):
            a, b = sorted(grouped)
            pairs = list(product(range(len(grouped[a])), range(len(grouped[b]))))
            pairs.sort(key=lambda val: sum(val) + 0.22 * max(val))
            for i, j in pairs[: count + extra]:
                q = self.wait.copy()
                _, q[:, a], ea = grouped[a][i]
                _, q[:, b], eb = grouped[b][j]
                yield (q, {a: ea, b: eb})
        elif len(grouped) == 1:
            h = next(iter(grouped))
            for value, x, e in grouped[h][: min(4, extra)]:
                q = self.idle.copy()
                q[:, h] = x
                yield (q, {h: e})


def interpolate(q0, q1, alpha):
    q = (1.0 - alpha[:, None]) * q0 + alpha[:, None] * q1
    prev = quat(q0[:, 3:7])
    arc = (quat(q1[:, 3:7]) * prev.inv()).as_rotvec()
    from scipy.spatial.transform import Rotation

    q[:, 3:7] = wxyz(Rotation.from_rotvec(alpha[:, None] * arc) * prev)
    return q
