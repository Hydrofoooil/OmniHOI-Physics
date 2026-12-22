import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .geometry import normalize, quat, wxyz
from .lift import rollout
from .motion import norm, ramp
from .release import stress
from .search import qmix, smoothstep, transform
from .sweep import descent


def collision_parts(probe):
    scene = probe.scene
    model, start = scene.model, probe.start
    for geom in np.flatnonzero(scene.layout["objects"] == probe.object):
        mesh = model.geom_dataid[geom]
        if mesh < 0:
            continue
        a = model.mesh_vertadr[mesh]
        v = model.mesh_vert[a : a + model.mesh_vertnum[mesh]].astype(float)
        v = quat(model.geom_quat[geom]).apply(v) + model.geom_pos[geom]
        yield probe.local(quat(start[3:7]).apply(v) + start[:3])


def openings(probe, vertical=False):
    parts = list(collision_parts(probe))
    if not parts:
        return
    cloud = np.vstack(parts)
    step = max(0.0015, np.ptp(cloud, axis=0).max() / 480)
    for ray in (1,) if vertical else (0, 1):
        side = 1 - ray

        def grid(k):
            return np.arange(cloud[:, k].min() - 0.006, cloud[:, k].max() + 0.006, step)

        x, z = np.meshgrid(grid(side), grid(2))
        pixels = np.stack([x, z], axis=2)
        ranges = []
        for vertices in parts:
            plane = vertices[:, [side, 2]]
            try:
                hull = ConvexHull(plane).equations
            except QhullError:
                continue
            window = np.nonzero(np.all((pixels >= plane.min(0)) & (pixels <= plane.max(0)), axis=-1))
            inside = (pixels[window] @ hull[:, :2].T + hull[:, 2]).max(1) < 0.0001
            ranges.append(
                (vertices[:, ray].min(), vertices[:, ray].max(), tuple(i[inside] for i in window))
            )
        for direction in (1, -1):
            visible = [
                (lo, hi, index) for lo, hi, index in ranges if (hi if direction > 0 else -lo) >= 0.012
            ]
            solid = np.zeros_like(x, dtype=bool)
            for _, _, index in visible:
                solid[index] = True
            solid = ndimage.binary_closing(solid, iterations=2)
            labels, count = ndimage.label(ndimage.binary_fill_holes(solid) & ~solid)
            for label in range(1, count + 1):
                mask = labels == label
                if mask.sum() < 100:
                    continue
                width, height = np.ptp(x[mask]), np.ptp(z[mask])
                if vertical:
                    if height < max(0.047, 1.32 * width) or width < 0.019:
                        continue
                elif width < 0.042 or height < 0.018:
                    continue
                clearance = ndimage.distance_transform_edt(mask) * step
                radius = clearance.max()
                if radius < 0.009:
                    continue
                mid, level = x[mask].mean(), z[mask].mean()
                if vertical:
                    if mid < 0.035:
                        continue
                    safe = mask & (clearance > 0.8 * radius)
                    inner = safe & (z >= np.quantile(z[safe], 0.83) - 0.008)
                    point = probe.center + np.array([mid, 0.0, level]) @ probe.basis
                    yield radius, point, z[inner].mean() - level
                    continue
                border = solid & (abs(x - mid) < width * 0.44) & (abs(z - level) < height * 0.89)
                wall = [(lo, hi) for lo, hi, index in visible if np.any(border[index])]
                if not wall:
                    continue
                target = np.array([mid, mid, level])
                target[ray] = direction * np.quantile(direction * np.asarray(wall).ravel(), 0.72)
                across = direction * probe.basis[ray]
                if abs(target[ray]) < 0.04 or (np.sign(target[ray]) != direction):
                    continue
                point = probe.center + target @ probe.basis
                rank = radius - 0.012 * norm(point - probe.mark)
                yield rank, point, across, 0.5 * width, 0.5 * height


class Hook:
    seed = 7281

    def __init__(self, probe, opening):
        self.probe = probe
        _, self.origin, outward, self.width, self.height = opening
        n = probe.n
        self.rotation = Rotation.from_matrix(np.stack([n, np.cross(n, outward), -outward], axis=1))
        self.limits = probe.fit.ranges[probe.hand].T

    def pose(self, p):
        tilt = Rotation.from_rotvec(p[3:6] * [0.24, 0.32, 0.20] + [0, -0.145, 0])
        root = self.rotation * tilt
        center = np.array([-0.002, 0.0, -0.163]) + p[:3] * [0.013, 0.017, 0.024]
        fingers = np.tile([0.146 + 0.16 * p[18], 0.57 + 0.57 * p[19]], 4) + p[10:18] * np.tile(
            [0.21, 0.65], 4
        )
        thumb = np.array([1.25, 0.88, 0.62, 0.0]) + p[6:10] * [0.73, 0.72, 0.75, 0.15]
        lo, hi = self.limits
        joints = np.clip(np.r_[thumb, fingers], lo, hi)
        pose = np.r_[self.origin + root.apply(center), wxyz(root), joints]
        opened = pose.copy()
        opened[:3] += self.rotation.apply([0.006 * p[20], p[21] * 0.004, -0.068 - 0.017 * p[22]])
        opened[8:10] = np.clip(pose[8:10] - 0.31 + p[23] * 0.26, lo[1:3], hi[1:3])
        opened[12::2] = np.clip(joints[5::2] * (0.62 + p[24] * 0.36), lo[5::2], hi[5::2])
        opened[11::2] = np.clip(joints[4::2] - 0.025 - 0.13 * p[25], lo[4::2], hi[4::2])
        return pose, opened

    def alignment(self, p):
        pose, opened = self.pose(p)
        fit = self.probe.fit
        pads = self.rotation.inv().apply(fit.pad_centers(pose) - self.origin)
        contact = fit.geometry(pose)
        obj = contact["objects"] == self.probe.object
        finger = contact["fingers"]
        gap = contact["dist"] - contact["margin"]
        distance = np.array([gap[(finger == f) & obj].min(initial=0.028) for f in range(5)])
        penalty = 490 * norm(np.minimum(gap + 0.0013, 0))
        reach = ramp(pads[1:, 2], -0.009, 0.018)
        inside = ramp(self.width - abs(pads[1:, 1]), 0.001, 0.013) * ramp(
            self.height - abs(pads[1:, 0]), -0.012, 0.012
        )
        score = np.sum((1.9 * reach + 0.63 * ramp(pads[1:, 0], -0.012, 0.014)) * inside) + 1.6 * max(
            reach * inside
        )
        score += 0.74 * np.sum(1.0 - ramp(distance[1:], 0.0, 0.010)) + 1.4 * (
            1.0 - ramp(distance[0], 0.0, 0.022)
        )
        score -= 0.1 * norm(p[:6]) + 17 * abs(pads[0, 1])
        if penalty < 4:
            for a in (0.0, 0.47, 0.78):
                info = fit.geometry(opened * (1 - a) + a * pose)
                penetration = np.minimum(info["dist"] - info["margin"] + 0.00075, 0.0)
                penalty += (300 if a == 0 else 146) * norm(penetration)
        return score - penalty

    def fit(self):
        grid = 2 * qmc.Sobol(26, seed=6584).random_base2(12) - 1
        pool = []
        for i, width in enumerate((1.0, 1.0, 0.84, 0.66, 0.51, 0.32, 0.23, 0.16, 0.10, 0.069, 0.042)):
            trials = []
            for j, row in enumerate(grid[i * 324 : (i + 1) * 324]):
                p = row if i < 2 else np.clip(pool[j % len(pool)][1] + row * width, -1.78, 1.78)
                trials.append((self.alignment(p), p))
            pool = sorted(trials + pool, key=lambda item: -item[0])[:68]
        return pool

    def path(self, p, rest):
        probe = self.probe
        t = probe.search.t
        pose, opened = self.pose(p[:26])
        pose = transform(pose, probe.start, rest)
        opened = transform(opened, probe.start, rest)
        mid = np.minimum(t - t[probe.begin] - p[26] * 0.074, t[probe.path["end"]] - t - p[27] * 0.07)
        opening = smoothstep(ramp(-mid, -0.017 + p[28] * 0.057, 0.167 + p[29] * 0.064))
        arm = qmix(
            np.broadcast_to(pose, (len(t), len(pose))),
            np.broadcast_to(opened, (len(t), len(pose))),
            opening,
        )
        retreat = smoothstep(ramp(-mid, 0.19 + p[30] * 0.063, 0.52 + p[31] * 0.114))
        arm[:, :3] += retreat[:, None] * normalize(opened[:3] - pose[:3]) * (0.042 + 0.027 * p[32])
        delta = (opened[7:] - pose[7:]) * (0.11 + 0.17 * p[33])
        arm[:, 7:] = np.clip(arm[:, 7:] + retreat[:, None] * delta, *self.limits)
        return arm, mid

    def grasp_index(self, mid):
        return np.argmin(abs(mid))

    def lifts(self, controls):
        probe = self.probe
        s, h, o, n = probe.search, probe.hand, probe.object, probe.n
        a = s.t[probe.begin]
        static = self.fit()
        rest = s.passive[min(int(a * 240), len(s.passive) - 1), o, :7]
        elite = []
        grid = qmc.Sobol(34, seed=self.seed).random_base2(10) * 2 - 1
        for i, width in enumerate(
            (0.0, 0.19, 0.13, 0.115, 0.089, 0.06, 0.04, 0.027, 0.019, 0.012, 0.008, 0.005)
        ):
            for k, row in enumerate(grid[42 * i : 42 * (i + 1)]):
                if i < 2 or not elite:
                    p = np.r_[static[k][1] + width * row[:26], row[26:] * 0.74]
                else:
                    scale = np.r_[np.full(26, width), np.full(8, width * 3)]
                    p = np.clip(elite[k % min(len(elite), 10)][1] + row * scale, -1.77, 1.77)
                arm, mid = self.path(p, rest)
                q = controls.copy()
                q[:, h] = arm
                q[:, h, :3] += smoothstep(ramp(mid, 0.052, 0.57))[:, None] * n * 0.105
                result = rollout(probe.scene, q, a + 1.14)
                if result is None:
                    continue
                r, u, _ = result
                k0 = int(240 * (a + 0.053))
                if len(r) <= k0:
                    continue
                quality = probe.evaluate(r[k0:], u[k0:])
                x = r[:, o]
                drift = norm(np.cross(x[k0 - 12, 7:10] - x[0, 7:10], n))
                quality -= (
                    6 * ramp(descent(x, n, probe.weight), 0.016, 0.046)
                    + 15 * ramp(stress(r, u), 0.025, 0.16)
                    + 4 * ramp(drift, 0.016, 0.063)
                )
                elite.append((quality, p, arm, mid))
            elite.sort(key=lambda item: -item[0])
            del elite[24:]
            if len(elite) > 4 and elite[0][0] > 7.94 and elite[4][0] > 6.58:
                break
        choices = []
        for quality, _, arm, mid in elite:
            pose = arm[self.grasp_index(mid)]
            contacts = probe.fit.geometry(pose)
            near = (contacts["objects"] == o) & (contacts["dist"] - contacts["margin"] < 0.006)
            links = tuple(map(int, contacts["bodies"][near]))
            choices.append((quality, arm, mid, links))
        return choices


class Handle(Hook):
    def grasp_index(self, mid):
        return np.argmax(mid)

    def __init__(self, probe, opening, direction):
        self.probe = probe
        _, self.origin, level = opening
        self.direction = direction
        self.rotation = Rotation.from_matrix(
            np.stack([probe.axis, direction * probe.n, -direction * probe.side], axis=1)
        )
        self.limits = probe.fit.ranges[probe.hand].T
        self.active = np.array([0, 1]) if direction > 0 else np.array([2, 3])
        self.folded = np.setdiff1d(np.arange(4), self.active)
        self.ids = np.array(probe.ids)
        self.pads = np.array([row[1] for row in probe.fit.pads[probe.hand].values()])
        self.offsets = direction * (
            level + 0.003 - 0.02 * (self.active if direction > 0 else 3 - self.active)
        )
        self.seed = 7382 if direction < 0 else 7281
        self.shape = np.r_[
            0.069,
            0.161,
            -0.003 if direction > 0 else -0.025,
            0.01,
            -0.34,
            0.176 * direction,
            1.52,
            1.15,
            0.63,
            0.0,
            np.tile([0.15, 0.31], 4),
        ]
        self.scale = np.r_[
            0.024, 0.025, 0.008, 0.15, 0.215, 0.16, 0.45, 0.43, 0.5, 0.028, np.tile([0.15, 0.32], 4)
        ]
        self.shape[10 + self.folded * 2] = 1.34
        self.shape[11 + self.folded * 2] = 0.97
        self.scale[10 + self.folded * 2] = 0.41
        self.scale[11 + self.folded * 2] = 0.56

    def pose(self, p):
        q = self.shape + p[:18] * self.scale
        root = self.rotation * Rotation.from_rotvec(q[3:6])
        lo, hi = self.limits
        pos = self.origin + self.rotation.apply([q[0], q[2], -q[1]])
        pose = np.r_[pos, wxyz(root), np.clip(q[6:], lo, hi)]
        opened = pose.copy()
        opened[:3] += self.rotation.apply([0.004 * p[18], 0.003 * p[19], -0.079 - 0.013 * p[20]])
        opened[8:10] = np.clip(pose[8:10] - 0.18 + p[21] * 0.29, lo[1:3], hi[1:3])
        opened[11::2] = np.clip(pose[11::2] + 0.058 * p[22], lo[4::2], hi[4::2])
        opened[12::2] = np.clip(pose[12::2] * (0.79 + 0.27 * p[23]), lo[5::2], hi[5::2])
        for i in (11, 12):
            opened[i + self.folded * 2] = pose[i + self.folded * 2]
        return pose, opened

    def placement(self, q):
        import mujoco

        fit = self.probe.fit
        d = fit.d
        d.qpos[fit.addr : fit.addr + 7] = q[:7]
        d.qpos[fit.joints] = q[7:]
        mujoco.mj_kinematics(fit.m, d)
        mid = d.xpos[self.ids]
        pads = mid + np.einsum("nij,nj->ni", d.xmat[self.ids].reshape(-1, 3, 3), self.pads)
        pads = self.rotation.inv().apply(pads - self.origin)
        mid = self.rotation.inv().apply(mid - self.origin)
        tips = pads[1 + self.active]
        pos = 0.6 * mid[1 + self.active] + 0.4 * tips
        tilt = self.direction * 0.19
        height = np.sum(np.square((pos[:, 1] - self.offsets) / 0.0055))
        loss = 0.52 * height + 0.77 * np.sum(np.square((pos[:, 0] + tilt * pos[:, 1]) / 0.005))
        loss += 0.24 * np.sum(np.square((tips[:, 0] + tilt * tips[:, 1] - 0.003) / 0.007))
        loss += 0.54 * np.sum(np.square((tips[:, 2] - 0.022) / 0.009)) + 0.094 * np.sum(
            np.square((pads[0] - [0.057, 0.011, -0.014]) / 0.014)
        )
        loss += 7.0 * np.maximum(0.0, 0.0185 - norm(tips[:-1] - tips[1:])).sum() / 0.005
        loss += np.sum(np.square(np.maximum(0.0, 0.055 - pads[1 + self.folded, 0]) / 0.016))
        return loss

    def alignment(self, p, contact=True):
        pose, opened = self.pose(p)
        loss = self.placement(pose) + 0.046 * (p @ p)
        if not contact:
            return -loss
        for a, weight in ((1.0, 1.0), (0.72, 0.83), (0.48, 0.68)):
            q = pose * a + opened * (1.0 - a)
            c = self.probe.fit.geometry(q)
            gap = c["dist"] - c["margin"]
            loss += weight * norm(np.minimum(gap + 0.001, 0.0)) / 0.00047
            if a == 1.0:
                thumb = gap[(c["objects"] == self.probe.object) & (c["fingers"] == 0)].min(initial=0.035)
                loss += 5 * ramp(thumb, 0.0015, 0.024)
        return -loss

    def fit(self):
        grid = 2 * qmc.Sobol(26, seed=2160 if self.direction < 0 else 2119).random_base2(13) - 1
        pool = []
        scales = (
            1.0,
            1.0,
            0.6,
            0.42,
            0.27,
            0.18,
            0.13,
            0.09,
            0.06,
            0.18,
            0.15,
            0.095,
            0.068,
            0.047,
            0.028,
            0.019,
            0.015,
            0.009,
            0.005,
        )
        for i, radius in enumerate(scales):
            if i == 7:
                pool = [(self.alignment(p), p) for _, p in pool]
                pool.sort(key=lambda row: -row[0])
            trials = []
            size = 260 if i < 7 else 145
            width = np.r_[np.full(18, radius), np.full(8, min(1.0, radius * 6))]
            for k, d in enumerate(grid[i * 300 : i * 300 + size]):
                p = d if i < 2 else np.clip(pool[k % 24][1] + d * width, -1.67, 1.67)
                trials.append((self.alignment(p, i >= 7), p))
            pool = sorted(trials + pool, key=lambda row: -row[0])[:52]
        return pool
