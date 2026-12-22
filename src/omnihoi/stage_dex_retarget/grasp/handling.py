import numpy as np
import trimesh
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

from .motion import movement, norm, ramp, runs
from .receiver import Receiver


def sustained(mask, hz):
    density = uniform_filter1d(mask.astype(float), max(1, round(0.075 * hz)), mode="nearest")
    return max((b - a for a, b in runs(density > 0.68)), default=0) / hz


class Handling:
    def __init__(self, traj, primary, target, mode):
        self.primary = primary
        self.target = target
        self.mode = mode
        self.n = traj.support_plane_normal
        self.weight = 9.81 * traj.object_mass
        self.floor = traj.support_plane_offset
        self.moving = {primary}
        for o in traj.hand_object_assignment:
            if o < 0 or not traj.object_dynamic[o]:
                continue
            height = traj.object_position[:, o] @ self.n
            travel = norm(traj.object_position[:, o] - traj.object_position[0, o])
            rise = np.quantile(height, 0.85) - height[0]
            if rise > 0.02 or np.quantile(travel, 0.88) > 0.048:
                self.moving.add(int(o))
            elif rise > 0.006 and o == target:
                rotation = Rotation.from_quat(traj.object_quaternion[:, o], scalar_first=True)
                upright = (rotation * rotation[0].inv()).apply(self.n) @ self.n
                owners = traj.hand_object_assignment == o
                touch = np.any(traj.contact_object_index[:, owners] == o, axis=(1, 2))
                raised = touch & (height > height[0] + 0.006) & (upright < np.cos(np.deg2rad(8.0)))
                if sustained(raised, traj.fps) > 0.32:
                    self.moving.add(int(o))
        self.hulls = {}
        self.home = {}
        for o in self.moving:
            displacement = traj.object_position[:, o] - traj.object_position[0, o]
            self.home[o] = norm(displacement[-1]) < 0.085 and displacement[-1] @ self.n < 0.046
        for o in self.moving:
            mesh = trimesh.load(traj.object_mesh_paths[o], process=False, force="mesh")
            v = np.asarray(mesh.vertices) * traj.object_mesh_scale[o]
            axis = np.linspace(-1, 1, 7)
            directions = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
            directions = directions[np.max(np.abs(directions), axis=1) == 1]
            self.hulls[o] = v[np.unique((v @ directions.T).argmax(0))]
        rot = Rotation.from_quat(traj.object_quaternion[:, primary], scalar_first=True)
        angle = np.arccos(np.clip((rot * rot[0].inv()).apply(self.n) @ self.n, -1.0, 1.0))
        self.tilt = np.clip(np.quantile(angle, 0.92), 0.75, 1.5)

        time = np.arange(traj.frame_count) / traj.fps
        start, end = movement(
            traj.object_position[:, primary], traj.object_quaternion[:, primary], time, self.n
        )
        pad = 0.18 * (end - start)
        self.window = (start + pad, end - pad)
        self.receiver = None
        if target is not None and mode in ("stroke", "place", "pour"):
            self.receiver = Receiver(traj, primary, target, self.hulls[primary])

    def obstruction(self, position, rotation, pair_force, hz):
        if self.mode not in ("pour", "stroke") or self.receiver is None:
            return 0.0
        count = min(len(position), max(1, round(0.24 * hz)))
        touching = np.mean(pair_force[-count:] > 0.025)
        if not touching or np.mean(pair_force[:count] > 0.025) > 0.2:
            return 0.0
        i = self.primary
        indices = np.r_[0, -count:0]
        up = Rotation.from_quat(rotation[indices, i], scalar_first=True).inv().apply(self.n)
        height = up @ self.hulls[i].T + (position[indices, i] @ self.n - self.floor)[:, None]
        if height[0].min() > 0.015:
            return 0.0
        excess = height[1:].max(1).mean() - height[0].max()
        return float(touching * ramp(excess, 0.012, 0.038))

    def shared_grasp(self, load, support, hz):
        a, b = self.window
        t = np.arange(len(load)) / hz
        active = (t >= a) & (t <= b)
        together = (load > 0.07).sum(1) >= 2
        selected = active & together & (support < 0.02)
        return float(selected.sum() / hz), float(selected.sum() / max(1, active.sum()))

    def stroke(self, force, pair, hz):
        a, b = self.window
        t = np.arange(len(force)) / hz
        touch = (force[:, self.primary] > 0.08 * self.weight[self.primary]) & (pair[:, 0] > 0.03)
        motion = touch & (t >= a) & (t <= b)
        distance = np.sum(np.minimum(0.48, pair[motion, 1] / pair[motion, 0])) / hz
        return float(ramp(distance, 0.001, 0.008) * ramp(motion.sum() / hz, 0.025, 0.15))

    def consistency(self, pos, quat, center, force, hz):
        o = self.primary
        t = np.arange(len(pos)) / hz
        a, b = self.window
        window = (t >= a) & (t <= b)
        rot = Rotation.from_quat(quat[:, o], scalar_first=True)
        contact = force[:, o] > max(0.04, self.weight[o] * 0.09)
        high = pos[:, o] @ self.n + (rot.inv().apply(self.n) @ self.hulls[o].T).min(1)
        free = high > self.floor + 0.001
        held = contact & free
        coverage = float((window & held).sum() / max(1, window.sum()))
        tail = slice(-max(1, round(0.24 * hz)), None)
        landing = 1.0
        if self.home[o]:
            displacement = center[tail, o].mean(0) - center[0, o]
            landing = ramp(0.16 - norm(displacement), 0.0, 0.09)
            if self.mode == "pour":
                tilt = (rot[tail] * rot[0].inv()).apply(self.n) @ self.n
                landing *= ramp(tilt.mean(), 0.56, 0.94)
        entry = None
        if self.mode != "pour" and self.receiver is not None and self.receiver.insertion:
            depth = self.receiver.engagement(pos, quat)
            entry = min(1.0, (depth * held * window).sum() / (hz * 0.3))
            if self.mode == "place":
                entry = 0.6 * entry + 0.4 * np.mean(depth[tail])
        score = 9.0 * ramp(coverage, 0.1, 0.74) + 5.0 * landing
        if entry is not None:
            score += 8.0 * entry
        return float(score), coverage, float(landing), entry

    def over_opening(self, pos, quat, center, force, hz):
        if self.mode != "pour" or self.receiver is None:
            return 0.0
        i, j = self.primary, self.target
        z, radius = self.receiver.distances(pos, quat)
        near = ((z > -0.008) & (z < 0.15) & (radius < 0.82 * self.receiver.radius)).any(1)
        rot = Rotation.from_quat(quat[:, i], scalar_first=True)
        up = (rot * rot[0].inv()).apply(self.n)
        tilt = np.arccos(np.clip(up @ self.n, -1.0, 1.0))
        delta = center[:, j] - center[:, i]
        xy = delta - (delta @ self.n)[:, None] * self.n
        dist = norm(xy)
        facing = (up * xy).sum(1) / np.maximum(0.01, dist)
        gripped = force[:, i] > max(0.04, self.weight[i] * 0.08)
        elevated = (-delta @ self.n > 0.01) & gripped
        aligned = (facing > 0.18) | (dist < 0.06) | (tilt > 2.3)
        weight = ramp(tilt, 0.48, self.tilt)
        return float((near * elevated * aligned * weight).sum() / hz)

    def measure(self, pos, quat, center, force, support, oppose, hz):
        n = self.n
        stride = max(1, round(hz / 60))
        sample = np.arange(0, len(force), stride)
        contact = {}
        lift = {}
        score = 0.0
        for o, v in self.hulls.items():
            rot = Rotation.from_quat(quat[sample, o], scalar_first=True)
            bottom = pos[sample, o] @ n + (rot.inv().apply(n) @ v.T).min(1) - self.floor
            free = np.interp(np.arange(len(pos)), sample, bottom) > 0.002
            height = (center[:, o] - center[0, o]) @ n
            high = (height > 0.02) | (bottom[0] > 0.025)
            pressing = force[:, o] > max(0.04, self.weight[o] * 0.09)
            opposed = oppose[:, o] > max(0.03, self.weight[o] * 0.1)
            grip = pressing & free & ((support[:, o] < 0.015) | opposed)
            contact[o] = grip
            lift[o] = sustained(high & grip, hz)
            value = 5.0 * ramp(lift[o], 0.04, 0.32) + 3.0 * ramp(lift[o], 0.25, 1.35)
            value += 3.0 * ramp(sustained(grip, hz), 0.18, 1.6)
            if self.home[o]:
                distance = norm(center[-round(hz * 0.18) :, o].mean(0) - center[0, o])
                value += 3.8 * ramp(0.16 - distance, 0.0, 0.11)
            score += value if o == self.primary else 0.65 * value
        o = self.primary
        grip = contact[o]
        together = np.logical_and.reduce(list(contact.values()))
        if len(contact) > 1:
            score += 5.0 * ramp(sustained(together, hz), 0.035, 0.52)
        pouring = 0.0
        if self.mode == "pour":
            rot = Rotation.from_quat(quat[sample, o], scalar_first=True)
            axis = (rot * rot[0].inv()).apply(n)
            delta = center[sample, self.target] - center[sample, o]
            xy = delta - (delta @ n)[:, None] * n
            dist = norm(xy)
            facing = (xy * axis).sum(1) / np.maximum(0.01, dist)
            tilt = np.arccos(np.clip(axis @ n, -1.0, 1.0))
            direction = np.maximum(ramp(facing, -0.04, 0.45), ramp(0.076 - dist, 0.0, 0.042))
            alignment = direction * ramp(0.16 - dist, 0.0, 0.091) * ramp(-delta @ n, -0.01, 0.045)
            pouring = (grip[sample] * alignment * ramp(tilt, 0.36, self.tilt)).sum() * stride / hz
            score += 6.5 * ramp(pouring, 0.0, 0.52)
        return float(score), lift, float(pouring)
