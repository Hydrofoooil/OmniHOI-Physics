import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .motion import norm, ramp


def rotate(q):
    return Rotation.from_quat(q, scalar_first=True)


class Receiver:
    def __init__(self, traj, tool, target, points):
        self.tool = tool
        self.target = target
        self.points = points
        self.normal = n = traj.support_plane_normal
        mesh = trimesh.load(traj.object_mesh_paths[target], process=False, force="mesh")
        v = trimesh.sample.sample_surface(mesh, 6400, seed=0)[0] * traj.object_mesh_scale[target]
        orientation = rotate(traj.object_quaternion[0, target])
        cloud = orientation.apply(v)
        center = np.median(cloud, axis=0)
        for _ in range(3):
            radius = norm(np.cross(cloud - center, n))
            shell = cloud[radius < np.quantile(radius, 0.91)]
            center = 0.5 * (shell.max(0) + shell.min(0))
        height = cloud @ n
        radius = norm(np.cross(cloud - center, n))
        width = np.quantile(radius, 0.81)
        top = np.quantile(height[radius < width * 1.12], 0.965)
        self.bottom = np.quantile(height, 0.001) - top
        center += n * (top - center @ n)
        self.origin = orientation.inv().apply(center)
        self.axis = orientation.inv().apply(n)
        core = height[radius < width * 0.46]
        self.depth = top - (np.quantile(core, 0.8) if len(core) > 8 else height.min())
        lip = radius[height > top - 0.009]
        self.radius = max(0.01, min(width, np.quantile(lip, 0.36)))
        self.hollow = self.depth > 0.016
        gap, radial = self.distances(traj.object_position, traj.object_quaternion)
        entry = np.where(radial < self.radius * 0.9, -gap, 0.0).max(1)
        self.crossing = self.hollow and np.mean((entry > 0.004) & (entry < -self.bottom)) > 0.055
        self.insertion = self.hollow and (
            np.quantile(entry, 0.91) > 0.012
            or (self.depth > 1.8 * width and np.ptp(points, axis=0).max() > 2.5 * width)
        )

    def mouth(self, pos, quat):
        rotation = rotate(quat[:, self.target])
        return pos[:, self.target] + rotation.apply(self.origin), rotation.apply(self.axis)

    def distances(self, pos, quat):
        center, axis = self.mouth(pos, quat)
        rot = rotate(quat[:, self.tool])
        delta = pos[:, self.tool] - center
        up = rot.inv().apply(axis)
        origin = rot.inv().apply(delta)
        height = up @ self.points.T + (delta * axis).sum(1, keepdims=True)
        squared = (self.points**2).sum(1) + (origin**2).sum(1, keepdims=True) + 2 * origin @ self.points.T
        return height, np.sqrt(np.maximum(squared - height**2, 0.0))

    def interior(self, gap, radial):
        near = ramp(self.radius - radial, 0, 0.38 * self.radius)
        depth = ramp(-gap, 0.003, np.clip(0.28 * self.depth, 0.012, 0.032))
        return near * depth * ramp(gap - self.bottom, -0.002, 0.003)

    def engagement(self, pos, quat):
        return self.interior(*self.distances(pos, quat)).max(1)
