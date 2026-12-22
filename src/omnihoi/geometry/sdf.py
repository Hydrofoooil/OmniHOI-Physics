"""Rigid mesh distance queries in world coordinates."""

from __future__ import annotations

import numpy as np
import trimesh
from pysdf import SDF


class ParitySDF:
    def __init__(self, mesh):
        import igl

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        self.field = SDF(vertices, faces)
        self.vertices_mm = vertices.astype(np.float64) * 1000.0
        self.faces = faces.astype(np.int64)
        self.lower = vertices.min(axis=0)
        self.upper = vertices.max(axis=0)
        self.tree = igl.AABB()
        self.tree.init(self.vertices_mm, self.faces)
        self.direction = np.sqrt([1.0, 2.0, 3.0]) / np.sqrt(6.0)

    def contains(self, points):
        active = np.all((points >= self.lower) & (points <= self.upper), axis=1)
        inside = np.zeros(len(points), dtype=bool)
        if active.any():
            origins = points[active].astype(np.float64) * 1000.0
            directions = np.broadcast_to(self.direction, origins.shape).copy()
            hits = self.tree.intersect_ray(self.vertices_mm, self.faces, origins, directions)
            inside[active] = np.fromiter((len(row) % 2 for row in hits), bool, len(hits))
        return inside

    def __call__(self, points):
        distance = np.abs(self.field(points, n_threads=1))
        return np.where(self.contains(points), distance, -distance)


class ObjectSDF:
    """Signed distance in meters, positive outside the triangle mesh."""

    def __init__(self, mesh: trimesh.Trimesh):
        self._sdf = ParitySDF(mesh)
        self._pose = np.eye(4)
        self._inv = np.eye(4)

    def set_pose(self, T: np.ndarray) -> None:
        """Update the world-from-object transform without rebuilding the mesh."""
        pose = np.asarray(T, dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite 4 by 4 object transform")
        self._inv = np.linalg.inv(pose)
        self._pose = pose.copy()

    def _to_object_frame(self, x: np.ndarray) -> np.ndarray:
        return x @ self._inv[:3, :3].T + self._inv[:3, 3]

    def phi(self, x: np.ndarray) -> np.ndarray:
        local = self._to_object_frame(np.atleast_2d(np.asarray(x, dtype=np.float64)))
        if not len(local):
            return np.empty(0, dtype=np.float64)
        # Each worker makes many small queries. Keep the native query single-threaded.
        return -np.asarray(self._sdf(local.astype(np.float32)), dtype=np.float64)

    def phi_and_grad(self, x: np.ndarray, h: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate distance and unit normals with centered world-space differences."""
        if h <= 0 or not np.isfinite(h):
            raise ValueError("The finite-difference step must be positive and finite")
        points = np.atleast_2d(np.asarray(x, dtype=np.float64))
        values = self.phi(points)
        offsets = np.eye(3) * h
        probes = np.stack((points[:, None] + offsets, points[:, None] - offsets), axis=2)
        samples = self.phi(probes.reshape(-1, 3)).reshape(len(points), 3, 2)
        grad = (samples[:, :, 0] - samples[:, :, 1]) / (2 * h)
        norm = np.linalg.norm(grad, axis=1, keepdims=True)
        np.divide(grad, norm, out=grad, where=norm > 1e-9)
        return values, grad


class IndexedObjectSDF(ObjectSDF):
    """Merge coincident vertices so each distance query sees all adjacent faces."""

    def __init__(self, mesh: trimesh.Trimesh):
        merged = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False)
        merged.merge_vertices()
        super().__init__(merged)
