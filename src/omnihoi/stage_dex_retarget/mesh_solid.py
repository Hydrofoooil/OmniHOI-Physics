from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import trimesh

MIN_BODY_FACES = 4
VOXEL_CACHE_VERSION = 1


def voxel_cache_dir() -> Path:
    """Where filled voxel grids are kept between processes.

    Voxelising the 12k-face Shadow palm takes about 5 s; every worker and
    every hand side would otherwise pay it.  The grid depends only on the
    mesh and the pitch, so it lives in the machine-independent cache
    (``XDG_CACHE_HOME``, shared across the clusters), keyed by the mesh
    content hash.
    """
    root = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(root) / "omnihoi" / "mesh_solid"


def _mesh_digest(mesh: trimesh.Trimesh, pitch: float) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(mesh.vertices, np.float64).tobytes())
    digest.update(np.ascontiguousarray(mesh.faces, np.int64).tobytes())
    digest.update(f"pitch={pitch!r};v={VOXEL_CACHE_VERSION}".encode())
    return digest.hexdigest()


def _filled_grid(mesh: trimesh.Trimesh, pitch: float):
    """Filled voxel grid of ``mesh``, from the cache when present."""
    path = voxel_cache_dir() / f"{_mesh_digest(mesh, pitch)}.npz"
    if path.is_file():
        try:
            with np.load(path) as data:
                matrix = np.asarray(data["matrix"], bool)
                transform = np.asarray(data["transform"], np.float64)
            return trimesh.voxel.VoxelGrid(matrix, transform=transform)
        except Exception:
            pass  # unreadable cache entry: rebuild and overwrite
    grid = mesh.voxelized(pitch).fill()
    matrix = np.asarray(grid.matrix, bool)
    transform = np.asarray(grid.transform, np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The suffix must be ".npz", otherwise numpy appends one and the rename
    # below would move the empty placeholder instead of the data.
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp.npz")
    os.close(handle)
    try:
        np.savez(temporary, matrix=matrix, transform=transform)
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
    return trimesh.voxel.VoxelGrid(matrix, transform=transform)


class MeshSolid:
    """Signed distance of a mesh volume, positive inside, deterministic."""

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        pitch: float = 0.001,
        min_body_faces: int = MIN_BODY_FACES,
        exact_depth: bool = False,
    ):
        from pysdf import SDF

        from omnihoi.geometry.sdf import ParitySDF

        merged = trimesh.Trimesh(
            np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64), process=False
        )
        merged.merge_vertices()
        bodies = [body for body in merged.split(only_watertight=False) if len(body.faces) >= min_body_faces]
        self.bounds = np.asarray(mesh.bounds, np.float64)
        self.tree = None
        if exact_depth:
            # The visual shell is static in its own link frame. Build this
            # tree once and reuse it during every linearization and trial.
            import igl

            self.v = np.ascontiguousarray(merged.vertices, np.float64)
            self.f = np.ascontiguousarray(merged.faces, np.int64)
            self.tree = igl.AABB()
            self.tree.init(self.v, self.f)
        self.body_count = len(bodies)
        self.open_bodies = sum(1 for body in bodies if not body.is_watertight)
        self.pitch = float(pitch)
        if bodies and self.open_bodies == 0:
            self.mode = "parity"
            self._sdfs = [ParitySDF(body) for body in bodies]
            self._grid = None
            self._unsigned = None
        else:
            self.mode = "voxel"
            self._sdfs = []
            self._grid = _filled_grid(merged, self.pitch)
            self._unsigned = SDF(
                np.asarray(merged.vertices, np.float32), np.asarray(merged.faces, np.uint32)
            )
        self.voxel_count = int(self._grid.filled_count) if self._grid is not None else 0

    def contains(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, np.float32).reshape(-1, 3)
        if self.mode == "parity":
            inside = np.zeros(len(points), bool)
            for sdf in self._sdfs:
                inside |= np.asarray(sdf.contains(points), bool)
            return inside
        # The outermost voxel layer reaches half a pitch beyond the mesh
        # bounds; points outside the bounds are never inside the volume.
        in_bounds = np.all((points >= self.bounds[0]) & (points <= self.bounds[1]), axis=1)
        filled = np.asarray(self._grid.is_filled(points.astype(np.float64)), bool)
        return filled & in_bounds

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Signed distance (metres), positive inside."""
        points = np.asarray(points, np.float32).reshape(-1, 3)
        if not len(points):
            return np.zeros(0, np.float32)
        if self.mode == "parity":
            values = np.stack([sdf(points) for sdf in self._sdfs])
            return values.max(axis=0)
        magnitude = np.abs(np.asarray(self._unsigned(points, n_threads=1), np.float32))
        sign = np.where(self.contains(points), 1.0, -1.0).astype(np.float32)
        return magnitude * sign

    def penetration(self, points):
        """Nonnegative penetration. Keep the original link solid convention."""
        points = np.ascontiguousarray(points, np.float64)
        signed = self(points)
        if self.tree is None:
            return np.maximum(signed, 0.0)
        inside = signed > 0.0
        d = np.zeros(len(points))
        if inside.any():
            squared, _, _ = self.tree.squared_distance(self.v, self.f, points[inside])
            d[inside] = np.sqrt(squared.clip(0.0))
        return d

    def inward(self, points):
        """Exact local derivative of positive depth on the active set."""
        points = np.ascontiguousarray(points, np.float64)
        squared, _, p = self.tree.squared_distance(self.v, self.f, points)
        return (points - p) / np.maximum(np.sqrt(squared.clip(0.0)), 1.0e-10)[:, None]

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "bodies": int(self.body_count),
            "open_bodies": int(self.open_bodies),
            "voxel_pitch_m": self.pitch if self.mode == "voxel" else None,
            "voxels": int(self.voxel_count),
        }
