from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from .geometry import rotation_geodesic, wxyz_to_xyzw


@dataclass(frozen=True)
class RotationSymmetry:
    kind: str
    axis: tuple[float, float, float]
    order: int
    fit_p95_m: float


def trajectory_rotation_geodesic(
    actual_quaternion: np.ndarray,
    target_quaternion: np.ndarray,
    mesh_paths: tuple[str, ...],
    mesh_scale: np.ndarray,
) -> np.ndarray:
    actual = np.asarray(actual_quaternion, dtype=np.float64)
    target = np.asarray(target_quaternion, dtype=np.float64)
    if actual.shape != target.shape or actual.ndim != 3 or actual.shape[-1] != 4:
        raise ValueError("object rotations must have shape [T, O, 4]")
    if len(mesh_paths) != actual.shape[1] or np.asarray(mesh_scale).shape != (
        actual.shape[1],
        3,
    ):
        raise ValueError("object symmetry metadata does not match rotations")
    output = np.empty(actual.shape[:2], dtype=np.float64)
    for object_index, path in enumerate(mesh_paths):
        scale = tuple(float(value) for value in mesh_scale[object_index])
        symmetry = infer_rotation_symmetry(str(path), scale)
        output[:, object_index] = rotation_geodesic_with_symmetry(
            actual[:, object_index],
            target[:, object_index],
            symmetry,
        )
    return output


def rotation_geodesic_with_symmetry(
    actual_quaternion: np.ndarray,
    target_quaternion: np.ndarray,
    symmetry: RotationSymmetry,
) -> np.ndarray:
    actual = np.asarray(actual_quaternion, dtype=np.float64)
    target = np.asarray(target_quaternion, dtype=np.float64)
    if symmetry.kind == "none":
        return rotation_geodesic(actual, target)
    actual_matrix = Rotation.from_quat(wxyz_to_xyzw(actual)).as_matrix()
    target_matrix = Rotation.from_quat(wxyz_to_xyzw(target)).as_matrix()
    axis = np.asarray(symmetry.axis, dtype=np.float64)
    if symmetry.kind == "continuous":
        actual_axis = np.einsum("tij,j->ti", actual_matrix, axis)
        target_axis = np.einsum("tij,j->ti", target_matrix, axis)
        cosine = np.sum(actual_axis * target_axis, axis=-1)
        return np.arccos(np.clip(cosine, -1.0, 1.0))
    if symmetry.kind != "discrete" or symmetry.order < 2:
        raise ValueError(f"unsupported rotation symmetry {symmetry}")
    candidates = []
    for index in range(symmetry.order):
        canonical = Rotation.from_rotvec(
            axis * (2.0 * np.pi * index / symmetry.order)
        ).as_matrix()
        equivalent_target = np.einsum("tij,jk->tik", target_matrix, canonical)
        delta = np.einsum("tij,tkj->tik", actual_matrix, equivalent_target)
        cosine = (np.trace(delta, axis1=-2, axis2=-1) - 1.0) / 2.0
        candidates.append(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.min(np.stack(candidates), axis=0)


@lru_cache(maxsize=256)
def infer_rotation_symmetry(
    mesh_path: str,
    mesh_scale: tuple[float, float, float],
) -> RotationSymmetry:
    loaded = trimesh.load_mesh(Path(mesh_path), process=True)
    mesh = (
        trimesh.util.concatenate(tuple(loaded.geometry.values()))
        if isinstance(loaded, trimesh.Scene)
        else loaded
    )
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"unsupported symmetry mesh {mesh_path}")
    mesh = mesh.copy()
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(mesh_scale)
    points, _ = trimesh.sample.sample_surface(mesh, 6000, seed=271828)
    centered = points - points.mean(axis=0)
    covariance = centered.T @ centered / len(centered)
    _, axes = np.linalg.eigh(covariance)
    diameter = float(np.linalg.norm(mesh.extents))
    threshold = max(0.003, 0.015 * diameter)
    tree = cKDTree(centered)

    def fit(axis: np.ndarray, angle: float) -> float:
        matrix = Rotation.from_rotvec(axis * angle).as_matrix()
        rotated = centered @ matrix.T
        forward = tree.query(rotated, k=1)[0]
        reverse = cKDTree(rotated).query(centered, k=1)[0]
        return float(max(np.percentile(forward, 95), np.percentile(reverse, 95)))

    candidates = [axes[:, index] for index in range(3)]
    for axis in candidates:
        errors = [fit(axis, np.deg2rad(angle)) for angle in (30.0, 60.0, 90.0)]
        if max(errors) <= threshold:
            normalized = axis / np.linalg.norm(axis)
            return RotationSymmetry(
                kind="continuous",
                axis=tuple(float(value) for value in normalized),
                order=0,
                fit_p95_m=float(max(errors)),
            )
    for order in (6, 4, 3, 2):
        for axis in candidates:
            errors = [
                fit(axis, 2.0 * np.pi * index / order)
                for index in range(1, order)
            ]
            if max(errors) <= threshold:
                normalized = axis / np.linalg.norm(axis)
                return RotationSymmetry(
                    kind="discrete",
                    axis=tuple(float(value) for value in normalized),
                    order=order,
                    fit_p95_m=float(max(errors)),
                )
    return RotationSymmetry(
        kind="none",
        axis=(0.0, 0.0, 0.0),
        order=1,
        fit_p95_m=float("inf"),
    )
