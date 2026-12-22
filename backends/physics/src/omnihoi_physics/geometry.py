from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

FloatArray = NDArray[np.float64]


def normalize_quaternion(quaternion_wxyz: ArrayLike) -> FloatArray:
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1.0e-12):
        raise ValueError("Quaternion norm must be non-zero")
    return quaternion / norm


def wxyz_to_xyzw(quaternion_wxyz: ArrayLike) -> FloatArray:
    quaternion = normalize_quaternion(quaternion_wxyz)
    return quaternion[..., [1, 2, 3, 0]]


def xyzw_to_wxyz(quaternion_xyzw: ArrayLike) -> FloatArray:
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    return normalize_quaternion(quaternion[..., [3, 0, 1, 2]])


def quaternion_to_matrix(quaternion_wxyz: ArrayLike) -> FloatArray:
    return Rotation.from_quat(wxyz_to_xyzw(quaternion_wxyz)).as_matrix()


def matrix_to_quaternion(matrix: ArrayLike) -> FloatArray:
    return xyzw_to_wxyz(Rotation.from_matrix(np.asarray(matrix)).as_quat())


def rotation_geodesic(
    first_wxyz: ArrayLike,
    second_wxyz: ArrayLike,
) -> FloatArray:
    first = normalize_quaternion(first_wxyz)
    second = normalize_quaternion(second_wxyz)
    dot = np.sum(first * second, axis=-1)
    return 2.0 * np.arccos(np.clip(np.abs(dot), 0.0, 1.0))


def compose_quaternions(
    left_wxyz: ArrayLike,
    right_wxyz: ArrayLike,
) -> FloatArray:
    left = Rotation.from_quat(wxyz_to_xyzw(left_wxyz))
    right = Rotation.from_quat(wxyz_to_xyzw(right_wxyz))
    return xyzw_to_wxyz((left * right).as_quat())


def apply_local_rotation_delta(
    base_wxyz: ArrayLike,
    delta_rotvec: ArrayLike,
) -> FloatArray:
    base = Rotation.from_quat(wxyz_to_xyzw(base_wxyz))
    delta = Rotation.from_rotvec(np.asarray(delta_rotvec, dtype=np.float64))
    return xyzw_to_wxyz((delta * base).as_quat())


def finite_difference_velocity(values: ArrayLike, timestep: float) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape[0] < 2:
        raise ValueError("At least two frames are required for finite differences")
    velocity = np.empty_like(array)
    velocity[1:] = np.diff(array, axis=0) / timestep
    velocity[0] = velocity[1]
    return velocity


def quaternion_angular_velocity(
    quaternion_wxyz: ArrayLike,
    timestep: float,
) -> FloatArray:
    quaternion = normalize_quaternion(quaternion_wxyz)
    if quaternion.shape[0] < 2:
        raise ValueError("At least two frames are required for angular velocity")
    rotations = Rotation.from_quat(wxyz_to_xyzw(quaternion))
    relative = rotations[1:] * rotations[:-1].inv()
    angular = np.empty((quaternion.shape[0], 3), dtype=np.float64)
    angular[1:] = relative.as_rotvec() / timestep
    angular[0] = angular[1]
    return angular


def transform_points(
    quaternion_wxyz: ArrayLike,
    translation: ArrayLike,
    local_points: ArrayLike,
) -> FloatArray:
    rotation = quaternion_to_matrix(quaternion_wxyz)
    points = np.asarray(local_points, dtype=np.float64)
    offset = np.asarray(translation, dtype=np.float64)
    return np.einsum("...ij,...kj->...ki", rotation, points) + offset[..., None, :]


def inverse_transform_points(
    quaternion_wxyz: ArrayLike,
    translation: ArrayLike,
    world_points: ArrayLike,
) -> FloatArray:
    rotation = quaternion_to_matrix(quaternion_wxyz)
    points = np.asarray(world_points, dtype=np.float64)
    offset = np.asarray(translation, dtype=np.float64)
    return np.einsum("...ji,...kj->...ki", rotation, points - offset[..., None, :])
