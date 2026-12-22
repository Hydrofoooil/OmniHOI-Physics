from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import rotation_geodesic, wxyz_to_xyzw, xyzw_to_wxyz


@dataclass(frozen=True)
class ShadowObservationConfig:
    position_data_scale_m: float = 0.002
    rotation_data_scale_rad: float = np.deg2rad(3.0)
    linear_acceleration_scale_m_s2: float = 4.0
    angular_acceleration_scale_rad_s2: float = 30.0
    joint_data_scale_rad: float = np.deg2rad(3.0)
    joint_acceleration_scale_rad_s2: float = 30.0
    maximum_evaluations: int = 200

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"Shadow observation setting {name} must be finite and positive"
                )


@dataclass(frozen=True)
class RigidPoseSmoothingResult:
    position: np.ndarray
    quaternion: np.ndarray
    diagnostics: dict[str, float | int]


def smooth_rigid_pose_sequence(
    position: np.ndarray,
    quaternion: np.ndarray,
    fps: float,
    config: ShadowObservationConfig = ShadowObservationConfig(),
) -> RigidPoseSmoothingResult:
    """Fit one equal-observation SE(3) trajectory with robust acceleration priors."""

    raw_position = np.asarray(position, dtype=np.float64)
    raw_quaternion = np.asarray(quaternion, dtype=np.float64)
    if raw_position.ndim != 2 or raw_position.shape[1] != 3:
        raise ValueError("rigid positions must have shape [T, 3]")
    if raw_quaternion.shape != (raw_position.shape[0], 4):
        raise ValueError("rigid quaternions must have shape [T, 4]")
    if raw_position.shape[0] < 4:
        raise ValueError("rigid smoothing requires at least four observations")
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("rigid smoothing FPS must be finite and positive")

    frame_count = raw_position.shape[0]
    raw_rotation = Rotation.from_quat(wxyz_to_xyzw(raw_quaternion))
    linear_step_scale = config.linear_acceleration_scale_m_s2 / fps**2
    angular_step_scale = config.angular_acceleration_scale_rad_s2 / fps**2

    def decode(value: np.ndarray) -> tuple[np.ndarray, Rotation]:
        correction = value.reshape(frame_count, 6)
        fitted_position = raw_position + correction[:, :3]
        fitted_rotation = Rotation.from_rotvec(correction[:, 3:]) * raw_rotation
        return fitted_position, fitted_rotation

    def residual(value: np.ndarray) -> np.ndarray:
        fitted_position, fitted_rotation = decode(value)
        correction = value.reshape(frame_count, 6)
        position_data = correction[:, :3] / config.position_data_scale_m
        rotation_data = correction[:, 3:] / config.rotation_data_scale_rad
        position_acceleration = (
            np.diff(fitted_position, n=2, axis=0) / linear_step_scale
        )
        angular_step = (
            fitted_rotation[1:] * fitted_rotation[:-1].inv()
        ).as_rotvec()
        angular_acceleration = np.diff(angular_step, axis=0) / angular_step_scale
        return np.concatenate(
            [
                position_data.reshape(-1),
                rotation_data.reshape(-1),
                position_acceleration.reshape(-1),
                angular_acceleration.reshape(-1),
            ]
        )

    optimized = least_squares(
        residual,
        np.zeros(frame_count * 6, dtype=np.float64),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=config.maximum_evaluations,
    )
    fitted_position, fitted_rotation = decode(optimized.x)
    fitted_quaternion = xyzw_to_wxyz(fitted_rotation.as_quat())
    position_correction = np.linalg.norm(fitted_position - raw_position, axis=-1)
    rotation_correction = rotation_geodesic(fitted_quaternion, raw_quaternion)
    diagnostics: dict[str, float | int] = {
        "optimizer_evaluations": int(optimized.nfev),
        "optimizer_cost": float(optimized.cost),
        "position_correction_rms_mm": float(
            np.sqrt(np.mean(position_correction**2)) * 1000.0
        ),
        "position_correction_max_mm": float(position_correction.max() * 1000.0),
        "rotation_correction_rms_deg": float(
            np.degrees(np.sqrt(np.mean(rotation_correction**2)))
        ),
        "rotation_correction_max_deg": float(
            np.degrees(rotation_correction.max())
        ),
        "raw_position_step_p95_mm": _position_step_p95_mm(raw_position),
        "smoothed_position_step_p95_mm": _position_step_p95_mm(fitted_position),
        "raw_rotation_step_p95_deg": _rotation_step_p95_deg(raw_quaternion),
        "smoothed_rotation_step_p95_deg": _rotation_step_p95_deg(
            fitted_quaternion
        ),
        "raw_rotation_acceleration_p95_deg": _rotation_acceleration_p95_deg(
            raw_quaternion
        ),
        "smoothed_rotation_acceleration_p95_deg": (
            _rotation_acceleration_p95_deg(fitted_quaternion)
        ),
    }
    return RigidPoseSmoothingResult(
        position=fitted_position,
        quaternion=fitted_quaternion,
        diagnostics=diagnostics,
    )


def smooth_joint_observations(
    joint_position: np.ndarray,
    fps: float,
    config: ShadowObservationConfig = ShadowObservationConfig(),
) -> np.ndarray:
    """Fit all retargeted joints jointly with equal data and acceleration terms."""
    raw = np.asarray(joint_position, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] < 4:
        raise ValueError("joint observations must have shape [T>=4, J]")
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("joint smoothing FPS must be finite and positive")
    frame_count, joint_count = raw.shape
    acceleration_scale = config.joint_acceleration_scale_rad_s2 / fps**2

    def residual(value: np.ndarray) -> np.ndarray:
        fitted = value.reshape(frame_count, joint_count)
        data = (fitted - raw) / config.joint_data_scale_rad
        acceleration = np.diff(fitted, n=2, axis=0) / acceleration_scale
        return np.concatenate([data.reshape(-1), acceleration.reshape(-1)])

    optimized = least_squares(
        residual,
        raw.reshape(-1),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=config.maximum_evaluations,
    )
    return optimized.x.reshape(frame_count, joint_count)


def smooth_object_observations(
    position: np.ndarray,
    quaternion: np.ndarray,
    fps: float,
    config: ShadowObservationConfig = ShadowObservationConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth every object's SE(3) observation with the shared robust fitter."""
    raw_position = np.asarray(position, dtype=np.float64)
    raw_quaternion = np.asarray(quaternion, dtype=np.float64)
    if raw_position.ndim != 3 or raw_position.shape[2] != 3:
        raise ValueError("object observations must have shape [T, O, 3]")
    if raw_quaternion.shape != (*raw_position.shape[:2], 4):
        raise ValueError("object quaternions must have shape [T, O, 4]")
    smoothed_position = raw_position.copy()
    smoothed_quaternion = raw_quaternion.copy()
    for object_index in range(raw_position.shape[1]):
        result = smooth_rigid_pose_sequence(
            raw_position[:, object_index],
            raw_quaternion[:, object_index],
            fps,
            config,
        )
        smoothed_position[:, object_index] = result.position
        smoothed_quaternion[:, object_index] = result.quaternion
    return smoothed_position, smoothed_quaternion


def smooth_coupled_hand_object_observations(
    joints: np.ndarray,
    vertices: np.ndarray,
    object_position: np.ndarray,
    object_quaternion: np.ndarray,
    hand_object_assignment: np.ndarray,
    fps: float,
    config: ShadowObservationConfig = ShadowObservationConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smooth object SE(3) while preserving assigned hand geometry object-locally."""

    raw_joints = np.asarray(joints, dtype=np.float64)
    raw_vertices = np.asarray(vertices, dtype=np.float64)
    raw_position = np.asarray(object_position, dtype=np.float64)
    raw_quaternion = np.asarray(object_quaternion, dtype=np.float64)
    assignment = np.asarray(hand_object_assignment, dtype=np.int64)
    if raw_joints.ndim != 4 or raw_joints.shape[-1] != 3:
        raise ValueError("coupled hand joints must have shape [T, H, J, 3]")
    if raw_vertices.ndim != 4 or raw_vertices.shape[:2] != raw_joints.shape[:2]:
        raise ValueError("coupled hand vertices must have shape [T, H, V, 3]")
    if raw_vertices.shape[-1] != 3:
        raise ValueError("coupled hand vertices must contain XYZ coordinates")
    if raw_position.shape[:1] != raw_joints.shape[:1]:
        raise ValueError("coupled object and hand frame counts differ")
    if assignment.shape != (raw_joints.shape[1],) or np.any(assignment < 0) or np.any(
        assignment >= raw_position.shape[1]
    ):
        raise ValueError("coupled hand-object assignment is invalid")

    smoothed_position, smoothed_quaternion = smooth_object_observations(
        raw_position,
        raw_quaternion,
        fps,
        config,
    )
    raw_rotation = Rotation.from_quat(
        wxyz_to_xyzw(raw_quaternion.reshape(-1, 4))
    ).as_matrix().reshape(*raw_quaternion.shape[:2], 3, 3)
    smoothed_rotation = Rotation.from_quat(
        wxyz_to_xyzw(smoothed_quaternion.reshape(-1, 4))
    ).as_matrix().reshape(*smoothed_quaternion.shape[:2], 3, 3)
    smoothed_joints = raw_joints.copy()
    smoothed_vertices = raw_vertices.copy()
    for hand, object_index in enumerate(assignment):
        raw_center = raw_position[:, object_index]
        smoothed_center = smoothed_position[:, object_index]
        raw_matrix = raw_rotation[:, object_index]
        smoothed_matrix = smoothed_rotation[:, object_index]
        for source, target in (
            (raw_joints[:, hand], smoothed_joints[:, hand]),
            (raw_vertices[:, hand], smoothed_vertices[:, hand]),
        ):
            local = np.einsum(
                "tni,tij->tnj",
                source - raw_center[:, None],
                raw_matrix,
            )
            target[:] = (
                np.einsum("tni,tji->tnj", local, smoothed_matrix)
                + smoothed_center[:, None]
            )
    return (
        smoothed_joints,
        smoothed_vertices,
        smoothed_position,
        smoothed_quaternion,
    )


def _position_step_p95_mm(position: np.ndarray) -> float:
    return float(np.quantile(np.linalg.norm(np.diff(position, axis=0), axis=-1), 0.95) * 1000.0)


def _rotation_step_p95_deg(quaternion: np.ndarray) -> float:
    return float(
        np.degrees(
            np.quantile(rotation_geodesic(quaternion[1:], quaternion[:-1]), 0.95)
        )
    )


def _rotation_acceleration_p95_deg(quaternion: np.ndarray) -> float:
    rotation = Rotation.from_quat(wxyz_to_xyzw(quaternion))
    angular_step = (rotation[1:] * rotation[:-1].inv()).as_rotvec()
    return float(np.degrees(np.quantile(np.linalg.norm(np.diff(angular_step, axis=0), axis=-1), 0.95)))
