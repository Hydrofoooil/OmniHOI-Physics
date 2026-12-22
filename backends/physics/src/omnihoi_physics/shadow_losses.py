from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .geometry import (
    finite_difference_velocity,
    quaternion_angular_velocity,
    quaternion_to_matrix,
    rotation_geodesic,
)
from .shadow_data import ShadowTrajectory
from .shadow_simulation import ShadowSimulationTrace
from .shadow_symmetry import trajectory_rotation_geodesic


@dataclass(frozen=True)
class ShadowLossConfig:
    object_position: float = 10.0
    object_rotation: float = 2.0
    object_position_max: float = 0.0
    object_rotation_max: float = 0.0
    object_velocity: float = 1.0
    symmetry_aware_rotation: bool = False
    relative_object_position: float = 5.0
    relative_object_rotation: float = 5.0
    hand_root_position: float = 1.0
    hand_root_rotation: float = 0.5
    hand_joint: float = 1.0
    contact: float = 5.0
    actual_contact: float = 0.0
    motion_contact: float = 10.0
    motion_proximity: float = 10.0
    penetration: float = 20.0
    control_smoothness: float = 0.1
    hand_velocity: float = 0.001
    actuator_effort: float = 0.001
    object_position_scale_m: float = 0.03
    object_rotation_scale_rad: float = np.deg2rad(30.0)
    object_position_max_tolerance_m: float = 0.03
    object_rotation_max_tolerance_rad: float = np.deg2rad(30.0)
    object_linear_velocity_scale_m_s: float = 0.5
    object_angular_velocity_scale_rad_s: float = 2.0
    hand_root_position_scale_m: float = 0.03
    hand_root_rotation_scale_rad: float = np.deg2rad(30.0)
    hand_joint_scale_rad: float = np.deg2rad(20.0)
    contact_distance_scale_m: float = 0.01
    penetration_tolerance_m: float = 0.005
    penetration_scale_m: float = 0.002
    actuator_delta_scale_rad: float = np.deg2rad(20.0)
    motion_contact_linear_speed_m_s: float = 0.02
    motion_contact_angular_speed_rad_s: float = 0.2
    motion_contact_missing_tolerance: float = 0.2
    motion_proximity_scale_m: float = 0.02
    motion_proximity_max_m: float = 0.05

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"Shadow loss setting {name} must be finite and non-negative")
        scales = [
            value
            for name, value in asdict(self).items()
            if name.endswith(("_m", "_rad", "_m_s", "_rad_s"))
        ]
        if any(value <= 0.0 for value in scales):
            raise ValueError("Shadow loss normalization scales must be positive")
        if not 0.0 <= self.motion_contact_missing_tolerance < 1.0:
            raise ValueError("motion contact missing tolerance must lie in [0, 1)")


@dataclass(frozen=True)
class ShadowLossBreakdown:
    total: float
    object_position: float
    object_rotation: float
    object_position_max: float
    object_rotation_max: float
    object_velocity: float
    relative_object_position: float
    relative_object_rotation: float
    hand_root_position: float
    hand_root_rotation: float
    hand_joint: float
    contact: float
    actual_contact: float
    motion_contact: float
    motion_proximity: float
    penetration: float
    control_smoothness: float
    hand_velocity: float
    actuator_effort: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def shadow_trajectory_loss(
    target: ShadowTrajectory,
    trace: ShadowSimulationTrace,
    config: ShadowLossConfig = ShadowLossConfig(),
) -> ShadowLossBreakdown:
    indices = trace.frame_indices
    target_object_position = target.object_position[indices]
    target_object_quaternion = target.object_quaternion[indices]
    evaluated_objects = (
        target.object_dynamic
        if np.any(target.object_dynamic)
        else np.ones_like(target.object_dynamic)
    )
    position_error = np.linalg.norm(
        trace.object_position[:, evaluated_objects]
        - target_object_position[:, evaluated_objects],
        axis=-1,
    )
    if config.symmetry_aware_rotation:
        evaluated_indices = np.flatnonzero(evaluated_objects)
        rotation_error = trajectory_rotation_geodesic(
            trace.object_quaternion[:, evaluated_objects],
            target_object_quaternion[:, evaluated_objects],
            tuple(target.object_mesh_paths[index] for index in evaluated_indices),
            target.object_mesh_scale[evaluated_objects],
        )
    else:
        rotation_error = rotation_geodesic(
            trace.object_quaternion[:, evaluated_objects],
            target_object_quaternion[:, evaluated_objects],
        )
    object_position = float(
        np.mean((position_error / config.object_position_scale_m) ** 2)
    )
    object_rotation = float(
        np.mean((rotation_error / config.object_rotation_scale_rad) ** 2)
    )
    object_position_max = float(
        max(
            float(position_error.max())
            - config.object_position_max_tolerance_m,
            0.0,
        )
        / config.object_position_scale_m
    )
    object_rotation_max = float(
        max(
            float(rotation_error.max())
            - config.object_rotation_max_tolerance_rad,
            0.0,
        )
        / config.object_rotation_scale_rad
    )

    target_linear_velocity = finite_difference_velocity(
        target.object_position,
        target.timestep,
    )[indices]
    target_angular_velocity = np.stack(
        [
            quaternion_angular_velocity(
                target.object_quaternion[:, object_index],
                target.timestep,
            )
            for object_index in range(target.object_count)
        ],
        axis=1,
    )[indices]
    linear_velocity_error = (
        trace.object_linear_velocity[:, evaluated_objects]
        - target_linear_velocity[:, evaluated_objects]
    ) / config.object_linear_velocity_scale_m_s
    angular_velocity_error = (
        trace.object_angular_velocity[:, evaluated_objects]
        - target_angular_velocity[:, evaluated_objects]
    ) / config.object_angular_velocity_scale_rad_s
    object_velocity = float(
        np.mean(linear_velocity_error**2) + np.mean(angular_velocity_error**2)
    )
    motion_pairs = motion_expected_contact_pairs(
        target,
        indices,
        linear_speed_m_s=config.motion_contact_linear_speed_m_s,
        angular_speed_rad_s=config.motion_contact_angular_speed_rad_s,
        linear_velocity=target_linear_velocity,
        angular_velocity=target_angular_velocity,
    )
    if np.any(motion_pairs):
        missing_contact_fraction = float(
            np.mean(trace.hand_object_contact_count[motion_pairs] == 0)
        )
        motion_contact = max(
            missing_contact_fraction - config.motion_contact_missing_tolerance,
            0.0,
        )
    else:
        motion_contact = 0.0
    moving_hands = np.any(motion_pairs, axis=-1)
    motion_proximity = (
        float(
            np.mean(
                (
                    np.minimum(
                        trace.assigned_object_distance[moving_hands],
                        config.motion_proximity_max_m,
                    )
                    / config.motion_proximity_scale_m
                )
                ** 2
            )
        )
        if np.any(moving_hands)
        else 0.0
    )

    target_root_position = target.hand_qpos[indices, :, :3]
    target_root_quaternion = target.hand_qpos[indices, :, 3:7]
    target_joint_position = target.hand_qpos[indices, :, 7:]
    expected_object = target.contact_object_index[indices]
    expected_pair = np.stack(
        [
            np.any(expected_object == object_index, axis=-1)
            if target.object_dynamic[object_index]
            else np.zeros(expected_object.shape[:2], dtype=np.bool_)
            for object_index in range(target.object_count)
        ],
        axis=-1,
    )
    relative_position_error, relative_rotation_error = _relative_object_errors(
        trace.root_position,
        trace.root_quaternion,
        trace.object_position,
        trace.object_quaternion,
        target_root_position,
        target_root_quaternion,
        target_object_position,
        target_object_quaternion,
    )
    if np.any(expected_pair):
        relative_object_position = float(
            np.mean(
                (
                    relative_position_error[expected_pair]
                    / config.object_position_scale_m
                )
                ** 2
            )
        )
        relative_object_rotation = float(
            np.mean(
                (
                    relative_rotation_error[expected_pair]
                    / config.object_rotation_scale_rad
                )
                ** 2
            )
        )
    else:
        relative_object_position = 0.0
        relative_object_rotation = 0.0
    hand_root_position = float(
        np.mean(
            (
                np.linalg.norm(
                    trace.root_position - target_root_position,
                    axis=-1,
                )
                / config.hand_root_position_scale_m
            )
            ** 2
        )
    )
    hand_root_rotation = float(
        np.mean(
            (
                rotation_geodesic(
                    trace.root_quaternion,
                    target_root_quaternion,
                )
                / config.hand_root_rotation_scale_rad
            )
            ** 2
        )
    )
    target_controllable = _controllable_shadow_coordinates(
        target_joint_position,
        target.joint_names,
    )
    trace_controllable = _controllable_shadow_coordinates(
        trace.joint_position,
        target.joint_names,
    )
    hand_joint = float(
        np.mean(
            (
                (trace_controllable - target_controllable)
                / config.hand_joint_scale_rad
            )
            ** 2
        )
    )

    safe_object = np.maximum(expected_object, 0)
    contact_mask = (expected_object >= 0) & target.object_dynamic[safe_object]
    if np.any(contact_mask):
        contact = float(
            np.mean(
                (
                    trace.contact_distance[contact_mask]
                    / config.contact_distance_scale_m
                )
                ** 2
            )
        )
    else:
        contact = 0.0
    if np.any(expected_pair):
        actual_contact = float(
            np.mean(
                trace.hand_object_contact_count[expected_pair] == 0
            )
        )
    else:
        actual_contact = 0.0
    normalized_penetration = np.maximum(
        trace.maximum_penetration - config.penetration_tolerance_m,
        0.0,
    ) / config.penetration_scale_m
    penetration = float(
        np.mean(normalized_penetration**2)
        + np.max(normalized_penetration) ** 2
    )

    if trace.frame_indices.size > 1:
        actuator_delta = np.diff(trace.actuator_control, axis=0)
        root_translation_delta = np.diff(trace.root_position, axis=0)
        root_rotation_delta = rotation_geodesic(
            trace.root_quaternion[1:],
            trace.root_quaternion[:-1],
        )
        control_smoothness = float(
            np.mean((actuator_delta / config.actuator_delta_scale_rad) ** 2)
            + np.mean(
                (root_translation_delta / config.hand_root_position_scale_m) ** 2
            )
            + np.mean(
                (root_rotation_delta / config.hand_root_rotation_scale_rad) ** 2
            )
        )
    else:
        control_smoothness = 0.0
    hand_velocity = float(np.mean(trace.hand_velocity_energy))
    actuator_effort = float(np.mean(trace.actuator_force**2))

    values = {
        "object_position": object_position,
        "object_rotation": object_rotation,
        "object_position_max": object_position_max,
        "object_rotation_max": object_rotation_max,
        "object_velocity": object_velocity,
        "relative_object_position": relative_object_position,
        "relative_object_rotation": relative_object_rotation,
        "hand_root_position": hand_root_position,
        "hand_root_rotation": hand_root_rotation,
        "hand_joint": hand_joint,
        "contact": contact,
        "actual_contact": actual_contact,
        "motion_contact": motion_contact,
        "motion_proximity": motion_proximity,
        "penetration": penetration,
        "control_smoothness": control_smoothness,
        "hand_velocity": hand_velocity,
        "actuator_effort": actuator_effort,
    }
    total = float(sum(getattr(config, name) * value for name, value in values.items()))
    if not np.isfinite(total):
        raise FloatingPointError("Shadow trajectory loss is not finite")
    return ShadowLossBreakdown(total=total, **values)


def motion_expected_contact_pairs(
    target: ShadowTrajectory,
    indices: np.ndarray,
    *,
    linear_speed_m_s: float = 0.02,
    angular_speed_rad_s: float = 0.2,
    linear_velocity: np.ndarray | None = None,
    angular_velocity: np.ndarray | None = None,
) -> np.ndarray:
    """Return hand-object pairs that move and therefore require physical contact."""

    frame_indices = np.asarray(indices, dtype=np.int64)
    if linear_velocity is None:
        linear_velocity = finite_difference_velocity(
            target.object_position,
            target.timestep,
        )[frame_indices]
    if angular_velocity is None:
        angular_velocity = np.stack(
            [
                quaternion_angular_velocity(
                    target.object_quaternion[:, object_index],
                    target.timestep,
                )
                for object_index in range(target.object_count)
            ],
            axis=1,
        )[frame_indices]
    moving = (
        np.linalg.norm(linear_velocity, axis=-1) >= linear_speed_m_s
    ) | (
        np.linalg.norm(angular_velocity, axis=-1) >= angular_speed_rad_s
    )
    assigned = (
        target.hand_object_assignment[:, None]
        == np.arange(target.object_count, dtype=np.int64)[None]
    )
    return (
        moving[:, None, :]
        & assigned[None, :, :]
        & target.object_dynamic[None, None, :]
    )


def _controllable_shadow_coordinates(
    joint_position: np.ndarray,
    joint_names: tuple[tuple[str, ...], ...],
) -> np.ndarray:
    values = np.asarray(joint_position, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != len(joint_names):
        raise ValueError("hand joints must have shape [T, H, J]")
    output = []
    for hand, names in enumerate(joint_names):
        if len(names) != 24 or not str(names[0]).startswith(("rh_", "lh_")):
            # Not a Shadow hand (e.g. XHand, 12 independently driven joints):
            # every joint is a controllable coordinate.
            output.append(values[:, hand, :])
            continue
        if values.shape[2] != 24:
            raise ValueError("Shadow joints must have shape [T, H, 24]")
        name_to_index = {str(name): index for index, name in enumerate(names)}
        prefix = "rh_" if str(names[0]).startswith("rh_") else "lh_"
        coupled_names = {
            prefix + finger + joint
            for finger in ("FF", "MF", "RF", "LF")
            for joint in ("J2", "J1")
        }
        direct_indices = [
            index for index, name in enumerate(names) if str(name) not in coupled_names
        ]
        coordinates = [values[:, hand, direct_indices]]
        for finger in ("FF", "MF", "RF", "LF"):
            first = name_to_index[prefix + finger + "J2"]
            second = name_to_index[prefix + finger + "J1"]
            coordinates.append(
                (values[:, hand, first] + values[:, hand, second])[:, None]
            )
        hand_coordinates = np.concatenate(coordinates, axis=-1)
        if hand_coordinates.shape[1] != 20:
            raise ValueError("Shadow controllable coordinates must have dimension 20")
        output.append(hand_coordinates)
    return np.stack(output, axis=1)


def _relative_object_errors(
    simulated_root_position: np.ndarray,
    simulated_root_quaternion: np.ndarray,
    simulated_object_position: np.ndarray,
    simulated_object_quaternion: np.ndarray,
    target_root_position: np.ndarray,
    target_root_quaternion: np.ndarray,
    target_object_position: np.ndarray,
    target_object_quaternion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    simulated_root_rotation = _rotation_matrices(simulated_root_quaternion)
    target_root_rotation = _rotation_matrices(target_root_quaternion)
    simulated_object_rotation = _rotation_matrices(simulated_object_quaternion)
    target_object_rotation = _rotation_matrices(target_object_quaternion)
    simulated_offset = (
        simulated_object_position[:, None] - simulated_root_position[:, :, None]
    )
    target_offset = target_object_position[:, None] - target_root_position[:, :, None]
    simulated_relative_position = np.einsum(
        "fhji,fhoj->fhoi",
        simulated_root_rotation,
        simulated_offset,
    )
    target_relative_position = np.einsum(
        "fhji,fhoj->fhoi",
        target_root_rotation,
        target_offset,
    )
    position_error = np.linalg.norm(
        simulated_relative_position - target_relative_position,
        axis=-1,
    )
    simulated_relative_rotation = np.einsum(
        "fhji,fojk->fhoik",
        simulated_root_rotation,
        simulated_object_rotation,
    )
    target_relative_rotation = np.einsum(
        "fhji,fojk->fhoik",
        target_root_rotation,
        target_object_rotation,
    )
    delta = np.einsum(
        "fhoij,fhokj->fhoik",
        simulated_relative_rotation,
        target_relative_rotation,
    )
    cosine = (np.trace(delta, axis1=-2, axis2=-1) - 1.0) / 2.0
    rotation_error = np.arccos(np.clip(cosine, -1.0, 1.0))
    return position_error, rotation_error


def _rotation_matrices(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    return quaternion_to_matrix(value.reshape(-1, 4)).reshape(
        *value.shape[:-1], 3, 3
    )
