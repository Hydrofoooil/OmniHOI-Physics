from __future__ import annotations

from dataclasses import asdict, dataclass
import json

import numpy as np

from .geometry import rotation_geodesic
from .shadow_data import ShadowTrajectory
from .shadow_losses import motion_expected_contact_pairs
from .shadow_simulation import ShadowSimulationTrace
from .shadow_symmetry import trajectory_rotation_geodesic


@dataclass(frozen=True)
class ShadowMetrics:
    object_translation_mean_cm: float
    object_translation_max_cm: float
    object_rotation_mean_deg: float
    object_rotation_max_deg: float
    hand_root_mean_cm: float
    hand_joint_mean_deg: float
    expected_contact_count: int
    recovered_contact_count: int
    contact_recall: float
    expected_contact_pair_count: int
    actual_contact_pair_count: int
    actual_contact_recall: float
    supported_object_frame_count: int
    free_object_frame_count: int
    maximum_penetration_mm: float
    mean_penetration_mm: float
    success: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def evaluate_shadow_trajectory(
    reference: ShadowTrajectory,
    trace: ShadowSimulationTrace,
    *,
    contact_tolerance_m: float = 0.01,
    translation_threshold_m: float = 0.03,
    rotation_threshold_rad: float = np.deg2rad(30.0),
    penetration_threshold_m: float = 0.005,
    contact_recall_threshold: float = 0.8,
    motion_contact_linear_speed_m_s: float = 0.02,
    motion_contact_angular_speed_rad_s: float = 0.2,
    symmetry_aware_rotation: bool = False,
) -> ShadowMetrics:
    indices = trace.frame_indices
    dynamic = reference.object_dynamic
    evaluated_objects = dynamic if np.any(dynamic) else np.ones_like(dynamic)
    translation = np.linalg.norm(
        trace.object_position[:, evaluated_objects]
        - reference.object_position[indices][:, evaluated_objects],
        axis=-1,
    )
    if symmetry_aware_rotation:
        evaluated_indices = np.flatnonzero(evaluated_objects)
        rotation = trajectory_rotation_geodesic(
            trace.object_quaternion[:, evaluated_objects],
            reference.object_quaternion[indices][:, evaluated_objects],
            tuple(reference.object_mesh_paths[index] for index in evaluated_indices),
            reference.object_mesh_scale[evaluated_objects],
        )
    else:
        rotation = rotation_geodesic(
            trace.object_quaternion[:, evaluated_objects],
            reference.object_quaternion[indices][:, evaluated_objects],
        )
    root = np.linalg.norm(
        trace.root_position - reference.hand_qpos[indices, :, :3],
        axis=-1,
    )
    joint = np.abs(
        trace.joint_position - reference.hand_qpos[indices, :, 7:]
    )
    expected_object = reference.contact_object_index[indices]
    safe_object = np.maximum(expected_object, 0)
    expected = (expected_object >= 0) & reference.object_dynamic[safe_object]
    recovered = expected & (trace.contact_distance <= contact_tolerance_m)
    expected_count = int(expected.sum())
    recovered_count = int(recovered.sum())
    contact_recall = (
        1.0 if expected_count == 0 else recovered_count / expected_count
    )
    expected_pairs = motion_expected_contact_pairs(
        reference,
        indices,
        linear_speed_m_s=motion_contact_linear_speed_m_s,
        angular_speed_rad_s=motion_contact_angular_speed_rad_s,
    )
    actual_pairs = expected_pairs & (trace.hand_object_contact_count > 0)
    expected_pair_count = int(expected_pairs.sum())
    actual_pair_count = int(actual_pairs.sum())
    actual_contact_recall = (
        1.0
        if expected_pair_count == 0
        else actual_pair_count / expected_pair_count
    )
    success = bool(
        np.all(translation <= translation_threshold_m)
        and np.all(rotation <= rotation_threshold_rad)
        and float(trace.maximum_penetration.max()) <= penetration_threshold_m
        and actual_contact_recall >= contact_recall_threshold
    )
    return ShadowMetrics(
        object_translation_mean_cm=float(translation.mean() * 100.0),
        object_translation_max_cm=float(translation.max() * 100.0),
        object_rotation_mean_deg=float(np.degrees(rotation).mean()),
        object_rotation_max_deg=float(np.degrees(rotation).max()),
        hand_root_mean_cm=float(root.mean() * 100.0),
        hand_joint_mean_deg=float(np.degrees(joint).mean()),
        expected_contact_count=expected_count,
        recovered_contact_count=recovered_count,
        contact_recall=float(contact_recall),
        expected_contact_pair_count=expected_pair_count,
        actual_contact_pair_count=actual_pair_count,
        actual_contact_recall=float(actual_contact_recall),
        supported_object_frame_count=int(
            trace.object_supported[:, reference.object_dynamic].sum()
        ),
        free_object_frame_count=int(
            trace.object_supported[:, reference.object_dynamic].size
            - trace.object_supported[:, reference.object_dynamic].sum()
        ),
        maximum_penetration_mm=float(trace.maximum_penetration.max() * 1000.0),
        mean_penetration_mm=float(trace.maximum_penetration.mean() * 1000.0),
        success=success,
    )


def shadow_metrics_json(metrics: ShadowMetrics) -> str:
    return json.dumps(metrics.to_dict(), indent=2, sort_keys=True)
