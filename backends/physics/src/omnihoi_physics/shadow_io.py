from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from .shadow_optimizer import ShadowRefinementResult
from .shadow_simulation import ShadowSimulationTrace
from .shadow_splines import (
    CompositeShadowControl,
    ResidualShadowControl,
    SampledShadowControl,
    ShadowControl,
)


def save_shadow_refinement_result(
    path: str | Path,
    result: ShadowRefinementResult,
    *,
    metadata: dict[str, object] | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "loss": result.loss.to_dict(),
        "optimized_hand_indices": result.optimized_hand_indices.tolist(),
        "windows": [
            {
                "keyframe_index": window.keyframe_index,
                "best_loss": window.best_loss,
                "iterations": window.iterations,
                "evaluations": window.evaluations,
            }
            for window in result.windows
        ],
        **(metadata or {}),
    }
    trace = result.trace
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        schema_version=np.int32(1),
        keyframe_indices=result.keyframe_indices,
        key_actuator_residual=result.key_actuator_residual,
        key_rotation_residual=result.key_rotation_residual,
        key_translation_residual=result.key_translation_residual,
        optimized_hand_indices=result.optimized_hand_indices,
        control_times=result.control_times,
        control_root_position=result.control_root_position,
        control_root_quaternion=result.control_root_quaternion,
        control_actuator=result.control_actuator,
        frame_indices=trace.frame_indices,
        root_position=trace.root_position,
        root_quaternion=trace.root_quaternion,
        joint_position=trace.joint_position,
        actuator_control=trace.actuator_control,
        actuator_force=trace.actuator_force,
        object_position=trace.object_position,
        object_quaternion=trace.object_quaternion,
        object_linear_velocity=trace.object_linear_velocity,
        object_angular_velocity=trace.object_angular_velocity,
        contact_distance=trace.contact_distance,
        hand_object_contact_count=trace.hand_object_contact_count,
        assigned_object_distance=trace.assigned_object_distance,
        maximum_penetration=trace.maximum_penetration,
        object_supported=trace.object_supported,
        hand_velocity_energy=trace.hand_velocity_energy,
        metadata_json=np.asarray(json.dumps(payload, sort_keys=True)),
    )


def load_shadow_residual_control(
    path: str | Path,
    base_control: ShadowControl,
) -> ShadowControl:
    """Reconstruct the committed control represented by a saved refinement result."""

    with np.load(path, allow_pickle=False) as data:
        if all(
            name in data.files
            for name in (
                "control_times",
                "control_root_position",
                "control_root_quaternion",
                "control_actuator",
            )
        ):
            return SampledShadowControl(
                np.asarray(data["control_times"], dtype=np.float64),
                np.asarray(data["control_root_position"], dtype=np.float64),
                np.asarray(data["control_root_quaternion"], dtype=np.float64),
                np.asarray(data["control_actuator"], dtype=np.float64),
            )
        indices = np.asarray(data["keyframe_indices"], dtype=np.int64)
        actuator = np.asarray(data["key_actuator_residual"], dtype=np.float64)
        rotation = np.asarray(data["key_rotation_residual"], dtype=np.float64)
        translation = np.asarray(data["key_translation_residual"], dtype=np.float64)
    if indices.ndim != 1 or indices.size < 4 or np.any(np.diff(indices) <= 0):
        raise ValueError("saved Shadow control has invalid keyframe indices")
    expected_prefix = (indices.size,)
    if (
        actuator.shape[:1] != expected_prefix
        or rotation.shape[:1] != expected_prefix
        or translation.shape[:1] != expected_prefix
    ):
        raise ValueError("saved Shadow residual arrays do not match keyframes")
    segments = []
    window_count = indices.size - 3
    for window_index in range(window_count):
        local = indices[window_index : window_index + 4]
        control = ResidualShadowControl(
            base_control,
            local,
            actuator[window_index : window_index + 4],
            rotation[window_index : window_index + 4],
            translation[window_index : window_index + 4],
        )
        segment_end = (
            int(local[-1])
            if window_index == window_count - 1
            else int(local[1])
        )
        segments.append((float(local[0]), float(segment_end), control))
    return CompositeShadowControl(segments)


def load_shadow_simulation_trace(path: str | Path) -> ShadowSimulationTrace:
    with np.load(path, allow_pickle=False) as data:
        if int(np.asarray(data["schema_version"]).item()) != 1:
            raise ValueError("unsupported Shadow refinement result schema")
        return ShadowSimulationTrace(
            frame_indices=np.asarray(data["frame_indices"], dtype=np.int64),
            root_position=np.asarray(data["root_position"], dtype=np.float64),
            root_quaternion=np.asarray(data["root_quaternion"], dtype=np.float64),
            joint_position=np.asarray(data["joint_position"], dtype=np.float64),
            actuator_control=np.asarray(data["actuator_control"], dtype=np.float64),
            actuator_force=np.asarray(data["actuator_force"], dtype=np.float64),
            object_position=np.asarray(data["object_position"], dtype=np.float64),
            object_quaternion=np.asarray(data["object_quaternion"], dtype=np.float64),
            object_linear_velocity=np.asarray(
                data["object_linear_velocity"], dtype=np.float64
            ),
            object_angular_velocity=np.asarray(
                data["object_angular_velocity"], dtype=np.float64
            ),
            contact_distance=np.asarray(data["contact_distance"], dtype=np.float64),
            hand_object_contact_count=np.asarray(
                data["hand_object_contact_count"], dtype=np.int64
            ),
            assigned_object_distance=(
                np.asarray(data["assigned_object_distance"], dtype=np.float64)
                if "assigned_object_distance" in data.files
                else np.full(
                    np.asarray(data["hand_object_contact_count"]).shape[:2],
                    0.1,
                    dtype=np.float64,
                )
            ),
            maximum_penetration=np.asarray(
                data["maximum_penetration"], dtype=np.float64
            ),
            object_supported=(
                np.asarray(data["object_supported"], dtype=np.bool_)
                if "object_supported" in data.files
                else np.zeros(
                    np.asarray(data["object_position"]).shape[:2],
                    dtype=np.bool_,
                )
            ),
            hand_velocity_energy=np.asarray(
                data["hand_velocity_energy"], dtype=np.float64
            ),
        )
