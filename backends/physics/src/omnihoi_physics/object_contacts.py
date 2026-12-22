"""Assign hands to objects and infer link contacts and scene support."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .shadow_data import HAND_LINK_COUNT


def _posed_vertices(mesh: trimesh.Trimesh, pose: np.ndarray) -> np.ndarray:
    return np.asarray(mesh.vertices, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]


def _rigid_motion_score(poses: np.ndarray) -> float:
    position = np.asarray(poses[:, :3, 3], dtype=np.float64)
    translation_path = float(np.linalg.norm(np.diff(position, axis=0), axis=1).sum())
    rotation = Rotation.from_matrix(np.asarray(poses[:, :3, :3], dtype=np.float64))
    angular_path = float(np.abs((rotation[1:] * rotation[:-1].inv()).magnitude()).sum())
    return translation_path + 0.05 * angular_path


def _assign_hands_to_objects(
    joints: np.ndarray,
    vertices: np.ndarray,
    object_records: list[dict[str, object]],
    object_position: np.ndarray,
    object_quaternion: np.ndarray,
) -> np.ndarray:
    from omnihoi.geometry.sdf import ObjectSDF

    frame_ids = np.unique(np.linspace(0, joints.shape[0] - 1, min(16, joints.shape[0])).astype(np.int64))
    costs = np.empty((joints.shape[1], len(object_records)), dtype=np.float64)
    for object_index, record in enumerate(object_records):
        sdf = ObjectSDF(record["mesh"])
        values = [[] for _ in range(joints.shape[1])]
        for frame in frame_ids:
            sdf.set_pose(
                _pose_matrix(
                    object_position[frame, object_index],
                    object_quaternion[frame, object_index],
                )
            )
            for hand in range(joints.shape[1]):
                distance = np.abs(sdf.phi(vertices[frame, hand]))
                values[hand].append(float(np.partition(distance, 9)[:10].mean()))
        for hand in range(joints.shape[1]):
            costs[hand, object_index] = float(np.median(values[hand]))
    rows, columns = linear_sum_assignment(costs)
    assignment = np.full(joints.shape[1], -1, dtype=np.int64)
    assignment[rows] = columns
    if np.any(assignment < 0):
        raise RuntimeError("could not assign every hand to an object")
    return assignment


def _infer_link_contacts(
    joints: np.ndarray,
    vertices: np.ndarray,
    object_records: list[dict[str, object]],
    object_position: np.ndarray,
    object_quaternion: np.ndarray,
    threshold: float,
    *,
    coupling_max_distance_m: float = 0.05,
    coupling_relative_step_m: float = 0.01,
    stable_link_band_m: float = 0.01,
    maximum_stable_links: int = 3,
) -> np.ndarray:
    from omnihoi.geometry.hands import HAND_LINES
    from omnihoi.geometry.sdf import ObjectSDF

    if (
        min(
            threshold,
            coupling_max_distance_m,
            coupling_relative_step_m,
            stable_link_band_m,
        )
        <= 0.0
    ):
        raise ValueError("geometry contact thresholds must be positive")
    if maximum_stable_links < 1:
        raise ValueError("maximum_stable_links must be positive")
    fields = [ObjectSDF(record["mesh"]) for record in object_records]
    shape = (joints.shape[0], joints.shape[1], HAND_LINK_COUNT)
    distance_by_object = np.full((*shape, len(fields)), np.inf, dtype=np.float64)
    for frame in range(joints.shape[0]):
        for object_index, field in enumerate(fields):
            field.set_pose(
                _pose_matrix(
                    object_position[frame, object_index],
                    object_quaternion[frame, object_index],
                )
            )
        for hand in range(joints.shape[1]):
            link = _nearest_segments(
                vertices[frame, hand],
                joints[frame, hand][HAND_LINES[:, 0]],
                joints[frame, hand][HAND_LINES[:, 1]],
            )
            for object_index, field in enumerate(fields):
                distance = np.abs(field.phi(vertices[frame, hand]))
                for link_index in range(HAND_LINK_COUNT):
                    selected = distance[link == link_index]
                    if selected.size:
                        distance_by_object[frame, hand, link_index, object_index] = float(selected.min())

    hand_rotation = _hand_coordinate_frames(joints)
    wrist = joints[:, :, 0]
    object_offset = object_position[:, None] - wrist[:, :, None]
    object_in_hand = np.einsum(
        "thji,thoj->thoi",
        hand_rotation,
        object_offset,
    )
    stable_pair = _stable_relative_position(
        object_in_hand,
        window_frames=5,
        threshold_m=coupling_relative_step_m,
    )
    stable_pair = _fill_short_false_gaps(stable_pair, max_gap_frames=2)
    pair_distance = np.min(distance_by_object, axis=2)
    stable_pair &= pair_distance <= coupling_max_distance_m

    # A contact may only *enter* through genuine surface proximity.  The
    # hand-frame stability test only *sustains* an already entered contact
    # across short reconstruction gaps; it must never initiate one from
    # far away, otherwise a jittering object whose centre stays put in the
    # hand frame would be labeled as grasped while its surfaces are
    # centimetres from the hand.
    entry_object = np.full(shape, -1, dtype=np.int64)
    best_object = np.argmin(distance_by_object, axis=-1)
    best_distance = np.min(distance_by_object, axis=-1)
    direct = best_distance <= threshold
    entry_object[direct] = best_object[direct]

    contacts = np.full(shape, -1, dtype=np.int64)
    exit_threshold = 2.0 * threshold
    sustain_max_distance = min(coupling_max_distance_m, 4.0 * threshold)
    for hand in range(joints.shape[1]):
        for link in range(HAND_LINK_COUNT):
            active_object = -1
            for frame in range(joints.shape[0]):
                candidate = int(entry_object[frame, hand, link])
                if active_object < 0:
                    active_object = candidate
                else:
                    distance = float(distance_by_object[frame, hand, link, active_object])
                    stays_direct = distance <= exit_threshold
                    stays_stable = bool(
                        stable_pair[frame, hand, active_object] and distance <= sustain_max_distance
                    )
                    if not (stays_direct or stays_stable):
                        active_object = candidate
                contacts[frame, hand, link] = active_object
    return contacts


def _infer_virtual_support_plane(
    vertices: np.ndarray,
    object_records: list[dict[str, object]],
    object_position: np.ndarray,
    object_quaternion: np.ndarray,
    contacts: np.ndarray,
) -> tuple[np.ndarray, float, str]:
    frame_count, object_count = object_position.shape[:2]
    linear_step = np.zeros((frame_count, object_count), dtype=np.float64)
    if frame_count > 1:
        linear_step[1:] = np.linalg.norm(np.diff(object_position, axis=0), axis=-1)
        linear_step[0] = linear_step[1]
    angular_step = np.zeros_like(linear_step)
    for object_index in range(object_count):
        if frame_count > 1:
            rotation = Rotation.from_quat(
                np.asarray([quaternion[[1, 2, 3, 0]] for quaternion in object_quaternion[:, object_index]])
            )
            angular_step[1:, object_index] = np.abs((rotation[1:] * rotation[:-1].inv()).magnitude())
            angular_step[0, object_index] = angular_step[1, object_index]

    candidates = []
    object_lower = np.inf
    for frame in range(frame_count):
        for object_index, record in enumerate(object_records):
            pose = _pose_matrix(
                object_position[frame, object_index],
                object_quaternion[frame, object_index],
            )
            world_vertices = (
                np.asarray(record["mesh"].vertices, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]
            )
            object_lower = min(
                object_lower,
                float(world_vertices[:, 2].min()),
            )
            has_hand_contact = bool(np.any(contacts[frame] == object_index))
            approximately_static = bool(
                linear_step[frame, object_index] <= 0.002
                and angular_step[frame, object_index] <= np.deg2rad(2.0)
            )
            if has_hand_contact or not approximately_static:
                continue
            candidates.append(float(np.quantile(world_vertices[:, 2], 0.005)))
    if len(candidates) >= 3:
        height = _densest_height_cluster(candidates, tolerance_m=0.005)
        if height <= object_lower + 0.005:
            return (
                np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
                height,
                "inferred_no_contact_static_object_support",
            )

    return (
        np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        object_lower - 0.005,
        "fallback_below_all_object_geometry",
    )


def _densest_height_cluster(
    values: list[float],
    *,
    tolerance_m: float,
) -> float:
    height = np.sort(np.asarray(values, dtype=np.float64))
    best = None
    for center in height:
        selected = height[np.abs(height - center) <= tolerance_m]
        candidate = (len(selected), -float(np.median(selected)))
        if best is None or candidate > best[0]:
            best = (candidate, float(np.median(selected)))
    assert best is not None
    return best[1]


def _hand_coordinate_frames(joints: np.ndarray) -> np.ndarray:
    wrist = joints[:, :, 0]
    lateral = joints[:, :, 5] - joints[:, :, 17]
    forward = np.mean(joints[:, :, [5, 9, 13, 17]], axis=2) - wrist
    x_axis = _normalize_vectors(lateral)
    forward = forward - np.sum(forward * x_axis, axis=-1, keepdims=True) * x_axis
    z_axis = _normalize_vectors(forward)
    y_axis = _normalize_vectors(np.cross(z_axis, x_axis))
    z_axis = _normalize_vectors(np.cross(x_axis, y_axis))
    return np.stack([x_axis, y_axis, z_axis], axis=-1)


def _stable_relative_position(
    object_in_hand: np.ndarray,
    *,
    window_frames: int,
    threshold_m: float,
) -> np.ndarray:
    if window_frames < 2:
        raise ValueError("stable-contact window must contain at least two frames")
    stable = np.zeros(object_in_hand.shape[:3], dtype=np.bool_)
    if object_in_hand.shape[0] < window_frames:
        return stable
    for start in range(object_in_hand.shape[0] - window_frames + 1):
        stop = start + window_frames
        values = object_in_hand[start:stop]
        center = np.mean(values, axis=0, keepdims=True)
        deviation = np.max(np.linalg.norm(values - center, axis=-1), axis=0)
        selected = deviation <= threshold_m
        stable[start:stop] |= selected[None]
    return stable


def _fill_short_false_gaps(
    mask: np.ndarray,
    *,
    max_gap_frames: int,
) -> np.ndarray:
    output = np.asarray(mask, dtype=np.bool_).copy()
    for index in np.ndindex(output.shape[1:]):
        values = output[(slice(None), *index)]
        true_frames = np.flatnonzero(values)
        for left, right in zip(true_frames[:-1], true_frames[1:], strict=True):
            if 0 < right - left - 1 <= max_gap_frames:
                values[left : right + 1] = True
    return output


def _normalize_vectors(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norm < 1.0e-8):
        raise ValueError("cannot construct a stable hand coordinate frame")
    return values / norm


def _nearest_segments(
    points: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> np.ndarray:
    segment = end - start
    denominator = np.sum(segment * segment, axis=-1)
    relative = points[:, None, :] - start[None, :, :]
    fraction = np.sum(relative * segment[None, :, :], axis=-1) / np.maximum(denominator[None, :], 1.0e-12)
    fraction = np.clip(fraction, 0.0, 1.0)
    closest = start[None, :, :] + fraction[:, :, None] * segment[None, :, :]
    distance_squared = np.sum((points[:, None, :] - closest) ** 2, axis=-1)
    return np.argmin(distance_squared, axis=1).astype(np.int64)


def _pose_matrix(position: np.ndarray, quaternion_wxyz: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    rotation = Rotation.from_quat(
        np.asarray([quaternion[1], quaternion[2], quaternion[3], quaternion[0]])
    ).as_matrix()
    output = np.eye(4, dtype=np.float64)
    output[:3, :3] = rotation
    output[:3, 3] = position
    return output


def _estimated_mass(mesh: trimesh.Trimesh) -> float:
    hull_volume = float(abs(mesh.convex_hull.volume))
    mesh_volume = float(abs(mesh.volume)) if mesh.is_watertight else 0.0
    volume = mesh_volume if mesh_volume > 0.01 * hull_volume else 0.35 * hull_volume
    return float(np.clip(1000.0 * volume, 0.02, 2.0))
