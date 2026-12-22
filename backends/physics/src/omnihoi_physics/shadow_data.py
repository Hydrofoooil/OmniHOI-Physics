from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geometry import normalize_quaternion


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

SHADOW_QPOS_SIZE = 31
SHADOW_JOINT_COUNT = 24
HAND_LINK_COUNT = 20
# Joint counts and contact-link slots per hand.
ROBOT_HAND_SHAPE = {
    "shadow": (SHADOW_JOINT_COUNT, HAND_LINK_COUNT),
    "xhand": (12, 15),
    "inspire": (12, 15),
    "sharpa_wave": (22, HAND_LINK_COUNT),
    # Wuji Hand: 20 joints, three moving phalanges per finger like the Shadow,
    # so the same 5 x (palm + 3) contact-link layout.
    "wuji": (20, HAND_LINK_COUNT),
}


@dataclass(frozen=True)
class ShadowTrajectory:
    """Dense, frame-aligned Shadow-hand and rigid-object observations."""

    fps: float
    hand_sides: tuple[str, ...]
    hand_qpos: FloatArray
    hand_keypoints: FloatArray
    joint_names: tuple[tuple[str, ...], ...]
    robot_scale: FloatArray
    object_names: tuple[str, ...]
    object_mesh_paths: tuple[str, ...]
    object_mesh_scale: FloatArray
    object_mass: FloatArray
    object_dynamic: BoolArray
    object_position: FloatArray
    object_quaternion: FloatArray
    hand_object_assignment: IntArray
    contact_object_index: IntArray
    source_frame_indices: IntArray
    initial_hand_qpos: FloatArray | None = None
    support_plane_normal: FloatArray | None = None
    support_plane_offset: float | None = None
    support_plane_source: str = "fallback_safety_floor"
    source_fps: float | None = None
    time_scale: float = 1.0
    # Optional articulation (backward-compatible extension): object ``i`` with
    # ``object_parent_index[i] >= 0`` is a child part attached to that parent
    # through a limited hinge (axis/origin in the parent body frame, which the
    # child body shares; ``object_joint_angle`` is the reference angle per frame).
    # ``None`` everywhere = independent rigid bodies (original behaviour).
    object_parent_index: IntArray | None = None
    object_joint_axis: FloatArray | None = None
    object_joint_origin: FloatArray | None = None
    object_joint_range: FloatArray | None = None
    object_joint_angle: FloatArray | None = None
    object_joint_frictionloss: FloatArray | None = None
    object_joint_damping: FloatArray | None = None
    # Robot hand the qpos describes.  "shadow": 24 joints (wrist first), 31-wide
    # qpos, 20 contact links (palm + 3 phalanges per finger).  "xhand": 12
    # joints, 19-wide qpos, 15 contact links (palm + 2 phalanges per finger).
    # Files written before this field exist are Shadow.
    robot_hand: str = "shadow"

    @property
    def joint_count(self) -> int:
        return len(self.joint_names[0])

    @property
    def qpos_size(self) -> int:
        return 7 + self.joint_count

    @property
    def hand_link_count(self) -> int:
        return int(self.contact_object_index.shape[2])

    def __post_init__(self) -> None:
        hand_qpos = np.asarray(self.hand_qpos, dtype=np.float64)
        hand_keypoints = np.asarray(self.hand_keypoints, dtype=np.float64)
        robot_scale = np.asarray(self.robot_scale, dtype=np.float64)
        object_mesh_scale = np.asarray(self.object_mesh_scale, dtype=np.float64)
        object_mass = np.asarray(self.object_mass, dtype=np.float64)
        object_mesh_paths = tuple(_stable_shared_path(value) for value in self.object_mesh_paths)
        object_dynamic = np.asarray(self.object_dynamic, dtype=np.bool_)
        object_position = np.asarray(self.object_position, dtype=np.float64)
        object_quaternion = normalize_quaternion(self.object_quaternion)
        hand_object_assignment = np.asarray(
            self.hand_object_assignment, dtype=np.int64
        )
        contact_object_index = np.asarray(self.contact_object_index, dtype=np.int64)
        source_frame_indices = np.asarray(self.source_frame_indices, dtype=np.int64)
        initial_hand_qpos = (
            hand_qpos[0].copy()
            if self.initial_hand_qpos is None
            else np.asarray(self.initial_hand_qpos, dtype=np.float64)
        )
        support_plane_normal = np.asarray(
            [0.0, 0.0, 1.0]
            if self.support_plane_normal is None
            else self.support_plane_normal,
            dtype=np.float64,
        )
        support_plane_offset = (
            -0.3 if self.support_plane_offset is None else float(self.support_plane_offset)
        )
        source_fps = self.fps if self.source_fps is None else float(self.source_fps)
        time_scale = float(self.time_scale)

        if not np.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError("fps must be positive and finite")
        if not np.isfinite(source_fps) or source_fps <= 0.0:
            raise ValueError("source_fps must be positive and finite")
        if not np.isfinite(time_scale) or time_scale < 1.0:
            raise ValueError("time_scale must be finite and at least one")
        if not np.isclose(source_fps / self.fps, time_scale, atol=1.0e-8):
            raise ValueError("source_fps / fps must equal time_scale")
        if hand_qpos.ndim != 3:
            raise ValueError("hand_qpos must have shape [T, H, 7 + joints]")
        frame_count, hand_count, qpos_size = hand_qpos.shape
        object_count = len(self.object_names)
        if frame_count < 4:
            raise ValueError("a Shadow trajectory needs at least four frames")
        if self.robot_hand not in ROBOT_HAND_SHAPE:
            raise ValueError(
                f"unknown robot_hand {self.robot_hand!r}; known: {sorted(ROBOT_HAND_SHAPE)}")
        joint_counts = {len(names) for names in self.joint_names}
        if len(self.joint_names) != hand_count or len(joint_counts) != 1:
            raise ValueError("joint_names must provide the same joint list length for every hand")
        joint_count = joint_counts.pop()
        expected_joint_count = ROBOT_HAND_SHAPE[self.robot_hand][0]
        if joint_count != expected_joint_count:
            raise ValueError(
                f"{self.robot_hand} joint_names must provide {expected_joint_count} names per hand"
            )
        expected_qpos_size = 7 + joint_count
        if qpos_size != expected_qpos_size:
            raise ValueError(
                f"hand_qpos must have {expected_qpos_size} values per hand, got {qpos_size}"
            )
        if len(self.hand_sides) != hand_count:
            raise ValueError("hand_sides must match the hand axis")
        if any(side not in {"right", "left"} for side in self.hand_sides):
            raise ValueError("hand sides must be 'right' or 'left'")
        if len(set(self.hand_sides)) != hand_count:
            raise ValueError("at most one hand per side is supported")
        if hand_keypoints.shape != (frame_count, hand_count, 21, 3):
            raise ValueError(
                "hand_keypoints must have shape "
                f"[{frame_count}, {hand_count}, 21, 3]"
            )
        if initial_hand_qpos.shape != (hand_count, expected_qpos_size):
            raise ValueError(f"initial_hand_qpos must have shape [H, {expected_qpos_size}]")
        if robot_scale.shape != (hand_count,) or np.any(robot_scale <= 0.0):
            raise ValueError("robot_scale must contain one positive value per hand")
        if not np.all(np.isfinite(robot_scale)):
            raise ValueError("robot_scale contains non-finite values")

        if object_count == 0:
            raise ValueError("at least one object is required")
        if len(object_mesh_paths) != object_count:
            raise ValueError("object mesh paths must match object names")
        if object_mesh_scale.shape != (object_count, 3) or np.any(
            object_mesh_scale <= 0.0
        ):
            raise ValueError("object_mesh_scale must contain one positive XYZ scale per object")
        if not np.all(np.isfinite(object_mesh_scale)):
            raise ValueError("object_mesh_scale contains non-finite values")
        if len(set(self.object_names)) != object_count:
            raise ValueError("object names must be unique")
        if object_mass.shape != (object_count,) or np.any(object_mass <= 0.0):
            raise ValueError("object_mass must contain one positive value per object")
        if object_dynamic.shape != (object_count,):
            raise ValueError("object_dynamic must match object names")
        if object_position.shape != (frame_count, object_count, 3):
            raise ValueError(
                "object_position must have shape "
                f"[{frame_count}, {object_count}, 3]"
            )
        if object_quaternion.shape != (frame_count, object_count, 4):
            raise ValueError(
                "object_quaternion must have shape "
                f"[{frame_count}, {object_count}, 4]"
            )
        if hand_object_assignment.shape != (hand_count,):
            raise ValueError("hand_object_assignment must contain one object per hand")
        if np.any(hand_object_assignment < 0) or np.any(
            hand_object_assignment >= object_count
        ):
            raise ValueError("hand-object assignments must be valid object indices")
        expected_link_count = ROBOT_HAND_SHAPE[self.robot_hand][1]
        if contact_object_index.shape != (
            frame_count,
            hand_count,
            expected_link_count,
        ):
            raise ValueError(
                "contact_object_index must have shape "
                f"[{frame_count}, {hand_count}, {expected_link_count}]"
            )
        if np.any(contact_object_index < -1) or np.any(
            contact_object_index >= object_count
        ):
            raise ValueError("contact object indices must be -1 or a valid object index")
        if source_frame_indices.shape != (frame_count,) or np.any(
            np.diff(source_frame_indices) <= 0
        ):
            raise ValueError("source_frame_indices must be strictly increasing")
        if support_plane_normal.shape != (3,) or not np.all(
            np.isfinite(support_plane_normal)
        ):
            raise ValueError("support_plane_normal must be a finite XYZ vector")
        support_norm = float(np.linalg.norm(support_plane_normal))
        if support_norm < 1.0e-12:
            raise ValueError("support plane normal must be non-zero")
        support_plane_normal = support_plane_normal / support_norm
        if not np.isfinite(support_plane_offset):
            raise ValueError("support plane offset must be finite")
        if not self.support_plane_source:
            raise ValueError("support plane source must be non-empty")

        finite_arrays = {
            "hand_qpos": hand_qpos,
            "hand_keypoints": hand_keypoints,
            "initial_hand_qpos": initial_hand_qpos,
            "object_mesh_scale": object_mesh_scale,
            "object_mass": object_mass,
            "object_position": object_position,
            "object_quaternion": object_quaternion,
        }
        for name, value in finite_arrays.items():
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains non-finite values")
        root_quaternion = hand_qpos[:, :, 3:7]
        root_norm = np.linalg.norm(root_quaternion, axis=-1)
        if not np.allclose(root_norm, 1.0, atol=1.0e-6):
            raise ValueError("Shadow root quaternions must be normalized")
        initial_root_norm = np.linalg.norm(initial_hand_qpos[:, 3:7], axis=-1)
        if not np.allclose(initial_root_norm, 1.0, atol=1.0e-6):
            raise ValueError("initial Shadow root quaternions must be normalized")

        object.__setattr__(self, "hand_qpos", hand_qpos)
        object.__setattr__(self, "hand_keypoints", hand_keypoints)
        object.__setattr__(self, "robot_scale", robot_scale)
        object.__setattr__(self, "object_mesh_paths", object_mesh_paths)
        object.__setattr__(self, "object_mesh_scale", object_mesh_scale)
        object.__setattr__(self, "object_mass", object_mass)
        object.__setattr__(self, "object_dynamic", object_dynamic)
        object.__setattr__(self, "object_position", object_position)
        object.__setattr__(self, "object_quaternion", object_quaternion)
        object.__setattr__(
            self, "hand_object_assignment", hand_object_assignment
        )
        object.__setattr__(self, "contact_object_index", contact_object_index)
        object.__setattr__(self, "source_frame_indices", source_frame_indices)
        object.__setattr__(self, "initial_hand_qpos", initial_hand_qpos)
        object.__setattr__(self, "support_plane_normal", support_plane_normal)
        object.__setattr__(self, "support_plane_offset", support_plane_offset)
        object.__setattr__(self, "source_fps", source_fps)
        object.__setattr__(self, "time_scale", time_scale)
        self._validate_articulation(frame_count, object_count, object_dynamic)

    def _validate_articulation(self, frame_count: int, object_count: int,
                               object_dynamic: BoolArray) -> None:
        fields = ("object_parent_index", "object_joint_axis", "object_joint_origin",
                  "object_joint_range", "object_joint_angle")
        present = [name for name in fields if getattr(self, name) is not None]
        if not present:
            if self.object_joint_frictionloss is not None or self.object_joint_damping is not None:
                raise ValueError("joint friction/damping need the articulation fields")
            return
        if len(present) != len(fields):
            raise ValueError(f"articulation needs all of {fields}, got {present}")
        parent = np.asarray(self.object_parent_index, dtype=np.int64)
        axis = np.asarray(self.object_joint_axis, dtype=np.float64)
        origin = np.asarray(self.object_joint_origin, dtype=np.float64)
        joint_range = np.asarray(self.object_joint_range, dtype=np.float64)
        angle = np.asarray(self.object_joint_angle, dtype=np.float64)
        frictionloss = np.asarray(
            np.zeros(object_count) if self.object_joint_frictionloss is None
            else self.object_joint_frictionloss, dtype=np.float64)
        damping = np.asarray(
            np.zeros(object_count) if self.object_joint_damping is None
            else self.object_joint_damping, dtype=np.float64)
        if parent.shape != (object_count,):
            raise ValueError("object_parent_index must have one entry per object")
        if axis.shape != (object_count, 3) or origin.shape != (object_count, 3):
            raise ValueError("object_joint_axis/origin must have shape [O, 3]")
        if joint_range.shape != (object_count, 2):
            raise ValueError("object_joint_range must have shape [O, 2]")
        if angle.shape != (frame_count, object_count):
            raise ValueError(f"object_joint_angle must have shape [{frame_count}, {object_count}]")
        if frictionloss.shape != (object_count,) or damping.shape != (object_count,):
            raise ValueError("object_joint_frictionloss/damping must have one entry per object")
        for value in (axis, origin, joint_range, angle, frictionloss, damping):
            if not np.all(np.isfinite(value)):
                raise ValueError("articulation arrays contain non-finite values")
        if np.any(frictionloss < 0.0) or np.any(damping < 0.0):
            raise ValueError("joint friction/damping must be non-negative")
        for index in range(object_count):
            p = int(parent[index])
            if p < -1 or p >= object_count:
                raise ValueError(f"object {index}: parent index {p} out of range")
            if p < 0:
                continue
            if p >= index:
                raise ValueError(f"object {index}: parent {p} must precede its child")
            if np.linalg.norm(axis[index]) < 1.0e-9:
                raise ValueError(f"object {index}: hinge axis must be non-zero")
            if joint_range[index, 0] > joint_range[index, 1]:
                raise ValueError(f"object {index}: joint range lower bound above upper bound")
            if not object_dynamic[index]:
                raise ValueError(f"object {index}: a hinged child part must be dynamic")
            axis[index] /= np.linalg.norm(axis[index])
        object.__setattr__(self, "object_parent_index", parent)
        object.__setattr__(self, "object_joint_axis", axis)
        object.__setattr__(self, "object_joint_origin", origin)
        object.__setattr__(self, "object_joint_range", joint_range)
        object.__setattr__(self, "object_joint_angle", angle)
        object.__setattr__(self, "object_joint_frictionloss", frictionloss)
        object.__setattr__(self, "object_joint_damping", damping)

    @property
    def articulated(self) -> bool:
        return self.object_parent_index is not None

    @property
    def frame_count(self) -> int:
        return int(self.hand_qpos.shape[0])

    @property
    def hand_count(self) -> int:
        return int(self.hand_qpos.shape[1])

    @property
    def object_count(self) -> int:
        return int(self.object_position.shape[1])

    @property
    def timestep(self) -> float:
        return 1.0 / self.fps

    @property
    def contact_mask(self) -> BoolArray:
        return self.contact_object_index >= 0

    def with_hand_qpos(self, hand_qpos: ArrayLike) -> ShadowTrajectory:
        return replace(self, hand_qpos=np.asarray(hand_qpos, dtype=np.float64))

    def with_initial_hand_qpos(self, hand_qpos: ArrayLike) -> ShadowTrajectory:
        return replace(
            self,
            initial_hand_qpos=np.asarray(hand_qpos, dtype=np.float64),
        )

    def slice_frames(self, start: int, stop: int) -> ShadowTrajectory:
        """Return a contiguous, frame-aligned subtrajectory."""

        if not 0 <= start < stop <= self.frame_count:
            raise ValueError(
                f"invalid Shadow trajectory slice [{start}, {stop}) "
                f"for {self.frame_count} frames"
            )
        return replace(
            self,
            hand_qpos=self.hand_qpos[start:stop],
            hand_keypoints=self.hand_keypoints[start:stop],
            object_position=self.object_position[start:stop],
            object_quaternion=self.object_quaternion[start:stop],
            contact_object_index=self.contact_object_index[start:stop],
            source_frame_indices=self.source_frame_indices[start:stop],
            initial_hand_qpos=self.hand_qpos[start].copy(),
            object_joint_angle=(
                None if self.object_joint_angle is None
                else self.object_joint_angle[start:stop]
            ),
        )

    def to_npz(self, path: str | Path) -> None:
        side_width = max(len(value) for value in self.hand_sides)
        object_width = max(len(value) for value in self.object_names)
        path_width = max(len(value) for value in self.object_mesh_paths)
        joint_width = max(len(value) for names in self.joint_names for value in names)
        articulation = {}
        if self.articulated:
            articulation = {
                "object_parent_index": self.object_parent_index,
                "object_joint_axis": self.object_joint_axis,
                "object_joint_origin": self.object_joint_origin,
                "object_joint_range": self.object_joint_range,
                "object_joint_angle": self.object_joint_angle,
                "object_joint_frictionloss": self.object_joint_frictionloss,
                "object_joint_damping": self.object_joint_damping,
            }
        np.savez_compressed(
            path,
            **articulation,
            schema_version=np.int32(1),
            fps=np.float64(self.fps),
            hand_sides=np.asarray(self.hand_sides, dtype=f"<U{side_width}"),
            hand_qpos=self.hand_qpos,
            hand_keypoints=self.hand_keypoints,
            joint_names=np.asarray(self.joint_names, dtype=f"<U{joint_width}"),
            robot_scale=self.robot_scale,
            object_names=np.asarray(self.object_names, dtype=f"<U{object_width}"),
            object_mesh_paths=np.asarray(
                self.object_mesh_paths, dtype=f"<U{path_width}"
            ),
            object_mesh_scale=self.object_mesh_scale,
            object_mass=self.object_mass,
            object_dynamic=self.object_dynamic,
            object_position=self.object_position,
            object_quaternion=self.object_quaternion,
            hand_object_assignment=self.hand_object_assignment,
            contact_object_index=self.contact_object_index,
            source_frame_indices=self.source_frame_indices,
            initial_hand_qpos=self.initial_hand_qpos,
            support_plane_normal=self.support_plane_normal,
            support_plane_offset=np.float64(self.support_plane_offset),
            support_plane_source=np.asarray(self.support_plane_source),
            source_fps=np.float64(self.source_fps),
            time_scale=np.float64(self.time_scale),
            robot_hand=np.asarray(self.robot_hand),
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> ShadowTrajectory:
        with np.load(path, allow_pickle=False) as data:
            if int(np.asarray(data["schema_version"]).item()) != 1:
                raise ValueError("unsupported Shadow trajectory schema")
            return cls(
                fps=float(np.asarray(data["fps"]).item()),
                hand_sides=tuple(np.asarray(data["hand_sides"]).astype(str)),
                hand_qpos=np.asarray(data["hand_qpos"], dtype=np.float64),
                hand_keypoints=np.asarray(data["hand_keypoints"], dtype=np.float64),
                joint_names=tuple(
                    tuple(row)
                    for row in np.asarray(data["joint_names"]).astype(str)
                ),
                robot_scale=np.asarray(data["robot_scale"], dtype=np.float64),
                object_names=tuple(np.asarray(data["object_names"]).astype(str)),
                object_mesh_paths=tuple(
                    str(Path(path).resolve().parent / name) if str(name).startswith("./") else str(name)
                    for name in np.asarray(data["object_mesh_paths"]).astype(str)
                ),
                object_mesh_scale=np.asarray(
                    data["object_mesh_scale"], dtype=np.float64
                ),
                object_mass=np.asarray(data["object_mass"], dtype=np.float64),
                object_dynamic=np.asarray(data["object_dynamic"], dtype=np.bool_),
                object_position=np.asarray(data["object_position"], dtype=np.float64),
                object_quaternion=np.asarray(
                    data["object_quaternion"], dtype=np.float64
                ),
                hand_object_assignment=np.asarray(
                    data["hand_object_assignment"], dtype=np.int64
                ),
                contact_object_index=np.asarray(
                    data["contact_object_index"], dtype=np.int64
                ),
                source_frame_indices=np.asarray(
                    data["source_frame_indices"], dtype=np.int64
                ),
                initial_hand_qpos=(
                    np.asarray(data["initial_hand_qpos"], dtype=np.float64)
                    if "initial_hand_qpos" in data.files
                    else None
                ),
                support_plane_normal=(
                    np.asarray(data["support_plane_normal"], dtype=np.float64)
                    if "support_plane_normal" in data.files
                    else None
                ),
                support_plane_offset=(
                    float(np.asarray(data["support_plane_offset"]).item())
                    if "support_plane_offset" in data.files
                    else None
                ),
                support_plane_source=(
                    str(np.asarray(data["support_plane_source"]).item())
                    if "support_plane_source" in data.files
                    else "fallback_safety_floor"
                ),
                source_fps=(
                    float(np.asarray(data["source_fps"]).item())
                    if "source_fps" in data.files
                    else None
                ),
                time_scale=(
                    float(np.asarray(data["time_scale"]).item())
                    if "time_scale" in data.files
                    else 1.0
                ),
                robot_hand=(
                    str(np.asarray(data["robot_hand"]).item())
                    if "robot_hand" in data.files
                    else "shadow"
                ),
                **{
                    name: (
                        np.asarray(data[name], dtype=np.int64)
                        if name == "object_parent_index"
                        else np.asarray(data[name], dtype=np.float64)
                    )
                    for name in (
                        "object_parent_index", "object_joint_axis", "object_joint_origin",
                        "object_joint_range", "object_joint_angle",
                        "object_joint_frictionloss", "object_joint_damping",
                    )
                    if name in data.files
                },
            )


def _stable_shared_path(value: str) -> str:
    path = str(value)
    import os
    for root in os.environ.get("OMNIHOI_ARCHIVE_ROOTS", "").split(os.pathsep):
        if root and path.startswith(root.rstrip("/") + "/"):
            return str(Path(os.environ.get("OMNIHOI_DATA", "data")) / path[len(root.rstrip("/")) + 1 :])
    return path
