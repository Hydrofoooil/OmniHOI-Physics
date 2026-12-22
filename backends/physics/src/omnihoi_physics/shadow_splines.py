from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

from .geometry import compose_quaternions, normalize_quaternion, wxyz_to_xyzw, xyzw_to_wxyz


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ShadowControlSample:
    root_position: FloatArray
    root_quaternion: FloatArray
    actuator_control: FloatArray


class ShadowControl(Protocol):
    start_time: float
    end_time: float

    def evaluate(self, time: float) -> ShadowControlSample:
        ...


class DenseShadowControl:
    """Framewise Shadow targets interpolated continuously for MuJoCo substeps."""

    def __init__(
        self,
        root_position: ArrayLike,
        root_quaternion: ArrayLike,
        actuator_control: ArrayLike,
    ) -> None:
        position = np.asarray(root_position, dtype=np.float64)
        quaternion = normalize_quaternion(root_quaternion)
        control = np.asarray(actuator_control, dtype=np.float64)
        if position.ndim != 3 or position.shape[2] != 3 or position.shape[0] < 4:
            raise ValueError("root_position must have shape [T>=4, H, 3]")
        frame_count, hand_count, _ = position.shape
        if quaternion.shape != (frame_count, hand_count, 4):
            raise ValueError("root_quaternion must match root_position")
        if control.ndim != 3 or control.shape[:2] != (frame_count, hand_count):
            raise ValueError("actuator_control must have shape [T, H, A]")
        times = np.arange(frame_count, dtype=np.float64)
        self.start_time = 0.0
        self.end_time = float(frame_count - 1)
        self._position = CubicSpline(times, position, axis=0)
        self._control = CubicSpline(times, control, axis=0)
        self._rotation = tuple(
            RotationSpline(
                times,
                Rotation.from_quat(wxyz_to_xyzw(quaternion[:, hand])),
            )
            for hand in range(hand_count)
        )

    def commands(self, times: ArrayLike) -> FloatArray:
        grid = np.asarray(times, dtype=np.float64)
        if grid.ndim != 1 or np.any(grid < self.start_time) or np.any(grid > self.end_time):
            raise ValueError("dense control grid lies outside the trajectory")
        orientation = np.stack([xyzw_to_wxyz(s(grid).as_quat()) for s in self._rotation], axis=1)
        return np.concatenate([self._position(grid), orientation, self._control(grid)], axis=2)

    def evaluate(self, time: float) -> ShadowControlSample:
        value = float(time)
        if not self.start_time - 1.0e-9 <= value <= self.end_time + 1.0e-9:
            raise ValueError("dense control query lies outside the trajectory")
        return ShadowControlSample(
            root_position=np.asarray(self._position(value), dtype=np.float64),
            root_quaternion=np.stack(
                [xyzw_to_wxyz(spline(value).as_quat()) for spline in self._rotation]
            ),
            actuator_control=np.asarray(self._control(value), dtype=np.float64),
        )


class SampledShadowControl:
    """Shadow targets sampled densely enough to reproduce every MuJoCo substep."""

    def __init__(
        self,
        times: ArrayLike,
        root_position: ArrayLike,
        root_quaternion: ArrayLike,
        actuator_control: ArrayLike,
    ) -> None:
        sample_times = np.asarray(times, dtype=np.float64)
        position = np.asarray(root_position, dtype=np.float64)
        quaternion = normalize_quaternion(root_quaternion)
        control = np.asarray(actuator_control, dtype=np.float64)
        if sample_times.ndim != 1 or sample_times.size < 2 or np.any(
            np.diff(sample_times) <= 0.0
        ):
            raise ValueError("sampled control times must be increasing")
        if position.ndim != 3 or position.shape[0] != sample_times.size or position.shape[2] != 3:
            raise ValueError("sampled root positions have the wrong shape")
        hand_count = position.shape[1]
        if quaternion.shape != (sample_times.size, hand_count, 4):
            raise ValueError("sampled root quaternions have the wrong shape")
        if control.ndim != 3 or control.shape[:2] != (sample_times.size, hand_count):
            raise ValueError("sampled actuator controls have the wrong shape")
        self.start_time = float(sample_times[0])
        self.end_time = float(sample_times[-1])
        self._position = CubicSpline(sample_times, position, axis=0)
        self._control = CubicSpline(sample_times, control, axis=0)
        self._rotation = tuple(
            Slerp(
                sample_times,
                Rotation.from_quat(wxyz_to_xyzw(quaternion[:, hand])),
            )
            for hand in range(hand_count)
        )

    def evaluate(self, time: float) -> ShadowControlSample:
        value = float(time)
        if not self.start_time - 1.0e-9 <= value <= self.end_time + 1.0e-9:
            raise ValueError("sampled control query lies outside the trajectory")
        return ShadowControlSample(
            root_position=np.asarray(self._position(value), dtype=np.float64),
            root_quaternion=np.stack(
                [xyzw_to_wxyz(spline(value).as_quat()) for spline in self._rotation]
            ),
            actuator_control=np.asarray(self._control(value), dtype=np.float64),
        )


class ResidualShadowControl:
    """Robot-space residual spline over a dense Shadow trajectory."""

    def __init__(
        self,
        base: ShadowControl,
        key_times: ArrayLike,
        actuator_residual: ArrayLike,
        rotation_residual: ArrayLike,
        translation_residual: ArrayLike | None = None,
    ) -> None:
        times = np.asarray(key_times, dtype=np.float64)
        actuator = np.asarray(actuator_residual, dtype=np.float64)
        rotation = np.asarray(rotation_residual, dtype=np.float64)
        if times.ndim != 1 or times.size < 2 or np.any(np.diff(times) <= 0.0):
            raise ValueError("residual control needs at least two increasing key times")
        if actuator.ndim != 3 or actuator.shape[0] != times.size:
            raise ValueError("actuator_residual must have shape [K, H, A]")
        hand_count = actuator.shape[1]
        if rotation.shape != (times.size, hand_count, 3):
            raise ValueError("rotation_residual must have shape [K, H, 3]")
        if translation_residual is None:
            translation = np.zeros((times.size, hand_count, 3), dtype=np.float64)
        else:
            translation = np.asarray(translation_residual, dtype=np.float64)
            if translation.shape != (times.size, hand_count, 3):
                raise ValueError("translation_residual must have shape [K, H, 3]")
        if times[0] < base.start_time or times[-1] > base.end_time:
            raise ValueError("residual window lies outside the dense control")
        self.base = base
        self.start_time = float(times[0])
        self.end_time = float(times[-1])
        self._actuator = CubicSpline(times, actuator, axis=0)
        self._translation = CubicSpline(times, translation, axis=0)
        self._rotation = tuple(
            RotationSpline(times, Rotation.from_rotvec(rotation[:, hand]))
            for hand in range(hand_count)
        )

    def evaluate(self, time: float) -> ShadowControlSample:
        value = float(time)
        if not self.start_time - 1.0e-9 <= value <= self.end_time + 1.0e-9:
            raise ValueError("residual control query lies outside its window")
        base = self.base.evaluate(value)
        residual_quaternion = np.stack(
            [xyzw_to_wxyz(spline(value).as_quat()) for spline in self._rotation]
        )
        return ShadowControlSample(
            root_position=base.root_position
            + np.asarray(self._translation(value), dtype=np.float64),
            root_quaternion=compose_quaternions(
                residual_quaternion,
                base.root_quaternion,
            ),
            actuator_control=base.actuator_control
            + np.asarray(self._actuator(value), dtype=np.float64),
        )


class CompositeShadowControl:
    """Contiguous committed residual segments from consecutive windows."""

    def __init__(
        self,
        segments: list[tuple[float, float, ShadowControl]],
    ) -> None:
        if not segments:
            raise ValueError("at least one Shadow control segment is required")
        ordered = sorted(segments, key=lambda item: item[0])
        for index, (start, end, control) in enumerate(ordered):
            if not start < end:
                raise ValueError("control segments need positive duration")
            if start < control.start_time - 1.0e-9 or end > control.end_time + 1.0e-9:
                raise ValueError("committed interval lies outside source control")
            if index and not np.isclose(start, ordered[index - 1][1], atol=1.0e-9):
                raise ValueError("committed Shadow control segments must be contiguous")
        self._segments = ordered
        self.start_time = float(ordered[0][0])
        self.end_time = float(ordered[-1][1])

    def evaluate(self, time: float) -> ShadowControlSample:
        value = float(time)
        for start, end, control in self._segments:
            if start - 1.0e-9 <= value <= end + 1.0e-9:
                return control.evaluate(value)
        raise ValueError("no committed Shadow control segment covers the query")
