from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import warnings

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Could not import matplotlib\.pyplot.*",
        category=UserWarning,
    )
    import cma
import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from .geometry import wxyz_to_xyzw
from .shadow_data import ShadowTrajectory
from .shadow_losses import (
    ShadowLossBreakdown,
    ShadowLossConfig,
    shadow_trajectory_loss,
)
from .shadow_simulation import (
    ShadowMujocoSimulator,
    ShadowSimulationTrace,
    ShadowSimulatorState,
)
from .shadow_splines import (
    CompositeShadowControl,
    ResidualShadowControl,
    ShadowControl,
)
from .splines import keyframe_indices


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_SHADOW_ACTUATOR_GROUPS = (
    np.arange(2, 7, dtype=np.int64),
    np.arange(7, 10, dtype=np.int64),
    np.arange(10, 13, dtype=np.int64),
    np.arange(13, 16, dtype=np.int64),
    np.arange(16, 20, dtype=np.int64),
)


@dataclass(frozen=True)
class ShadowCmaConfig:
    sigma: float = 0.3
    population_size: int = 16
    max_iterations: int = 30
    actuator_residual_bound_rad: float = np.deg2rad(20.0)
    root_rotation_bound_rad: float = np.deg2rad(15.0)
    root_translation_bound_m: float = 0.015
    optimize_startup: bool = True
    startup_root_stage: bool = True
    startup_finger_stages: bool = True
    window_contact_blocks: bool = True
    window_root_pair_stage: bool = False
    global_root_stage: bool = False
    global_control_stage: bool = False
    global_control_nodes: int = 3
    global_coordinate_stage: bool = False
    global_coordinate_sweeps: int = 1
    initial_settle_steps: int = 24
    seed: int = 0
    failure_penalty: float = 1.0e12

    def __post_init__(self) -> None:
        if self.sigma <= 0.0:
            raise ValueError("Shadow CMA sigma must be positive")
        if self.population_size < 2 or self.max_iterations < 1:
            raise ValueError("Shadow CMA needs population >= 2 and iterations >= 1")
        if min(
            self.actuator_residual_bound_rad,
            self.root_rotation_bound_rad,
            self.root_translation_bound_m,
        ) <= 0.0:
            raise ValueError("Shadow CMA residual bounds must be positive")
        if self.failure_penalty <= 0.0:
            raise ValueError("Shadow CMA failure penalty must be positive")
        if self.initial_settle_steps < 0:
            raise ValueError("Shadow initial_settle_steps must be non-negative")
        if self.global_control_nodes < 2:
            raise ValueError("global control stage needs at least two nodes")
        if self.global_coordinate_sweeps < 1:
            raise ValueError("global coordinate sweeps must be positive")


@dataclass(frozen=True)
class ShadowOptimizationProgress:
    window_index: int
    window_count: int
    iteration: int
    best_loss: float


@dataclass(frozen=True)
class ShadowWindowResult:
    keyframe_index: int
    best_loss: float
    iterations: int
    evaluations: int


@dataclass(frozen=True)
class ShadowRefinementResult:
    keyframe_indices: IntArray
    key_actuator_residual: FloatArray
    key_rotation_residual: FloatArray
    key_translation_residual: FloatArray
    optimized_hand_indices: IntArray
    control_times: FloatArray
    control_root_position: FloatArray
    control_root_quaternion: FloatArray
    control_actuator: FloatArray
    trace: ShadowSimulationTrace
    loss: ShadowLossBreakdown
    windows: tuple[ShadowWindowResult, ...]


class ShadowTrajectoryRefiner:
    """Robot-space four-node CMA-ES refinement over a dense Shadow trajectory."""

    def __init__(
        self,
        trajectory: ShadowTrajectory,
        simulator: ShadowMujocoSimulator,
        *,
        keyframe_interval: int = 5,
        loss_config: ShadowLossConfig = ShadowLossConfig(),
        cma_config: ShadowCmaConfig = ShadowCmaConfig(),
        optimize_hand_indices: IntArray | None = None,
        base_control: ShadowControl | None = None,
        keyframe_indices_override: IntArray | None = None,
    ) -> None:
        self.trajectory = trajectory
        self.simulator = simulator
        self.keyframe_interval = keyframe_interval
        self.loss_config = loss_config
        self.cma_config = cma_config
        self.base_control = base_control
        if base_control is not None and (
            base_control.start_time > 0.0
            or base_control.end_time < trajectory.frame_count - 1
        ):
            raise ValueError("Shadow base control must span the full trajectory")
        if keyframe_interval < 1:
            raise ValueError("Shadow keyframe interval must be positive")
        override = (
            None
            if keyframe_indices_override is None
            else np.asarray(keyframe_indices_override, dtype=np.int64)
        )
        if override is not None and (
            override.ndim != 1
            or override.size < 4
            or int(override[0]) != 0
            or int(override[-1]) != trajectory.frame_count - 1
            or np.any(np.diff(override) <= 0)
        ):
            raise ValueError(
                "Shadow keyframe override must contain increasing endpoints and at least four nodes"
            )
        self.keyframe_indices_override = (
            None if override is None else override.copy()
        )
        if optimize_hand_indices is None:
            dynamic = trajectory.object_dynamic[
                trajectory.hand_object_assignment
            ]
            selected = np.flatnonzero(dynamic).astype(np.int64)
            if selected.size == 0:
                selected = np.arange(trajectory.hand_count, dtype=np.int64)
        else:
            selected = np.asarray(optimize_hand_indices, dtype=np.int64)
        if selected.ndim != 1 or selected.size == 0:
            raise ValueError("at least one Shadow hand must be optimized")
        if len(np.unique(selected)) != selected.size or np.any(selected < 0) or np.any(
            selected >= trajectory.hand_count
        ):
            raise ValueError("optimized Shadow hand indices are invalid")
        self.optimize_hand_indices = selected
        self._startup_enabled = bool(cma_config.optimize_startup)
        if not np.isclose(
            simulator.model.opt.timestep,
            1.0 / 240.0,
            atol=1.0e-12,
        ):
            raise ValueError("Shadow physics refinement currently requires 240 Hz MuJoCo")

    def refine(
        self,
        progress: Callable[[ShadowOptimizationProgress], None] | None = None,
    ) -> ShadowRefinementResult:
        indices = (
            keyframe_indices(
                self.trajectory.frame_count,
                self.keyframe_interval,
            )
            if self.keyframe_indices_override is None
            else self.keyframe_indices_override.copy()
        )
        base = (
            self.base_control
            if self.base_control is not None
            else self.simulator.control_from_trajectory(self.trajectory)
        )
        key_actuator = np.zeros(
            (
                indices.size,
                self.trajectory.hand_count,
                self.simulator.actuator_count,
            ),
            dtype=np.float64,
        )
        key_rotation = np.zeros(
            (indices.size, self.trajectory.hand_count, 3),
            dtype=np.float64,
        )
        key_translation = np.zeros_like(key_rotation)
        if self.cma_config.global_coordinate_stage:
            return self._refine_global_coordinates(
                indices,
                base,
                key_actuator,
                key_rotation,
                key_translation,
                progress,
            )
        if self._startup_enabled:
            base_initial = base.evaluate(0.0)
            initial_actuator = self.simulator.actuator_control_from_hand_qpos(
                self.trajectory.initial_hand_qpos
            )
            actuator_seed = np.clip(
                initial_actuator - base_initial.actuator_control,
                -self.cma_config.actuator_residual_bound_rad,
                self.cma_config.actuator_residual_bound_rad,
            )
            rotation_seed = (
                Rotation.from_quat(
                    wxyz_to_xyzw(self.trajectory.initial_hand_qpos[:, 3:7])
                )
                * Rotation.from_quat(
                    wxyz_to_xyzw(base_initial.root_quaternion)
                ).inv()
            ).as_rotvec()
            rotation_seed = np.clip(
                rotation_seed,
                -self.cma_config.root_rotation_bound_rad,
                self.cma_config.root_rotation_bound_rad,
            )
            translation_seed = np.clip(
                self.trajectory.initial_hand_qpos[:, :3]
                - base_initial.root_position,
                -self.cma_config.root_translation_bound_m,
                self.cma_config.root_translation_bound_m,
            )
            for slot in (0, 1):
                key_actuator[slot] = actuator_seed
                key_rotation[slot] = rotation_seed
                key_translation[slot] = translation_seed
        window_count = indices.size - 3
        checkpoint: ShadowSimulatorState | None = None
        committed: list[tuple[float, float, ShadowControl]] = []
        window_results = []
        startup_groups = (
            self._startup_actuator_groups()
            if self._startup_enabled
            and self.cma_config.startup_finger_stages
            else []
        )
        startup_stage_count = (
            int(self._startup_enabled)
            + int(
                self._startup_enabled
                and self.cma_config.startup_root_stage
            )
            + len(startup_groups)
        )

        if self._startup_enabled and self.cma_config.startup_root_stage:
            root_initial = self._encode_root(
                key_rotation[0],
                key_translation[0],
            )
            root_parameters, root_loss, root_iterations, root_evaluations = self._run_cma(
                root_initial,
                self.cma_config.seed,
                lambda candidate: self._evaluate_startup_root(
                    candidate,
                    indices,
                    key_actuator,
                    key_rotation,
                    key_translation,
                    base,
                ),
                progress,
                progress_window_index=0,
                progress_window_count=window_count + startup_stage_count,
            )
            root_rotation, root_translation = self._decode_root(root_parameters)
            for slot in (0, 1):
                key_rotation[slot, self.optimize_hand_indices] = root_rotation
                key_translation[slot, self.optimize_hand_indices] = root_translation
            window_results.append(
                ShadowWindowResult(
                    keyframe_index=int(indices[0]),
                    best_loss=root_loss,
                    iterations=root_iterations,
                    evaluations=root_evaluations,
                )
            )

        for group_index, (hand_index, actuator_indices) in enumerate(startup_groups):
            block_initial = (
                key_actuator[0, hand_index, actuator_indices]
                / self.cma_config.actuator_residual_bound_rad
            )
            block_parameters, block_loss, block_iterations, block_evaluations = self._run_cma(
                block_initial,
                self.cma_config.seed
                + int(self.cma_config.startup_root_stage)
                + group_index,
                lambda candidate, hand=hand_index, actuators=actuator_indices: (
                    self._evaluate_startup_actuator_block(
                        candidate,
                        hand,
                        actuators,
                        indices,
                        key_actuator,
                        key_rotation,
                        key_translation,
                        base,
                    )
                ),
                progress,
                progress_window_index=int(self.cma_config.startup_root_stage)
                + group_index,
                progress_window_count=window_count + startup_stage_count,
            )
            block_residual = (
                block_parameters * self.cma_config.actuator_residual_bound_rad
            )
            for slot in (0, 1):
                key_actuator[slot, hand_index, actuator_indices] = block_residual
            window_results.append(
                ShadowWindowResult(
                    keyframe_index=int(indices[0]),
                    best_loss=block_loss,
                    iterations=block_iterations,
                    evaluations=block_evaluations,
                )
            )

        if self._startup_enabled:
            initial = self._encode(
                key_actuator[0],
                key_rotation[0],
                key_translation[0],
            )
            strategy = cma.CMAEvolutionStrategy(
                initial,
                self.cma_config.sigma,
                self._cma_options(
                    initial.size,
                    self.cma_config.seed
                    + int(self.cma_config.startup_root_stage)
                    + len(startup_groups),
                ),
            )
            best_parameters = initial.copy()
            best_loss = self._evaluate_startup(
                best_parameters,
                indices,
                key_actuator,
                key_rotation,
                key_translation,
                base,
            )
            evaluations = 1
            iterations = 0
            while not strategy.stop() and iterations < self.cma_config.max_iterations:
                population = strategy.ask()
                losses = self._evaluate_population(
                    "startup",
                    (indices, key_actuator, key_rotation, key_translation, base),
                    population,
                )
                strategy.tell(population, losses)
                iterations += 1
                evaluations += len(losses)
                generation_best = int(np.argmin(losses))
                if losses[generation_best] < best_loss:
                    best_loss = float(losses[generation_best])
                    best_parameters = np.asarray(
                        population[generation_best], dtype=np.float64
                    ).copy()
                if progress is not None:
                    progress(
                        ShadowOptimizationProgress(
                            window_index=int(self.cma_config.startup_root_stage)
                            + len(startup_groups),
                            window_count=window_count + startup_stage_count,
                            iteration=iterations,
                            best_loss=best_loss,
                        )
                    )
            actuator, rotation, translation = self._decode(best_parameters)
            for slot in (0, 1):
                key_actuator[slot, self.optimize_hand_indices] = actuator
                key_rotation[slot, self.optimize_hand_indices] = rotation
                key_translation[slot, self.optimize_hand_indices] = translation
            window_results.append(
                ShadowWindowResult(
                    keyframe_index=int(indices[0]),
                    best_loss=best_loss,
                    iterations=iterations,
                    evaluations=evaluations,
                )
            )

        if self.cma_config.global_control_stage:
            seeded_base = ResidualShadowControl(
                base,
                indices,
                key_actuator,
                key_rotation,
                key_translation,
            )
            base, global_loss, global_iterations, global_evaluations = (
                self._refine_global_control(
                    seeded_base,
                    progress,
                    startup_stage_count,
                    window_count + startup_stage_count + 1,
                )
            )
            key_actuator.fill(0.0)
            key_rotation.fill(0.0)
            key_translation.fill(0.0)
            window_results.append(
                ShadowWindowResult(
                    keyframe_index=-2,
                    best_loss=global_loss,
                    iterations=global_iterations,
                    evaluations=global_evaluations,
                )
            )

        if self.cma_config.global_root_stage:
            global_initial = self._encode_global_root(
                key_rotation,
                key_translation,
            )
            global_parameters, global_loss, global_iterations, global_evaluations = (
                self._run_cma(
                    global_initial,
                    self.cma_config.seed + 20000,
                    lambda candidate: self._evaluate_global_root(
                        candidate,
                        indices,
                        key_actuator,
                        base,
                    ),
                    progress,
                    progress_window_index=startup_stage_count,
                    progress_window_count=window_count + startup_stage_count + 1,
                )
            )
            global_rotation, global_translation = self._decode_global_root(
                global_parameters,
                indices.size,
            )
            key_rotation[:, self.optimize_hand_indices] = global_rotation
            key_translation[:, self.optimize_hand_indices] = global_translation
            window_results.append(
                ShadowWindowResult(
                    keyframe_index=-1,
                    best_loss=global_loss,
                    iterations=global_iterations,
                    evaluations=global_evaluations,
                )
            )

        for window_index in range(window_count):
            target_slot = window_index + 2
            if self.cma_config.window_root_pair_stage:
                root_iterations, root_evaluations = self._refine_window_root_pair(
                    window_index,
                    target_slot,
                    indices,
                    key_actuator,
                    key_rotation,
                    key_translation,
                    base,
                    checkpoint,
                    progress,
                    startup_stage_count,
                    window_count + startup_stage_count,
                )
            else:
                root_iterations, root_evaluations = 0, 0
            if self.cma_config.window_contact_blocks:
                pre_iterations, pre_evaluations = self._refine_window_contact_blocks(
                    window_index,
                    target_slot,
                    indices,
                    key_actuator,
                    key_rotation,
                    key_translation,
                    base,
                    checkpoint,
                )
            else:
                pre_iterations, pre_evaluations = 0, 0
            pre_iterations += root_iterations
            pre_evaluations += root_evaluations
            initial = self._encode(
                key_actuator[target_slot],
                key_rotation[target_slot],
                key_translation[target_slot],
            )
            seed_offset = startup_stage_count
            strategy = cma.CMAEvolutionStrategy(
                initial,
                self.cma_config.sigma,
                self._cma_options(
                    initial.size,
                    self.cma_config.seed + seed_offset + window_index,
                ),
            )
            best_parameters = initial.copy()
            best_loss = self._evaluate_window(
                window_index,
                best_parameters,
                indices,
                key_actuator,
                key_rotation,
                key_translation,
                base,
                checkpoint,
            )
            evaluations = 1
            iterations = 0
            while not strategy.stop() and iterations < self.cma_config.max_iterations:
                population = strategy.ask()
                losses = self._evaluate_population(
                    "window",
                    (window_index, indices, key_actuator, key_rotation,
                     key_translation, base, checkpoint),
                    population,
                )
                strategy.tell(population, losses)
                iterations += 1
                evaluations += len(losses)
                generation_best = int(np.argmin(losses))
                if losses[generation_best] < best_loss:
                    best_loss = float(losses[generation_best])
                    best_parameters = np.asarray(
                        population[generation_best], dtype=np.float64
                    ).copy()
                if progress is not None:
                    progress(
                        ShadowOptimizationProgress(
                            window_index=window_index + startup_stage_count,
                            window_count=window_count + startup_stage_count,
                            iteration=iterations,
                            best_loss=best_loss,
                        )
                    )

            actuator, rotation, translation = self._decode(best_parameters)
            key_actuator[target_slot, self.optimize_hand_indices] = actuator
            key_rotation[target_slot, self.optimize_hand_indices] = rotation
            key_translation[target_slot, self.optimize_hand_indices] = translation
            best_control = self._window_control(
                window_index,
                indices,
                key_actuator,
                key_rotation,
                key_translation,
                base,
            )
            local_indices = indices[window_index : window_index + 4]
            segment_end = (
                int(local_indices[-1])
                if window_index == window_count - 1
                else int(local_indices[1])
            )
            committed.append(
                (float(local_indices[0]), float(segment_end), best_control)
            )
            if window_index < window_count - 1:
                self.simulator.rollout(
                    self.trajectory,
                    best_control,
                    int(local_indices[0]),
                    int(local_indices[1]),
                    initial_state=checkpoint,
                    initial_settle_steps=(
                        self.cma_config.initial_settle_steps
                        if self._startup_enabled and checkpoint is None
                        else 0
                    ),
                )
                checkpoint = self.simulator.capture_state()
            window_results.append(
                ShadowWindowResult(
                    keyframe_index=int(indices[target_slot]),
                    best_loss=best_loss,
                    iterations=iterations + pre_iterations,
                    evaluations=evaluations + pre_evaluations,
                )
            )

        final_control = CompositeShadowControl(committed)
        trace = self.simulator.rollout(
            self.trajectory,
            final_control,
            0,
            self.trajectory.frame_count - 1,
            initial_settle_steps=(
                self.cma_config.initial_settle_steps
                if self._startup_enabled
                else 0
            ),
        )
        loss = shadow_trajectory_loss(
            self.trajectory,
            trace,
            self.loss_config,
        )
        substeps = int(
            round(self.trajectory.timestep / self.simulator.model.opt.timestep)
        )
        control_times = np.linspace(
            0.0,
            float(self.trajectory.frame_count - 1),
            (self.trajectory.frame_count - 1) * substeps + 1,
        )
        control_samples = [
            final_control.evaluate(float(time)) for time in control_times
        ]
        return ShadowRefinementResult(
            keyframe_indices=indices,
            key_actuator_residual=key_actuator,
            key_rotation_residual=key_rotation,
            key_translation_residual=key_translation,
            optimized_hand_indices=self.optimize_hand_indices.copy(),
            control_times=control_times,
            control_root_position=np.stack(
                [sample.root_position for sample in control_samples]
            ),
            control_root_quaternion=np.stack(
                [sample.root_quaternion for sample in control_samples]
            ),
            control_actuator=np.stack(
                [sample.actuator_control for sample in control_samples]
            ),
            trace=trace,
            loss=loss,
            windows=tuple(window_results),
        )

    def _refine_global_coordinates(
        self,
        indices: IntArray,
        base: ShadowControl,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        progress: Callable[[ShadowOptimizationProgress], None] | None,
    ) -> ShadowRefinementResult:
        """Monotonically optimize one control node at a time on the full rollout."""

        stage_count = self.cma_config.global_coordinate_sweeps * indices.size
        window_results = []
        for sweep in range(self.cma_config.global_coordinate_sweeps):
            for slot in range(indices.size):
                initial = self._encode(
                    key_actuator[slot],
                    key_rotation[slot],
                    key_translation[slot],
                )

                def evaluate(parameters: FloatArray) -> float:
                    actuator = key_actuator.copy()
                    rotation = key_rotation.copy()
                    translation = key_translation.copy()
                    candidate_actuator, candidate_rotation, candidate_translation = (
                        self._decode(parameters)
                    )
                    actuator[slot, self.optimize_hand_indices] = candidate_actuator
                    rotation[slot, self.optimize_hand_indices] = candidate_rotation
                    translation[slot, self.optimize_hand_indices] = candidate_translation
                    control = ResidualShadowControl(
                        base,
                        indices,
                        actuator,
                        rotation,
                        translation,
                    )
                    try:
                        trace = self.simulator.rollout(
                            self.trajectory,
                            control,
                            0,
                            self.trajectory.frame_count - 1,
                            initial_settle_steps=self.cma_config.initial_settle_steps,
                        )
                        value = shadow_trajectory_loss(
                            self.trajectory,
                            trace,
                            self.loss_config,
                        ).total
                    except (FloatingPointError, mujoco.FatalError):
                        return self.cma_config.failure_penalty
                    return (
                        value
                        if np.isfinite(value)
                        else self.cma_config.failure_penalty
                    )

                progress_index = sweep * indices.size + slot
                best, best_loss, iterations, evaluations = self._run_cma(
                    initial,
                    self.cma_config.seed + 40000 + progress_index,
                    evaluate,
                    progress,
                    progress_window_index=progress_index,
                    progress_window_count=stage_count,
                )
                actuator, rotation, translation = self._decode(best)
                key_actuator[slot, self.optimize_hand_indices] = actuator
                key_rotation[slot, self.optimize_hand_indices] = rotation
                key_translation[slot, self.optimize_hand_indices] = translation
                window_results.append(
                    ShadowWindowResult(
                        keyframe_index=int(indices[slot]),
                        best_loss=best_loss,
                        iterations=iterations,
                        evaluations=evaluations,
                    )
                )

        final_control = ResidualShadowControl(
            base,
            indices,
            key_actuator,
            key_rotation,
            key_translation,
        )
        trace = self.simulator.rollout(
            self.trajectory,
            final_control,
            0,
            self.trajectory.frame_count - 1,
            initial_settle_steps=self.cma_config.initial_settle_steps,
        )
        loss = shadow_trajectory_loss(
            self.trajectory,
            trace,
            self.loss_config,
        )
        substeps = int(
            round(self.trajectory.timestep / self.simulator.model.opt.timestep)
        )
        control_times = np.linspace(
            0.0,
            float(self.trajectory.frame_count - 1),
            (self.trajectory.frame_count - 1) * substeps + 1,
        )
        control_samples = [
            final_control.evaluate(float(time)) for time in control_times
        ]
        return ShadowRefinementResult(
            keyframe_indices=indices,
            key_actuator_residual=key_actuator,
            key_rotation_residual=key_rotation,
            key_translation_residual=key_translation,
            optimized_hand_indices=self.optimize_hand_indices.copy(),
            control_times=control_times,
            control_root_position=np.stack(
                [sample.root_position for sample in control_samples]
            ),
            control_root_quaternion=np.stack(
                [sample.root_quaternion for sample in control_samples]
            ),
            control_actuator=np.stack(
                [sample.actuator_control for sample in control_samples]
            ),
            trace=trace,
            loss=loss,
            windows=tuple(window_results),
        )

    def _refine_global_control(
        self,
        base: ShadowControl,
        progress: Callable[[ShadowOptimizationProgress], None] | None,
        progress_index: int,
        progress_count: int,
    ) -> tuple[ShadowControl, float, int, int]:
        node_count = self.cma_config.global_control_nodes
        times = np.linspace(
            0.0,
            float(self.trajectory.frame_count - 1),
            node_count,
        )
        per_hand = self.simulator.actuator_count + 6
        initial = np.zeros(
            node_count * self.optimize_hand_indices.size * per_hand,
            dtype=np.float64,
        )

        def decode(parameters: FloatArray):
            values = np.asarray(parameters, dtype=np.float64).reshape(
                node_count,
                self.optimize_hand_indices.size,
                per_hand,
            )
            actuator = np.zeros(
                (node_count, self.trajectory.hand_count, self.simulator.actuator_count),
                dtype=np.float64,
            )
            rotation = np.zeros(
                (node_count, self.trajectory.hand_count, 3),
                dtype=np.float64,
            )
            translation = np.zeros_like(rotation)
            actuator[:, self.optimize_hand_indices] = (
                values[:, :, : self.simulator.actuator_count]
                * self.cma_config.actuator_residual_bound_rad
            )
            rotation[:, self.optimize_hand_indices] = (
                values[
                    :,
                    :,
                    self.simulator.actuator_count : self.simulator.actuator_count + 3,
                ]
                * self.cma_config.root_rotation_bound_rad
            )
            translation[:, self.optimize_hand_indices] = (
                values[:, :, self.simulator.actuator_count + 3 :]
                * self.cma_config.root_translation_bound_m
            )
            return actuator, rotation, translation

        def control_from(parameters: FloatArray) -> ShadowControl:
            actuator, rotation, translation = decode(parameters)
            return ResidualShadowControl(
                base,
                times,
                actuator,
                rotation,
                translation,
            )

        def evaluate(parameters: FloatArray) -> float:
            control = control_from(parameters)
            try:
                trace = self.simulator.rollout(
                    self.trajectory,
                    control,
                    0,
                    self.trajectory.frame_count - 1,
                    initial_settle_steps=self.cma_config.initial_settle_steps,
                )
                value = shadow_trajectory_loss(
                    self.trajectory,
                    trace,
                    self.loss_config,
                ).total
            except (FloatingPointError, mujoco.FatalError):
                return self.cma_config.failure_penalty
            return value if np.isfinite(value) else self.cma_config.failure_penalty

        best, loss, iterations, evaluations = self._run_cma(
            initial,
            self.cma_config.seed + 30000,
            evaluate,
            progress,
            progress_window_index=progress_index,
            progress_window_count=progress_count,
        )
        return control_from(best), loss, iterations, evaluations

    def _encode_global_root(
        self,
        rotation: FloatArray,
        translation: FloatArray,
    ) -> FloatArray:
        values = []
        for slot in range(rotation.shape[0]):
            values.extend(
                self._encode_root(rotation[slot], translation[slot]).tolist()
            )
        return np.asarray(values, dtype=np.float64)

    def _decode_global_root(
        self,
        parameters: FloatArray,
        slot_count: int,
    ) -> tuple[FloatArray, FloatArray]:
        values = np.asarray(parameters, dtype=np.float64).reshape(
            slot_count,
            self.optimize_hand_indices.size,
            6,
        )
        return (
            values[:, :, :3] * self.cma_config.root_rotation_bound_rad,
            values[:, :, 3:] * self.cma_config.root_translation_bound_m,
        )

    def _evaluate_global_root(
        self,
        parameters: FloatArray,
        indices: IntArray,
        key_actuator: FloatArray,
        base: ShadowControl,
    ) -> float:
        rotation_values, translation_values = self._decode_global_root(
            parameters,
            indices.size,
        )
        rotation = np.zeros(
            (indices.size, self.trajectory.hand_count, 3),
            dtype=np.float64,
        )
        translation = np.zeros_like(rotation)
        rotation[:, self.optimize_hand_indices] = rotation_values
        translation[:, self.optimize_hand_indices] = translation_values
        control = ResidualShadowControl(
            base,
            indices,
            key_actuator,
            rotation,
            translation,
        )
        try:
            trace = self.simulator.rollout(
                self.trajectory,
                control,
                0,
                self.trajectory.frame_count - 1,
                initial_settle_steps=self.cma_config.initial_settle_steps,
            )
            value = shadow_trajectory_loss(
                self.trajectory,
                trace,
                self.loss_config,
            ).total
        except (FloatingPointError, mujoco.FatalError):
            return self.cma_config.failure_penalty
        return value if np.isfinite(value) else self.cma_config.failure_penalty

    def _refine_window_root_pair(
        self,
        window_index: int,
        target_slot: int,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
        checkpoint: ShadowSimulatorState | None,
        progress: Callable[[ShadowOptimizationProgress], None] | None,
        progress_offset: int,
        progress_count: int,
    ) -> tuple[int, int]:
        slots = (target_slot, target_slot + 1)
        initial_values = []
        for slot in slots:
            initial_values.extend(
                self._encode_root(
                    key_rotation[slot],
                    key_translation[slot],
                ).tolist()
            )
        initial = np.asarray(initial_values, dtype=np.float64)

        def evaluate(parameters: FloatArray) -> float:
            values = np.asarray(parameters, dtype=np.float64).reshape(
                2,
                self.optimize_hand_indices.size,
                6,
            )
            rotation = key_rotation.copy()
            translation = key_translation.copy()
            for pair_index, slot in enumerate(slots):
                rotation[slot, self.optimize_hand_indices] = (
                    values[pair_index, :, :3]
                    * self.cma_config.root_rotation_bound_rad
                )
                translation[slot, self.optimize_hand_indices] = (
                    values[pair_index, :, 3:]
                    * self.cma_config.root_translation_bound_m
                )
            control = self._window_control(
                window_index,
                indices,
                key_actuator,
                rotation,
                translation,
                base,
            )
            local = indices[window_index : window_index + 4]
            try:
                trace = self.simulator.rollout(
                    self.trajectory,
                    control,
                    int(local[0]),
                    int(local[-1]),
                    initial_state=checkpoint,
                    initial_settle_steps=(
                        self.cma_config.initial_settle_steps
                        if checkpoint is None
                        else 0
                    ),
                )
                value = shadow_trajectory_loss(
                    self.trajectory,
                    trace,
                    self.loss_config,
                ).total
            except (FloatingPointError, mujoco.FatalError):
                return self.cma_config.failure_penalty
            return value if np.isfinite(value) else self.cma_config.failure_penalty

        best, _, iterations, evaluations = self._run_cma(
            initial,
            self.cma_config.seed + 10000 + window_index,
            evaluate,
            progress,
            progress_window_index=progress_offset + window_index,
            progress_window_count=progress_count,
        )
        values = best.reshape(2, self.optimize_hand_indices.size, 6)
        for pair_index, slot in enumerate(slots):
            key_rotation[slot, self.optimize_hand_indices] = (
                values[pair_index, :, :3]
                * self.cma_config.root_rotation_bound_rad
            )
            key_translation[slot, self.optimize_hand_indices] = (
                values[pair_index, :, 3:]
                * self.cma_config.root_translation_bound_m
            )
        return iterations, evaluations

    def _refine_window_contact_blocks(
        self,
        window_index: int,
        target_slot: int,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
        checkpoint: ShadowSimulatorState | None,
    ) -> tuple[int, int]:
        local_indices = indices[window_index : window_index + 4]
        start, end = int(local_indices[0]), int(local_indices[-1])
        total_iterations = 0
        total_evaluations = 0
        block_number = 0
        for hand in self.optimize_hand_indices:
            expected_object = self.trajectory.contact_object_index[start : end + 1, hand]
            safe_object = np.maximum(expected_object, 0)
            dynamic_contact = (
                (expected_object >= 0)
                & self.trajectory.object_dynamic[safe_object]
            )
            active_fingers = np.flatnonzero(
                np.any(dynamic_contact.reshape(end - start + 1, 5, 4), axis=(0, 2))
            )
            if active_fingers.size == 0:
                continue

            root_initial = np.concatenate(
                [
                    key_rotation[target_slot, hand]
                    / self.cma_config.root_rotation_bound_rad,
                    key_translation[target_slot, hand]
                    / self.cma_config.root_translation_bound_m,
                ]
            )
            root_parameters, _, iterations, evaluations = self._run_cma(
                root_initial,
                self.cma_config.seed + 10000 + 100 * window_index + block_number,
                lambda candidate, selected_hand=int(hand): self._evaluate_window_root_block(
                    candidate,
                    window_index,
                    target_slot,
                    selected_hand,
                    indices,
                    key_actuator,
                    key_rotation,
                    key_translation,
                    base,
                    checkpoint,
                ),
                None,
                progress_window_index=0,
                progress_window_count=1,
            )
            key_rotation[target_slot, hand] = (
                root_parameters[:3] * self.cma_config.root_rotation_bound_rad
            )
            key_translation[target_slot, hand] = (
                root_parameters[3:] * self.cma_config.root_translation_bound_m
            )
            total_iterations += iterations
            total_evaluations += evaluations
            block_number += 1

            for finger in active_fingers:
                actuator_indices = _SHADOW_ACTUATOR_GROUPS[int(finger)]
                initial = (
                    key_actuator[target_slot, hand, actuator_indices]
                    / self.cma_config.actuator_residual_bound_rad
                )
                parameters, _, iterations, evaluations = self._run_cma(
                    initial,
                    self.cma_config.seed
                    + 10000
                    + 100 * window_index
                    + block_number,
                    lambda candidate, selected_hand=int(hand), selected_actuators=actuator_indices: (
                        self._evaluate_window_actuator_block(
                            candidate,
                            window_index,
                            target_slot,
                            selected_hand,
                            selected_actuators,
                            indices,
                            key_actuator,
                            key_rotation,
                            key_translation,
                            base,
                            checkpoint,
                        )
                    ),
                    None,
                    progress_window_index=0,
                    progress_window_count=1,
                )
                key_actuator[target_slot, hand, actuator_indices] = (
                    parameters * self.cma_config.actuator_residual_bound_rad
                )
                total_iterations += iterations
                total_evaluations += evaluations
                block_number += 1
        return total_iterations, total_evaluations

    def _evaluate_window_root_block(
        self,
        parameters: FloatArray,
        window_index: int,
        target_slot: int,
        hand_index: int,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
        checkpoint: ShadowSimulatorState | None,
    ) -> float:
        parameter = np.asarray(parameters, dtype=np.float64)
        if parameter.shape != (6,):
            raise ValueError("Shadow window root block has the wrong dimension")
        rotation = key_rotation.copy()
        translation = key_translation.copy()
        rotation[target_slot, hand_index] = (
            parameter[:3] * self.cma_config.root_rotation_bound_rad
        )
        translation[target_slot, hand_index] = (
            parameter[3:] * self.cma_config.root_translation_bound_m
        )
        return self._evaluate_fixed_window_control(
            window_index,
            indices,
            key_actuator,
            rotation,
            translation,
            base,
            checkpoint,
        )

    def _evaluate_window_actuator_block(
        self,
        parameters: FloatArray,
        window_index: int,
        target_slot: int,
        hand_index: int,
        actuator_indices: IntArray,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
        checkpoint: ShadowSimulatorState | None,
    ) -> float:
        parameter = np.asarray(parameters, dtype=np.float64)
        if parameter.shape != (len(actuator_indices),):
            raise ValueError("Shadow window actuator block has the wrong dimension")
        actuator = key_actuator.copy()
        actuator[target_slot, hand_index, actuator_indices] = (
            parameter * self.cma_config.actuator_residual_bound_rad
        )
        return self._evaluate_fixed_window_control(
            window_index,
            indices,
            actuator,
            key_rotation,
            key_translation,
            base,
            checkpoint,
        )

    def _evaluate_fixed_window_control(
        self,
        window_index: int,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
        checkpoint: ShadowSimulatorState | None,
    ) -> float:
        control = self._window_control(
            window_index,
            indices,
            key_actuator,
            key_rotation,
            key_translation,
            base,
        )
        local_indices = indices[window_index : window_index + 4]
        try:
            trace = self.simulator.rollout(
                self.trajectory,
                control,
                int(local_indices[0]),
                int(local_indices[-1]),
                initial_state=checkpoint,
                initial_settle_steps=(
                    self.cma_config.initial_settle_steps
                    if self._startup_enabled and checkpoint is None
                    else 0
                ),
            )
            value = shadow_trajectory_loss(
                self.trajectory,
                trace,
                self.loss_config,
            ).total
        except (FloatingPointError, mujoco.FatalError):
            return self.cma_config.failure_penalty
        return value if np.isfinite(value) else self.cma_config.failure_penalty

    def _window_control(
        self,
        window_index: int,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
    ) -> ResidualShadowControl:
        local = slice(window_index, window_index + 4)
        return ResidualShadowControl(
            base,
            indices[local],
            key_actuator[local],
            key_rotation[local],
            key_translation[local],
        )

    def _evaluate_population(
        self,
        kind: str,
        context: tuple,
        population,
    ) -> list[float]:
        """Loss of every CMA candidate of one generation.

        The default is the original serial loop; subclasses override this to
        evaluate the generation in parallel (the candidates are independent
        rollouts from the same checkpoint).  ``kind`` is "startup" or "window"
        and ``context`` holds the arguments shared by the generation.
        """
        if kind == "startup":
            indices, key_actuator, key_rotation, key_translation, base = context
            return [
                self._evaluate_startup(
                    np.asarray(candidate, dtype=np.float64),
                    indices,
                    key_actuator,
                    key_rotation,
                    key_translation,
                    base,
                )
                for candidate in population
            ]
        (window_index, indices, key_actuator, key_rotation,
         key_translation, base, checkpoint) = context
        return [
            self._evaluate_window(
                window_index,
                np.asarray(candidate, dtype=np.float64),
                indices,
                key_actuator,
                key_rotation,
                key_translation,
                base,
                checkpoint,
            )
            for candidate in population
        ]

    def _evaluate_window(
        self,
        window_index: int,
        parameters: FloatArray,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
        checkpoint: ShadowSimulatorState | None,
    ) -> float:
        target_slot = window_index + 2
        actuator = key_actuator.copy()
        rotation = key_rotation.copy()
        translation = key_translation.copy()
        candidate_actuator, candidate_rotation, candidate_translation = self._decode(
            parameters
        )
        actuator[target_slot, self.optimize_hand_indices] = candidate_actuator
        rotation[target_slot, self.optimize_hand_indices] = candidate_rotation
        translation[target_slot, self.optimize_hand_indices] = candidate_translation
        control = self._window_control(
            window_index,
            indices,
            actuator,
            rotation,
            translation,
            base,
        )
        local_indices = indices[window_index : window_index + 4]
        try:
            trace = self.simulator.rollout(
                self.trajectory,
                control,
                int(local_indices[0]),
                int(local_indices[-1]),
                initial_state=checkpoint,
                initial_settle_steps=(
                    self.cma_config.initial_settle_steps
                    if checkpoint is None
                    else 0
                ),
            )
            value = shadow_trajectory_loss(
                self.trajectory,
                trace,
                self.loss_config,
            ).total
        except (FloatingPointError, mujoco.FatalError):
            return self.cma_config.failure_penalty
        return value if np.isfinite(value) else self.cma_config.failure_penalty

    def _startup_actuator_groups(self) -> list[tuple[int, IntArray]]:
        groups = []
        initial_object = self.trajectory.contact_object_index[0]
        safe_object = np.maximum(initial_object, 0)
        initial_contact = (
            (initial_object >= 0)
            & self.trajectory.object_dynamic[safe_object]
        )
        for hand in self.optimize_hand_indices:
            active_fingers = np.flatnonzero(
                np.any(initial_contact[hand].reshape(5, 4), axis=1)
            )
            for finger in active_fingers:
                groups.append((int(hand), _SHADOW_ACTUATOR_GROUPS[int(finger)]))
        return groups

    def _evaluate_startup_actuator_block(
        self,
        parameters: FloatArray,
        hand_index: int,
        actuator_indices: IntArray,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
    ) -> float:
        parameter = np.asarray(parameters, dtype=np.float64)
        if parameter.shape != (len(actuator_indices),):
            raise ValueError("Shadow startup actuator block has the wrong dimension")
        actuator = key_actuator.copy()
        residual = parameter * self.cma_config.actuator_residual_bound_rad
        for slot in (0, 1):
            actuator[slot, hand_index, actuator_indices] = residual
        control = self._window_control(
            0,
            indices,
            actuator,
            key_rotation,
            key_translation,
            base,
        )
        try:
            trace = self.simulator.rollout(
                self.trajectory,
                control,
                int(indices[0]),
                int(indices[3]),
                initial_settle_steps=self.cma_config.initial_settle_steps,
            )
            value = shadow_trajectory_loss(
                self.trajectory,
                trace,
                self.loss_config,
            ).total
        except (FloatingPointError, mujoco.FatalError):
            return self.cma_config.failure_penalty
        return value if np.isfinite(value) else self.cma_config.failure_penalty

    def _evaluate_startup_root(
        self,
        parameters: FloatArray,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
    ) -> float:
        actuator = key_actuator.copy()
        rotation = key_rotation.copy()
        translation = key_translation.copy()
        candidate_rotation, candidate_translation = self._decode_root(parameters)
        for slot in (0, 1):
            rotation[slot, self.optimize_hand_indices] = candidate_rotation
            translation[slot, self.optimize_hand_indices] = candidate_translation
        control = self._window_control(
            0,
            indices,
            actuator,
            rotation,
            translation,
            base,
        )
        try:
            trace = self.simulator.rollout(
                self.trajectory,
                control,
                int(indices[0]),
                int(indices[3]),
                initial_settle_steps=self.cma_config.initial_settle_steps,
            )
            value = shadow_trajectory_loss(
                self.trajectory,
                trace,
                self.loss_config,
            ).total
        except (FloatingPointError, mujoco.FatalError):
            return self.cma_config.failure_penalty
        return value if np.isfinite(value) else self.cma_config.failure_penalty

    def _evaluate_startup(
        self,
        parameters: FloatArray,
        indices: IntArray,
        key_actuator: FloatArray,
        key_rotation: FloatArray,
        key_translation: FloatArray,
        base: ShadowControl,
    ) -> float:
        actuator = key_actuator.copy()
        rotation = key_rotation.copy()
        translation = key_translation.copy()
        candidate_actuator, candidate_rotation, candidate_translation = self._decode(
            parameters
        )
        for slot in (0, 1):
            actuator[slot, self.optimize_hand_indices] = candidate_actuator
            rotation[slot, self.optimize_hand_indices] = candidate_rotation
            translation[slot, self.optimize_hand_indices] = candidate_translation
        control = self._window_control(
            0,
            indices,
            actuator,
            rotation,
            translation,
            base,
        )
        try:
            trace = self.simulator.rollout(
                self.trajectory,
                control,
                int(indices[0]),
                int(indices[3]),
                initial_settle_steps=self.cma_config.initial_settle_steps,
            )
            value = shadow_trajectory_loss(
                self.trajectory,
                trace,
                self.loss_config,
            ).total
        except (FloatingPointError, mujoco.FatalError):
            return self.cma_config.failure_penalty
        return value if np.isfinite(value) else self.cma_config.failure_penalty

    def _run_cma(
        self,
        initial: FloatArray,
        seed: int,
        evaluate: Callable[[FloatArray], float],
        progress: Callable[[ShadowOptimizationProgress], None] | None,
        *,
        progress_window_index: int,
        progress_window_count: int,
    ) -> tuple[FloatArray, float, int, int]:
        strategy = cma.CMAEvolutionStrategy(
            initial,
            self.cma_config.sigma,
            self._cma_options(initial.size, seed),
        )
        best_parameters = initial.copy()
        best_loss = float(evaluate(best_parameters))
        evaluations = 1
        iterations = 0
        while not strategy.stop() and iterations < self.cma_config.max_iterations:
            population = strategy.ask()
            losses = [
                float(evaluate(np.asarray(candidate, dtype=np.float64)))
                for candidate in population
            ]
            strategy.tell(population, losses)
            iterations += 1
            evaluations += len(losses)
            generation_best = int(np.argmin(losses))
            if losses[generation_best] < best_loss:
                best_loss = float(losses[generation_best])
                best_parameters = np.asarray(
                    population[generation_best], dtype=np.float64
                ).copy()
            if progress is not None:
                progress(
                    ShadowOptimizationProgress(
                        window_index=progress_window_index,
                        window_count=progress_window_count,
                        iteration=iterations,
                        best_loss=best_loss,
                    )
                )
        return best_parameters, best_loss, iterations, evaluations

    def _encode_root(
        self,
        rotation: FloatArray,
        translation: FloatArray,
    ) -> FloatArray:
        values = []
        for hand in self.optimize_hand_indices:
            values.extend(
                (rotation[hand] / self.cma_config.root_rotation_bound_rad).tolist()
            )
            values.extend(
                (translation[hand] / self.cma_config.root_translation_bound_m).tolist()
            )
        return np.asarray(values, dtype=np.float64)

    def _decode_root(
        self,
        parameters: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        parameter = np.asarray(parameters, dtype=np.float64)
        if parameter.shape != (self.optimize_hand_indices.size * 6,):
            raise ValueError("Shadow startup root parameter vector has the wrong dimension")
        reshaped = parameter.reshape(self.optimize_hand_indices.size, 6)
        return (
            reshaped[:, :3] * self.cma_config.root_rotation_bound_rad,
            reshaped[:, 3:] * self.cma_config.root_translation_bound_m,
        )

    def _cma_options(self, dimension: int, seed: int) -> dict[str, object]:
        return {
            "bounds": [
                np.full(dimension, -1.0).tolist(),
                np.full(dimension, 1.0).tolist(),
            ],
            "popsize": self.cma_config.population_size,
            "seed": seed,
            "maxiter": self.cma_config.max_iterations,
            "verbose": -9,
            "verb_disp": 0,
            "verb_log": 0,
        }

    def _encode(
        self,
        actuator: FloatArray,
        rotation: FloatArray,
        translation: FloatArray,
    ) -> FloatArray:
        values = []
        for hand in self.optimize_hand_indices:
            values.extend(
                (
                    actuator[hand]
                    / self.cma_config.actuator_residual_bound_rad
                ).tolist()
            )
            values.extend(
                (
                    rotation[hand]
                    / self.cma_config.root_rotation_bound_rad
                ).tolist()
            )
            values.extend(
                (
                    translation[hand]
                    / self.cma_config.root_translation_bound_m
                ).tolist()
            )
        return np.asarray(values, dtype=np.float64)

    def _decode(
        self,
        parameters: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        parameter = np.asarray(parameters, dtype=np.float64)
        per_hand = self.simulator.actuator_count + 6
        if parameter.shape != (self.optimize_hand_indices.size * per_hand,):
            raise ValueError("Shadow CMA parameter vector has the wrong dimension")
        reshaped = parameter.reshape(self.optimize_hand_indices.size, per_hand)
        actuator = (
            reshaped[:, : self.simulator.actuator_count]
            * self.cma_config.actuator_residual_bound_rad
        )
        rotation = (
            reshaped[
                :,
                self.simulator.actuator_count : self.simulator.actuator_count + 3,
            ]
            * self.cma_config.root_rotation_bound_rad
        )
        translation = (
            reshaped[:, self.simulator.actuator_count + 3 :]
            * self.cma_config.root_translation_bound_m
        )
        return actuator, rotation, translation
