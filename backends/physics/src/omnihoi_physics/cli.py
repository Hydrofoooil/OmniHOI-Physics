from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import yaml

from .shadow_config import ShadowRefinementConfig
from .shadow_data import ShadowTrajectory
from .shadow_io import (
    load_shadow_residual_control,
    save_shadow_refinement_result,
)
from .shadow_losses import shadow_trajectory_loss
from .shadow_metrics import evaluate_shadow_trajectory, shadow_metrics_json
from .shadow_optimizer import (
    ShadowOptimizationProgress,
    ShadowRefinementResult,
    ShadowTrajectoryRefiner,
)
from .shadow_scene import build_shadow_scene
from .shadow_simulation import ShadowMujocoSimulator


def _shadow_config(path: str | None) -> ShadowRefinementConfig:
    return ShadowRefinementConfig() if path is None else ShadowRefinementConfig.from_toml(path)


def _apply_shadow_config_overrides(
    config: ShadowRefinementConfig,
    assignments: list[str] | None,
) -> ShadowRefinementConfig:
    for assignment in assignments or []:
        if "=" not in assignment:
            raise ValueError(f"Config override must be path=value, got {assignment!r}")
        path, raw_value = assignment.split("=", 1)
        value = yaml.safe_load(raw_value)
        if path == "keyframe_interval":
            config = replace(config, keyframe_interval=value)
            continue
        if "." not in path:
            raise ValueError(f"Config override needs a section, got {path!r}")
        section_name, field_name = path.split(".", 1)
        if section_name not in {"simulation", "scene", "loss", "cma"}:
            raise ValueError(f"Unknown Shadow config section {section_name!r}")
        section = getattr(config, section_name)
        if not hasattr(section, field_name):
            raise ValueError(f"Unknown Shadow config field {path!r}")
        current = getattr(section, field_name)
        if isinstance(current, tuple):
            value = tuple(value)
        config = replace(
            config,
            **{section_name: replace(section, **{field_name: value})},
        )
    return config


def _shadow_progress(update: ShadowOptimizationProgress) -> None:
    print(
        f"window={update.window_index + 1}/{update.window_count} "
        f"iteration={update.iteration} best_loss={update.best_loss:.8g}",
        flush=True,
    )


def _shadow_support_metadata(trajectory: ShadowTrajectory) -> dict[str, object]:
    return {
        "support_plane": {
            "normal": trajectory.support_plane_normal.tolist(),
            "offset": trajectory.support_plane_offset,
            "source": trajectory.support_plane_source,
        }
    }


def _build_shadow_simulator(
    trajectory: ShadowTrajectory,
    args: argparse.Namespace,
    config: ShadowRefinementConfig,
) -> ShadowMujocoSimulator:
    scene = build_shadow_scene(
        trajectory,
        args.right_hand_xml,
        args.left_hand_xml,
        simulation=config.simulation,
        floor_height_m=config.scene.floor_height_m,
        collision_decomposition=config.scene.collision_decomposition,
        coacd_threshold_m=config.scene.coacd_threshold_m,
        coacd_max_hulls=config.scene.coacd_max_hulls,
        hand_collision_geometry=config.scene.hand_collision_geometry,
        hand_coacd_threshold_m=config.scene.hand_coacd_threshold_m,
        hand_coacd_max_hulls=config.scene.hand_coacd_max_hulls,
        collision_cache_dir=args.collision_cache,
    )
    return ShadowMujocoSimulator(scene.model, scene.layout)


def _run_replay_shadow(args: argparse.Namespace) -> int:
    config = _apply_shadow_config_overrides(
        _shadow_config(args.config),
        args.set_values,
    )
    trajectory = ShadowTrajectory.from_npz(args.input)
    simulator = _build_shadow_simulator(trajectory, args, config)
    control = simulator.control_from_trajectory(trajectory)
    trace = simulator.rollout(
        trajectory,
        control,
        0,
        trajectory.frame_count - 1,
    )
    substeps = int(round(trajectory.timestep / simulator.model.opt.timestep))
    control_times = np.linspace(
        0.0,
        float(trajectory.frame_count - 1),
        (trajectory.frame_count - 1) * substeps + 1,
    )
    control_samples = [control.evaluate(float(time)) for time in control_times]
    result = ShadowRefinementResult(
        keyframe_indices=np.asarray([], dtype=np.int64),
        key_actuator_residual=np.zeros(
            (0, trajectory.hand_count, simulator.actuator_count),
            dtype=np.float64,
        ),
        key_rotation_residual=np.zeros((0, trajectory.hand_count, 3), dtype=np.float64),
        key_translation_residual=np.zeros((0, trajectory.hand_count, 3), dtype=np.float64),
        optimized_hand_indices=np.asarray([], dtype=np.int64),
        control_times=control_times,
        control_root_position=np.stack([sample.root_position for sample in control_samples]),
        control_root_quaternion=np.stack([sample.root_quaternion for sample in control_samples]),
        control_actuator=np.stack([sample.actuator_control for sample in control_samples]),
        trace=trace,
        loss=shadow_trajectory_loss(trajectory, trace, config.loss),
        windows=(),
    )
    save_shadow_refinement_result(
        args.output,
        result,
        metadata={
            "config": config.to_dict(),
            "input": str(args.input),
            "mode": "replay",
            **_shadow_support_metadata(trajectory),
        },
    )
    reference = trajectory if args.reference is None else ShadowTrajectory.from_npz(args.reference)
    metrics = evaluate_shadow_trajectory(
        reference,
        trace,
        symmetry_aware_rotation=config.loss.symmetry_aware_rotation,
    )
    rendered = shadow_metrics_json(metrics)
    if args.metrics_output is not None:
        args.metrics_output.write_text(json.dumps(metrics.to_dict(), indent=2, sort_keys=True))
    print(f"output={args.output} replay_loss={result.loss.total:.8g}")
    print(rendered)
    return 0


def _run_refine_shadow(args: argparse.Namespace) -> int:
    config = _apply_shadow_config_overrides(
        _shadow_config(args.config),
        args.set_values,
    )
    cma_overrides = {
        name: value
        for name, value in {
            "seed": args.seed,
            "max_iterations": args.iterations,
            "population_size": args.population,
        }.items()
        if value is not None
    }
    if cma_overrides:
        config = replace(config, cma=replace(config.cma, **cma_overrides))
    trajectory = ShadowTrajectory.from_npz(args.input)
    simulator = _build_shadow_simulator(trajectory, args, config)
    base_control = None
    if args.base_result is not None:
        base_control = load_shadow_residual_control(
            args.base_result,
            simulator.control_from_trajectory(trajectory),
        )
    selected = None if args.optimize_hand is None else np.asarray(args.optimize_hand, dtype=np.int64)
    keyframe_override = None
    keyframe_schedule_metadata = None
    if args.keyframe_schedule is not None:
        keyframe_schedule_metadata = json.loads(args.keyframe_schedule.read_text())
        if int(keyframe_schedule_metadata.get("frame_count", -1)) != trajectory.frame_count:
            raise ValueError("keyframe schedule frame count differs from trajectory")
        keyframe_override = np.asarray(
            keyframe_schedule_metadata["selected_indices"],
            dtype=np.int64,
        )
    result = ShadowTrajectoryRefiner(
        trajectory,
        simulator,
        keyframe_interval=config.keyframe_interval,
        loss_config=config.loss,
        cma_config=config.cma,
        optimize_hand_indices=selected,
        base_control=base_control,
        keyframe_indices_override=keyframe_override,
    ).refine(None if args.quiet else _shadow_progress)
    save_shadow_refinement_result(
        args.output,
        result,
        metadata={
            "config": config.to_dict(),
            "input": str(args.input),
            "base_result": (None if args.base_result is None else str(args.base_result)),
            "keyframe_schedule": (None if args.keyframe_schedule is None else str(args.keyframe_schedule)),
            "keyframe_schedule_metadata": keyframe_schedule_metadata,
            **_shadow_support_metadata(trajectory),
        },
    )
    reference = trajectory if args.reference is None else ShadowTrajectory.from_npz(args.reference)
    metrics = evaluate_shadow_trajectory(
        reference,
        result.trace,
        symmetry_aware_rotation=config.loss.symmetry_aware_rotation,
    )
    rendered = shadow_metrics_json(metrics)
    if args.metrics_output is not None:
        args.metrics_output.write_text(json.dumps(metrics.to_dict(), indent=2, sort_keys=True))
    print(f"output={args.output} final_loss={result.loss.total:.8g}")
    print(rendered)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnihoi-physics",
        description="Physics-in-the-loop trajectory refinement",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    replay_shadow_parser = subparsers.add_parser(
        "replay-shadow",
        help="replay a dense Shadow target without CMA-ES refinement",
    )
    replay_shadow_parser.add_argument("--input", required=True, type=Path)
    replay_shadow_parser.add_argument("--output", required=True, type=Path)
    replay_shadow_parser.add_argument("--right-hand-xml", required=True, type=Path)
    replay_shadow_parser.add_argument("--left-hand-xml", required=True, type=Path)
    replay_shadow_parser.add_argument("--reference", type=Path)
    replay_shadow_parser.add_argument("--config", type=Path)
    replay_shadow_parser.add_argument("--collision-cache", type=Path)
    replay_shadow_parser.add_argument("--metrics-output", type=Path)
    replay_shadow_parser.add_argument(
        "--set",
        dest="set_values",
        action="append",
        help="repeatable Shadow config override",
    )
    replay_shadow_parser.set_defaults(handler=_run_replay_shadow)

    refine_shadow_parser = subparsers.add_parser(
        "refine-shadow",
        help="physically refine a dense Shadow hand-object trajectory",
    )
    refine_shadow_parser.add_argument("--input", required=True, type=Path)
    refine_shadow_parser.add_argument("--output", required=True, type=Path)
    refine_shadow_parser.add_argument("--right-hand-xml", required=True, type=Path)
    refine_shadow_parser.add_argument("--left-hand-xml", required=True, type=Path)
    refine_shadow_parser.add_argument("--reference", type=Path)
    refine_shadow_parser.add_argument("--config", type=Path)
    refine_shadow_parser.add_argument("--collision-cache", type=Path)
    refine_shadow_parser.add_argument("--metrics-output", type=Path)
    refine_shadow_parser.add_argument(
        "--base-result",
        type=Path,
        help="saved Shadow refinement whose committed controls become the new base",
    )
    refine_shadow_parser.add_argument(
        "--keyframe-schedule",
        type=Path,
        help="JSON schedule of penetration-filtered keyframe indices",
    )
    refine_shadow_parser.add_argument("--optimize-hand", action="append", type=int)
    refine_shadow_parser.add_argument(
        "--set",
        dest="set_values",
        action="append",
        help="repeatable Shadow config override, for example loss.contact=10",
    )
    refine_shadow_parser.add_argument("--seed", type=int)
    refine_shadow_parser.add_argument("--iterations", type=int)
    refine_shadow_parser.add_argument("--population", type=int)
    refine_shadow_parser.add_argument("--quiet", action="store_true")
    refine_shadow_parser.set_defaults(handler=_run_refine_shadow)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
