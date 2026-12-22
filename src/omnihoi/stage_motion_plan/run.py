"""Bridge ordered Stage 7 poses into one global cuRobo waypoint trajectory.

Stage 8 reads every hand-present frame in resolved video order. Each side is
optimized once through all ordered configurations, and every configuration is
pinned to the trajectory state at its own source timestamp, so the planned
motion reaches each keyframe exactly when the source video did. Contact flags
and task events are not planning inputs. Right and left global
trajectories are synchronized at each waypoint and committed after every
artifact validates.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import shlex
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

from omnihoi import layout
from omnihoi.config import load_config
from omnihoi.robot_hand import get_profile
from omnihoi.stage_real_capture.adaptive_sampling import LEGACY_SAMPLING_MODES, SAMPLING_MODE

SEQUENCE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
# Resolved video inputs this stage reads: uniform stride plus every adaptive
# selector, current and superseded (the resolved file carries the chosen
# frame indices, so an older run stays readable after the selector changes).
ACCEPTED_INPUT_MODES = (
    "video_frame_stride",
    f"video_{SAMPLING_MODE}",
    *(f"video_{mode}" for mode in LEGACY_SAMPLING_MODES),
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def conda_python(conda_sh: str, env_name: str) -> str:
    conda_root = Path(conda_sh).expanduser().absolute().parents[2]
    path = (conda_root / "envs" / env_name / "bin" / "python").absolute()
    if not path.is_file():
        raise FileNotFoundError(f"conda env python not found: {env_name}: {path}")
    return str(path)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def git_identity(root: Path) -> dict:
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain"], text=True
    ).splitlines()
    return {"root": str(root), "head": head, "status": status}


def marker_current(path: Path, fingerprint: str, robot_hand: str | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        marker = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    # A plan for another hand in the same root is never current (one hand per
    # OUT_ROOT; Stage 7 enforces the same rule on its marker).
    if robot_hand is not None and marker.get("robot_hand", "shadow") != robot_hand:
        return False
    if (
        marker.get("schema_version") != 8
        or marker.get("planner") != "curobo_global_ordered_waypoint_trajopt"
        or marker.get("all_keyframes_single_global_solve") is not True
        or marker.get("source_timestamps_used_for_planning") is not True
        or marker.get("waypoint_timing_mode") != "exact_state_index"
        or marker.get("waypoint_arrival_times_constrained") is not True
        or marker.get("task_events_used_for_planning") is not False
    ):
        return False
    del fingerprint  # recorded in the marker, not compared
    for key in ("raw_stage7_request_json", "request_json", "synchronized_trajectory_npz"):
        value = marker.get(key)
        if not value or not Path(value).is_file() or Path(value).stat().st_size == 0:
            return False
    hands = marker.get("hands") or {}
    if not hands or not set(hands).issubset({"right", "left"}):
        return False
    required = (
        "planner_request_json",
        "trajectory_npz",
        "trajectory_qpos_npy",
        "optimizer_states_npz",
        "planner_report_json",
        "proxy_urdf",
    )
    return all(
        record.get(name) and Path(record[name]).is_file() and Path(record[name]).stat().st_size > 0
        for record in hands.values()
        for name in required
    )


def movable_urdf_joint_names(path: Path, expected: int = 22) -> list[str]:
    root = ET.parse(path).getroot()
    names = [
        joint.get("name") for joint in root.findall("joint") if joint.get("type") not in ("fixed", None)
    ]
    if len(names) != expected or any(not name for name in names):
        raise ValueError(f"local planning URDF must have {expected} movable joints: {names}")
    return names


def motion_planning_frame_ids(resolved: dict) -> list[str]:
    """Return hand-present frames in sampled source-video order."""
    if resolved.get("schema_version") != 2 or resolved.get("input_mode") not in ACCEPTED_INPUT_MODES:
        raise ValueError(
            "Stage 8 requires resolved video input schema 2, one of " + ", ".join(ACCEPTED_INPUT_MODES)
        )
    frames = resolved.get("frames")
    if not isinstance(frames, list):
        raise ValueError("resolved video input frames must be a list")
    frame_ids = [str(frame.get("frame_id", "")) for frame in frames]
    source_indices = [frame.get("source_frame_index") for frame in frames]
    if len(frame_ids) < 2:
        raise ValueError("Stage 8 requires at least two hand-present sampled frames")
    if len(set(frame_ids)) != len(frame_ids):
        raise ValueError("resolved video input has duplicate frame ids")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in source_indices) or any(
        right <= left for left, right in itertools.pairwise(source_indices)
    ):
        raise ValueError("resolved frames must have strictly increasing source_frame_index")
    return frame_ids


def load_ordered_keyframes(cfg, resolved: dict, frame_ids: list[str]) -> tuple[list[dict], dict]:
    manifest = json.loads(Path(cfg.manifest_path).read_text())
    by_sample = {row["sample_id"]: row for row in manifest}
    resolved_by_frame = {str(frame["frame_id"]): frame for frame in resolved["frames"]}
    if len(resolved_by_frame) != len(resolved["frames"]):
        raise ValueError("resolved video input has duplicate frame ids")
    if len(frame_ids) < 2:
        raise ValueError("Stage 8 requires at least two planned keyframes")
    missing = [frame_id for frame_id in frame_ids if frame_id not in by_sample]
    if missing:
        raise KeyError(f"resolved frames are absent from samples.json: {missing}")

    keyframes = []
    common: dict = {}
    for frame_id in frame_ids:
        row = by_sample[frame_id]
        stage7_dir = Path(
            layout.sample_dir(cfg.out_root, layout.STAGE_DEX_RETARGET, row["category"], row["sample_id"])
        )
        marker_path = stage7_dir / "result.json"
        if not marker_path.is_file():
            raise FileNotFoundError(f"{row['key']}: missing Stage 7 marker: {marker_path}")
        marker = json.loads(marker_path.read_text())
        result_path = Path(marker["result_npz"])
        object_scene_path = Path(marker["scene_camera_glb"])
        if not result_path.is_file() or not object_scene_path.is_file():
            raise FileNotFoundError(f"{row['key']}: incomplete Stage 7 result or camera scene")
        with np.load(result_path, allow_pickle=False) as data:
            if int(np.asarray(data["schema_version"]).item()) != 4:
                raise RuntimeError(f"{row['key']}: stale Stage 7 schema")
            robot_hand = str(np.asarray(data["robot_hand"]).item())
            qpos = np.asarray(data["qpos"], dtype=np.float64)
            side = np.asarray(data["side"]).astype(str)
            hand_indices = np.asarray(data["hand_index"]).astype(int)
            normalization_mode = str(np.asarray(data["normalization_mode"]).item())
            output_scene_scale = float(np.asarray(data["output_scene_scale"]).item())
            robot_scale_from_solver = float(np.asarray(data["robot_scale_from_solver"]).item())
            profile = get_profile(robot_hand)  # rejects unknown hands
            if (
                qpos.ndim != 2
                or qpos.shape[1] != profile.nq
                or side.shape != (qpos.shape[0],)
                or qpos.shape[0] not in (1, 2)
                or len(set(side.tolist())) != len(side)
                or not set(side.tolist()).issubset({"right", "left"})
            ):
                raise ValueError(
                    f"{row['key']}: expected one {profile.nq}-wide row per "
                    f"present {profile.name} side, got qpos={qpos.shape}, "
                    f"side={side.tolist()}"
                )
            if (
                normalization_mode != "native_robot_scale"
                or not np.isclose(output_scene_scale, 1.0, rtol=0.0, atol=1e-12)
                or not np.isclose(robot_scale_from_solver, 1.0, rtol=0.0, atol=1e-12)
            ):
                raise ValueError(f"{row['key']}: invalid native-size Stage 7 contract")
            joint_names_by_side = {}
            for hand_side in side.tolist():
                joint_names = np.asarray(data[f"joint_names_{hand_side}"]).astype(str).tolist()
                if joint_names != list(profile.joint_names(hand_side)):
                    raise ValueError(
                        f"{row['key']}: invalid {hand_side} {profile.name} joints {joint_names}"
                    )
                joint_names_by_side[hand_side] = joint_names

        values = {
            "robot_hand": robot_hand,
            "normalization_mode": normalization_mode,
            "robot_scale_from_solver": robot_scale_from_solver,
        }
        if not common:
            common = values
        elif values != common:
            raise ValueError(f"Stage 7 hand identity/order changed at {row['key']}: {values} != {common}")
        resolved_frame = resolved_by_frame[frame_id]
        keyframes.append(
            {
                "sample_key": row["key"],
                "frame_id": frame_id,
                "source_frame_index": int(resolved_frame["source_frame_index"]),
                "source_timestamp_s": float(resolved_frame["timestamp_s"]),
                "sides": side.tolist(),
                "hand_indices": hand_indices.tolist(),
                "stage7_marker": str(marker_path),
                "stage7_result": str(result_path),
                "stage7_object_scene": str(object_scene_path),
                "record_json": row.get("record_json"),
            }
        )
    return keyframes, common


def _resolve_path(value: str, parent: Path) -> Path:
    path = Path(os.path.expanduser(str(value)))
    if not path.is_absolute():
        path = parent / path
    return path.resolve()


def input_fingerprint(
    resolved_path: Path,
    hyper_path: Path,
    planner_script: Path,
    planner_support_script: Path,
    shadow_convert_script: Path,
    robot_urdfs: dict,
    curobo_python: Path,
    curobo_source: dict,
    keyframes: list[dict],
    robot_hand: str = "shadow",
) -> str:
    payload = {
        "schema_version": 4,
        "robot_hand": robot_hand,
        "resolved_input_sha256": file_sha256(resolved_path),
        "hyper_sha256": file_sha256(hyper_path),
        "stage8_bridge_sha256": file_sha256(__file__),
        "shadow_convert_sha256": file_sha256(shadow_convert_script),
        "motion_planner_script_sha256": file_sha256(planner_script),
        "motion_planner_support_sha256": file_sha256(planner_support_script),
        "curobo_python": str(curobo_python),
        "curobo_source": curobo_source,
        "robot_urdf_sha256": {side: file_sha256(path) for side, path in sorted(robot_urdfs.items())},
        "keyframes": [
            {
                "sample_key": row["sample_key"],
                "source_frame_index": row["source_frame_index"],
                "stage7_marker_sha256": file_sha256(row["stage7_marker"]),
                "stage7_result_sha256": file_sha256(row["stage7_result"]),
                "stage7_object_scene_sha256": file_sha256(row["stage7_object_scene"]),
                "record_json_sha256": (
                    file_sha256(row["record_json"])
                    if row.get("record_json") and Path(row["record_json"]).is_file()
                    else None
                ),
            }
            for row in keyframes
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_trajectory(path: Path, keyframes: list[dict], fingerprint: str, hyper: dict) -> dict:
    expected_qpos = np.asarray([row["qpos"] for row in keyframes], np.float64)
    with np.load(path, allow_pickle=False) as data:
        if int(np.asarray(data["schema_version"]).item()) != 4:
            raise RuntimeError("Stage 8 timestamped trajectory schema must be 4")
        if (
            not bool(np.asarray(data["ordered_required_waypoints"]).item())
            or not bool(np.asarray(data["source_timestamps_used"]).item())
            or str(np.asarray(data["waypoint_timing_mode"]).item()) != "exact_state_index"
            or not bool(np.asarray(data["waypoint_arrival_times_constrained"]).item())
            or bool(np.asarray(data["task_events_used"]).item())
        ):
            raise RuntimeError("Stage 8 trajectory violated timestamped waypoint semantics")
        planning_dt_s = float(np.asarray(data["planning_dt_s"]).item())
        if not np.isfinite(planning_dt_s) or planning_dt_s <= 0.0:
            raise RuntimeError(f"invalid Stage 8 planning dt {planning_dt_s}")
        stored_fingerprint = str(np.asarray(data["input_fingerprint"]).item())
        qpos = np.asarray(data["qpos"], np.float64)
        keyframe_indices = np.asarray(data["keyframe_indices"], np.int64)
        timestamps = np.asarray(data["timestamps_s"], np.float64)
        if stored_fingerprint != fingerprint:
            raise RuntimeError("Stage 8 planner returned the wrong fingerprint")
        if qpos.ndim != 2 or qpos.shape[1] != expected_qpos.shape[1] or len(qpos) < len(keyframes):
            raise ValueError(f"invalid Stage 8 qpos trajectory shape {qpos.shape}")
        if keyframe_indices.shape != (len(keyframes),):
            raise ValueError(f"invalid keyframe index shape {keyframe_indices.shape}")
        if timestamps.shape != (len(qpos),) or not np.all(np.diff(timestamps) > 0):
            raise ValueError("Stage 8 timestamps must be strictly increasing")
        if not np.isfinite(qpos).all():
            raise ValueError("Stage 8 trajectory contains non-finite qpos")

    source_offsets = np.asarray([row["source_timestamp_s"] for row in keyframes], np.float64)
    source_offsets = source_offsets - source_offsets[0]
    keyframe_time_error = np.abs(timestamps[keyframe_indices] - source_offsets)
    if keyframe_time_error.max() > 1e-6:
        raise RuntimeError(
            "Stage 8 keyframes are not reached at their source timestamps: "
            f"max error {keyframe_time_error.max():.3e}s"
        )
    actual = qpos[keyframe_indices]
    position_error = np.linalg.norm(actual[:, :3] - expected_qpos[:, :3], axis=1)
    joint_error = np.max(np.abs(actual[:, 7:] - expected_qpos[:, 7:]), axis=1)
    orientation_error = []
    from scipy.spatial.transform import Rotation

    for expected, value in zip(expected_qpos, actual):
        left = Rotation.from_quat(expected[[4, 5, 6, 3]])
        right = Rotation.from_quat(value[[4, 5, 6, 3]])
        orientation_error.append(float(np.degrees((left.inv() * right).magnitude())))
    # Per-axis planner bands -> admissible norm / geodesic maxima (sqrt(3))
    # with the planner's hinge slack; mirrors plan_stage7_sequence.py.
    band_slack = float(hyper["waypoint_band_slack"])
    position_tolerance = (
        float(hyper["global_waypoint_root_position_tolerance_m"]) * np.sqrt(3.0) * band_slack
    )
    orientation_tolerance_deg = (
        float(np.degrees(hyper["global_waypoint_root_orientation_tolerance_rad"]))
        * np.sqrt(3.0)
        * band_slack
    )
    joint_tolerance = float(hyper["global_waypoint_finger_tolerance_rad"]) * band_slack
    metrics = {
        "trajectory_steps": len(qpos),
        "duration_s": float(timestamps[-1]),
        "source_duration_s": float(source_offsets[-1]),
        "planning_dt_s": planning_dt_s,
        "keyframe_time_error_max_s": float(keyframe_time_error.max()),
        "keyframe_root_position_error_max_m": float(position_error.max()),
        "keyframe_root_orientation_error_max_deg": max(orientation_error),
        "keyframe_joint_error_max_rad": float(joint_error.max()),
        "waypoint_root_position_tolerance_m": position_tolerance,
        "waypoint_root_orientation_tolerance_deg": orientation_tolerance_deg,
        "waypoint_finger_tolerance_rad": joint_tolerance,
    }
    if (
        metrics["keyframe_root_position_error_max_m"] > position_tolerance
        or metrics["keyframe_root_orientation_error_max_deg"] > orientation_tolerance_deg
        or metrics["keyframe_joint_error_max_rad"] > joint_tolerance
    ):
        raise RuntimeError(f"Stage 8 missed an ordered waypoint: {metrics}")
    return metrics


def synchronize_trajectories(
    converted_request: dict,
    hand_results: dict,
    keyframes: list[dict],
    fingerprint: str,
    output_path: Path,
    sample_period_s: float,
) -> tuple[list[dict], dict]:
    if not np.isfinite(sample_period_s) or sample_period_s <= 0.0:
        raise ValueError(f"invalid Stage 8 sample period {sample_period_s}")

    stage_count = len(keyframes)
    profile = get_profile(str(converted_request.get("robot_hand", "shadow")))
    width = profile.planner_nq  # 29 for the Shadow, 19 for the XHand
    side_chunks: dict[str, list[np.ndarray]] = {}
    for side in ("right", "left"):
        hand = converted_request["hands"][side]
        stages = hand["stages"]
        if len(stages) != stage_count:
            raise ValueError(f"{side} Stage 8 stage count changed")
        if side not in hand_results:
            inactive = np.asarray(hand["inactive_qpos"], np.float64)
            if inactive.shape != (width,) or not np.isfinite(inactive).all():
                raise ValueError(f"invalid inactive {side} qpos")
            side_chunks[side] = [inactive[None].copy() for _ in stages]
            continue

        trajectory_path = Path(hand_results[side]["trajectory_npz"])
        with np.load(trajectory_path, allow_pickle=False) as data:
            qpos = np.asarray(data["qpos"], np.float64)
            timestamps = np.asarray(data["timestamps_s"], np.float64)
            waypoint_indices = np.asarray(data["keyframe_indices"], np.int64)
        if (
            qpos.ndim != 2
            or qpos.shape[1] != width
            or timestamps.shape != (len(qpos),)
            or waypoint_indices.shape != (len(hand["keyframes"]),)
        ):
            raise ValueError(f"invalid {side} trajectory synchronization inputs")
        if len(timestamps) > 1 and not np.allclose(
            np.diff(timestamps), sample_period_s, rtol=0.0, atol=1e-9
        ):
            raise ValueError(f"{side} trajectory does not use the configured rate")

        chunks = []
        for index, stage in enumerate(stages):
            start_waypoint = 0 if index == 0 else int(stages[index - 1]["goal_waypoint_index"])
            goal_waypoint = int(stage["goal_waypoint_index"])
            if not 0 <= start_waypoint <= goal_waypoint < len(waypoint_indices):
                raise ValueError(
                    f"invalid {side} stage {index} waypoint interval {start_waypoint}->{goal_waypoint}"
                )
            start_sample = int(waypoint_indices[start_waypoint])
            goal_sample = int(waypoint_indices[goal_waypoint])
            if not 0 <= start_sample <= goal_sample < len(qpos):
                raise ValueError(
                    f"invalid {side} stage {index} trajectory interval {start_sample}->{goal_sample}"
                )
            chunks.append(qpos[start_sample : goal_sample + 1].copy())
        side_chunks[side] = chunks

    synchronized = {"right": [], "left": []}
    hold_masks = {"right": [], "left": []}
    stage_indices = []
    endpoint_indices = []
    stage_timing = []
    state_count = 0
    for index, frame in enumerate(keyframes):
        counts = {side: len(side_chunks[side][index]) for side in ("right", "left")}
        synchronized_count = max(counts.values())
        if synchronized_count < 1:
            raise RuntimeError(f"empty synchronized Stage 8 stage {index}")
        for side in ("right", "left"):
            values = side_chunks[side][index]
            padding = synchronized_count - len(values)
            if padding:
                values = np.concatenate(
                    (
                        values,
                        np.repeat(values[-1:], padding, axis=0),
                    ),
                    axis=0,
                )
            held = np.arange(synchronized_count) >= counts[side]
            if side not in hand_results:
                held[:] = True
            if index:
                values = values[1:]
                held = held[1:]
            synchronized[side].append(values)
            hold_masks[side].append(held)
        appended = synchronized_count if index == 0 else synchronized_count - 1
        stage_indices.append(np.full(appended, index, np.int32))
        state_count += appended
        endpoint_indices.append(state_count - 1)
        durations = {side: (counts[side] - 1) * sample_period_s for side in ("right", "left")}
        stage_timing.append(
            {
                "stage_index": index,
                "frame_id": frame["frame_id"],
                "right_duration_s": durations["right"],
                "left_duration_s": durations["left"],
                "synchronized_duration_s": max(durations.values()),
                "shorter_hand_policy": "hold_goal_until_stage_barrier",
            }
        )

    right_qpos = np.concatenate(synchronized["right"], axis=0)
    left_qpos = np.concatenate(synchronized["left"], axis=0)
    right_hold = np.concatenate(hold_masks["right"], axis=0)
    left_hold = np.concatenate(hold_masks["left"], axis=0)
    stages = np.concatenate(stage_indices)
    endpoints = np.asarray(endpoint_indices, np.int32)
    timestamps = np.arange(state_count, dtype=np.float64) * sample_period_s
    if (
        right_qpos.shape != (state_count, width)
        or left_qpos.shape != (state_count, width)
        or right_hold.shape != (state_count,)
        or left_hold.shape != (state_count,)
        or stages.shape != (state_count,)
        or endpoints.shape != (stage_count,)
        or not np.isfinite(right_qpos).all()
        or not np.isfinite(left_qpos).all()
    ):
        raise RuntimeError("invalid synchronized Stage 8 trajectory")

    atomic_npz(
        output_path,
        schema_version=np.asarray(1, np.int32),
        sequence_id=np.asarray(converted_request["sequence_id"]),
        robot_hand=np.asarray(profile.name),
        sample_period_s=np.asarray(sample_period_s, np.float64),
        timestamps_s=timestamps,
        stage_indices=stages,
        stage_endpoint_indices=endpoints,
        frame_ids=np.asarray([row["frame_id"] for row in keyframes]),
        right_qpos=right_qpos,
        left_qpos=left_qpos,
        right_hold_mask=right_hold,
        left_hold_mask=left_hold,
        right_active=np.asarray(bool(converted_request["hands"]["right"]["active"])),
        left_active=np.asarray(bool(converted_request["hands"]["left"]["active"])),
        right_hand_present_by_stage=np.asarray(
            [bool(stage["hand_present"]) for stage in converted_request["hands"]["right"]["stages"]]
        ),
        left_hand_present_by_stage=np.asarray(
            [bool(stage["hand_present"]) for stage in converted_request["hands"]["left"]["stages"]]
        ),
        right_joint_names=np.asarray(converted_request["hands"]["right"]["joint_names"]),
        left_joint_names=np.asarray(converted_request["hands"]["left"]["joint_names"]),
        right_source_trajectory=np.asarray(hand_results.get("right", {}).get("trajectory_npz", "")),
        left_source_trajectory=np.asarray(hand_results.get("left", {}).get("trajectory_npz", "")),
        input_fingerprint=np.asarray(fingerprint),
    )
    metrics = {
        "trajectory_steps": state_count,
        "duration_s": float(timestamps[-1]),
        "sample_period_s": sample_period_s,
        "adjacent_transition_count": max(0, stage_count - 1),
        "right_active": bool(converted_request["hands"]["right"]["active"]),
        "left_active": bool(converted_request["hands"]["left"]["active"]),
        "right_hold_steps": int(right_hold.sum()),
        "left_hold_steps": int(left_hold.sum()),
    }
    return stage_timing, metrics


def rebuild_report(cfg) -> Path:
    root = Path(cfg.out_root) / layout.STAGE_MOTION_PLAN
    records = []
    if root.is_dir():
        for path in sorted(root.glob("*/result.json")):
            records.append(json.loads(path.read_text()))
    report_path = root / "report.json"
    atomic_json(
        report_path,
        {
            "schema_version": 1,
            "sequences": records,
        },
    )
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--hyper", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hyper_path = Path(args.hyper).resolve()
    hyper = yaml.safe_load(hyper_path.read_text())
    if hyper.get("schema_version") != 2:
        raise ValueError("motion planning hyper schema_version must be 2")

    resolved_path = Path(cfg.out_root) / "scene_input_resolved.json"
    if not resolved_path.is_file():
        raise FileNotFoundError("Stage 8 is sequence-level and requires scene_input_resolved.json")
    resolved = json.loads(resolved_path.read_text())
    sequence_id = str(resolved.get("sequence_id", "")).strip()
    if not SEQUENCE_ID_RE.fullmatch(sequence_id):
        raise ValueError(f"sequence_id must match {SEQUENCE_ID_RE.pattern}: {sequence_id!r}")
    frame_ids = motion_planning_frame_ids(resolved)
    keyframes, common = load_ordered_keyframes(cfg, resolved, frame_ids)

    motion_root = Path(cfg.omnihoi_motion_root).expanduser().absolute()
    planner_script = motion_root / "scripts" / "plan_stage7_sequence.py"
    planner_support_script = motion_root / "scripts" / "global_waypoint_cost.py"
    curobo_python = Path(cfg.curobo_python).expanduser().absolute()
    for path in (planner_script, planner_support_script):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not curobo_python.is_file():
        raise FileNotFoundError(curobo_python)
    curobo_source = git_identity(motion_root / "third_party" / "curobo")
    shadow_convert_script = Path(__file__).with_name("shadow_convert.py")
    if not shadow_convert_script.is_file():
        raise FileNotFoundError(shadow_convert_script)
    # The hand is whatever Stage 7 produced in this OUT_ROOT (one hand per root).
    profile = get_profile(str(common["robot_hand"]))
    robot_urdfs = {
        side: profile.planner_urdf(
            side,
            rl_root=Path(cfg.omnihoi_rl_root).expanduser().absolute(),
            asset_root=getattr(cfg, profile.asset_root_attribute, None),
        )
        for side in ("right", "left")
    }
    for path in robot_urdfs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    robot_urdf = robot_urdfs["right"]
    local_joint_names = movable_urdf_joint_names(robot_urdf, len(profile.planner_joint_order))
    if tuple(local_joint_names) != profile.planner_joint_names("right"):
        raise ValueError(
            f"{profile.name} planning URDF joint order {local_joint_names} "
            f"differs from the Stage 7 export order"
        )

    fingerprint = input_fingerprint(
        resolved_path,
        hyper_path,
        planner_script,
        planner_support_script,
        shadow_convert_script,
        robot_urdfs,
        curobo_python,
        curobo_source,
        keyframes,
        profile.name,
    )
    # One directory per keyframe selection, not per sequence: re-sampling the
    # same video a different way plans a different trajectory, and both are
    # worth keeping. Two selections that pick the same frames share a directory
    # because they are the same plan.
    selection = layout.selection_id(resolved)
    output_dir = Path(layout.motion_sequence_dir(cfg.out_root, sequence_id, selection))
    marker_path = output_dir / "result.json"
    if not args.force and marker_current(marker_path, fingerprint, profile.name):
        report_path = rebuild_report(cfg)
        print(f"[motion_plan] {sequence_id} [{selection}] current; report -> {report_path}", flush=True)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    marker_path.unlink(missing_ok=True)
    raw_request_path = output_dir / "stage7_shadow_keyframes.json"
    request_path = output_dir / "keyframes.json"
    resolved_camera = resolved.get("camera") or {}
    raw_request = {
        "schema_version": 4,
        "sequence_id": sequence_id,
        "selection_id": selection,
        "robot_hand": profile.name,
        "resolved_input": str(resolved_path),
        "local_joint_names": local_joint_names,
        "robot_urdf": str(robot_urdf),
        "robot_urdfs": {side: str(path) for side, path in robot_urdfs.items()},
        "curobo_source": curobo_source,
        "input_fingerprint": fingerprint,
        "sampled_frame_order": frame_ids,
        "adjacent_transition_count": len(frame_ids) - 1,
        "camera_extrinsics_R_cv": resolved_camera.get("extrinsics_R_cv"),
        "camera_extrinsics_t_cv": resolved_camera.get("extrinsics_t_cv"),
        "frames": keyframes,
    }
    atomic_json(raw_request_path, raw_request)
    project_root = Path(__file__).resolve().parents[3]
    convert_command = [
        conda_python(cfg.conda_sh, cfg.wuji_retarget_env),
        "-m",
        "omnihoi.stage_motion_plan.shadow_convert",
        "--input",
        str(raw_request_path),
        "--output",
        str(request_path),
    ]
    convert_environment = os.environ.copy()
    convert_environment["PYTHONPATH"] = str(project_root / "src")
    print("$ " + " ".join(shlex.quote(part) for part in convert_command), flush=True)
    subprocess.run(convert_command, cwd=project_root, env=convert_environment, check=True)
    converted_request = json.loads(request_path.read_text())
    standard_urdf = Path(converted_request["standard_robot_urdf"])
    if not standard_urdf.is_file():
        raise FileNotFoundError(standard_urdf)
    hand_results = {}
    for side in ("right", "left"):
        hand = converted_request["hands"][side]
        if not hand["active"]:
            continue
        side_dir = output_dir / side
        side_dir.mkdir(parents=True, exist_ok=True)
        side_request_path = side_dir / "planner_request.json"
        side_request = {
            "schema_version": 3,
            "sequence_id": f"{sequence_id}:{side}",
            "robot_hand": profile.name,
            "side": side,
            "joint_names": hand["joint_names"],
            "planner_joint_names": hand["planner_joint_names"],
            "robot_urdf": hand["robot_urdf"],
            "planner_base_link": hand.get("planner_base_link", profile.planner_base_link),
            "mirror_output_x": hand["mirror_output_x"],
            "curobo_source": curobo_source,
            "input_fingerprint": fingerprint,
            "keyframes": hand["keyframes"],
        }
        atomic_json(side_request_path, side_request)
        command = [
            str(curobo_python),
            str(planner_script),
            "--input",
            str(side_request_path),
            "--hyper",
            str(hyper_path),
            "--out",
            str(side_dir),
        ]
        environment = os.environ.copy()
        print("$ " + " ".join(shlex.quote(part) for part in command), flush=True)
        subprocess.run(command, cwd=motion_root, env=environment, check=True)

        trajectory_path = side_dir / "trajectory.npz"
        planner_report_path = side_dir / "planner_result.json"
        if not planner_report_path.is_file():
            raise FileNotFoundError(planner_report_path)
        planner_report = json.loads(planner_report_path.read_text())
        contract = planner_report.get("global_waypoint_contract") or {}
        if (
            planner_report.get("schema_version") != 4
            or planner_report.get("planner") != "curobo_global_ordered_waypoint_trajopt"
            or not contract.get("ordered_required_waypoints")
            or contract.get("source_timestamps_used") is not True
            or contract.get("waypoint_timing_mode") != "exact_state_index"
            or contract.get("waypoint_arrival_times_constrained") is not True
            or contract.get("task_events_used") is not False
        ):
            raise RuntimeError(
                f"cuRobo {side} returned a non-timestamped waypoint contract: {planner_report}"
            )
        if not planner_report.get("success"):
            raise RuntimeError(f"cuRobo {side} planner failed: {planner_report}")
        validation = validate_trajectory(trajectory_path, hand["keyframes"], fingerprint, hyper)

        proxy_urdf = Path(planner_report["artifacts"]["proxy_urdf"])
        qpos_path = Path(planner_report["artifacts"]["trajectory_qpos_npy"])
        optimizer_states_path = Path(planner_report["artifacts"]["optimizer_states_npz"])
        if not optimizer_states_path.is_file():
            raise FileNotFoundError(optimizer_states_path)
        hand_results[side] = {
            "side": side,
            "joint_names": hand["joint_names"],
            "mirror_planner_x": hand["mirror_output_x"],
            "stages": hand["stages"],
            "planner": planner_report["planner"],
            "world_mode": planner_report["world_mode"],
            "environment_collision_check": planner_report["environment_collision_check"],
            "curobo_environment_collision_check_all_segments": planner_report[
                "curobo_environment_collision_check_all_segments"
            ],
            "collision_sphere_mode": planner_report["collision_sphere_mode"],
            "collision_sphere_count": planner_report["collision_sphere_count"],
            "collision_world": planner_report["collision_world"],
            "metrics": planner_report["metrics"],
            "segments": planner_report["segments"],
            "limitations": planner_report["limitations"],
            "bridge_validation": validation,
            "planner_request_json": str(side_request_path),
            "trajectory_npz": str(trajectory_path),
            "trajectory_qpos_npy": str(qpos_path),
            "optimizer_states_npz": str(optimizer_states_path),
            "planner_report_json": str(planner_report_path),
            "proxy_urdf": str(proxy_urdf),
        }

    if not hand_results:
        raise RuntimeError(f"Stage 8 has no {profile.name} hand trajectory to plan")
    world_modes = {record["world_mode"] for record in hand_results.values()}
    if len(world_modes) != 1:
        raise RuntimeError(f"Stage 8 hands used different collision modes: {world_modes}")
    world_mode = next(iter(world_modes))

    planning_periods = {
        float(record["bridge_validation"]["planning_dt_s"]) for record in hand_results.values()
    }
    if len(planning_periods) != 1:
        raise RuntimeError(f"Stage 8 hands planned on different time grids: {planning_periods}")
    sample_period_s = next(iter(planning_periods))
    synchronized_path = output_dir / "synchronized_trajectory.npz"
    stage_timing, synchronized_metrics = synchronize_trajectories(
        converted_request, hand_results, keyframes, fingerprint, synchronized_path, sample_period_s
    )

    marker = {
        "schema_version": 8,
        "sequence_id": sequence_id,
        "selection_id": selection,
        "sampling": {
            key: value
            for key, value in (resolved.get("sampling") or {}).items()
            if key not in ("motion_signal", "hands")
        },
        "frame_ids": [row["frame_id"] for row in keyframes],
        "sampled_frame_order": frame_ids,
        "sampled_source_frame_indices": [row["source_frame_index"] for row in keyframes],
        "stage_count": len(keyframes),
        "adjacent_transition_count": len(keyframes) - 1,
        "initial_state": "first_sampled_keyframe",
        "robot_hand": profile.name,
        "input_fingerprint": fingerprint,
        "planner": "curobo_global_ordered_waypoint_trajopt",
        "global_waypoint_count": len(keyframes),
        "all_keyframes_single_global_solve": True,
        "source_timestamps_used_for_planning": True,
        "waypoint_timing_mode": "exact_state_index",
        "waypoint_arrival_times_constrained": True,
        "planning_dt_s": sample_period_s,
        "task_events_used_for_planning": False,
        "world_mode": world_mode,
        "environment_collision_check": world_mode == "static_collision",
        "self_collision_check": False,
        "attached_object_model": False,
        "limitations": planner_report["limitations"],
        "stage_timing": stage_timing,
        "wrist_folding_diagnostics": (converted_request["wrist_folding_diagnostics"]),
        "raw_stage7_request_json": str(raw_request_path),
        "request_json": str(request_path),
        "synchronized_trajectory_npz": str(synchronized_path),
        "synchronized_metrics": synchronized_metrics,
        "hands": hand_results,
    }
    atomic_json(marker_path, marker)
    report_path = rebuild_report(cfg)
    summary = ", ".join(
        f"{side}={record['bridge_validation']['trajectory_steps']} steps"
        for side, record in hand_results.items()
    )
    print(f"[motion_plan] committed {sequence_id} [{selection}]: {summary} -> {marker_path}", flush=True)
    print(f"[motion_plan] report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
