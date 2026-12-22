"""Convert Stage 7 robot hands into local floating-hand waypoint chains.

Shadow: the 31-wide Stage 7 qpos carries two wrist joints (WRJ2/WRJ1) that the
planner does not model; they are folded into the floating root by re-rooting
the hand at the palm of the local (wrist-free, right-hand) URDF, and the left
hand is expressed as a mirror image of that right model.  XHand: the 19-wide
qpos has no wrist joints and Stage 7's root frame (``hand_base``) is already
the planning root of the per-side URDF, so the conversion is a pass-through
(plus the same forward-kinematics check against Stage 7's link poses) and the
left side is planned with its own left model.  Which of the two applies is
decided by the hand profile in :mod:`omnihoi.robot_hand`.
"""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from omnihoi.robot_hand import ReplayHandProfile, get_profile


MIRROR_X = np.diag([-1.0, 1.0, 1.0])
BODY_POSITION_TOLERANCE_M = 2e-4


def materialize_standard_urdf(source: Path, output: Path) -> None:
    """Copy the native-size URDF while making mesh references self-contained."""
    tree = ET.parse(source)
    root = tree.getroot()
    for element in root.iter("mesh"):
        filename = Path(element.attrib["filename"])
        if not filename.is_absolute():
            element.set("filename", str((source.parent / filename).resolve()))
    output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output, encoding="utf-8", xml_declaration=True)


def _normalize(quaternion: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("zero quaternion")
    return quaternion / norm


def _multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = _normalize(np.asarray(left, dtype=np.float64))
    right = _normalize(np.asarray(right, dtype=np.float64))
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return _normalize(
        np.stack(
            (
                lw * rw - lx * rx - ly * ry - lz * rz,
                lw * rx + lx * rw + ly * rz - lz * ry,
                lw * ry - lx * rz + ly * rw + lz * rx,
                lw * rz + lx * ry - ly * rx + lz * rw,
            ),
            axis=-1,
        )
    )


def _conjugate(quaternion: np.ndarray) -> np.ndarray:
    result = np.asarray(quaternion, dtype=np.float64).copy()
    result[..., 1:] *= -1.0
    return result


def _quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = _normalize(quaternion)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(matrix).as_quat()
    return _normalize(np.array([q[3], q[0], q[1], q[2]]))


def _angle(left: np.ndarray, right: np.ndarray) -> float:
    relative = _multiply(_conjugate(left), right)
    scalar = float(np.clip(abs(relative[0]), 0.0, 1.0))
    return 2.0 * float(np.arccos(scalar))


def _urdf_child_pose(urdf_path: Path, child_name: str) -> tuple[np.ndarray, np.ndarray]:
    root = ET.parse(urdf_path).getroot()
    for joint in root.findall("joint"):
        if joint.find("child").get("link") != child_name:
            continue
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        rotation = Rotation.from_euler("xyz", rpy).as_matrix()
        return xyz, _matrix_to_quat(rotation)
    raise ValueError(f"URDF has no joint whose child is {child_name!r}")


def _mirror_pose(position: np.ndarray, quaternion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return MIRROR_X @ position, _matrix_to_quat(MIRROR_X @ _quat_to_matrix(quaternion) @ MIRROR_X)


def _apply_camera_transform(
    rotation: np.ndarray,
    translation: np.ndarray,
    qpos_rows: np.ndarray,
    root_pose: np.ndarray,
    link_poses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rigidly move world-frame Stage 7 poses into the camera frame."""
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if rotation.shape == (9,):
        rotation = rotation.reshape(3, 3)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError(f"invalid camera extrinsics {rotation.shape}/{translation.shape}")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9) or not np.allclose(
        np.linalg.det(rotation), 1.0, atol=1e-9
    ):
        raise ValueError("camera extrinsics rotation is not a valid rotation")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    camera_rotation = Rotation.from_matrix(rotation)
    transformed_qpos = np.asarray(qpos_rows, dtype=np.float64).copy()
    for row in transformed_qpos:
        world_rotation = Rotation.from_quat(row[[4, 5, 6, 3]])
        row[:3] = rotation @ row[:3] + translation
        row[3:7] = (camera_rotation * world_rotation).as_quat()[[3, 0, 1, 2]]
    transformed_root = root_pose.copy()
    transformed_root[:3, :3] = rotation @ root_pose[:3, :3]
    transformed_root[:3, 3] = rotation @ root_pose[:3, 3] + translation
    transformed_links = transform @ link_poses
    return transformed_qpos, transformed_root, transformed_links


class LocalHand:
    """The wrist-free planning model of one side: URDF, MuJoCo model, palm offset."""

    def __init__(
        self, profile: ReplayHandProfile, side: str, source_urdf: Path, standard_urdf: Path
    ) -> None:
        self.profile = profile
        self.side = side
        self.source_urdf = source_urdf
        self.standard_urdf = standard_urdf
        materialize_standard_urdf(source_urdf, standard_urdf)
        self.model = mujoco.MjModel.from_xml_path(str(standard_urdf))
        expected = len(profile.planner_joint_order)
        if self.model.nq != expected:
            raise ValueError(f"local {profile.name} URDF nq={self.model.nq}, expected {expected}")
        self.palm_position, self.palm_quaternion = _urdf_child_pose(standard_urdf, profile.local_palm_link)
        # Model side: a mirrored profile keeps one right model for both sides.
        self.model_side = "right" if profile.mirror_left else side
        self.mirrored = profile.mirror_left and side == "left"


def convert_hand(
    row: dict,
    side: str,
    local: LocalHand,
    camera_rotation: np.ndarray | None = None,
    camera_translation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], dict] | None:
    profile = local.profile
    with np.load(row["stage7_result"], allow_pickle=False) as source:
        sides = np.asarray(source["side"]).astype(str)
        matches = np.flatnonzero(sides == side)
        if len(matches) == 0:
            return None
        if len(matches) != 1:
            raise ValueError(f"{row['sample_key']}: multiple {side} hands")
        source_row = int(matches[0])
        qpos_rows = np.asarray(source["qpos"], dtype=np.float64)
        source_names = tuple(np.asarray(source[f"joint_names_{side}"]).astype(str).tolist())
        link_names = tuple(np.asarray(source["kinematic_link_names"]).astype(str).tolist())
        link_poses = np.asarray(source["kinematic_link_poses_cam"], dtype=np.float64)[source_row]
        root_pose = np.asarray(source["root_pose_cam"], dtype=np.float64)[source_row]
    if camera_rotation is not None:
        if camera_translation is None:
            raise ValueError("camera extrinsics translation is missing")
        qpos_rows, root_pose, link_poses = _apply_camera_transform(
            camera_rotation,
            camera_translation,
            qpos_rows,
            root_pose,
            link_poses,
        )
    if link_poses.shape != (len(link_names), 4, 4):
        raise ValueError(f"{row['sample_key']}: invalid Stage7 link poses {link_poses.shape}")
    target_by_name = dict(zip(link_names, link_poses, strict=True))
    if profile.stage7_palm_link not in target_by_name:
        raise ValueError(f"{row['sample_key']}: Stage7 link poses have no {profile.stage7_palm_link!r}")

    expected_names = profile.joint_names(side)
    if source_names != expected_names:
        raise ValueError(f"{row['sample_key']}: {side} Stage7 joint order mismatch")
    source_qpos = qpos_rows[source_row]
    if source_qpos.shape != (profile.nq,):
        raise ValueError(f"each {profile.name} hand qpos must have width {profile.nq}")
    if (
        np.linalg.norm(source_qpos[:3] - root_pose[:3, 3]) > 1e-9
        or _angle(source_qpos[3:7], _matrix_to_quat(root_pose[:3, :3])) > 1e-9
    ):
        raise ValueError(f"{row['sample_key']}: Stage7 root pose/qpos mismatch")
    source_by_name = dict(zip(source_names, source_qpos[7:], strict=True))
    side_planner_names = tuple(profile.prefix[side] + name for name in profile.planner_joint_order)
    finger_qpos = np.asarray([source_by_name[name] for name in side_planner_names], dtype=np.float64)
    local_data = mujoco.MjData(local.model)
    local_data.qpos[:] = finger_qpos
    mujoco.mj_forward(local.model, local_data)

    if profile.wrist_joints:
        # Fold the wrist: re-root at the palm of the local model.
        target_palm = target_by_name[profile.stage7_palm_link]
        if not local.mirrored:
            side_palm_position = local.palm_position
            side_palm_rotation = _quat_to_matrix(local.palm_quaternion)
        else:
            side_palm_position = MIRROR_X @ local.palm_position
            side_palm_rotation = MIRROR_X @ _quat_to_matrix(local.palm_quaternion) @ MIRROR_X
        root_rotation = target_palm[:3, :3] @ side_palm_rotation.T
        root_quaternion = _matrix_to_quat(root_rotation)
        root_position = target_palm[:3, 3] - root_rotation @ side_palm_position
        stage7_pose_authority = "wuji_kinematic_link_poses_cam"
    else:
        # No wrist: Stage 7's root frame is the planning root of the local model.
        root_rotation = root_pose[:3, :3]
        root_quaternion = _matrix_to_quat(root_rotation)
        root_position = root_pose[:3, 3].copy()
        stage7_pose_authority = "stage7_root_pose_cam"
    actual_qpos = np.concatenate((root_position, root_quaternion, finger_qpos))

    position_errors = []
    rotation_errors = []
    model_prefix = profile.prefix[local.model_side]
    for local_body_id in range(1, local.model.nbody):
        body_name = mujoco.mj_id2name(local.model, mujoco.mjtObj.mjOBJ_BODY, local_body_id)
        link_name = body_name.removeprefix(model_prefix) if model_prefix else body_name
        if link_name not in target_by_name:
            raise ValueError(f"{row['sample_key']}: Stage7 lacks {profile.name} link {link_name!r}")
        local_position = np.asarray(local_data.xpos[local_body_id])
        local_rotation = _quat_to_matrix(local_data.xquat[local_body_id])
        if local.mirrored:
            local_position = MIRROR_X @ local_position
            local_rotation = MIRROR_X @ local_rotation @ MIRROR_X
        expected_position = root_position + root_rotation @ local_position
        expected_quaternion = _matrix_to_quat(root_rotation @ local_rotation)
        target_pose = target_by_name[link_name]
        position_errors.append(float(np.linalg.norm(expected_position - target_pose[:3, 3])))
        rotation_errors.append(_angle(expected_quaternion, _matrix_to_quat(target_pose[:3, :3])))
    diagnostics = {
        "side": side,
        "robot_hand": profile.name,
        "source_qpos_width": int(profile.nq),
        "output_qpos_width": int(profile.planner_nq),
        "folded_joints": list(profile.wrist_joint_names(side)),
        "body_position_error_max_m": max(position_errors),
        "body_orientation_error_max_rad": max(rotation_errors),
        "body_frame_orientation_validation": ("diagnostic_only_wuji_and_planner_urdf_frames_diverge"),
        "body_position_validation_tolerance_m": BODY_POSITION_TOLERANCE_M,
        "stage7_pose_authority": stage7_pose_authority,
    }
    if diagnostics["body_position_error_max_m"] > BODY_POSITION_TOLERANCE_M:
        raise RuntimeError(f"{profile.name} root conversion position mismatch: {diagnostics}")

    output_names = side_planner_names
    if not local.mirrored:
        planner_qpos = actual_qpos.copy()
    else:
        planner_position, planner_quaternion = _mirror_pose(actual_qpos[:3], actual_qpos[3:7])
        planner_qpos = np.concatenate((planner_position, planner_quaternion, finger_qpos))
    return actual_qpos, planner_qpos, output_names, diagnostics


def build_hand_chain(
    side: str,
    frames: list[dict],
    converted_by_frame: dict[str, dict[str, tuple]],
    local: LocalHand,
) -> dict:
    """Build one waypoint per sampled frame, holding through missed detections."""
    profile = local.profile
    actual_names = tuple(profile.prefix[side] + name for name in profile.planner_joint_order)
    planner_names = profile.planner_joint_names(side)
    observed = [
        (index, frame, converted_by_frame[frame["frame_id"]].get(side))
        for index, frame in enumerate(frames)
        if converted_by_frame[frame["frame_id"]].get(side) is not None
    ]
    inactive = np.zeros(profile.planner_nq, dtype=np.float64)
    inactive[3] = 1.0
    common = {
        "schema_version": 2,
        "side": side,
        "joint_names": list(actual_names),
        "planner_joint_names": list(planner_names),
        "robot_urdf": str(local.standard_urdf),
        "planner_base_link": profile.planner_base_link,
        "mirror_output_x": bool(local.mirrored),
    }
    if not observed:
        return {
            **common,
            "active": False,
            "inactive_qpos": inactive.tolist(),
            "keyframes": [],
            "stages": [
                {
                    "stage_index": index,
                    "frame_id": frame["frame_id"],
                    "goal_waypoint_index": 0,
                    "goal_kind": "inactive_side",
                    "hand_present": False,
                }
                for index, frame in enumerate(frames)
            ],
        }

    first_observed_index, first_observed_frame, first_converted = observed[0]
    first_actual, first_planner, _names, _diag = first_converted
    inactive = first_actual.copy()
    waypoints = []
    stages = []
    previous_actual = first_actual
    previous_planner = first_planner
    previous_source_frame = first_observed_frame["frame_id"]
    for frame_index, frame in enumerate(frames):
        frame_id = frame["frame_id"]
        current = converted_by_frame[frame_id].get(side)
        if current is not None:
            actual, planner, _names, _diag = current
            goal_kind = "stage7_pose"
            previous_actual = actual
            previous_planner = planner
            previous_source_frame = frame_id
        elif frame_index < first_observed_index:
            actual = first_actual
            planner = first_planner
            goal_kind = "hold_first_observed_pose"
        else:
            actual = previous_actual
            planner = previous_planner
            goal_kind = "hold_previous_pose"
        waypoints.append(
            {
                "sample_key": f"{side}:{frame_id}",
                "qpos": actual.tolist(),
                "planner_qpos": planner.tolist(),
                "kind": goal_kind,
                "frame_id": frame_id,
                "source_timestamp_s": float(frame["source_timestamp_s"]),
                "source_frame_index": int(frame["source_frame_index"]),
                "pose_source_frame_id": previous_source_frame,
                "record_json": frame.get("record_json"),
            }
        )
        stages.append(
            {
                "stage_index": frame_index,
                "frame_id": frame_id,
                "start_kind": ("initial_sampled_pose" if frame_index == 0 else "previous_sampled_frame"),
                "goal_kind": goal_kind,
                "goal_waypoint_index": frame_index,
                "hand_present": current is not None,
            }
        )
    return {
        **common,
        "active": True,
        "inactive_qpos": inactive.tolist(),
        "keyframes": waypoints,
        "stages": stages,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_path = Path(args.input).expanduser().absolute()
    output_path = Path(args.output).expanduser().absolute()
    source = json.loads(source_path.read_text())
    if source.get("schema_version") != 4:
        raise ValueError("waypoint request must use schema 4")
    profile = get_profile(str(source.get("robot_hand", "shadow")))
    robot_urdfs = source.get("robot_urdfs") or {side: source["robot_urdf"] for side in ("right", "left")}
    local_joint_names = tuple(source["local_joint_names"])
    if local_joint_names != profile.planner_joint_names("right"):
        raise ValueError(f"local {profile.name} joint names differ from the profile: {local_joint_names}")
    locals_by_side: dict[str, LocalHand] = {}
    for side in ("right", "left"):
        source_urdf = Path(robot_urdfs[side])
        if profile.mirror_left:
            standard_urdf = output_path.parent / f"standard_{profile.name}_hand.urdf"
        else:
            standard_urdf = output_path.parent / f"standard_{profile.name}_{side}.urdf"
        if profile.mirror_left and "right" in locals_by_side:
            # one right model serves both sides
            locals_by_side[side] = LocalHand(profile, side, source_urdf, standard_urdf)
            locals_by_side[side].model = locals_by_side["right"].model
        else:
            locals_by_side[side] = LocalHand(profile, side, source_urdf, standard_urdf)
    camera_rotation = source.get("camera_extrinsics_R_cv")
    camera_translation = source.get("camera_extrinsics_t_cv")
    if (camera_rotation is None) != (camera_translation is None):
        raise ValueError("camera extrinsics must provide R and t together")
    converted_by_frame = {}
    diagnostics = []
    for row in source["frames"]:
        frame_hands = {}
        for side in ("right", "left"):
            converted = convert_hand(
                row,
                side,
                locals_by_side[side],
                camera_rotation,
                camera_translation,
            )
            if converted is not None:
                frame_hands[side] = converted
                diagnostics.append({"sample_key": row["sample_key"], **converted[3]})
        converted_by_frame[row["frame_id"]] = frame_hands

    hands = {
        side: build_hand_chain(
            side,
            source["frames"],
            converted_by_frame,
            locals_by_side[side],
        )
        for side in ("right", "left")
    }
    output = {
        "schema_version": 4,
        "sequence_id": source["sequence_id"],
        "robot_hand": profile.name,
        "input_fingerprint": source["input_fingerprint"],
        "curobo_source": source["curobo_source"],
        "source_robot_urdf": str(robot_urdfs["right"]),
        "source_robot_urdfs": {side: str(path) for side, path in robot_urdfs.items()},
        "standard_robot_urdf": str(locals_by_side["right"].standard_urdf),
        "standard_robot_urdfs": {side: str(local.standard_urdf) for side, local in locals_by_side.items()},
        "scale_mode": "native_robot_scale",
        "resolved_input": source["resolved_input"],
        "sampled_frame_order": source["sampled_frame_order"],
        "adjacent_transition_count": source["adjacent_transition_count"],
        "hands": hands,
        "wrist_folding_diagnostics": diagnostics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, output_path)
    print(
        f"[shadow_convert] {profile.name}: {len(source['frames'])} sampled stages -> {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
