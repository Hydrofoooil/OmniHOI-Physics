"""Build the replay trajectory from retargeted video keyframes and reconstructed objects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from omnihoi import layout
from omnihoi.robot_hand import project_to_coupled, collapse_contact_links, get_profile

from omnihoi_physics.shadow_data import ShadowTrajectory
from omnihoi_physics.object_contacts import (
    _assign_hands_to_objects,
    _estimated_mass,
    _infer_link_contacts,
    _infer_virtual_support_plane,
    _rigid_motion_score,
)

SIDES = ("right", "left")


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(np.asarray(q, dtype=np.float64)[[1, 2, 3, 0]]).as_matrix()


def matrix_to_quat_wxyz(m: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(m).as_quat()[[3, 0, 1, 2]]
    return q if q[0] >= 0.0 else -q


def pose_matrix(position: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = quat_wxyz_to_matrix(quat_wxyz)
    out[:3, 3] = position
    return out


def support_plane_from_static_bottoms(
    records, object_position, object_quaternion, contacts, *, fallback, tilt_max_deg: float = 3.0
):
    """Common support plane of every static, hand-free object.

    Each static hand-free frame contributes one support point per object: the
    centroid of that object's lowest vertex cluster (vertices within 1 mm of
    its minimum height). All objects share
    one plane and gravity follows its normal:
    * with support points from at least three objects that are not collinear
      in the horizontal plane, the plane (tilt and offset) is fitted by least
      squares, rejected if it tilts more than tilt_max_deg;
    * otherwise the plane is horizontal (calibrated z up) at the equal-weight
      mean of the per-object resting heights, i.e. the least-squares height.
    """
    frame_count, object_count = object_position.shape[:2]
    linear_step = np.zeros((frame_count, object_count))
    angular_step = np.zeros((frame_count, object_count))
    if frame_count > 1:
        linear_step[1:] = np.linalg.norm(np.diff(object_position, axis=0), axis=-1)
        linear_step[0] = linear_step[1]
        for index in range(object_count):
            rotations = Rotation.from_quat(object_quaternion[:, index][:, [1, 2, 3, 0]])
            angular_step[1:, index] = np.abs((rotations[1:] * rotations[:-1].inv()).magnitude())
            angular_step[0, index] = angular_step[1, index]
    per_object = {}
    support_points = {}
    for index, record in enumerate(records):
        vertices = np.asarray(record["mesh"].vertices)
        points = []
        for frame in range(frame_count):
            static = linear_step[frame, index] <= 0.002 and angular_step[frame, index] <= np.deg2rad(2.0)
            touched = bool(np.any(contacts[frame] == index))
            if not static or touched:
                continue
            pose = pose_matrix(object_position[frame, index], object_quaternion[frame, index])
            world = vertices @ pose[:3, :3].T + pose[:3, 3]
            lowest = world[world[:, 2] <= world[:, 2].min() + 0.001]
            points.append(lowest.mean(axis=0))
        if points:
            points = np.asarray(points)
            support_points[record["name"]] = points
            per_object[record["name"]] = {
                "static_free_frames": int(len(points)),
                "resting_height_m": float(np.median(points[:, 2])),
                "resting_height_spread_m": float(points[:, 2].max() - points[:, 2].min()),
            }
    if not per_object:
        normal, offset, source = fallback
        return (
            np.asarray(normal),
            float(offset),
            f"{source} (no static hand-free object frames)",
            per_object,
        )
    # One representative point per object (median over its static frames) so
    # that objects with many static frames do not dominate the fit.
    representatives = np.asarray([np.median(points, axis=0) for points in support_points.values()])
    heights = representatives[:, 2]
    normal = np.asarray([0.0, 0.0, 1.0])
    offset = float(heights.mean())
    source = "common_plane_horizontal_mean_of_static_object_bottoms"
    if len(representatives) >= 3:
        xy = representatives[:, :2] - representatives[:, :2].mean(axis=0)
        if np.linalg.matrix_rank(xy, tol=0.02) == 2:
            design = np.column_stack([representatives[:, :2], np.ones(len(representatives))])
            (a, b, c), *_ = np.linalg.lstsq(design, heights, rcond=None)
            candidate = np.asarray([-a, -b, 1.0])
            candidate /= np.linalg.norm(candidate)
            tilt = np.degrees(np.arccos(candidate[2]))
            if tilt <= tilt_max_deg:
                normal = candidate
                offset = float(np.mean(representatives @ normal))
                source = f"common_plane_fitted_tilt_{tilt:.2f}deg"
    for name, points in support_points.items():
        residual = np.median(points @ normal) - offset
        per_object[name]["residual_to_plane_m"] = float(residual)
    return normal, offset, source, per_object


def load_bundle(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        bundle = {key: np.asarray(data[key]) for key in data.files}
    bundle["metadata"] = json.loads(str(bundle.pop("metadata_json")))
    return bundle


def bundle_times_on_stage8_clock(
    keyframe_positions: np.ndarray, keyframe_times: np.ndarray, frame_count: int, fps: float
) -> tuple[np.ndarray, dict]:
    """Time of every bundle row on the Stage 8 clock (the time contract of the replay input).

    The bundle is dense at the source rate (row i = one source frame) and Stage 8 starts its clock
    at the FIRST KEYFRAME, so row i sits at (i - row of the first keyframe) / fps.  Reading it as
    i / fps -- what this module did until 2026-09-30 -- is right only when the first keyframe is the
    first bundle row; a video whose hands enter late had its object target,
    MANO keypoints and expected contacts that many frames behind the robot hands (062 itw_0220:
    38 frames, 1.3 s).  Every keyframe's Stage 8 time must land on its own bundle row on this clock
    (half a source frame of slack); a sparse bundle or a different frame rate stops here instead of
    shifting the target silently."""
    rows = np.asarray(keyframe_positions, dtype=np.int64)
    times = (np.arange(frame_count, dtype=np.float64) - float(rows[0])) / fps
    error = np.abs(times[rows] - np.asarray(keyframe_times, dtype=np.float64))
    if float(error.max()) > 0.5 / fps:
        worst = int(np.argmax(error))
        raise ValueError(
            f"Stage 8 keyframe {worst} (bundle row {int(rows[worst])}) is at {float(keyframe_times[worst]):.4f} s but "
            f"its bundle row is at {float(times[rows[worst]]):.4f} s on the Stage 8 clock ({fps:g} fps from the "
            f"first keyframe, bundle row {int(rows[0])}): the bundle is not dense at the source rate or the rates differ"
        )
    return times, {
        "first_keyframe_bundle_row": int(rows[0]),
        "source_fps": float(fps),
        "keyframe_time_error_max_s": float(error.max()),
    }


VIDEO_INDEX_BY_SOURCE: dict[int, int] = {}
SOURCE_BY_VIDEO_INDEX: dict[int, int] = {}


def stage7_frame_dir(frame_id: str) -> str | None:
    index = VIDEO_INDEX_BY_SOURCE.get(int(frame_id))
    return None if index is None else f"frame_{index:06d}"


def bundle_key(frame_id: str) -> str:
    """Bundle frame ids are source video IDs; Stage 8 frame ids of a video
    root are ``frame_<video index>`` and map through the task record."""
    tail = str(frame_id).split("_")[-1]
    if str(frame_id).startswith("frame_") and SOURCE_BY_VIDEO_INDEX:
        return str(SOURCE_BY_VIDEO_INDEX[int(tail)])
    return str(int(tail))


def _park_missing_side(side: str, present: list[dict], joint_names: dict, profile) -> None:
    """A side no Stage 7 frame carries (a single-hand video): every frame gets a copy of the other
    side's hand with the root moved PARK_OFFSET_M up (camera -y), out of the scene.  Its bundle MANO is
    far away too (real_video.physics), so it has no expected contact and is not optimised."""
    other = next(s for s in SIDES if s != side)

    def up(x):
        x = np.array(x, dtype=np.float64, copy=True)
        if x.shape == (4, 4):
            x[1, 3] -= PARK_OFFSET_M
        else:
            x.reshape(-1)[1] -= PARK_OFFSET_M
        return x

    for entry in present:
        row, palm, root_pose = entry[other]
        row = np.array(row, dtype=np.float64, copy=True)
        row[1] -= PARK_OFFSET_M
        entry[side] = (row, up(palm), up(root_pose))
    joint_names[side] = tuple(profile.joint_names(side))
    print(
        f"[build_input] no Stage 7 {side} hand in the sequence: parked a copy of the {other} hand "
        f"{PARK_OFFSET_M} m up (single-hand video)",
        flush=True,
    )


def load_stage7(
    root: Path,
    frame_ids: list[str],
    allow_missing: bool = False,
    park_missing_side: bool = False,
) -> dict:
    """Load retargeted video frames and hold missing hands at their nearest observation."""
    qpos, wrist, palm_pose, root_pose = [], [], [], []
    available = []
    joint_names = None
    coupling_residuals: list[float] = []
    robot_scale = None
    # per frame and side: (qpos row, palm pose, root pose); a video-entry
    # root may lack one side in a frame (detector miss) -- Stage 8 holds that
    # side at its nearest observation, and so does this loader
    per_side: list[dict | None] = []
    for frame_id in frame_ids:
        category = "real"
        frame_dir = stage7_frame_dir(frame_id)
        path = root / "7_dex_retarget" / category / (frame_dir or "__none__") / "result.npz"
        if allow_missing and not path.is_file():
            per_side.append(None)
            continue
        with np.load(path, allow_pickle=False) as data:
            sides = list(np.asarray(data["side"]).astype(str))
            if not sides or any(side not in SIDES for side in sides):
                raise ValueError(f"{path}: unexpected hand sides {sides}")
            names_by_side = {
                side: tuple(np.asarray(data[f"joint_names_{side}"]).astype(str).tolist()) for side in sides
            }
            scale = float(np.asarray(data["robot_scale_from_solver"]).item())
            hand_name = str(np.asarray(data["robot_hand"]).item())
            links = list(np.asarray(data["kinematic_link_names"]).astype(str))
            link_poses = np.asarray(data["kinematic_link_poses_cam"], dtype=np.float64)
            qpos_all = np.asarray(data["qpos"], dtype=np.float64)
            roots_all = np.asarray(data["root_pose_cam"], dtype=np.float64)
        if joint_names is None:
            joint_names = {}
            robot_scale = scale
            robot_hand = hand_name
            profile = get_profile(robot_hand)
        elif abs(scale - robot_scale) > 1e-12 or hand_name != robot_hand:
            raise ValueError(f"{path}: Stage 7 hand contract changed within the sequence")
        for side, names in names_by_side.items():
            if joint_names.setdefault(side, names) != names:
                raise ValueError(f"{path}: Stage 7 joint names changed within the sequence")
        entry = {}
        for k, side in enumerate(sides):
            row = np.array(qpos_all[k], dtype=np.float64, copy=True)
            if profile.coupled_joints:
                # The one gate between planning and physics: a hand whose joints
                # are geared together can only hold poses on that manifold, and
                # no planner in this comparison knows it (every importer drops
                # the URDF <mimic> tag).  Projecting here, rather than letting
                # the simulator's equality constraints resolve it during the
                # rollout, means the pose that is scored is the pose that was
                # commanded.  See robot_hand.project_to_coupled.
                row[7:], residual = project_to_coupled(profile, row[7:], joint_names=names_by_side[side])
                coupling_residuals.append(float(np.abs(residual).max()))
            entry[side] = (row, link_poses[k, links.index(profile.stage7_palm_link)], roots_all[k])
        per_side.append(entry)
    if coupling_residuals:
        worst = np.degrees(max(coupling_residuals))
        median = np.degrees(np.median(coupling_residuals))
        print(
            f"[build_input] {robot_hand}: projected {len(coupling_residuals)} hands onto "
            f"the coupled manifold, joint change median {median:.1f} deg, max {worst:.1f} deg"
        )
    present = [e for e in per_side if e is not None]
    for side in SIDES:
        if park_missing_side and present and not any(side in e for e in present):
            _park_missing_side(side, present, joint_names, profile)
        if not any(side in e for e in present):
            raise FileNotFoundError(
                f"no Stage 7 result carries the {side} hand under {root / '7_dex_retarget'}"
            )
    held_sides = 0
    for index, entry in enumerate(per_side):
        if entry is None:
            qpos.append(None)
            wrist.append(None)
            palm_pose.append(None)
            root_pose.append(None)
            available.append(False)
            continue
        rows = []
        for side in SIDES:
            if side not in entry:
                # nearest frame (by position) that carries this side
                candidates = [
                    (abs(j - index), j) for j, e in enumerate(per_side) if e is not None and side in e
                ]
                _, j = min(candidates)
                entry[side] = per_side[j][side]
                held_sides += 1
            rows.append(entry[side])
        qpos_rows = np.stack([r[0] for r in rows])
        qpos.append(qpos_rows)
        wrist.append(qpos_rows[:, 7 : 7 + len(profile.wrist_joints)])
        palm_pose.append(np.stack([r[1] for r in rows]))
        root_pose.append(np.stack([r[2] for r in rows]))
        available.append(True)
    if held_sides:
        print(
            f"[build_input] {held_sides} missing hand sides held from their nearest Stage 7 frame",
            flush=True,
        )
    joint_names = tuple(joint_names[side] for side in SIDES)
    if not any(available):
        raise FileNotFoundError(f"no Stage 7 results under {root / '7_dex_retarget' / 'real'}")
    # Zero-fill the frames that were never retargeted so every array still has
    # one row per bundle frame and positions stay comparable.
    shapes = {
        name: next(item for item in values if item is not None).shape
        for name, values in (
            ("qpos", qpos),
            ("wrist", wrist),
            ("palm_pose", palm_pose),
            ("root_pose", root_pose),
        )
    }
    for name, values in (
        ("qpos", qpos),
        ("wrist", wrist),
        ("palm_pose", palm_pose),
        ("root_pose", root_pose),
    ):
        for index, item in enumerate(values):
            if item is None:
                values[index] = np.zeros(shapes[name], dtype=np.float64)
    for side_index, side in enumerate(SIDES):
        if joint_names[side_index] != profile.joint_names(side):
            raise ValueError(f"{side} Stage 7 joint order differs from the {profile.name} export order")
    return {
        "qpos": np.stack(qpos),  # [N, 2, nq] world frame (31 Shadow, 19 XHand)
        "wrist": np.stack(wrist),  # [N, 2, W]  wrist joints folded by Stage 8 (2 / 0)
        "palm_pose": np.stack(palm_pose),  # [N, 2, 4, 4]
        "root_pose": np.stack(root_pose),  # [N, 2, 4, 4]
        "joint_names": joint_names,
        "robot_scale": robot_scale,
        "robot_hand": robot_hand,
        "profile": profile,
        "available": np.asarray(available, dtype=bool),
    }


STATIC_ROTATION_TOLERANCE_DEG = 5.0


def _max_rotation_deg(poses: np.ndarray) -> float:
    """Largest rotation away from the first frame over the whole trajectory."""
    rotations = np.asarray(poses, dtype=np.float64)[:, :3, :3]
    traces = np.einsum("ij,fij->f", rotations[0], rotations)
    return float(np.degrees(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0))).max())


MASS_OVERRIDES: dict[str, float] = {}
# --park-missing-side: how far (m, camera -y) the synthesised hand of a side the video never shows is moved
PARK_OFFSET_M = 3.0


def _object_mass(record: dict) -> float:
    if str(record["name"]) in MASS_OVERRIDES:
        return MASS_OVERRIDES[str(record["name"])]
    return _estimated_mass(record["mesh"])


def object_records(bundle: dict) -> tuple[list[dict], np.ndarray, np.ndarray]:
    poses = np.asarray(bundle["object_poses"], dtype=np.float64)  # [O, N, 4, 4]
    records = []
    for slot, item in enumerate(bundle["metadata"]["objects"]):
        mesh_path = Path(item["mesh"]).resolve()
        loaded = trimesh.load_mesh(mesh_path, process=False)
        mesh = (
            trimesh.util.concatenate(tuple(loaded.geometry.values()))
            if isinstance(loaded, trimesh.Scene)
            else loaded
        ).copy()
        scale = float(item.get("scale", 1.0))
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale
        records.append(
            {
                "name": str(item["id"]).replace(".npy", ""),
                "path": mesh_path,
                "scale": scale,
                "mesh": mesh,
                "poses": poses[slot],
            }
        )
    position = np.stack([record["poses"][:, :3, 3] for record in records], axis=1)
    quaternion = np.stack(
        [np.asarray([matrix_to_quat_wxyz(pose[:3, :3]) for pose in record["poses"]]) for record in records],
        axis=1,
    )
    return records, position, quaternion


def interpolate_poses(
    position: np.ndarray, quaternion: np.ndarray, source_times: np.ndarray, target_times: np.ndarray
):
    """Linear position / slerp orientation resampling of [N, O, ...] poses."""
    count = position.shape[1]
    out_position = np.empty((len(target_times), count, 3))
    out_quaternion = np.empty((len(target_times), count, 4))
    for index in range(count):
        for axis in range(3):
            out_position[:, index, axis] = np.interp(target_times, source_times, position[:, index, axis])
        rotations = Rotation.from_quat(quaternion[:, index][:, [1, 2, 3, 0]])
        slerp = Slerp(source_times, rotations)
        clipped = np.clip(target_times, source_times[0], source_times[-1])
        out_quaternion[:, index] = slerp(clipped).as_quat()[:, [3, 0, 1, 2]]
    return out_position, out_quaternion


def articulation_from_record(
    record_scene: dict, records: list[dict], bundle_frames: list, dynamic: np.ndarray
) -> dict | None:
    """Hinge articulations of the frozen task scene, mapped onto the bundle objects.

    ``scene_record.json["articulations"]`` entries name a parent and a child
    ``placed_objects`` number, the hinge axis/origin in the parent body frame
    (which the child body shares), the joint range, the joint angle per video
    frame (aligned with ``video.source_frame_ids``) and the hold friction /
    damping of the hinge. The child part is forced dynamic: it moves through
    the hinge even when its parent is a static support object.
    """
    entries = record_scene.get("articulations") or []
    if not entries:
        return None
    count = len(records)
    parent = np.full(count, -1, dtype=np.int64)
    axis = np.zeros((count, 3))
    origin = np.zeros((count, 3))
    joint_range = np.zeros((count, 2))
    angle = np.zeros((len(bundle_frames), count))
    frictionloss = np.zeros(count)
    damping = np.zeros(count)
    lookup = {
        str(value): index
        for index, value in enumerate((record_scene.get("video") or {}).get("source_frame_ids", []))
    }
    rows = []
    for frame in bundle_frames:
        key = str(frame)
        if key not in lookup:
            raise ValueError(f"bundle frame {frame} is not a video frame of the task record")
        rows.append(lookup[key])

    def find(number: str) -> int:
        matches = [
            index
            for index, record in enumerate(records)
            if record["name"] == number or number in record["name"]
        ]
        if len(matches) != 1:
            raise ValueError(f"articulation object {number!r} matches {matches} bundle objects")
        return matches[0]

    summary = []
    for entry in entries:
        if entry.get("type", "hinge") != "hinge":
            raise ValueError(f"unsupported articulation type {entry.get('type')!r}")
        p_index, c_index = find(str(entry["parent_number"])), find(str(entry["child_number"]))
        if p_index >= c_index:
            raise ValueError("articulation parent must precede its child in the bundle object order")
        parent[c_index] = p_index
        axis[c_index] = np.asarray(entry["axis_parent_frame"], dtype=np.float64)
        origin[c_index] = np.asarray(entry.get("origin_parent_frame_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        joint_range[c_index] = np.asarray(entry["range_rad"], dtype=np.float64)
        frictionloss[c_index] = float(entry.get("hold_frictionloss_nm", 0.0))
        damping[c_index] = float(entry.get("damping_nms", 0.0))
        trajectory = np.asarray(entry["angle_trajectory_rad"], dtype=np.float64)
        angle[:, c_index] = trajectory[rows]
        dynamic[c_index] = True
        summary.append(
            {
                "parent": records[p_index]["name"],
                "child": records[c_index]["name"],
                "axis_parent_frame": axis[c_index].tolist(),
                "origin_parent_frame_m": origin[c_index].tolist(),
                "range_rad": joint_range[c_index].tolist(),
                "hold_frictionloss_nm": frictionloss[c_index],
                "damping_nms": damping[c_index],
                "angle_rad_first_last": [float(angle[0, c_index]), float(angle[-1, c_index])],
            }
        )
    return {
        "parent": parent,
        "axis": axis,
        "origin": origin,
        "range": joint_range,
        "angle": angle,
        "frictionloss": frictionloss,
        "damping": damping,
        "summary": summary,
    }


def stage8_sync_path(root: Path, sequence_id: str) -> tuple[Path, list[str]]:
    """The Stage 8 trajectory planned through *this* root's keyframe selection.

    Stage 8 names its output after the selection as well as the sequence, so a
    root can hold several trajectories from several samplings of the same
    video. Picking one by globbing would be a coin flip, so the selection is
    recomputed from the resolved input that is in force right now and the
    trajectory is required to have been planned through exactly those frames.
    """
    resolved_path = root / "scene_input_resolved.json"
    if not resolved_path.is_file():
        raise FileNotFoundError(resolved_path)
    resolved = json.loads(resolved_path.read_text())
    selection = layout.selection_id(resolved)
    sequence_id = str(resolved.get("sequence_id") or sequence_id)
    directory = Path(layout.motion_sequence_dir(str(root), sequence_id, selection))
    path = directory / "synchronized_trajectory.npz"
    if not path.is_file():
        available = sorted(
            child.name
            for child in (root / "8_motion_plan").glob("*")
            if (child / "synchronized_trajectory.npz").is_file()
        )
        raise FileNotFoundError(
            f"no Stage 8 trajectory for selection {selection!r} of "
            f"{sequence_id!r}; run stage_motion_plan for the current "
            f"scene_input_resolved.json. Present: {available}"
        )
    expected = [str(frame["frame_id"]) for frame in resolved["frames"]]
    return path, expected


def camera_extrinsics(root, args):
    """World -> OpenCV camera (R, t) of the sequence: from the resolved input, or,
    for a video-entry root that works in the camera frame and records none, from
    the fixed camera of the video."""
    resolved = json.loads((root / "scene_input_resolved.json").read_text())
    camera = resolved["camera"]
    if "extrinsics_R_cv" in camera:
        rotation = np.asarray(camera["extrinsics_R_cv"], dtype=np.float64).reshape(3, 3)
        translation = np.asarray(camera["extrinsics_t_cv"], dtype=np.float64)
    elif args.task_record:
        fixed = json.loads(Path(args.task_record).read_text())["fixed_camera"]
        rotation = np.asarray(
            quat_wxyz_to_matrix(np.asarray(fixed["quat_wxyz_ros"], dtype=np.float64)), dtype=np.float64
        ).T
        translation = -rotation @ np.asarray(fixed["position"], dtype=np.float64)
    else:
        raise SystemExit(
            "scene_input_resolved.json carries no camera extrinsics; "
            "pass --task-record for a video-entry root"
        )
    return rotation, translation


def apply_alignment(T_fix, rows) -> None:
    """In place: move every root pose (columns 0:3 position, 3:7 quat wxyz) by T_fix."""
    flat = rows.reshape(-1, rows.shape[-1])
    for state in range(len(flat)):
        moved = T_fix @ pose_matrix(flat[state, :3], flat[state, 3:7])
        flat[state, :3] = moved[:3, 3]
        flat[state, 3:7] = matrix_to_quat_wxyz(moved[:3, :3])


def apply_sim3(sim3: dict, rows) -> None:
    """In place: root poses (columns 0:3 position, 3:7 quat wxyz) through a similarity
    p' = s R p + t, R' = R R_pose (the hand's size is the robot's, only positions scale)."""
    scale = float(sim3["scale"])
    R = np.asarray(sim3["R"], dtype=np.float64)
    t = np.asarray(sim3["t"], dtype=np.float64)
    flat = rows.reshape(-1, rows.shape[-1])
    for state in range(len(flat)):
        flat[state, :3] = scale * (R @ flat[state, :3]) + t
        flat[state, 3:7] = matrix_to_quat_wxyz(R @ quat_wxyz_to_matrix(flat[state, 3:7]))


def world_frame_alignment(root, args, records, position_of, keyframe_qpos, sync_frame_ids):
    """The keyframes' Stage 7 root poses (each frame's OpenCV camera frame in that frame's units)
    go through the root's self-consistent world frame (``_world/world_sequence.json``: per-frame
    similarity from the fixed-camera frame alignment, the hand-defined metric scale and the table
    plane as z up) and then into the replay world by ONE in-plane rigid transform: yaw so that the
    world x axis (the camera's viewing axis on the table) matches the task record's fixed camera,
    translation so that the reconstructed --align-object (default: the sequence's tool) at the first
    keyframe sits at its bundle position."""
    seq = json.loads((root / "_world" / "world_sequence.json").read_text())
    by_fid = {str(row["frame_id"]): row for row in seq["frames"]}
    tool = str(args.align_object or seq["tool"])
    missing = [fid for fid in sync_frame_ids if fid not in by_fid]
    if missing:
        raise SystemExit(f"world_sequence.json has no frame {missing[:4]}")
    for k, fid in enumerate(sync_frame_ids):
        apply_sim3(by_fid[fid]["sim3_cam_to_world"], keyframe_qpos[k])
    rotation, _translation = camera_extrinsics(root, args)  # world -> camera
    forward = rotation[2, :]  # camera z axis in the sim world
    yaw = float(np.arctan2(forward[1], forward[0]))
    R_yaw = Rotation.from_euler("z", yaw).as_matrix()
    align_fid = str(sync_frame_ids[0])
    if tool not in by_fid[align_fid]["objects"]:
        raise SystemExit(f"world_sequence.json frame {align_fid} has no object {tool!r}")
    p_est = np.asarray(by_fid[align_fid]["objects"][tool]["pose_world"], dtype=np.float64)[:3, 3]
    slot = next((i for i, r in enumerate(records) if r["name"] == tool), None)
    if slot is None:
        raise SystemExit(f"bundle has no object {tool!r}: {[r['name'] for r in records]}")
    key = bundle_key(align_fid)
    if key not in position_of:
        raise SystemExit(f"alignment frame {align_fid} is not a bundle frame")
    p_bundle = np.asarray(records[slot]["poses"][position_of[key]], dtype=np.float64)[:3, 3]
    T_align = np.eye(4)
    T_align[:3, :3] = R_yaw
    first_translation = p_bundle - R_yaw @ p_est
    T_align[:3, 3] = first_translation
    if args.reconstructed_origin:
        # Our bundle is already expressed in the same table coordinates.
        # A rejected registration can have an arbitrary displacement. Its
        # interpolated replacement must not translate every hand keyframe.
        # Only the actual (constant) tool table correction enters the map.
        diagnostic = Path(args.bundle).parent / "bundle_real_diagnostics.json"
        offsets = json.loads(diagnostic.read_text())
        if abs(yaw) > 1.0e-5 or tool not in offsets:
            raise ValueError("Expected a reconstruction bundle in this camera's own table coordinates")
        T_align[:3, 3] = [0.0, 0.0, float(offsets[tool]["table_snap_dz_mm"]) * 0.001]
    apply_alignment(T_align, keyframe_qpos)
    scales = [float(by_fid[fid]["sim3_cam_to_world"]["scale"]) for fid in sync_frame_ids]
    info = {
        "object": tool,
        "frame_id": align_fid,
        "mode": "world_frame: yaw from fixed camera + translation",
        "yaw_deg": float(np.degrees(yaw)),
        "translation_m": T_align[:3, 3].tolist(),
        "object_position_correction_m": float(np.linalg.norm(T_align[:3, 3])),
        "first_translation_m": first_translation.tolist(),
        "reconstructed_origin": bool(args.reconstructed_origin),
        "global_scale": float(seq.get("global_scale", 1.0)),
        "keyframe_sim3_scale_min_median_max": [min(scales), float(np.median(scales)), max(scales)],
    }
    print(
        f"[build_input] world frame -> sim world: yaw {info['yaw_deg']:.1f} deg, {tool} at {align_fid} moved "
        f"{info['object_position_correction_m'] * 1000:.1f} mm; keyframe cam->world scale "
        f"{min(scales):.3f}..{max(scales):.3f}",
        flush=True,
    )
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Video output directory")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contact-distance", type=float, default=0.005)
    parser.add_argument("--task-record", required=True, help="Scene and camera for the video")
    parser.add_argument("--reconstructed-origin", action="store_true")
    parser.add_argument("--align-object", help="Object used for world alignment")
    parser.add_argument("--masses", help="JSON mapping object IDs to masses in kg")
    parser.add_argument(
        "--park-missing-side",
        action="store_true",
        help="single-hand videos: a side no Stage 7 frame carries is a copy of the other hand "
        f"parked {PARK_OFFSET_M} m out of the scene instead of an error",
    )
    parser.add_argument(
        "--share-objects",
        action="store_true",
        help="fewer objects than hands (a real video: one object, two hands): each hand takes its "
        "own nearest object instead of the one-to-one assignment, which leaves a hand "
        "unassigned (-1)",
    )
    args = parser.parse_args()

    # A task root that has never been replayed has no replay/ directory, and
    # numpy will not create one for its own output.
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    root = Path(args.root).resolve()
    MASS_OVERRIDES.clear()
    if args.masses:
        MASS_OVERRIDES.update(
            {str(k): float(v) for k, v in json.loads(Path(args.masses).read_text()).items()}
        )
    bundle = load_bundle(Path(args.bundle))
    sequence_id = str(bundle["metadata"]["sequence_id"])
    frame_ids = [str(value) for value in bundle["frame_ids"]]
    frame_count = len(frame_ids)
    source_fps = 30.0

    source_ids = json.loads(Path(args.task_record).read_text())["video"]["source_frame_ids"]
    VIDEO_INDEX_BY_SOURCE.clear()
    SOURCE_BY_VIDEO_INDEX.clear()
    for index, sid in enumerate(source_ids):
        VIDEO_INDEX_BY_SOURCE[int(sid)] = index
        SOURCE_BY_VIDEO_INDEX[index] = int(sid)
    stage7 = load_stage7(
        root,
        frame_ids,
        allow_missing=True,
        park_missing_side=args.park_missing_side,
    )
    joints = np.stack([bundle["right_joints"], bundle["left_joints"]], axis=1).astype(np.float64)
    vertices = np.stack([bundle["right_verts"], bundle["left_verts"]], axis=1).astype(np.float64)
    records, object_position, object_quaternion = object_records(bundle)
    extra_static = []
    if args.task_record:
        # Include static scene geometry from the video record.
        record_scene = json.loads(Path(args.task_record).read_text())
        bundle_names = {record["name"] for record in records}
        frame_lookup = {}
        for index, source_id in enumerate(record_scene.get("video", {}).get("source_frame_ids", [])):
            try:
                frame_lookup[int(source_id)] = index
            except (TypeError, ValueError):
                frame_lookup[str(source_id)] = index
        bundle_frames = [int(v) for v in bundle["frame_ids"]]
        for item in record_scene.get("placed_objects") or []:
            number = str(item.get("number"))
            if any(number in name or name in number for name in bundle_names):
                continue
            trajectory = (record_scene.get("object_trajectory") or {}).get(number)
            if trajectory is None:
                continue
            positions = np.asarray(trajectory["position_world_m"], dtype=np.float64)
            quaternions = np.asarray(trajectory["quaternion_wxyz"], dtype=np.float64)
            rows = [
                frame_lookup.get(frame, min(frame_lookup.get(frame, 0), len(positions) - 1))
                for frame in bundle_frames
            ]
            poses = np.tile(np.eye(4), (len(rows), 1, 1))
            for slot, row in enumerate(rows):
                poses[slot, :3, :3] = quat_wxyz_to_matrix(quaternions[row])
                poses[slot, :3, 3] = positions[row]
            mesh = trimesh.load_mesh(item["mesh"], process=False)
            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
            records.append(
                {
                    "name": f"scene_{number}",
                    "path": Path(item["mesh"]),
                    "scale": 1.0,
                    "mesh": mesh.copy(),
                    "poses": poses,
                }
            )
            extra_static.append(f"scene_{number}")
        background = record_scene.get("scene_background") or {}
        plane = background.get("support_plane") or {}
        environment = record_scene.get("environment_glb")
        if environment and not plane.get("synthetic", False) and Path(environment).is_file():
            mesh = trimesh.load(environment, force="mesh", process=False)
            poses = np.tile(np.eye(4), (len(bundle_frames), 1, 1))
            records.append(
                {
                    "name": "scene_environment",
                    "path": Path(environment),
                    "scale": 1.0,
                    "mesh": mesh,
                    "poses": poses,
                }
            )
            extra_static.append("scene_environment")
        if extra_static:
            object_position = np.stack([record["poses"][:, :3, 3] for record in records], axis=1)
            object_quaternion = np.stack(
                [
                    np.asarray([matrix_to_quat_wxyz(pose[:3, :3]) for pose in record["poses"]])
                    for record in records
                ],
                axis=1,
            )

    motion = np.asarray([_rigid_motion_score(record["poses"]) for record in records])
    dynamic = motion >= max(0.02, 0.2 * float(motion.max()))
    if args.share_objects and len(records) < joints.shape[1]:
        assignment = np.concatenate(
            [
                _assign_hands_to_objects(
                    joints[:, [hand]], vertices[:, [hand]], records, object_position, object_quaternion
                )
                for hand in range(joints.shape[1])
            ]
        )
    else:
        assignment = _assign_hands_to_objects(joints, vertices, records, object_position, object_quaternion)
    contact_index = _infer_link_contacts(
        joints, vertices, records, object_position, object_quaternion, args.contact_distance
    )
    # An object a hand touches in the video must be free to move: freezing it removes
    # the constraint the other hand/tool is supposed to act against (129's target
    # is held by the left hand and moves 6.6 cm, yet scored static).
    touched = np.asarray([bool((contact_index == index).any()) for index in range(len(records))])
    dynamic = dynamic | touched
    for index, record in enumerate(records):
        if record["name"] in extra_static:
            dynamic[index] = False
    task_record = None
    if args.task_record:
        task_record = json.loads(Path(args.task_record).read_text())
        placed = task_record.get("placed_objects") or []
        bundle_ids = {record["name"] for record in records}
        missing = [
            str(item.get("number"))
            for item in placed
            if not any(
                str(item.get("number")) in name or name in str(item.get("number")) for name in bundle_ids
            )
        ]
        if missing:
            raise ValueError(
                f"task record objects missing from the bundle: {missing} (bundle has {sorted(bundle_ids)})"
            )
        # Leave articulated parts and objects rotating in place free to move.
        articulated_children = {
            str(entry.get("child_number")) for entry in (task_record.get("articulations") or [])
        }
        for item in placed:
            number = str(item.get("number"))
            static_flag = item.get("static_in_sequence")
            for index, record in enumerate(records):
                if number not in record["name"]:
                    continue
                if static_flag is False:
                    dynamic[index] = True
                elif (
                    static_flag is True
                    and number not in articulated_children
                    and _max_rotation_deg(record["poses"]) <= STATIC_ROTATION_TOLERANCE_DEG
                ):
                    dynamic[index] = False
    articulation = None
    if task_record is not None:
        articulation = articulation_from_record(
            task_record, records, [int(v) for v in bundle["frame_ids"]], dynamic
        )
    library_normal, library_offset, library_source = _infer_virtual_support_plane(
        vertices, records, object_position, object_quaternion, contact_index
    )
    support_normal, support_offset, support_source, support_diagnostics = support_plane_from_static_bottoms(
        records,
        object_position,
        object_quaternion,
        contact_index,
        fallback=(library_normal, library_offset, library_source),
    )
    masses = np.asarray([_object_mass(record) for record in records])
    if task_record is not None:
        plane = task_record["scene_background"]["support_plane"]
        normal = np.asarray(plane["normal_world"], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        centre = np.asarray(plane["centre_world_m"], dtype=np.float64)
        support_normal = normal
        support_offset = float(normal @ centre)
        support_source = f"task_record:{plane.get('source', 'support_plane')}"
        support_diagnostics = {
            "task_record": str(args.task_record),
            "height_world_m": float(plane.get("height_world_m", centre[2])),
        }

    checks = {
        "sequence_id": sequence_id,
        "mode": "stage7pchip",
        "frame_count": frame_count,
        "object_names": [record["name"] for record in records],
        "object_dynamic": dynamic.tolist(),
        "object_motion_score": motion.tolist(),
        "object_mass_kg": masses.tolist(),
        "hand_object_assignment": assignment.tolist(),
        "support_plane_normal": np.asarray(support_normal).tolist(),
        "support_plane_offset_m": float(support_offset),
        "support_plane_source": support_source,
        "support_plane_diagnostics": support_diagnostics,
        "library_support_plane": {
            "normal": np.asarray(library_normal).tolist(),
            "offset_m": float(library_offset),
            "source": library_source,
        },
        "expected_contact_link_frames": int((contact_index >= 0).sum()),
        "articulations": None if articulation is None else articulation["summary"],
    }

    # Keyframe base for the physics-in-the-loop keyframe optimiser: the Stage 7
    # qpos of the adaptive keyframes, pinned to their timestamps on the Stage 8
    # 60 Hz state grid and interpolated with PCHIP (root rotation: SO(3) cubic
    # spline).  This is the initial guess Stage 8 hands to cuRobo, without the
    # in-band smoothing, so the executed trajectory has exactly one source of
    # uncertainty (the keyframe values).
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import RotationSpline

    sync_path, selection_frame_ids = stage8_sync_path(root, sequence_id)
    with np.load(sync_path, allow_pickle=False) as sync:
        state_times = np.asarray(sync["timestamps_s"], dtype=np.float64)
        endpoints = np.asarray(sync["stage_endpoint_indices"], dtype=np.int64)
        sync_frame_ids = [str(value) for value in np.asarray(sync["frame_ids"])]
        sample_period = float(np.asarray(sync["sample_period_s"]).item())
    if sync_frame_ids != selection_frame_ids:
        raise ValueError(
            f"{sync_path} was planned through a different frame set than "
            f"the current scene_input_resolved.json"
        )
    bundle_frame_ids = [str(int(value)) for value in frame_ids]
    position_of = {value: index for index, value in enumerate(bundle_frame_ids)}
    sync_keys = [bundle_key(value) for value in sync_frame_ids]
    unknown = [value for value in sync_keys if value not in position_of]
    if unknown:
        raise ValueError(f"Stage 8 frames are not bundle frames: {unknown[:4]}")
    keyframe_positions = np.asarray([position_of[value] for value in sync_keys], dtype=np.int64)
    if len(keyframe_positions) < 4 or np.any(np.diff(keyframe_positions) <= 0):
        raise ValueError("keyframe order is not strictly increasing in the bundle")
    if (
        len(keyframe_positions) != len(endpoints)
        or int(endpoints[0]) != 0
        or int(endpoints[-1]) != len(state_times) - 1
    ):
        raise ValueError("Stage 8 stage endpoints do not match its keyframe count / state grid")
    missing_keyframes = [
        bundle_frame_ids[position] for position in keyframe_positions if not stage7["available"][position]
    ]
    if missing_keyframes:
        raise FileNotFoundError(f"keyframes without a Stage 7 result: {missing_keyframes[:5]}")
    state_count = len(state_times)
    fps = 1.0 / sample_period
    keyframe_times = state_times[endpoints]
    source_times, checks["time_contract"] = bundle_times_on_stage8_clock(
        keyframe_positions, keyframe_times, frame_count, source_fps
    )
    nq = int(stage7["qpos"].shape[-1])  # 31 Shadow, 19 XHand
    keyframe_qpos = stage7["qpos"][keyframe_positions].copy()  # [K, 2, nq]
    checks["align_object"] = world_frame_alignment(
        root, args, records, position_of, keyframe_qpos, sync_frame_ids
    )
    checks["stage7_frame"] = (
        "camera -> root world frame (frame alignment + hand scale + table plane)"
        " -> replay world (yaw from the record's camera, translation from the aligned object)"
    )
    hand_qpos = np.empty((state_count, 2, nq), dtype=np.float64)
    for side_index in range(2):
        for column in list(range(3)) + list(range(7, nq)):
            hand_qpos[:, side_index, column] = PchipInterpolator(
                keyframe_times, keyframe_qpos[:, side_index, column]
            )(state_times)
        spline = RotationSpline(
            keyframe_times, Rotation.from_quat(keyframe_qpos[:, side_index][:, [4, 5, 6, 3]])
        )
        hand_qpos[:, side_index, 3:7] = spline(state_times).as_quat()[:, [3, 0, 1, 2]]
    knot_error = float(
        np.abs(hand_qpos[endpoints] - keyframe_qpos)[:, :, list(range(3)) + list(range(7, nq))].max()
    )
    if knot_error > 1e-9:
        raise RuntimeError(f"PCHIP base does not pass through the Stage 7 keyframes ({knot_error})")
    checks["keyframes"] = {
        "count": int(len(endpoints)),
        "state_indices": endpoints.tolist(),
        "times_s": keyframe_times.tolist(),
        "bundle_positions": keyframe_positions.tolist(),
        "frame_ids": sync_frame_ids,
        "interpolation": "pchip_time + so3_cubic_spline",
        "gap_frames_min_median_max": [
            int(np.diff(endpoints).min()),
            float(np.median(np.diff(endpoints))),
            int(np.diff(endpoints).max()),
        ],
    }
    target_times = state_times
    positions, quaternions = interpolate_poses(
        object_position, object_quaternion, source_times, target_times
    )
    keypoints = np.empty((state_count, 2, 21, 3), dtype=np.float64)
    for hand in range(2):
        for point in range(21):
            for axis in range(3):
                keypoints[:, hand, point, axis] = np.interp(
                    target_times, source_times, joints[:, hand, point, axis]
                )
    nearest = np.clip(
        np.rint(target_times * source_fps).astype(np.int64) + int(keyframe_positions[0]),
        0,
        frame_count - 1,
    )
    contacts = contact_index[nearest]
    source_frame_indices = np.arange(state_count, dtype=np.int64)
    joint_angle = (
        None
        if articulation is None
        else np.stack(
            [
                np.interp(target_times, source_times, articulation["angle"][:, index])
                for index in range(articulation["angle"].shape[1])
            ],
            axis=1,
        )
    )
    keyframe_sidecar = Path(args.output).with_suffix(".keyframes.npz")
    np.savez_compressed(
        keyframe_sidecar,
        state_indices=endpoints,
        times_s=keyframe_times,
        stage7_qpos=keyframe_qpos,
        frame_ids=np.asarray(sync_frame_ids),
    )
    checks["keyframe_sidecar"] = str(keyframe_sidecar)

    trajectory = ShadowTrajectory(
        fps=fps,
        hand_sides=SIDES,
        hand_qpos=hand_qpos,
        hand_keypoints=keypoints,
        joint_names=stage7["joint_names"],
        robot_scale=np.full(2, stage7["robot_scale"]),
        object_names=tuple(f"object_{record['name']}" for record in records),
        object_mesh_paths=tuple(str(record["path"]) for record in records),
        object_mesh_scale=np.asarray([[record["scale"]] * 3 for record in records]),
        object_mass=masses,
        object_dynamic=dynamic,
        object_position=positions,
        object_quaternion=quaternions,
        hand_object_assignment=assignment,
        contact_object_index=collapse_contact_links(contacts, stage7["profile"]),
        source_frame_indices=source_frame_indices,
        robot_hand=stage7["robot_hand"],
        support_plane_normal=support_normal,
        support_plane_offset=support_offset,
        support_plane_source=support_source,
        source_fps=fps,
        **(
            {}
            if articulation is None
            else {
                "object_parent_index": articulation["parent"],
                "object_joint_axis": articulation["axis"],
                "object_joint_origin": articulation["origin"],
                "object_joint_range": articulation["range"],
                "object_joint_angle": joint_angle,
                "object_joint_frictionloss": articulation["frictionloss"],
                "object_joint_damping": articulation["damping"],
            }
        ),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    trajectory.to_npz(output)
    checks["output"] = str(output)
    checks["fps"] = fps
    checks["state_count"] = int(trajectory.frame_count)
    output.with_suffix(".checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps({k: v for k, v in checks.items() if k not in ("object_motion_score",)}, indent=1))


if __name__ == "__main__":
    main()
