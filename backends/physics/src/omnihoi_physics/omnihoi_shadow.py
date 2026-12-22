from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .geometry import xyzw_to_wxyz
from .shadow_data import ShadowTrajectory
from .object_contacts import _infer_link_contacts, _infer_virtual_support_plane


def _load_source_timestamps(path: Path) -> dict[int, float]:
    """Real capture time, in seconds, of each SOURCE frame index.

    Accepts either a bare list of times indexed by source frame, or a list (or
    ``{"frames": [...]}``) of per-frame dicts carrying ``frame_index`` and one
    of ``color_stamp_s`` / ``timestamp_s`` / ``t_s``.
    """
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict):
        payload = payload.get("frames", payload)
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{path}: expected a non-empty list of frame times")
    if isinstance(payload[0], (int, float)):
        return {index: float(value) for index, value in enumerate(payload)}
    times: dict[int, float] = {}
    for row in payload:
        for key in ("color_stamp_s", "timestamp_s", "t_s", "time_s"):
            if key in row:
                times[int(row["frame_index"])] = float(row[key])
                break
        else:
            raise ValueError(f"{path}: no timestamp field in {sorted(row)[:6]}")
    return times


def _pchip_axis(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """PCHIP along axis 0, applied independently to every trailing component."""
    from scipy.interpolate import PchipInterpolator

    flat = values.reshape(len(times), -1)
    out = np.empty((len(grid), flat.shape[1]), dtype=np.float64)
    for column in range(flat.shape[1]):
        out[:, column] = PchipInterpolator(times, flat[:, column])(grid)
    return out.reshape((len(grid),) + values.shape[1:])


def _rotation_spline(times: np.ndarray, quat_wxyz: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """SO(3) cubic spline through wxyz quaternions, evaluated on ``grid``."""
    from scipy.spatial.transform import RotationSpline

    spline = RotationSpline(times, Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]]))
    return spline(grid).as_quat()[:, [3, 0, 1, 2]]


def prepare_omnihoi_shadow_sequence(
    out_root: str | Path,
    output_path: str | Path,
    *,
    fps: float = 30.0,
    start_frame: int | None = None,
    end_frame: int | None = None,
    object_mass: float | str = 0.02,
    contact_distance_m: float = 0.005,
    source_timestamps: str | Path | None = None,
    dense_fps: float = 0.0,
) -> ShadowTrajectory:
    """Collect dense OmniHOI Stage 7 frames into the common Shadow contract."""

    if fps <= 0.0 or not np.isfinite(fps):
        raise ValueError("fps must be positive and finite")
    # object_mass is validated per object once the object set is known: it may
    # be a scalar for every object or a comma-separated value per object.
    root = Path(out_root).resolve()
    manifest = json.loads((root / "samples.json").read_text())
    rows = {str(row["sample_id"]): row for row in manifest}
    selected = []
    for stage7 in sorted((root / "7_dex_retarget").glob("*/*/result.npz")):
        frame_id = stage7.parent.name
        if frame_id not in rows:
            continue
        numeric = _frame_number(frame_id)
        if start_frame is not None and numeric < start_frame:
            continue
        if end_frame is not None and numeric >= end_frame:
            continue
        selected.append((frame_id, numeric, rows[frame_id], stage7))
    if len(selected) < 4:
        raise ValueError("selected OmniHOI range has fewer than four Stage 7 frames")
    if len({numeric for _, numeric, _, _ in selected}) != len(selected):
        raise ValueError("repeated frame ids are not valid for a dense observation sequence")
    selected.sort(key=lambda value: value[1])

    frame_qpos = []
    frame_keypoints = []
    frame_vertices = []
    frame_position = []
    frame_quaternion = []
    hand_sides: tuple[str, ...] | None = None
    robot_hand: str | None = None
    joint_names: tuple[tuple[str, ...], ...] | None = None
    robot_scale: np.ndarray | None = None
    first_mesh_path: Path | None = None
    first_mesh: trimesh.Trimesh | None = None
    object_names: tuple[str, ...] | None = None
    object_mesh_paths: tuple[Path, ...] | None = None
    object_meshes: list[trimesh.Trimesh] = []
    origin: np.ndarray | None = None

    first_moge_path: Path | None = None

    for frame_id, _, row, stage7_path in selected:
        with np.load(stage7_path, allow_pickle=False) as data:
            qpos = np.asarray(data["qpos"], dtype=np.float64)
            sides = tuple(np.asarray(data["side"]).astype(str))
            hand_model = (str(np.asarray(data["robot_hand"]).item())
                          if "robot_hand" in data.files else "shadow")
            scales = np.repeat(
                float(np.asarray(data["robot_scale_from_solver"]).item()),
                len(sides),
            )
            names = tuple(
                tuple(np.asarray(data[f"joint_names_{side}"]).astype(str))
                for side in sides
            )
            hand_indices = np.asarray(data["hand_index"], dtype=np.int64)
            source_result_path = Path(
                str(np.asarray(data["source_hand_result"]).item())
            )
        if hand_sides is None:
            hand_sides = sides
            joint_names = names
            robot_scale = scales
            robot_hand = hand_model
        elif (sides != hand_sides or names != joint_names
              or hand_model != robot_hand or not np.allclose(
                  scales, robot_scale, atol=1.0e-12)):
            raise ValueError(f"{frame_id}: Stage 7 hand contract changed within sequence")

        record_path = Path(row["record_json"])
        record = json.loads(record_path.read_text())
        if first_moge_path is None:
            candidate_moge = record_path.parent / "moge2.npz"
            if candidate_moge.is_file():
                first_moge_path = candidate_moge
        scene_objects = _scene_objects(record)
        if object_names is None:
            object_names = tuple(item["name"] for item in scene_objects)
            object_mesh_paths = tuple(item["mesh_path"] for item in scene_objects)
            for mesh_path in object_mesh_paths:
                loaded = trimesh.load_mesh(mesh_path, process=False)
                mesh = (
                    trimesh.util.concatenate(tuple(loaded.geometry.values()))
                    if isinstance(loaded, trimesh.Scene)
                    else loaded
                )
                if not isinstance(mesh, trimesh.Trimesh):
                    raise TypeError(f"unsupported OmniHOI object mesh {mesh_path}")
                object_meshes.append(mesh)
            first_mesh_path = object_mesh_paths[0]
            first_mesh = object_meshes[0]
        elif tuple(item["name"] for item in scene_objects) != object_names:
            raise ValueError(
                f"{frame_id}: object set changed within the sequence "
                f"({tuple(item['name'] for item in scene_objects)} vs {object_names})")
        position, quaternion = scene_objects[0]["pose"]
        if origin is None:
            assert first_mesh is not None
            posed = (
                np.asarray(first_mesh.vertices, dtype=np.float64)
                @ Rotation.from_quat(
                    [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
                ).as_matrix().T
                + position
            )
            origin = np.asarray(
                [position[0], position[1], float(posed[:, 2].min())],
                dtype=np.float64,
            )
        qpos = qpos.copy()
        qpos[:, :3] -= origin
        frame_qpos.append(qpos)
        frame_position.append(
            np.stack([item["pose"][0] - origin for item in scene_objects]))
        frame_quaternion.append(
            np.stack([item["pose"][1] for item in scene_objects]))

        with np.load(source_result_path, allow_pickle=False) as source_data:
            source_indices = np.asarray(source_data["hand_index"], dtype=np.int64)
            source_joints = np.asarray(source_data["joints_cam"], dtype=np.float64)
            source_vertices = np.asarray(source_data["verts_cam"], dtype=np.float64)
        raw_keypoints = {
            int(hand_index): source_joints[slot]
            for slot, hand_index in enumerate(source_indices)
        }
        raw_vertices = {
            int(hand_index): source_vertices[slot]
            for slot, hand_index in enumerate(source_indices)
        }
        keypoints = []
        vertices = []
        for hand_index in hand_indices:
            index = int(hand_index)
            if index not in raw_keypoints or index not in raw_vertices:
                raise KeyError(f"{frame_id}: source hand {hand_index} is missing")
            keypoints.append(raw_keypoints[index] - origin)
            vertices.append(raw_vertices[index] - origin)
        frame_keypoints.append(np.stack(keypoints))
        frame_vertices.append(np.stack(vertices))

    assert hand_sides is not None
    assert joint_names is not None
    assert robot_scale is not None
    assert first_mesh_path is not None
    assert first_mesh is not None
    position_array = np.asarray(frame_position, dtype=np.float64)
    quaternion_array = np.asarray(frame_quaternion, dtype=np.float64)
    keypoint_array = np.stack(frame_keypoints)
    vertex_array = np.stack(frame_vertices)
    qpos_array = np.stack(frame_qpos)
    source_indices_out = np.asarray(
        [numeric for _, numeric, _, _ in selected], dtype=np.int64
    )

    # ---- optional densification of a SPARSE, unevenly spaced Stage 7 -------

    if dense_fps > 0.0:
        if source_timestamps is None:
            raise ValueError("dense_fps requires --source-timestamps")
        times_by_frame = _load_source_timestamps(Path(source_timestamps))
        missing = [int(n) for n in source_indices_out if int(n) not in times_by_frame]
        if missing:
            raise KeyError(f"no capture timestamp for source frames {missing[:6]}")
        key_times = np.asarray(
            [times_by_frame[int(n)] for n in source_indices_out], dtype=np.float64
        )
        key_times -= key_times[0]
        if np.any(np.diff(key_times) <= 0.0):
            raise ValueError("source timestamps are not strictly increasing")
        step = 1.0 / float(dense_fps)
        grid = np.arange(0.0, key_times[-1] + 0.5 * step, step)
        grid[-1] = min(grid[-1], key_times[-1])
        qpos_dense = np.empty((len(grid),) + qpos_array.shape[1:], dtype=np.float64)
        columns = list(range(3)) + list(range(7, qpos_array.shape[-1]))
        for side_index in range(qpos_array.shape[1]):
            qpos_dense[:, side_index][:, columns] = _pchip_axis(
                key_times, qpos_array[:, side_index][:, columns], grid)
            qpos_dense[:, side_index, 3:7] = _rotation_spline(
                key_times, qpos_array[:, side_index, 3:7], grid)
        # A uniform grid does not in general contain the keyframe times, so the
        # knot check evaluates the SAME interpolant at the key times instead of
        # sampling the grid; it validates the column mapping and the ordering.
        knot_check = np.stack([
            _pchip_axis(key_times, qpos_array[:, side][:, columns], key_times)
            for side in range(qpos_array.shape[1])
        ], axis=1)
        drift = float(np.abs(knot_check - qpos_array[:, :, columns]).max())
        if drift > 1.0e-9:
            raise RuntimeError(
                f"densified hand does not reproduce the Stage 7 keyframes ({drift:.3g})")
        quat_dense = np.empty((len(grid),) + quaternion_array.shape[1:], dtype=np.float64)
        for slot in range(quaternion_array.shape[1]):
            quat_dense[:, slot] = _rotation_spline(
                key_times, quaternion_array[:, slot], grid)
        qpos_array = qpos_dense
        position_array = _pchip_axis(key_times, position_array, grid)
        quaternion_array = quat_dense
        keypoint_array = _pchip_axis(key_times, keypoint_array, grid)
        vertex_array = _pchip_axis(key_times, vertex_array, grid)
        # After densification a row is a grid sample, not a source frame; the
        # contract wants strictly increasing indices and build_input.py's own
        # `stage7pchip` mode resolves this the same way (build_input.py:682).
        nearest_source = source_indices_out[
            np.abs(grid[:, None] - key_times[None, :]).argmin(axis=1)]
        source_indices_out = np.arange(len(grid), dtype=np.int64)
        fps = float(dense_fps)
        print(
            f"[densify] {len(key_times)} keyframes over {key_times[-1]:.3f} s "
            f"-> {len(grid)} frames @ {fps:g} fps ({grid[-1]:.3f} s); "
            f"real keyframe gaps {np.diff(key_times).min()*1000:.0f}-"
            f"{np.diff(key_times).max()*1000:.0f} ms; rows now index the grid, "
            f"nearest source frames {nearest_source[0]}-{nearest_source[-1]}",
            flush=True,
        )
    object_dicts = [{"mesh": mesh} for mesh in object_meshes]
    contact = _infer_link_contacts(
        keypoint_array,
        vertex_array,
        object_dicts,
        position_array,
        quaternion_array,
        contact_distance_m,
    )
    object_rotation = Rotation.from_quat(
        [
            quaternion_array[0, 0, 1],
            quaternion_array[0, 0, 2],
            quaternion_array[0, 0, 3],
            quaternion_array[0, 0, 0],
        ]
    ).as_matrix()
    object_vertices_local = (
        np.asarray(first_mesh.vertices, dtype=np.float64)
        @ object_rotation.T
        + position_array[0, 0]
    )
    fitted = (
        None
        if first_moge_path is None
        else _fit_support_plane_from_moge(
            first_moge_path,
            origin,
            object_vertices_local,
        )
    )
    if fitted is not None:
        support_normal, support_offset = fitted
        support_source = _point_cloud_support_source(first_moge_path)
    else:
        support_normal, support_offset, support_source = _infer_virtual_support_plane(
            vertex_array,
            [{"mesh": first_mesh}],
            position_array,
            quaternion_array,
            contact,
        )
    # Per-object mass.  A single --object-mass applies to every object; a
    # comma-separated list gives one value per object in `object_names` order.
    masses = [float(value) for value in str(object_mass).split(",")] \
        if isinstance(object_mass, str) else [float(object_mass)]
    if len(masses) == 1:
        masses = masses * len(object_names)
    if len(masses) != len(object_names) or any(value <= 0.0 for value in masses):
        raise ValueError(
            f"object mass {object_mass!r} does not give a positive value for "
            f"each of {object_names}")
    mass_array = np.asarray(masses, dtype=np.float64)

    # Which object each hand is holding.  With one object this is all zeros --
    # the historical value -- so single-object runs are unchanged.
    if len(object_names) == 1:
        assignment = np.zeros(len(hand_sides), dtype=np.int64)
    else:
        from .object_contacts import _assign_hands_to_objects

        assignment = _assign_hands_to_objects(
            keypoint_array,
            vertex_array,
            object_dicts,
            position_array,
            quaternion_array,
        )

    return_value = ShadowTrajectory(
        fps=fps,
        robot_hand=robot_hand or "shadow",
        hand_sides=hand_sides,
        hand_qpos=qpos_array,
        hand_keypoints=keypoint_array,
        joint_names=joint_names,
        robot_scale=robot_scale,
        object_names=object_names,
        object_mesh_paths=tuple(str(path) for path in object_mesh_paths),
        object_mesh_scale=np.ones((len(object_names), 3), dtype=np.float64),
        object_mass=mass_array,
        object_dynamic=np.ones(len(object_names), dtype=np.bool_),
        object_position=position_array,
        object_quaternion=quaternion_array,
        hand_object_assignment=assignment,
        contact_object_index=_collapse_contacts(contact, robot_hand or "shadow"),
        source_frame_indices=source_indices_out,
        support_plane_normal=support_normal,
        support_plane_offset=support_offset,
        support_plane_source=support_source,
    )
    return_value.to_npz(output_path)
    return return_value


def _collapse_contacts(contact: np.ndarray, robot_hand: str) -> np.ndarray:
    """Map the 20 reference contact slots to the robot hand's links.

    Shadow already uses all 20 slots. Other hands use the same mapping as
    the replay pipeline, which combines the slots into 15 links for XHand.
    """
    if robot_hand == "shadow":
        return contact
    from omnihoi.robot_hand import collapse_contact_links, get_profile
    return collapse_contact_links(contact, get_profile(robot_hand))

def _point_cloud_support_source(path: Path) -> str:
    """Name the cloud the support plane was actually fitted on.

    The per-frame cloud is always written to ``moge2.npz``, but that filename is
    historical: on an RGBD capture the upstream ``sensor_rgbd_aligned_depth``
    backend passes the measured depth straight through (anchor scale 1.0, shift
    0.0), so the plane is fitted on RealSense metres, not on a monocular
    network's guess.  Reporting it as "moge_..." regardless has already sent one
    investigation down the wrong path, so read the backend the file records.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            if "backend" not in data.files:
                return "moge_point_cloud_ransac_support"
            backend = str(np.asarray(data["backend"]).item())
    except (OSError, ValueError, KeyError):
        return "moge_point_cloud_ransac_support"
    return f"{backend}_point_cloud_ransac_support"


def _fit_support_plane_from_moge(
    path: Path,
    origin_camera: np.ndarray,
    object_vertices_local: np.ndarray,
) -> tuple[np.ndarray, float] | None:
    with np.load(path, allow_pickle=False) as data:
        points = np.asarray(data["points"], dtype=np.float64)[::6, ::6].reshape(-1, 3)
        normals = np.asarray(data["normal"], dtype=np.float64)[::6, ::6].reshape(-1, 3)
        valid = np.asarray(data["valid"], dtype=np.bool_)[::6, ::6].reshape(-1)
    valid &= np.isfinite(points).all(axis=1) & np.isfinite(normals).all(axis=1)
    points = points[valid] - origin_camera
    normals = normals[valid]
    normal_norm = np.linalg.norm(normals, axis=-1)
    keep = normal_norm > 1.0e-6
    points = points[keep]
    normals = normals[keep] / normal_norm[keep, None]
    if len(points) < 50:
        return None
    center = np.mean(object_vertices_local, axis=0)
    radius = max(0.25, 2.0 * float(np.linalg.norm(np.ptp(object_vertices_local, axis=0))))
    nearby = np.linalg.norm(points - center, axis=-1) <= radius
    points = points[nearby]
    normals = normals[nearby]
    if len(points) < 50:
        return None
    candidate_indices = np.linspace(
        0,
        len(points) - 1,
        min(512, len(points)),
        dtype=np.int64,
    )
    best = None
    cosine = np.cos(np.deg2rad(15.0))
    for index in candidate_indices:
        normal = normals[index].copy()
        offset = float(np.dot(normal, points[index]))
        object_signed = object_vertices_local @ normal - offset
        if np.median(object_signed) < 0.0:
            normal *= -1.0
            offset *= -1.0
            object_signed *= -1.0
        if np.mean(object_signed >= -0.005) < 0.95:
            continue
        bottom_gap = float(np.quantile(object_signed, 0.01))
        if not -0.01 <= bottom_gap <= 0.05:
            continue
        point_distance = np.abs(points @ normal - offset)
        aligned = np.abs(normals @ normal) >= cosine
        inliers = (point_distance <= 0.008) & aligned
        count = int(inliers.sum())
        if count < 50:
            continue
        score = count - 500.0 * abs(bottom_gap)
        if best is None or score > best[0]:
            best = (score, normal, inliers)
    if best is None:
        return None
    _, normal, inliers = best
    aligned_normals = normals[inliers].copy()
    aligned_normals[(aligned_normals @ normal) < 0.0] *= -1.0
    normal = np.mean(aligned_normals, axis=0)
    normal /= np.linalg.norm(normal)
    offset = float(np.median(points[inliers] @ normal))
    if np.median(object_vertices_local @ normal - offset) < 0.0:
        normal *= -1.0
        offset *= -1.0
    return normal, offset


def _pose_in_camera(object_pose: dict, camera: dict) -> tuple[np.ndarray, np.ndarray]:
    """One object's world pose expressed in the camera frame (position, wxyz)."""
    object_rotation_world = Rotation.from_quat(
        _wxyz_to_xyzw(object_pose["quaternion_wxyz"])
    )
    object_position_world = np.asarray(object_pose["position"], dtype=np.float64)
    camera_rotation_world = Rotation.from_quat(
        _wxyz_to_xyzw(camera["quat_wxyz_ros"])
    )
    camera_position_world = np.asarray(camera["position"], dtype=np.float64)
    world_to_camera = camera_rotation_world.inv()
    rotation_camera = world_to_camera * object_rotation_world
    position_camera = world_to_camera.apply(
        object_position_world - camera_position_world
    )
    return position_camera, xyzw_to_wxyz(rotation_camera.as_quat())


def _scene_objects(record: dict) -> list[dict]:
    """Every placed object of this frame, primary first.

    ``consolidate_run.py`` folds a bimanual task's second object into each
    frame's ``scene_objects``; a single-object run has only the contact object,
    which is then reconstructed from the flat ``obj_mesh`` / ``object_pose``
    fields so both shapes take the same path.
    """
    camera = record["camera"]
    listed = record.get("scene_objects")
    if isinstance(listed, list) and listed:
        primary = str(record.get("contact_object_id") or "")
        ordered = sorted(listed, key=lambda item: str(item.get("number")) != primary)
        return [
            {
                "name": str(item.get("number") or f"object_{index}"),
                "mesh_path": Path(item["obj_mesh"]).resolve(),
                "pose": _pose_in_camera(item["object_pose"], camera),
            }
            for index, item in enumerate(ordered)
        ]
    return [
        {
            "name": str(record.get("contact_object_id") or "active_object"),
            "mesh_path": Path(record["obj_mesh"]).resolve(),
            "pose": _pose_in_camera(record["object_pose"], camera),
        }
    ]


def _object_pose_in_camera(record: dict) -> tuple[np.ndarray, np.ndarray]:
    object_pose = record["object_pose"]
    object_rotation_world = Rotation.from_quat(
        _wxyz_to_xyzw(object_pose["quaternion_wxyz"])
    )
    object_position_world = np.asarray(object_pose["position"], dtype=np.float64)
    camera = record["camera"]
    camera_rotation_world = Rotation.from_quat(
        _wxyz_to_xyzw(camera["quat_wxyz_ros"])
    )
    camera_position_world = np.asarray(camera["position"], dtype=np.float64)
    world_to_camera = camera_rotation_world.inv()
    rotation_camera = world_to_camera * object_rotation_world
    position_camera = world_to_camera.apply(
        object_position_world - camera_position_world
    )
    return position_camera, xyzw_to_wxyz(rotation_camera.as_quat())


def _wxyz_to_xyzw(value) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return quaternion[[1, 2, 3, 0]]


def _frame_number(frame_id: str) -> int:
    try:
        return int(frame_id.rsplit("_", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"invalid OmniHOI frame id {frame_id!r}") from error


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect dense OmniHOI Stage 7 outputs into a Shadow trajectory"
    )
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument(
        "--object-mass", type=str, default="0.02",
        help="kg; one value for every object, or a comma-separated value per "
             "object in scene order (contact object first)")
    parser.add_argument("--contact-distance", type=float, default=0.005)
    parser.add_argument(
        "--source-timestamps", type=Path, default=None,
        help="JSON with the real capture time of each SOURCE frame; needed "
             "when the Stage 7 frames are sparse or unevenly spaced")
    parser.add_argument(
        "--dense-fps", type=float, default=0.0,
        help="resample every per-frame array onto a uniform grid at this rate "
             "using --source-timestamps (0 = off, keep one row per Stage 7 "
             "frame).  Pick a rate that divides the MuJoCo timestep, e.g. 60.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    trajectory = prepare_omnihoi_shadow_sequence(
        args.out_root,
        args.output,
        fps=args.fps,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        object_mass=args.object_mass,
        contact_distance_m=args.contact_distance,
        source_timestamps=args.source_timestamps,
        dense_fps=args.dense_fps,
    )
    print(
        f"output={args.output} frames={trajectory.frame_count} "
        f"source={trajectory.source_frame_indices[0]}-"
        f"{trajectory.source_frame_indices[-1]} hands={trajectory.hand_sides} "
        f"contacts={int(trajectory.contact_mask.sum())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
