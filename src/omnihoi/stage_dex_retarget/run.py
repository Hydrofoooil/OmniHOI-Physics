"""Retarget MANO with Wuji, then apply per-finger MANO contact guidance.

The formal Stage 7 bridge keeps the standard robot-hand geometry unchanged.
It first runs native-scale Wuji retargeting for every hand. Stage 6 authority
hands then derive filled 5 mm MANO/object contact regions and the chain repair
(contact_refine.py / chain_repair.py) moves the robot hand out of the object and
onto those regions. Stage 4-bypassed hands keep the unmodified Wuji result.
Outputs per frame: result.npz / result.json, the camera-frame GLB and overlay,
and the contact-guidance GLB and overlay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from omnihoi import layout
from omnihoi.config import load_config
from omnihoi.stage_dex_retarget.contact_guidance import (
    CONTACT_GUIDANCE_SCHEMA_VERSION,
    FINGER_NAMES,
    MANO_VERTEX_LABEL_PATH,
    build_contact_guidance,
    empty_contact_guidance,
)
from omnihoi.stage_dex_retarget.contact_refine import (
    CONTACT_OPTIMIZER_ID,
    CONTACT_REFINER_SCHEMA_VERSION,
    ContactRefiner,
    validate_contact_config,
)
from omnihoi.stage_dex_retarget.hand_profiles import SHADOW_JOINT_ORDER, asset_dir_sha256, get_profile
from omnihoi.stage_grasp_refine.provenance import SCHEMA_VERSION as STAGE6_SCHEMA_VERSION


METHOD_NAME = "Wuji Adaptive Analytical + MANO Contact Guidance"
METHOD_TAG = "wuji_mano_contact_guidance"
NATIVE_SCALE_MODE = "native_robot_scale"
STAGE7_SCHEMA_VERSION = 4
_WORKER_STATE: dict = {}
#: Shadow joint order, kept under its old name for the Stage 8 bridge.
STAGE8_JOINT_ORDER = SHADOW_JOINT_ORDER


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def source_sha256(root: Path) -> str:
    paths = sorted((root / "wuji_retargeting").rglob("*.py"))
    if not paths:
        raise FileNotFoundError(f"wuji-retargeting Python sources missing under {root}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def contact_model_hashes(profile, cfg) -> dict[str, str]:
    """Fingerprint the kinematics, distance field and hand assets."""
    root = Path(__file__).resolve().parents[1]
    sources = sorted((root / "geometry").glob("*.py"))
    sources.extend(Path(__file__).with_name(name) for name in ("contact_refine.py", "hand_profiles.py"))
    assets = profile.contact_asset_root(cfg)
    if not sources or not assets.is_dir():
        raise FileNotFoundError(f"contact sources/assets missing under {root} / {assets}")
    digest = hashlib.sha256()
    for path in sources:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return {
        "contact_geometry_sha256": digest.hexdigest(),
        "contact_assets_sha256": asset_dir_sha256(assets),
    }


def _mesh_path(urdf_path: Path, filename: str) -> Path:
    if filename.startswith("package://"):
        filename = filename.split("/", 3)[-1]
    path = Path(filename)
    if not path.is_absolute():
        path = urdf_path.parent / path
    return path.resolve()


def urdf_assets_sha256(urdf_path: Path) -> str:
    root = ET.parse(urdf_path).getroot()
    paths = [urdf_path.resolve()]
    paths.extend(_mesh_path(urdf_path, mesh.attrib["filename"]) for mesh in root.iter("mesh"))
    unique = list(dict.fromkeys(paths))
    missing = [str(path) for path in unique if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"hand URDF references missing assets: {missing[:8]}")
    digest = hashlib.sha256()
    for path in unique:
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_manifest(cfg, sample_filter: str | None) -> list[dict]:
    rows = json.loads(Path(cfg.manifest_path).read_text())
    selected = []
    for row in rows:
        key = f"{row['category']}/{row['sample_id']}"
        if sample_filter and sample_filter not in (key, row["sample_id"]):
            continue
        flags = row.get("flags") or {}
        source_stage = int(flags.get("retarget_source_stage", 6 if flags.get("contact") is True else 4))
        if source_stage not in (4, 6):
            raise ValueError(f"{key}: retarget_source_stage must be 4 or 6, got {source_stage}")
        source_override = flags.get("retarget_source_result")
        if source_override:
            source_result = Path(str(source_override))
            if not source_result.is_file():
                raise FileNotFoundError(f"{key}: missing authoritative hand result: {source_result}")
            with np.load(source_result, allow_pickle=False) as data:
                required = {
                    "sample_key",
                    "hand_index",
                    "is_right",
                    "joints_cam",
                    "verts_cam",
                    "faces",
                    "hand_scale",
                    "hand_source_stage",
                }
                missing = sorted(required - set(data.files))
                if missing:
                    raise RuntimeError(f"{key}: authoritative hand result missing {missing}")
        elif source_stage == 6:
            source_result = (
                Path(
                    layout.sample_dir(
                        cfg.out_root, layout.STAGE_GRASP_REFINE, row["category"], row["sample_id"]
                    )
                )
                / "result.npz"
            )
            if not source_result.is_file():
                raise FileNotFoundError(f"{key}: contact frame missing Stage 6 result: {source_result}")
            with np.load(source_result, allow_pickle=False) as data:
                if int(np.asarray(data["schema_version"]).item()) != STAGE6_SCHEMA_VERSION:
                    raise RuntimeError(f"{key}: stale Stage 6 result")
        else:
            source_result = Path(layout.stage4_npz(cfg.out_root, row["category"], row["sample_id"]))
            if not source_result.is_file():
                raise FileNotFoundError(f"{key}: non-contact frame missing Stage 4 result: {source_result}")
            with np.load(source_result, allow_pickle=False) as data:
                required = {
                    "sample_key",
                    "hand_index",
                    "is_right",
                    "joints_cam",
                    "verts_cam",
                    "faces",
                    "hand_scale",
                }
                missing = sorted(required - set(data.files))
                if missing:
                    raise RuntimeError(f"{key}: Stage 4 retarget source missing {missing}")
        selected.append(
            dict(
                row, key=key, retarget_source_stage=source_stage, retarget_source_result=str(source_result)
            )
        )
    if not selected:
        raise RuntimeError(f"no retarget samples selected by {sample_filter!r}")
    return selected


def sample_fingerprint(
    cfg,
    row: dict,
    hyper_path: Path,
    wuji_source_hash: str,
    urdf_asset_hashes: dict[str, str],
    contact_hashes: dict[str, str],
) -> str:
    simulation_path = simulation_record_path(cfg, row["sample_id"])
    payload = {
        "schema_version": STAGE7_SCHEMA_VERSION,
        "sample_key": row["key"],
        "retarget_source_stage": row["retarget_source_stage"],
        "retarget_source_sha256": file_sha256(row["retarget_source_result"]),
        "record_sha256": file_sha256(row["record_json"]),
        "generated_image_sha256": (file_sha256(row["gen_png"]) if Path(row["gen_png"]).is_file() else None),
        "simulation_record_sha256": (file_sha256(simulation_path) if simulation_path else None),
        "hyper_sha256": file_sha256(hyper_path),
        "stage7_bridge_sha256": file_sha256(__file__),
        "contact_refiner_sha256": file_sha256(Path(__file__).with_name("contact_refine.py")),
        "contact_guidance_sha256": file_sha256(Path(__file__).with_name("contact_guidance.py")),
        "chain_repair_sha256": file_sha256(Path(__file__).with_name("chain_repair.py")),
        "mano_repair_geometry_sha256": file_sha256(
            Path(__file__).parents[1] / "stage_mano_repair" / "geometry.py"
        ),
        "mano_vertex_finger_labels_sha256": file_sha256(MANO_VERTEX_LABEL_PATH),
        "contact_refiner_schema_version": CONTACT_REFINER_SCHEMA_VERSION,
        "contact_guidance_schema_version": CONTACT_GUIDANCE_SCHEMA_VERSION,
        "wuji_source_sha256": wuji_source_hash,
        "shadow_urdf_assets_sha256": urdf_asset_hashes,
        **contact_hashes,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def marker_current(path: Path, fingerprint: str, robot_hand: str | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        marker = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    # Reuse is by existence, but one output root holds one hand: a result left
    # by a different robot would otherwise be handed on as this robot's pose.
    if robot_hand is not None and marker.get("robot_hand") not in (None, robot_hand):
        raise RuntimeError(
            f"{path} holds a {marker.get('robot_hand')!r} result but "
            f"{robot_hand!r} was requested; use a separate output root per "
            f"hand, or --force to overwrite"
        )
    required = [
        "result_npz",
        "scene_camera_glb",
        "scene_overlay_png",
        "contact_guidance_glb",
        "contact_guidance_overlay_png",
    ]
    return (
        marker.get("schema_version") == STAGE7_SCHEMA_VERSION
        and marker.get("backend") == "wuji-retargeting"
        # input_fingerprint is recorded in the marker but not compared
        and (marker.get("solver") or {}).get("object_aware") is True
        and int((marker.get("solver") or {}).get("contact_refiner_schema_version", -1))
        == CONTACT_REFINER_SCHEMA_VERSION
        and int((marker.get("solver") or {}).get("contact_guidance_schema_version", -1))
        == CONTACT_GUIDANCE_SCHEMA_VERSION
        and (marker.get("robot_scale_authority") or {}).get("mode") == NATIVE_SCALE_MODE
        and all(
            marker.get(name) and Path(marker[name]).is_file() and Path(marker[name]).stat().st_size > 0
            for name in required
        )
    )


def add_named(scene: trimesh.Scene, name: str, geometry) -> None:
    scene.add_geometry(geometry, geom_name=name, node_name=name)


def project_lines(
    image: np.ndarray, mesh: trimesh.Trimesh, K: np.ndarray, colour: tuple[int, int, int], target_lines: int
) -> None:
    vertices = np.asarray(mesh.vertices, np.float64)
    faces = np.asarray(mesh.faces, np.int64)
    uv = np.stack(
        [
            K[0, 0] * vertices[:, 0] / vertices[:, 2] + K[0, 2],
            K[1, 1] * vertices[:, 1] / vertices[:, 2] + K[1, 2],
        ],
        axis=1,
    )
    stride = max(1, len(faces) // target_lines)
    for triangle in uv[faces[::stride]]:
        if np.isfinite(triangle).all():
            cv2.polylines(image, [triangle.astype(np.int32)], True, colour, 1)


def simulation_record_path(cfg, sample_id: str) -> str | None:
    """The frame's scene record (real video: the pseudo record), as recorded in its
    prompt.json; provenance of the fingerprint only."""
    prompt_path = Path(cfg.realimage_root) / sample_id / "prompt.json"
    if not prompt_path.is_file():
        return None
    path = json.loads(prompt_path.read_text()).get("simulation_record_json")
    if not path:
        return None
    path = Path(os.path.expanduser(str(path)))
    if not path.is_absolute():
        path = prompt_path.parent / path
    return os.path.realpath(path)


def object_camera_mesh(record: dict) -> trimesh.Trimesh:
    mesh = trimesh.load(record["obj_mesh"], force="mesh", process=False)
    pose = record["object_pose"]
    transform = trimesh.transformations.quaternion_matrix(np.asarray(pose["quaternion_wxyz"], np.float64))
    transform[:3, 3] = np.asarray(pose["position"], np.float64)
    mesh.apply_transform(transform)
    return mesh


def _origin_pose(element: ET.Element | None) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    if element is None:
        return pose
    xyz = np.fromstring(element.attrib.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(element.attrib.get("rpy", "0 0 0"), sep=" ")
    if xyz.shape != (3,) or rpy.shape != (3,):
        raise ValueError(f"invalid URDF origin: {element.attrib}")
    pose[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    pose[:3, 3] = xyz
    return pose


def _as_mesh(value) -> trimesh.Trimesh:
    if isinstance(value, trimesh.Trimesh):
        return value
    if isinstance(value, trimesh.Scene):
        geometry = value.to_geometry()
        if isinstance(geometry, trimesh.Trimesh):
            return geometry
        return trimesh.util.concatenate(list(geometry))
    raise TypeError(f"unsupported mesh type {type(value).__name__}")


def _visual_mesh(visual: ET.Element, urdf_path: Path) -> trimesh.Trimesh:
    geometry = visual.find("geometry")
    if geometry is None:
        raise ValueError("URDF visual has no geometry")
    mesh_element = geometry.find("mesh")
    if mesh_element is not None:
        path = _mesh_path(urdf_path, mesh_element.attrib["filename"])
        mesh = _as_mesh(trimesh.load(path, force="scene", process=False))
        scale = np.fromstring(mesh_element.attrib.get("scale", "1 1 1"), sep=" ")
        if scale.shape != (3,):
            raise ValueError(f"invalid mesh scale in {urdf_path}: {scale}")
        mesh.vertices = np.asarray(mesh.vertices, np.float64) * scale
    elif geometry.find("box") is not None:
        size = np.fromstring(geometry.find("box").attrib["size"], sep=" ")
        mesh = trimesh.creation.box(extents=size)
    elif geometry.find("sphere") is not None:
        radius = float(geometry.find("sphere").attrib["radius"])
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    elif geometry.find("cylinder") is not None:
        cylinder = geometry.find("cylinder")
        mesh = trimesh.creation.cylinder(
            radius=float(cylinder.attrib["radius"]), height=float(cylinder.attrib["length"]), sections=32
        )
    else:
        raise ValueError(f"unsupported visual geometry in {urdf_path}")
    mesh.apply_transform(_origin_pose(visual.find("origin")))
    return mesh


def load_hand_assets(urdf_path: Path, palm_link: str = "palm") -> dict:
    """Link names and per-link visual meshes of one hand URDF."""
    root = ET.parse(urdf_path).getroot()
    link_names = [link.attrib["name"] for link in root.findall("link") if link.attrib["name"] != "world"]
    visuals = {}
    for link in root.findall("link"):
        name = link.attrib["name"]
        if name in {"world", "forearm"}:
            continue
        values = [_visual_mesh(visual, urdf_path) for visual in link.findall("visual")]
        if values:
            visuals[name] = values
    if palm_link not in link_names or not visuals:
        raise ValueError(f"invalid hand URDF visual contract: {urdf_path}")
    return {
        "urdf": urdf_path,
        "link_names": link_names,
        "visuals": visuals,
    }


def articulated_hand_mesh(assets: dict, link_poses: np.ndarray) -> trimesh.Trimesh:
    names = assets["link_names"]
    if link_poses.shape != (len(names), 4, 4):
        raise ValueError(f"link pose shape {link_poses.shape} does not match {len(names)} links")
    pose_by_name = dict(zip(names, link_poses, strict=True))
    parts = []
    for link_name, local_meshes in assets["visuals"].items():
        for local_mesh in local_meshes:
            mesh = local_mesh.copy()
            mesh.apply_transform(pose_by_name[link_name])
            parts.append(mesh)
    if not parts:
        raise RuntimeError("hand has no articulated visual geometry")
    hand = trimesh.util.concatenate(parts)
    hand.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=np.asarray([96, 103, 113, 255], np.uint8),
            metallicFactor=0.1,
            roughnessFactor=0.72,
            doubleSided=True,
        )
    )
    return hand


GUIDANCE_COLOURS = np.asarray(
    [
        [239, 68, 68, 255],
        [245, 158, 11, 255],
        [234, 179, 8, 255],
        [76, 175, 80, 255],
        [59, 130, 246, 255],
    ],
    np.uint8,
)
GUIDANCE_PALM_COLOUR = np.asarray([168, 85, 247, 255], np.uint8)


def export_contact_guidance(path: Path, object_mesh: trimesh.Trimesh, hands: list[dict]) -> None:
    scene = trimesh.Scene()
    add_named(scene, "object_mesh", object_mesh.copy())
    for hand in hands:
        guidance = hand["contact_guidance"]
        hand_index = hand["hand_index"]
        side = hand["side"]
        for finger, name in enumerate(FINGER_NAMES):
            mano_mask = guidance["mano_filled_masks"][finger]
            if np.any(mano_mask):
                points = guidance["mano_vertices"][mano_mask]
                colours = np.repeat(GUIDANCE_COLOURS[finger][None], len(points), axis=0)
                geometry_name = f"mano_hand{hand_index}_{side}_{name}_contact"
                add_named(scene, geometry_name, trimesh.points.PointCloud(vertices=points, colors=colours))
            object_mask = guidance["object_filled_masks"][finger]
            if np.any(object_mask):
                points = guidance["object_points"][object_mask]
                colour = GUIDANCE_COLOURS[finger].copy()
                colour[3] = 210
                colours = np.repeat(colour[None], len(points), axis=0)
                geometry_name = f"object_hand{hand_index}_{side}_{name}_target"
                add_named(scene, geometry_name, trimesh.points.PointCloud(vertices=points, colors=colours))
        mano_palm = guidance["mano_all_filled_mask"] & ~np.any(guidance["mano_filled_masks"], axis=0)
        if np.any(mano_palm):
            points = guidance["mano_vertices"][mano_palm]
            colours = np.repeat(GUIDANCE_PALM_COLOUR[None], len(points), axis=0)
            add_named(
                scene,
                f"mano_hand{hand_index}_{side}_palm_contact",
                trimesh.points.PointCloud(vertices=points, colors=colours),
            )
        object_palm = guidance["object_all_filled_mask"] & ~np.any(guidance["object_filled_masks"], axis=0)
        if np.any(object_palm):
            points = guidance["object_points"][object_palm]
            colour = GUIDANCE_PALM_COLOUR.copy()
            colour[3] = 210
            colours = np.repeat(colour[None], len(points), axis=0)
            add_named(
                scene,
                f"object_hand{hand_index}_{side}_palm_target",
                trimesh.points.PointCloud(vertices=points, colors=colours),
            )
    scene.export(path)


def export_contact_guidance_overlay(
    image: np.ndarray, K: np.ndarray, hands: list[dict], path: Path
) -> None:
    output = np.asarray(image).copy()
    height, width = output.shape[:2]
    for hand in hands:
        guidance = hand["contact_guidance"]
        for finger in range(len(FINGER_NAMES)):
            colour = tuple(map(int, GUIDANCE_COLOURS[finger, :3][::-1]))
            for points, radius in (
                (guidance["object_points"][guidance["object_filled_masks"][finger]], 1),
                (guidance["mano_vertices"][guidance["mano_filled_masks"][finger]], 3),
            ):
                if not len(points):
                    continue
                valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-6)
                points = points[valid]
                uv = np.column_stack(
                    (
                        K[0, 0] * points[:, 0] / points[:, 2] + K[0, 2],
                        K[1, 1] * points[:, 1] / points[:, 2] + K[1, 2],
                    )
                )
                uv = np.rint(uv).astype(np.int32)
                inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
                for x, y in uv[inside]:
                    cv2.circle(output, (int(x), int(y)), radius, colour, -1, lineType=cv2.LINE_AA)
        palm_colour = tuple(map(int, GUIDANCE_PALM_COLOUR[:3][::-1]))
        palm_regions = (
            (
                guidance["object_points"][
                    guidance["object_all_filled_mask"] & ~np.any(guidance["object_filled_masks"], axis=0)
                ],
                1,
            ),
            (
                guidance["mano_vertices"][
                    guidance["mano_all_filled_mask"] & ~np.any(guidance["mano_filled_masks"], axis=0)
                ],
                3,
            ),
        )
        for points, radius in palm_regions:
            if not len(points):
                continue
            valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-6)
            points = points[valid]
            uv = np.column_stack(
                (
                    K[0, 0] * points[:, 0] / points[:, 2] + K[0, 2],
                    K[1, 1] * points[:, 1] / points[:, 2] + K[1, 2],
                )
            )
            uv = np.rint(uv).astype(np.int32)
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
            for x, y in uv[inside]:
                cv2.circle(output, (int(x), int(y)), radius, palm_colour, -1, lineType=cv2.LINE_AA)
    if not cv2.imwrite(str(path), output):
        raise RuntimeError(f"failed to write {path}")


def _root_pose_cam(solver, qpos: np.ndarray, wrist_pose_cam: np.ndarray) -> np.ndarray:
    robot = solver.optimizer.robot
    robot.compute_forward_kinematics(qpos)
    palm_pose = robot.get_link_pose(robot.get_link_index(solver.optimizer.origin_link_name))
    root = np.asarray(wrist_pose_cam, np.float64).copy()
    root[:3, 3] -= root[:3, :3] @ palm_pose[:3, 3]
    return root


def _link_poses_from_root(
    solver, native_qpos: np.ndarray, root_pose_cam: np.ndarray, link_names: list[str]
) -> np.ndarray:
    robot = solver.optimizer.robot
    robot.compute_forward_kinematics(native_qpos)
    return np.stack(
        [root_pose_cam @ robot.get_link_pose(robot.get_link_index(name)) for name in link_names]
    )


def _camera_keypoint_errors_mm(
    solver, native_qpos: np.ndarray, root_pose_cam: np.ndarray, joints_cam: np.ndarray
) -> tuple[float, float]:
    robot = solver.optimizer.robot
    optimizer = solver.optimizer
    robot.compute_forward_kinematics(native_qpos)

    def positions(indices) -> np.ndarray:
        model = np.stack(
            [robot.get_link_pose(optimizer.computed_link_indices[index])[:3, 3] for index in indices]
        )
        return model @ root_pose_cam[:3, :3].T + root_pose_cam[:3, 3]

    pip = positions(optimizer.link3_indices)
    dip = positions(optimizer.link4_indices)
    tip = positions(optimizer.task_indices)
    target = np.asarray(joints_cam, np.float64)
    errors = np.concatenate(
        [
            np.linalg.norm(pip - target[optimizer.MP_PIP_INDICES], axis=1),
            np.linalg.norm(dip - target[optimizer.MP_DIP_INDICES], axis=1),
            np.linalg.norm(tip - target[optimizer.MP_TIP_INDICES], axis=1),
        ]
    )
    tip_errors = np.linalg.norm(tip - target[optimizer.MP_TIP_INDICES], axis=1)
    return float(errors.mean() * 1000.0), float(tip_errors.mean() * 1000.0)


def _quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(rotation).as_quat()
    result = np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], np.float64)
    if result[0] < 0.0:
        result *= -1.0
    return result / np.linalg.norm(result)


def _root_pose_from_qpos(qpos: np.ndarray, width: int = 31) -> np.ndarray:
    value = np.asarray(qpos, np.float64)
    if value.shape != (width,):
        raise ValueError(f"hand qpos must have shape ({width},)")
    quaternion = value[3:7] / np.linalg.norm(value[3:7])
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Rotation.from_quat(
        [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
    ).as_matrix()
    pose[:3, 3] = value[:3]
    return pose


def solve_hand(
    solver,
    assets: dict,
    joints_cam: np.ndarray,
    mano_vertices: np.ndarray,
    mano_faces: np.ndarray,
    hand_index: int,
    side: str,
    source_stage: int,
    object_mesh: trimesh.Trimesh,
    contact_refiner: ContactRefiner,
    *,
    wuji_frame=None,
) -> dict:
    profile = contact_refiner.profile
    joint_order = profile.joint_order
    started = time.perf_counter()
    # A precomputed frame lets the native Wuji sequence solver keep its own
    # warm start. Contact repair and the FK contract below are unchanged.
    solved = (
        wuji_frame
        if wuji_frame is not None
        else solver.retarget_sequence(np.asarray(joints_cam, np.float64)[None], apply_filter=False)
    )
    native_initial = np.asarray(solved.qpos[0], np.float64)
    native_names = tuple(solver.joint_names)
    by_name = dict(zip(native_names, native_initial, strict=True))
    missing = [name for name in joint_order if name not in by_name]
    if missing or len(native_names) != profile.num_joints:
        raise ValueError(
            f"{side} Wuji {profile.name} joint contract mismatch: missing={missing}, native={native_names}"
        )
    ordered_initial = np.asarray([by_name[name] for name in joint_order], np.float64)
    native_limits = solver.optimizer.robot.joint_limits
    limit_by_name = dict(zip(native_names, native_limits, strict=True))
    ordered_limits = np.stack([limit_by_name[name] for name in joint_order])
    wrist_pose = np.asarray(solved.wrist_poses[0], np.float64)
    root_initial = _root_pose_cam(solver, native_initial, wrist_pose)
    link_names = assets["link_names"]
    links_initial = np.asarray(solver.link_poses_world(native_initial, wrist_pose, link_names), np.float64)
    qpos_initial = np.concatenate(
        (root_initial[:3, 3], _quaternion_wxyz(root_initial[:3, :3]), ordered_initial)
    )
    initial_fk, initial_tip = _camera_keypoint_errors_mm(solver, native_initial, root_initial, joints_cam)
    if (
        abs(initial_fk - float(solved.fk_error_mm[0])) > 1.0e-4
        or abs(initial_tip - float(solved.tip_error_mm[0])) > 1.0e-4
    ):
        raise RuntimeError(f"{side} camera-frame Wuji metric reconstruction failed")

    contact = None
    qpos = qpos_initial
    if source_stage == 6:
        guidance = build_contact_guidance(mano_vertices, mano_faces, object_mesh, contact_refiner.config)
        contact = contact_refiner.refine(
            qpos_initial, object_mesh, assets, link_names, links_initial, guidance, ordered_limits
        )
        qpos = np.asarray(contact["qpos"], np.float64)
    elif source_stage == 4:
        guidance = empty_contact_guidance(mano_vertices, mano_faces, "per-hand authority is Stage 4")
    else:
        raise ValueError(f"unsupported per-hand source stage {source_stage}")

    root_pose = _root_pose_from_qpos(qpos, profile.nq)
    ordered_final = dict(zip(joint_order, qpos[7:], strict=True))
    native_qpos = np.asarray([ordered_final[name] for name in native_names], np.float64)
    limits = solver.optimizer.robot.joint_limits
    if np.any(native_qpos < limits[:, 0] - 1.0e-6) or np.any(native_qpos > limits[:, 1] + 1.0e-6):
        raise RuntimeError(f"{side} contact-refined qpos violates URDF limits")
    link_poses = _link_poses_from_root(solver, native_qpos, root_pose, link_names)
    if contact is not None:
        contact["final_model_alignment_max_mm"] = contact_refiner.link_alignment_max_mm(
            qpos, link_names, link_poses
        )
    palm_pose = link_poses[link_names.index(profile.palm_link)]
    final_fk, final_tip = _camera_keypoint_errors_mm(solver, native_qpos, root_pose, joints_cam)
    if contact is None and not np.allclose(palm_pose[:3, 3], joints_cam[0], atol=1e-8, rtol=0.0):
        raise RuntimeError(f"{side} Wuji palm did not align to MANO wrist")
    if qpos.shape != (profile.nq,) or not np.isfinite(qpos).all():
        raise RuntimeError(f"{side} invalid {profile.nq}D {profile.name} qpos")

    from wuji_retargeting.mediapipe import apply_mediapipe_transformations

    canonical = apply_mediapipe_transformations(joints_cam, side)
    contact_metrics = (
        {key: value for key, value in contact.items() if key != "qpos"}
        if contact is not None
        else {
            "changed": False,
            "reason": "per-hand authority is Stage 4",
        }
    )
    prefix = profile.body_prefix[side]
    return {
        "hand_index": int(hand_index),
        "side": side,
        "source_hand_stage": int(source_stage),
        "qpos": qpos,
        "qpos_wuji_initial": qpos_initial,
        "joint_names": np.asarray([prefix + name for name in joint_order]),
        "solver_qpos_native": native_qpos,
        "solver_qpos_native_wuji_initial": native_initial,
        "solver_joint_names_native": np.asarray(native_names),
        "root_pose_cam": root_pose,
        "root_pose_cam_wuji_initial": root_initial,
        "palm_pose_cam": palm_pose,
        "kinematic_link_poses_cam": link_poses,
        "mesh": articulated_hand_mesh(assets, link_poses),
        "contact_guidance": guidance,
        "contact_refine": contact_metrics,
        "metrics": {
            "cost": float(solver.optimizer.compute_cost(native_qpos, canonical)),
            "fk_error_mm": final_fk,
            "tip_error_mm": final_tip,
            "wuji_cost_before_contact_refine": float(solved.costs[0]),
            "wuji_fk_error_mm_before_contact_refine": initial_fk,
            "wuji_tip_error_mm_before_contact_refine": initial_tip,
            "contact_refine_eligible": source_stage == 6,
            "contact_refine_changed": bool(contact is not None and contact["changed"]),
            "solve_time_ms": float((time.perf_counter() - started) * 1000.0),
        },
    }


def _stack_meshes(meshes: list[trimesh.Trimesh]) -> tuple[np.ndarray, ...]:
    vertex_count = np.asarray([len(mesh.vertices) for mesh in meshes], np.int64)
    face_count = np.asarray([len(mesh.faces) for mesh in meshes], np.int64)
    max_vertices = int(vertex_count.max())
    max_faces = int(face_count.max())
    vertices = np.zeros((len(meshes), max_vertices, 3), np.float64)
    faces = np.zeros((len(meshes), max_faces, 3), np.int64)
    for index, mesh in enumerate(meshes):
        value_vertices = np.asarray(mesh.vertices, np.float64)
        value_faces = np.asarray(mesh.faces, np.int64)
        vertices[index, : len(value_vertices)] = value_vertices
        faces[index, : len(value_faces)] = value_faces
    return vertices, faces, vertex_count, face_count


def export_sample(
    cfg,
    row: dict,
    hyper: dict,
    fingerprint: str,
    solvers: dict,
    assets: dict,
    contact_refiners: dict,
    wuji_source_hash: str,
    urdf_asset_hashes: dict[str, str],
    contact_hashes: dict[str, str],
) -> dict:
    key = row["key"]
    hand_profile = contact_refiners["right"].profile
    with np.load(row["retarget_source_result"], allow_pickle=False) as source:
        required = {"joints_cam", "hand_index", "is_right", "hand_scale"}
        missing = sorted(required - set(source.files))
        if missing:
            raise RuntimeError(f"{key}: retarget source missing {missing}")
        joints = np.asarray(source["joints_cam"], np.float64)
        mano_vertices = np.asarray(source["verts_cam"], np.float64)
        mano_faces = np.asarray(source["faces"], np.int64)
        hand_indices = np.asarray(source["hand_index"], np.int64)
        is_right = np.asarray(source["is_right"], np.uint8).astype(bool)
        hand_scale = np.asarray(source["hand_scale"], np.float64)
        source_hand_stages = (
            np.asarray(source["hand_source_stage"], np.int32)
            if "hand_source_stage" in source.files
            else np.full(len(joints), row["retarget_source_stage"], np.int32)
        )
    if mano_faces.ndim == 2:
        mano_faces = np.repeat(mano_faces[None], len(joints), axis=0)
    if (
        joints.ndim != 3
        or joints.shape[1:] != (21, 3)
        or mano_vertices.shape != (len(joints), 778, 3)
        or mano_faces.ndim != 3
        or mano_faces.shape[0] != len(joints)
        or mano_faces.shape[2] != 3
        or hand_indices.shape != (len(joints),)
        or is_right.shape != (len(joints),)
        or hand_scale.shape != (len(joints),)
        or source_hand_stages.shape != (len(joints),)
        or len(joints) not in (1, 2)
    ):
        raise ValueError(
            f"{key}: invalid hand source shapes joints={joints.shape}, "
            f"indices={hand_indices.shape}, sides={is_right.shape}, "
            f"scale={hand_scale.shape}"
        )
    sides = ["right" if value else "left" for value in is_right]
    if len(set(sides)) != len(sides):
        raise ValueError(f"{key}: at most one hand per side is supported: {sides}")

    record = json.loads(Path(row["record_json"]).read_text())
    object_mesh = object_camera_mesh(record)
    hands = [
        solve_hand(
            solvers[side],
            assets[side],
            joints[index],
            mano_vertices[index],
            mano_faces[index],
            int(hand_indices[index]),
            side,
            int(source_hand_stages[index]),
            object_mesh,
            contact_refiners[side],
        )
        for index, side in enumerate(sides)
    ]
    common_links = assets["right"]["link_names"]
    if assets["left"]["link_names"] != common_links:
        raise ValueError("right/left Shadow URDF link order differs")

    camera_scene = trimesh.Scene()
    add_named(camera_scene, "object_mesh", object_mesh)
    for hand in hands:
        side_tag = "R" if hand["side"] == "right" else "L"
        add_named(camera_scene, f"{METHOD_TAG}_hand{hand['hand_index']}_{side_tag}", hand["mesh"])

    output_dir = Path(
        layout.sample_dir(cfg.out_root, layout.STAGE_DEX_RETARGET, row["category"], row["sample_id"])
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    camera_path = output_dir / "dex_hand_object_camera.glb"
    overlay_path = output_dir / "dex_hand_object_overlay.png"
    guidance_path = output_dir / "contact_guidance.glb"
    guidance_overlay_path = output_dir / "contact_guidance_overlay.png"
    result_path = output_dir / "result.npz"
    marker_path = output_dir / "result.json"
    camera_scene.export(camera_path)
    export_contact_guidance(guidance_path, object_mesh, hands)

    image = cv2.imread(row["gen_png"])
    if image is None:
        raise FileNotFoundError(f"{key}: input image unreadable: {row['gen_png']}")
    K = np.asarray(record["camera"]["intrinsics_3x3"], np.float64)
    export_contact_guidance_overlay(image, K, hands, guidance_overlay_path)
    project_lines(image, object_mesh, K, (0, 255, 0), 500)
    for hand in hands:
        project_lines(image, hand["mesh"], K, (255, 0, 255), 600)
    if not cv2.imwrite(str(overlay_path), image):
        raise RuntimeError(f"failed to write {overlay_path}")

    simulation_path = simulation_record_path(cfg, row["sample_id"])

    vertices, faces, vertex_count, face_count = _stack_meshes([hand["mesh"] for hand in hands])
    joint_names = {
        side: next((hand["joint_names"] for hand in hands if hand["side"] == side), np.asarray([], str))
        for side in ("right", "left")
    }
    contact_applied = np.asarray([hand["metrics"]["contact_refine_eligible"] for hand in hands], np.uint8)

    def contact_values(phase: str, name: str, default=np.nan):
        return np.asarray([hand["contact_refine"].get(phase, {}).get(name, default) for hand in hands])

    guidance_targets = []
    guidance_normals = []
    guidance_labels = []
    for hand in hands:
        guidance = hand["contact_guidance"]
        labels = np.concatenate(
            [
                np.full(int(guidance["object_filled_masks"][finger].sum()), finger, np.int8)
                for finger in range(len(FINGER_NAMES))
            ]
        )
        points = np.concatenate(
            [
                guidance["object_points"][guidance["object_filled_masks"][finger]]
                for finger in range(len(FINGER_NAMES))
            ],
            axis=0,
        )
        normals = np.concatenate(
            [
                guidance["object_normals"][guidance["object_filled_masks"][finger]]
                for finger in range(len(FINGER_NAMES))
            ],
            axis=0,
        )
        guidance_targets.append(points)
        guidance_normals.append(normals)
        guidance_labels.append(labels)
    guidance_target_count = np.asarray([len(points) for points in guidance_targets], np.int32)
    maximum_targets = max(1, int(guidance_target_count.max()))
    guidance_target_points = np.zeros((len(hands), maximum_targets, 3), np.float64)
    guidance_target_normals = np.zeros_like(guidance_target_points)
    guidance_target_labels = np.full((len(hands), maximum_targets), -1, np.int8)
    for slot, (points, normals, labels) in enumerate(
        zip(guidance_targets, guidance_normals, guidance_labels, strict=True)
    ):
        guidance_target_points[slot, : len(points)] = points
        guidance_target_normals[slot, : len(normals)] = normals
        guidance_target_labels[slot, : len(labels)] = labels

    guidance_all_object = [
        hand["contact_guidance"]["object_points"][hand["contact_guidance"]["object_all_filled_mask"]]
        for hand in hands
    ]
    guidance_all_object_count = np.asarray([len(points) for points in guidance_all_object], np.int32)
    maximum_all = max(1, int(guidance_all_object_count.max()))
    guidance_all_object_points = np.zeros((len(hands), maximum_all, 3), np.float64)
    for slot, points in enumerate(guidance_all_object):
        guidance_all_object_points[slot, : len(points)] = points

    temporary_result = result_path.with_suffix(".npz.tmp")
    with open(temporary_result, "wb") as stream:
        np.savez_compressed(
            stream,
            schema_version=np.int32(STAGE7_SCHEMA_VERSION),
            sample_key=np.asarray(key),
            robot_hand=np.asarray(hyper["robot_hand"]),
            backend=np.asarray("wuji-retargeting"),
            method=np.asarray(hyper["method"]),
            optimizer=np.asarray(hyper["optimizer"]),
            qpos=np.stack([hand["qpos"] for hand in hands]),
            qpos_wuji_initial=np.stack([hand["qpos_wuji_initial"] for hand in hands]),
            contact_refine_applied=contact_applied,
            contact_refine_changed=np.asarray(
                [hand["metrics"]["contact_refine_changed"] for hand in hands], np.uint8
            ),
            contact_guidance_active_fingers=np.stack(
                [hand["contact_guidance"]["active_fingers"] for hand in hands]
            ).astype(np.uint8),
            contact_guidance_mano_seed_mask=np.stack(
                [hand["contact_guidance"]["mano_seed_masks"] for hand in hands]
            ).astype(np.uint8),
            contact_guidance_mano_filled_mask=np.stack(
                [hand["contact_guidance"]["mano_filled_masks"] for hand in hands]
            ).astype(np.uint8),
            contact_guidance_mano_all_seed_mask=np.stack(
                [hand["contact_guidance"]["mano_all_seed_mask"] for hand in hands]
            ).astype(np.uint8),
            contact_guidance_mano_all_filled_mask=np.stack(
                [hand["contact_guidance"]["mano_all_filled_mask"] for hand in hands]
            ).astype(np.uint8),
            contact_guidance_target_count=guidance_target_count,
            contact_guidance_target_points=guidance_target_points,
            contact_guidance_target_normals=guidance_target_normals,
            contact_guidance_target_finger=guidance_target_labels,
            contact_guidance_object_all_count=guidance_all_object_count,
            contact_guidance_object_all_points=guidance_all_object_points,
            contact_anchor_near_fraction_initial=contact_values("initial", "anchor_near_fraction"),
            contact_anchor_near_fraction_final=contact_values("final", "anchor_near_fraction"),
            contact_surface_inside_count_initial=contact_values(
                "initial", "surface_inside_count", -1
            ).astype(np.int32),
            contact_surface_inside_count_final=contact_values("final", "surface_inside_count", -1).astype(
                np.int32
            ),
            contact_visual_inside_vertex_count_initial=contact_values(
                "initial", "visual_inside_vertex_count", -1
            ).astype(np.int32),
            contact_visual_inside_vertex_count_final=contact_values(
                "final", "visual_inside_vertex_count", -1
            ).astype(np.int32),
            contact_max_penetration_mm_initial=contact_values("initial", "max_penetration_mm"),
            contact_max_penetration_mm_final=contact_values("final", "max_penetration_mm"),
            contact_visual_max_penetration_mm_initial=contact_values(
                "initial", "visual_max_penetration_mm"
            ),
            contact_visual_max_penetration_mm_final=contact_values("final", "visual_max_penetration_mm"),
            hand_index=np.asarray([hand["hand_index"] for hand in hands], np.int64),
            side=np.asarray([hand["side"] for hand in hands]),
            verts_cam=vertices,
            verts_cam_visual=vertices,
            faces=faces,
            vertex_count=vertex_count,
            face_count=face_count,
            root_pose_cam=np.stack([hand["root_pose_cam"] for hand in hands]),
            root_pose_cam_wuji_initial=np.stack([hand["root_pose_cam_wuji_initial"] for hand in hands]),
            palm_pose_cam=np.stack([hand["palm_pose_cam"] for hand in hands]),
            kinematic_link_names=np.asarray(common_links),
            kinematic_link_poses_cam=np.stack([hand["kinematic_link_poses_cam"] for hand in hands]),
            solver_qpos_native=np.stack([hand["solver_qpos_native"] for hand in hands]),
            solver_qpos_native_wuji_initial=np.stack(
                [hand["solver_qpos_native_wuji_initial"] for hand in hands]
            ),
            solver_joint_names_native=hands[0]["solver_joint_names_native"],
            normalization_mode=np.asarray(NATIVE_SCALE_MODE),
            source_keypoint_scale=np.float64(hyper["target_scale"]),
            output_scene_scale=np.float64(1.0),
            robot_scale_from_solver=np.float64(1.0),
            source_hand_scale=hand_scale,
            source_hand_stage=np.int32(row["retarget_source_stage"]),
            source_hand_stage_per_hand=source_hand_stages,
            source_hand_result=np.asarray(row["retarget_source_result"]),
            input_fingerprint=np.asarray(fingerprint),
            joint_names_right=joint_names["right"],
            joint_names_left=joint_names["left"],
        )
    os.replace(temporary_result, result_path)

    per_hand_metrics = {
        f"hand_{hand['hand_index']}_{hand['side']}": {
            "hand_index": hand["hand_index"],
            "side": hand["side"],
            **hand["metrics"],
            "contact_guidance": hand["contact_guidance"]["audit"],
            "contact_refine": hand["contact_refine"],
        }
        for hand in hands
    }
    marker = {
        "schema_version": STAGE7_SCHEMA_VERSION,
        "sample_key": key,
        "robot_hand": hyper["robot_hand"],
        "backend": "wuji-retargeting",
        "method": hyper["method"],
        "optimizer": hyper["optimizer"],
        "source_hand_stage": row["retarget_source_stage"],
        "source_hand_stage_per_hand": source_hand_stages.tolist(),
        "source_hand_result": row["retarget_source_result"],
        "input_fingerprint": fingerprint,
        "robot_scale_authority": {
            "mode": NATIVE_SCALE_MODE,
            "source_keypoint_scale": float(hyper["target_scale"]),
            "standard_robot_geometry_scale": 1.0,
            "output_scene_scale": 1.0,
            "robot_scale_from_solver": 1.0,
            "policy": (
                "No MANO/scene normalization and no robot inverse scaling; "
                "the native robot URDF size is authoritative."
            ),
        },
        "solver": {
            "wuji_root": str(Path(cfg.wuji_retarget_root).resolve()),
            "wuji_source_sha256": wuji_source_hash,
            "robot_hand": hyper["robot_hand"],
            "hand_urdf_root": str(hand_profile.asset_root(cfg)),
            "shadow_urdf_assets_sha256": urdf_asset_hashes,
            "contact_model_hashes": contact_hashes,
            "target_scale": float(hyper["target_scale"]),
            "norm_delta": float(hyper["norm_delta"]),
            "collision_weight": float(hyper.get("collision_weight", 0.0)),
            "collision_margin_m": float(hyper.get("collision_margin_m", 0.001)),
            "low_pass_filter": False,
            "object_aware": True,
            "contact_refiner_schema_version": CONTACT_REFINER_SCHEMA_VERSION,
            "contact_guidance_schema_version": CONTACT_GUIDANCE_SCHEMA_VERSION,
            "contact_refiner_optimizer": CONTACT_OPTIMIZER_ID,
            "contact_refine_config": hyper["contact_refine"],
            "contact_refine_policy": (
                "Applied only when source_hand_stage_per_hand is 6. MANO and "
                "object surface regions within 5 mm are filled and mapped per "
                "finger; Stage 4-bypassed hands keep the raw Wuji result."
            ),
        },
        "metrics": per_hand_metrics,
        "metric_definitions": {
            "fk_error_mm": (
                "Mean final PIP/DIP/tip distance between contact-refined "
                "native-size Shadow FK and unscaled MANO targets; millimetres."
            ),
            "tip_error_mm": ("Mean final five-fingertip distance to unscaled MANO targets; millimetres."),
            "contact_refine": (
                "MANO and object surface regions within 5 mm are closed on their "
                "surface graphs, assigned to five fingers, and used as per-finger "
                "Shadow target regions at a 1 mm outside offset."
            ),
        },
        "result_npz": str(result_path),
        "scene_camera_glb": str(camera_path),
        "scene_overlay_png": str(overlay_path),
        "contact_guidance_glb": str(guidance_path),
        "contact_guidance_overlay_png": str(guidance_overlay_path),
        "simulation_record_json": simulation_path,
    }
    temporary_marker = marker_path.with_suffix(".json.tmp")
    temporary_marker.write_text(json.dumps(marker, indent=2, allow_nan=False))
    os.replace(temporary_marker, marker_path)
    return marker


def limit_cv2_threads() -> None:
    """OpenCV keeps its own thread pool (``cv2.getNumThreads()`` = all
    cores) that ignores OMP/MKL caps; every overlay draw/resize otherwise
    fans out to ~120 spinning threads per worker."""
    try:
        import cv2

        cv2.setNumThreads(1)
    except ImportError:
        pass


def build_hand_solvers(cfg, hyper: dict, profile, wuji_root: Path) -> dict:
    """Wuji solver, URDF visual assets and contact refiner, per side."""
    sys.path.insert(0, str(wuji_root))
    import wuji_retargeting
    from wuji_retargeting import OfflineHandRetargeter as Wuji

    assert Path(wuji_retargeting.__file__).resolve().parents[1] == wuji_root
    urdf_paths = {side: profile.urdf_path(cfg, side) for side in ("right", "left")}
    missing = [str(path) for path in urdf_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{profile.name} URDFs missing: {missing}")
    asset_root = profile.asset_root(cfg)
    return {
        "urdf_paths": urdf_paths,
        "solvers": {
            side: Wuji(
                urdf_paths[side],
                side,
                target_scale=float(hyper["target_scale"]),
                lp_alpha=float(hyper["lp_alpha"]),
                norm_delta=float(hyper["norm_delta"]),
                collision_weight=float(hyper.get("collision_weight", 0.0)),
                collision_margin_m=float(hyper.get("collision_margin_m", 0.001)),
                link_naming=profile.wuji_link_naming,
                num_joints=profile.num_joints,
            )
            for side in ("right", "left")
        },
        "assets": {side: load_hand_assets(path, profile.palm_link) for side, path in urdf_paths.items()},
        "refiners": {
            side: ContactRefiner(side, profile, hyper["contact_refine"], asset_root)
            for side in ("right", "left")
        },
    }


def initialize_stage7_worker(
    cfg_path: str, hyper_payload: dict, wuji_root_path: str, profile_name: str
) -> None:
    limit_cv2_threads()
    """Build one worker-local solver set; runs once per pool process."""
    from omnihoi.config import load_config as load

    worker_cfg = load(cfg_path)
    wuji_path = Path(wuji_root_path)
    profile = get_profile(profile_name, wuji_path)
    built = build_hand_solvers(worker_cfg, hyper_payload, profile, wuji_path)
    _WORKER_STATE.update(
        {
            "cfg": worker_cfg,
            "hyper": hyper_payload,
            "wuji_hash": source_sha256(wuji_path),
            "asset_hashes": {side: urdf_assets_sha256(path) for side, path in built["urdf_paths"].items()},
            "contact_hashes": contact_model_hashes(profile, worker_cfg),
            "solvers": built["solvers"],
            "assets": built["assets"],
            "refiners": built["refiners"],
        }
    )


def process_stage7_sample(payload: tuple[dict, str]) -> str:
    """Export one sample using the worker-local solver set."""
    row, fingerprint = payload
    state = _WORKER_STATE
    marker = export_sample(
        state["cfg"],
        row,
        state["hyper"],
        fingerprint,
        state["solvers"],
        state["assets"],
        state["refiners"],
        state["wuji_hash"],
        state["asset_hashes"],
        state["contact_hashes"],
    )
    print(f"[dex_retarget] {row['key']} -> {marker['scene_camera_glb']}", flush=True)
    return marker["result_npz"]


def rebuild_report(cfg, rows: list[dict], hyper: dict) -> Path:
    report_path = Path(layout.stage_root(cfg.out_root, layout.STAGE_DEX_RETARGET)) / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        marker_path = (
            Path(
                layout.sample_dir(
                    cfg.out_root, layout.STAGE_DEX_RETARGET, row["category"], row["sample_id"]
                )
            )
            / "result.json"
        )
        if marker_path.is_file():
            records.append(json.loads(marker_path.read_text()))
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": STAGE7_SCHEMA_VERSION,
                "robot_hand": hyper["robot_hand"],
                "backend": "wuji-retargeting",
                "method": hyper["method"],
                "normalization_mode": NATIVE_SCALE_MODE,
                "samples": records,
            },
            indent=2,
            allow_nan=False,
        )
    )
    os.replace(temporary, report_path)
    return report_path


def main() -> None:
    limit_cv2_threads()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--hyper", required=True)
    parser.add_argument("--sample", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--workers", type=int, default=1, help="parallel worker processes for stale samples"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    hyper_path = Path(args.hyper).resolve()
    hyper = yaml.safe_load(hyper_path.read_text())
    if hyper.get("schema_version") != STAGE7_SCHEMA_VERSION:
        raise ValueError(f"dex retarget hyper schema_version must be {STAGE7_SCHEMA_VERSION}")
    if (
        hyper.get("method") != METHOD_NAME
        or hyper.get("optimizer") != "AdaptiveOptimizerAnalytical"
        or hyper.get("normalization_mode") != NATIVE_SCALE_MODE
        or not np.isclose(float(hyper.get("target_scale", np.nan)), 1.0, rtol=0.0, atol=0.0)
        or hyper.get("apply_filter") is not False
    ):
        raise ValueError(
            "formal Stage 7 requires native-size Wuji retargeting with "
            "target_scale=1 and filtering disabled"
        )

    contact_config = hyper.get("contact_refine")
    validate_contact_config(contact_config)
    if int(contact_config.get("source_hand_stage", -1)) != 6:
        raise ValueError("formal contact refinement must select per-hand Stage 6")

    wuji_root = Path(cfg.wuji_retarget_root).expanduser().resolve()
    package_init = wuji_root / "wuji_retargeting" / "__init__.py"
    if not package_init.is_file():
        raise FileNotFoundError(package_init)
    sys.path.insert(0, str(wuji_root))
    import wuji_retargeting

    imported_root = Path(wuji_retargeting.__file__).resolve().parents[1]
    if imported_root != wuji_root:
        raise RuntimeError(f"imported wuji-retargeting from {imported_root}, expected {wuji_root}")

    profile = get_profile(hyper.get("robot_hand"), wuji_root)
    built = build_hand_solvers(cfg, hyper, profile, wuji_root)
    urdf_paths = built["urdf_paths"]
    wuji_hash = source_sha256(wuji_root)
    asset_hashes = {side: urdf_assets_sha256(path) for side, path in urdf_paths.items()}
    contact_hashes = contact_model_hashes(profile, cfg)

    all_rows = load_manifest(cfg, None)
    rows = load_manifest(cfg, args.sample) if args.sample else all_rows
    fingerprints = {
        row["key"]: sample_fingerprint(cfg, row, hyper_path, wuji_hash, asset_hashes, contact_hashes)
        for row in rows
    }
    stale = []
    for row in rows:
        marker = (
            Path(
                layout.sample_dir(
                    cfg.out_root, layout.STAGE_DEX_RETARGET, row["category"], row["sample_id"]
                )
            )
            / "result.json"
        )
        if args.force or not marker_current(marker, fingerprints[row["key"]], profile.name):
            stale.append(row)
    if not stale:
        report_path = rebuild_report(cfg, rows, hyper)
        print(f"[dex_retarget] {len(rows)} samples current; report -> {report_path}")
        return

    build_solvers = built["solvers"]
    assets = built["assets"]
    contact_refiners = built["refiners"]
    workers = max(1, int(args.workers))
    if workers > 1 and len(stale) > 1:
        import multiprocessing

        context = multiprocessing.get_context("fork")
        with context.Pool(
            processes=workers,
            initializer=initialize_stage7_worker,
            initargs=(args.config, dict(hyper), str(wuji_root), profile.name),
        ) as pool:
            for _ in pool.imap_unordered(
                process_stage7_sample, [(row, fingerprints[row["key"]]) for row in stale]
            ):
                pass
    else:
        for row in stale:
            marker = export_sample(
                cfg,
                row,
                hyper,
                fingerprints[row["key"]],
                build_solvers,
                assets,
                contact_refiners,
                wuji_hash,
                asset_hashes,
                contact_hashes,
            )
            print(f"[dex_retarget] {row['key']} -> {marker['scene_camera_glb']}", flush=True)

    report_path = rebuild_report(cfg, rows, hyper)
    print(f"[dex_retarget] report {len(rows)} samples -> {report_path}")


if __name__ == "__main__":
    main()
