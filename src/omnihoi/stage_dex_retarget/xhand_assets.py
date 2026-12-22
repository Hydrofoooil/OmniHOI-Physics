"""Extract the XHand assets and derive the URDF Stage 7 needs.

Stage 7 needs two descriptions of the same hand: a URDF (pinocchio, for the
Wuji retargeting FK/Jacobians and for the visual meshes the contact refinement
samples) and an MJCF (MuJoCo, for the contact model that carries
the keypoint chain, the surface samples and the joint limits).  The XHand ships
as an MJCF only, so this module copies the meshes and the MJCF out of the
source package and writes the matching URDF from the same file, which keeps the
two models kinematically identical by construction instead of by convention.

The conversion is a literal transcription of the MJCF body tree: one URDF link
per body, one revolute joint per hinge with the body's ``pos``/``quat`` as the
joint origin, and every mesh geom copied as a ``<visual>``/``<collision>`` with
its authored offset.  MuJoCo re-centres mesh assets on their inertial frame
internally, so the compiled ``geom_pos`` is *not* what a URDF consumer needs;
the authored XML values are, and those are what this module reads.

Each finger also gets a geometry-free fixed ``*_tip`` link at the fingertip
keypoint, because the Wuji optimizer matches a robot tip frame against the MANO
fingertip and the MJCF has no such body.  The tip lies on the distal link's medial axis one segment radius back from the
farthest collision-surface point.

Usage::

    python -m omnihoi.stage_dex_retarget.xhand_assets --out <dir> [--source <dir>]
    python -m omnihoi.stage_dex_retarget.xhand_assets --out <dir> --verify-only
"""

from __future__ import annotations

from omnihoi.resources import DATA_ROOT as _DATA_ROOT


import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

DEFAULT_SOURCE = Path(f"{_DATA_ROOT}/OmniHOI_assets/bimanual_ur5e_xhand")
DEFAULT_WUJI_ROOT = Path(f"{_DATA_ROOT}/wuji-retargeting")
#: Default extraction target; overridden by ``XHAND_ASSET_ROOT`` in the .env.
DEFAULT_ASSET_ROOT = Path(f"{_DATA_ROOT}/OmniHOI_assets/xhand")
SIDES = ("right", "left")
MESH_SUBDIR = "meshes"
FINGERS = ("thumb", "index", "mid", "ring", "pinky")
PALM_LINK = "hand_link"
#: Distal body per finger; the fingertip frame is measured on this body.
TIP_PARENTS = {
    "thumb": "hand_thumb_rota_link2",
    "index": "hand_index_rota_link2",
    "mid": "hand_mid_link2",
    "ring": "hand_ring_link2",
    "pinky": "hand_pinky_link2",
}
#: Where the four MANO keypoints of each finger sit on the XHand.
#:
#: The XHand finger has two phalanges where a human has three, so the human
#: chain cannot be read off the body origins alone.  Each role is therefore
#: pinned explicitly, as (body, offset rule) with "zero" the body origin,
#: "tip" the measured fingertip and "half_tip" the midpoint between the last
#: pivot and that fingertip:
#:
#: * thumb -- a one-to-one match: CMC/MCP/IP/TIP are the bend pivot, the two
#:   rotation pivots and the fingertip;
#: * the four fingers -- the knuckle pivot is the MCP and the second pivot the
#:   PIP, which leaves the DIP inside the distal link.  It is placed at the
#:   midpoint of that link because on the 56-hand test set the MANO DIP sits at
#:   0.48-0.52 of the PIP-to-tip bone chain (per-finger medians 0.486 / 0.479 /
#:   0.514 / 0.521, p10-p90 within +-0.02), i.e. exactly halfway within noise.
FINGER_FRAMES = {
    "thumb": {
        "mcp": ("hand_thumb_bend_link", "zero"),
        "pip": ("hand_thumb_rota_link1", "zero"),
        "dip": ("hand_thumb_rota_link2", "zero"),
        "tip": ("hand_thumb_rota_link2", "tip"),
    },
    "index": {
        "mcp": ("hand_index_rota_link1", "zero"),
        "pip": ("hand_index_rota_link2", "zero"),
        "dip": ("hand_index_rota_link2", "half_tip"),
        "tip": ("hand_index_rota_link2", "tip"),
    },
    "mid": {
        "mcp": ("hand_mid_link1", "zero"),
        "pip": ("hand_mid_link2", "zero"),
        "dip": ("hand_mid_link2", "half_tip"),
        "tip": ("hand_mid_link2", "tip"),
    },
    "ring": {
        "mcp": ("hand_ring_link1", "zero"),
        "pip": ("hand_ring_link2", "zero"),
        "dip": ("hand_ring_link2", "half_tip"),
        "tip": ("hand_ring_link2", "tip"),
    },
    "pinky": {
        "mcp": ("hand_pinky_link1", "zero"),
        "pip": ("hand_pinky_link2", "zero"),
        "dip": ("hand_pinky_link2", "half_tip"),
        "tip": ("hand_pinky_link2", "tip"),
    },
}
ROLES = ("mcp", "pip", "dip", "tip")
#: Frame both models are rooted at, so the Stage 7 root pose is the hand's
#: wrist in the MANO canonical convention rather than the vendor's mount frame.
BASE_LINK = "hand_base"
#: Geometry-free URDF link carrying each role, named so one Wuji
#: ``link_naming`` template resolves every finger.
ROLE_LINKS = {(finger, role): f"hand_{finger}_{role}" for finger in FINGERS for role in ROLES}
JOINT_EFFORT_NM = 10.0
JOINT_VELOCITY_RAD_S = 3.14


def _floats(value: str | None, default: tuple) -> np.ndarray:
    if value is None:
        return np.asarray(default, np.float64)
    return np.fromstring(value.strip(), sep=" ", dtype=np.float64)


def _rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw of a MuJoCo (w, x, y, z) quaternion."""
    rotation = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
    return rotation.as_euler("xyz")


def _origin(position: np.ndarray, quat_wxyz: np.ndarray | None = None) -> str:
    rpy = np.zeros(3) if quat_wxyz is None else _rpy(quat_wxyz)
    return (
        f'<origin xyz="{position[0]:.9g} {position[1]:.9g} '
        f'{position[2]:.9g}" rpy="{rpy[0]:.9g} {rpy[1]:.9g} {rpy[2]:.9g}"/>'
    )


def parse_mjcf(xml_path: Path) -> dict:
    """Body tree, hinge joints and mesh geoms exactly as authored in the MJCF."""
    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    mesh_dir = "" if compiler is None else compiler.get("meshdir", "")
    meshes = {
        mesh.attrib["name"]: str(Path(mesh_dir) / mesh.attrib["file"])
        for mesh in root.iter("mesh")
        if "file" in mesh.attrib
    }
    bodies: dict[str, dict] = {}
    order: list[str] = []

    def walk(element, parent: str | None) -> None:
        for body in element.findall("body"):
            name = body.attrib["name"]
            inertial = body.find("inertial")
            joints = [
                {
                    "name": joint.attrib["name"],
                    "axis": _floats(joint.get("axis"), (0.0, 0.0, 1.0)),
                    "range": _floats(joint.get("range"), (0.0, 0.0)),
                }
                for joint in body.findall("joint")
            ]
            geoms = []
            for geom in body.findall("geom"):
                mesh_name = geom.get("mesh")
                if mesh_name is None:
                    continue
                geoms.append(
                    {
                        "name": geom.attrib["name"],
                        "mesh": meshes[mesh_name],
                        "pos": _floats(geom.get("pos"), (0.0, 0.0, 0.0)),
                        "quat": (
                            None if geom.get("quat") is None else _floats(geom.get("quat"), (1.0, 0, 0, 0))
                        ),
                        "rgba": _floats(geom.get("rgba"), (0.5, 0.5, 0.5, 1.0)),
                        "collision": geom.get("class") == "xhand_collision",
                    }
                )
            sites = {
                site.attrib["name"]: _floats(site.get("pos"), (0.0, 0.0, 0.0))
                for site in body.findall("site")
            }
            bodies[name] = {
                "parent": parent,
                "pos": _floats(body.get("pos"), (0.0, 0.0, 0.0)),
                "quat": (None if body.get("quat") is None else _floats(body.get("quat"), (1.0, 0, 0, 0))),
                "joints": joints,
                "geoms": geoms,
                "sites": sites,
                "inertial": None
                if inertial is None
                else {
                    "pos": _floats(inertial.get("pos"), (0.0, 0.0, 0.0)),
                    "mass": float(inertial.attrib["mass"]),
                    "fullinertia": _floats(inertial.get("fullinertia"), (0, 0, 0, 0, 0, 0)),
                },
            }
            order.append(name)
            walk(body, name)

    walk(root.find("worldbody"), None)
    return {"bodies": bodies, "order": order}


def measure_tip_offsets(xml_path: Path) -> dict[str, np.ndarray]:
    """Fingertip keypoints in their distal body frame.

    The tip sits on the link's medial axis one segment radius back from the
    farthest collision-surface point, so it is an interior point comparable
    with the MANO fingertip joint rather than a point on the shell.
    """
    tree = parse_mjcf(xml_path)
    offsets = {}
    for finger, body_name in TIP_PARENTS.items():
        body = tree["bodies"][body_name]
        vertices = []
        for geom in body["geoms"]:
            if not geom["collision"]:
                continue
            mesh = trimesh.load(xml_path.parent / geom["mesh"], process=False)
            points = np.asarray(mesh.vertices, np.float64)
            if geom["quat"] is not None:
                points = (
                    points
                    @ Rotation.from_quat(
                        [geom["quat"][1], geom["quat"][2], geom["quat"][3], geom["quat"][0]]
                    )
                    .as_matrix()
                    .T
                )
            vertices.append(points + geom["pos"])
        if not vertices:
            raise ValueError(f"{body_name} has no collision geometry")
        points = np.concatenate(vertices, axis=0)
        axis = points[np.argmax(np.linalg.norm(points, axis=1))]
        axis = axis / max(float(np.linalg.norm(axis)), 1.0e-12)
        along = points @ axis
        perpendicular = points - np.outer(along, axis)
        centre = perpendicular.mean(axis=0)
        radius = float(np.median(np.linalg.norm(perpendicular - centre, axis=1)))
        offsets[finger] = centre + axis * (float(along.max()) - radius)
    return offsets


def role_frames(tip_offsets: dict[str, np.ndarray]) -> dict:
    """(body, offset) of every MANO-correspondence frame, keyed (finger, role).

    The same table drives the URDF's geometry-free role links and the
    contact model, so the frame Wuji aims at and the keypoint the
    contact model reports are one point.
    """
    out = {}
    for finger, roles in FINGER_FRAMES.items():
        tip = np.asarray(tip_offsets[finger], np.float64)
        for role, (body, rule) in roles.items():
            offset = {"zero": np.zeros(3), "tip": tip, "half_tip": 0.5 * tip}[rule]
            out[(finger, role)] = (body, offset)
    return out


def canonical_base_rotation(xml_path: Path, wuji_root: Path) -> np.ndarray:
    """Rotation from the vendor palm frame to the MANO canonical hand frame.

    The Wuji objective compares robot link positions with canonicalised MANO
    keypoints in the *model* frame, so a hand whose URDF root is not the
    canonical wrist frame is retargeted into a rotated pose.  The Shadow model
    happens to be authored in that convention; the XHand is not -- its fingers
    run along -z and its knuckles spread along x, where the canonical frame
    wants +z and y.  The rotation is derived with the very estimator the
    pipeline applies to the human hand (wrist, index MCP and middle MCP of the
    hand at rest), so robot and human are canonicalised by one rule.
    """
    if str(wuji_root) not in sys.path:
        sys.path.insert(0, str(wuji_root))
    from wuji_retargeting.mediapipe import (
        OPERATOR2MANO_LEFT,
        OPERATOR2MANO_RIGHT,
        estimate_frame_from_hand_points,
    )

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def body_origin(name: str) -> np.ndarray:
        return np.asarray(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)], np.float64)

    keypoints = np.zeros((21, 3), np.float64)
    keypoints[0] = body_origin(PALM_LINK)
    keypoints[5] = body_origin(FINGER_FRAMES["index"]["mcp"][0])
    keypoints[9] = body_origin(FINGER_FRAMES["mid"]["mcp"][0])
    keypoints -= keypoints[0]
    operator = OPERATOR2MANO_RIGHT if xml_path.stem.endswith("right") else OPERATOR2MANO_LEFT
    return (estimate_frame_from_hand_points(keypoints) @ operator).T


def build_urdf(xml_path: Path, robot_name: str, tip_offsets: dict[str, np.ndarray]) -> str:
    """URDF text transcribing one XHand MJCF, plus the MANO role links.

    The MJCF is expected to already carry the canonical ``hand_base`` root that
    :func:`build` writes, so both models share one root frame.
    """
    tree = parse_mjcf(xml_path)
    bodies, order = tree["bodies"], tree["order"]
    if bodies[PALM_LINK]["parent"] != BASE_LINK:
        raise ValueError(f"{xml_path} is not rooted at {BASE_LINK}; rebuild the MJCF")
    lines = [
        '<?xml version="1.0"?>',
        f'<robot name="{robot_name}">',
        "  <!-- Generated by omnihoi.stage_dex_retarget.xhand_assets from",
        f"       {xml_path.name}; edit the MJCF and regenerate. -->",
    ]
    for name in order:
        body = bodies[name]
        lines.append(f'  <link name="{name}">')
        inertial = body["inertial"]
        if inertial is not None:
            ixx, iyy, izz, ixy, ixz, iyz = inertial["fullinertia"]
            lines.append("    <inertial>")
            lines.append("      " + _origin(inertial["pos"]))
            lines.append(f'      <mass value="{inertial["mass"]:.9g}"/>')
            lines.append(
                f'      <inertia ixx="{ixx:.9g}" ixy="{ixy:.9g}" ixz="{ixz:.9g}"'
                f' iyy="{iyy:.9g}" iyz="{iyz:.9g}" izz="{izz:.9g}"/>'
            )
            lines.append("    </inertial>")
        for geom in body["geoms"]:
            tag = "collision" if geom["collision"] else "visual"
            lines.append(f'    <{tag} name="{geom["name"]}">')
            lines.append("      " + _origin(geom["pos"], geom["quat"]))
            lines.append("      <geometry>")
            lines.append(f'        <mesh filename="{geom["mesh"]}"/>')
            lines.append("      </geometry>")
            if tag == "visual":
                rgba = geom["rgba"]
                lines.append(f'      <material name="{geom["name"]}_material">')
                lines.append(
                    f'        <color rgba="{rgba[0]:.4g} {rgba[1]:.4g} {rgba[2]:.4g} {rgba[3]:.4g}"/>'
                )
                lines.append("      </material>")
            lines.append(f"    </{tag}>")
        lines.append("  </link>")
    for link_name in ROLE_LINKS.values():
        lines.append(f'  <link name="{link_name}"/>')
    for name in order:
        body = bodies[name]
        if body["parent"] is None:
            continue
        joints = body["joints"]
        if len(joints) > 1:
            raise ValueError(f"{name} declares {len(joints)} joints")
        origin = "      " + _origin(body["pos"], body["quat"])
        if not joints:
            lines.extend(
                [
                    f'  <joint name="{name}_fixed" type="fixed">',
                    origin,
                    f'    <parent link="{body["parent"]}"/>',
                    f'    <child link="{name}"/>',
                    "  </joint>",
                ]
            )
            continue
        joint = joints[0]
        axis, limits = joint["axis"], joint["range"]
        lines.extend(
            [
                f'  <joint name="{joint["name"]}" type="revolute">',
                origin,
                f'    <parent link="{body["parent"]}"/>',
                f'    <child link="{name}"/>',
                f'    <axis xyz="{axis[0]:.9g} {axis[1]:.9g} {axis[2]:.9g}"/>',
                f'    <limit lower="{limits[0]:.9g}" upper="{limits[1]:.9g}"'
                f' effort="{JOINT_EFFORT_NM:.9g}"'
                f' velocity="{JOINT_VELOCITY_RAD_S:.9g}"/>',
                "  </joint>",
            ]
        )
    frames = role_frames(tip_offsets)
    for (finger, role), link_name in ROLE_LINKS.items():
        parent, offset = frames[(finger, role)]
        lines.extend(
            [
                f'  <joint name="{link_name}_fixed" type="fixed">',
                "      " + _origin(offset),
                f'    <parent link="{parent}"/>',
                f'    <child link="{link_name}"/>',
                "  </joint>",
            ]
        )
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def build(source: Path, out: Path, wuji_root: Path = DEFAULT_WUJI_ROOT) -> dict:
    """Copy the XHand meshes and MJCF into ``out`` and write the URDFs."""
    source = Path(source).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    mesh_source = source / "meshes" / "xhand"
    if not mesh_source.is_dir():
        raise FileNotFoundError(mesh_source)
    mesh_out = out / MESH_SUBDIR
    mesh_out.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in sorted(mesh_source.glob("*hand_*.STL")):
        # STL stores three vertices per facet, so the vendor meshes carry ~6x
        # the vertices of the surface they describe.  Stage 7 tests every
        # visual vertex against the object on every line-search step, so they
        # are welded into an indexed OBJ: the same surface, a sixth of the
        # points, and vertex normals averaged over the adjacent facets instead
        # of repeated per facet.
        mesh = trimesh.load(path, process=False)
        mesh.merge_vertices()
        target = mesh_out / (path.stem + ".obj")
        target.write_bytes(trimesh.exchange.export.export_mesh(mesh, None, file_type="obj").encode())
        copied.append(target.name)
    written = {"meshes": copied, "mjcf": [], "urdf": [], "base_quat_wxyz": {}}
    for side in SIDES:
        mjcf_source = source / f"xhand_{side}.xml"
        text = (
            mjcf_source.read_text()
            .replace('meshdir="meshes"', f'meshdir="{MESH_SUBDIR}"')
            .replace('file="xhand/', 'file="')
            .replace('.STL"', '.obj"')
            .replace('content_type="model/stl"', 'content_type="model/obj"')
        )
        mjcf_out = out / f"xhand_{side}.xml"
        mjcf_out.write_text(text)
        rotation = canonical_base_rotation(mjcf_out, Path(wuji_root))
        quaternion = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
        if quaternion[0] < 0.0:
            quaternion = -quaternion
        mjcf_out.write_text(_insert_base_body(text, quaternion))
        written["mjcf"].append(mjcf_out.name)
        written["base_quat_wxyz"][side] = quaternion.tolist()
        tips = measure_tip_offsets(mjcf_out)
        urdf_out = out / f"xhand_{side}.urdf"
        urdf_out.write_text(build_urdf(mjcf_out, f"xhand_{side}", tips))
        written["urdf"].append(urdf_out.name)
    return written


def _insert_base_body(text: str, base_quat_wxyz: np.ndarray) -> str:
    """Re-root the MJCF at ``hand_base``, with the palm rotated into it.

    The vendor model is rooted at the mount flange, whose axes are not the MANO
    canonical hand frame; the retargeting compares model-frame vectors, so both
    the URDF and the MJCF are given a shared canonical root and the whole hand
    is rotated underneath it.
    """
    marker = f'<body name="{PALM_LINK}" pos="0 0 0"'
    if marker not in text:
        raise ValueError(f"MJCF has no {PALM_LINK} root body to re-root")
    quaternion = " ".join(f"{value:.12g}" for value in base_quat_wxyz)
    head, tail = text.split(marker, 1)
    indent = head[head.rfind("\n") + 1 :]
    text = (
        head
        + f'<body name="{BASE_LINK}" pos="0 0 0">\n{indent}  '
        + marker.replace('pos="0 0 0"', f'pos="0 0 0" quat="{quaternion}"')
        + tail
    )
    closing = text.rfind("</worldbody>")
    line_start = text.rfind("\n", 0, closing) + 1
    return text[:line_start] + text[line_start:closing].rstrip() + f"\n{indent}</body>\n" + text[closing:]


def verify(out: Path, samples: int = 16, seed: int = 0) -> dict:
    """Check the URDF against the MJCF: link frames, tips and visual geometry.

    Both models are posed at the same random joint vectors; every URDF link
    frame must coincide with the MuJoCo body of the same name, the fixed tip
    links with the measured fingertips, and each visual mesh must
    land where MuJoCo puts the same mesh.
    """
    import mujoco
    import pinocchio as pin

    out = Path(out).expanduser().resolve()
    report = {}
    for side in SIDES:
        urdf_path = out / f"xhand_{side}.urdf"
        mjcf_path = out / f"xhand_{side}.xml"
        model = pin.buildModelFromUrdf(str(urdf_path))
        data = model.createData()
        mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        mj_data = mujoco.MjData(mj_model)
        joint_names = [
            mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, index) for index in range(mj_model.njnt)
        ]
        urdf_names = [name for index, name in enumerate(model.names) if model.nqs[index] > 0]
        if sorted(urdf_names) != sorted(joint_names):
            raise AssertionError(f"{side} joint sets differ: {urdf_names} vs {joint_names}")
        # urdfdom hands pinocchio the links in its own order, so the two models
        # index the same joints differently; Stage 7 maps by name and so does
        # this check.
        to_urdf = np.asarray([model.idx_qs[model.getJointId(name)] for name in joint_names])
        tree = parse_mjcf(mjcf_path)
        tips = measure_tip_offsets(mjcf_path)
        rng = np.random.default_rng(seed)
        low, high = mj_model.jnt_range[:, 0], mj_model.jnt_range[:, 1]
        worst_link = worst_tip = worst_mesh = 0.0
        for index in range(samples):
            qpos = np.zeros(mj_model.nq) if index == 0 else rng.uniform(low, high)
            mj_data.qpos[:] = qpos
            mujoco.mj_forward(mj_model, mj_data)
            urdf_qpos = np.zeros(model.nq)
            urdf_qpos[to_urdf] = qpos
            pin.forwardKinematics(model, data, urdf_qpos)
            pin.updateFramePlacements(model, data)
            for name in tree["order"]:
                frame = data.oMf[model.getFrameId(name, pin.BODY)]
                body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
                worst_link = max(
                    worst_link, float(np.linalg.norm(frame.translation - mj_data.xpos[body_id]))
                )
                worst_link = max(
                    worst_link, float(np.abs(frame.rotation - mj_data.xmat[body_id].reshape(3, 3)).max())
                )
            frames = role_frames(tips)
            for key, link_name in ROLE_LINKS.items():
                parent, offset = frames[key]
                frame = data.oMf[model.getFrameId(link_name, pin.BODY)]
                parent_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, parent)
                expected = mj_data.xpos[parent_id] + mj_data.xmat[parent_id].reshape(3, 3) @ offset
                worst_tip = max(worst_tip, float(np.linalg.norm(frame.translation - expected)))
            if index > 2:
                continue
            for body_name, body in tree["bodies"].items():
                body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                pose = np.eye(4)
                pose[:3, :3] = mj_data.xmat[body_id].reshape(3, 3)
                pose[:3, 3] = mj_data.xpos[body_id]
                for geom in body["geoms"]:
                    if geom["collision"]:
                        continue
                    mesh = trimesh.load(mjcf_path.parent / geom["mesh"], process=False)
                    points = np.asarray(mesh.vertices, np.float64)
                    urdf_world = (points + geom["pos"]) @ pose[:3, :3].T + pose[:3, 3]
                    geom_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom["name"])
                    mesh_id = mj_model.geom_dataid[geom_id]
                    start = mj_model.mesh_vertadr[mesh_id]
                    count = mj_model.mesh_vertnum[mesh_id]
                    local = mj_model.mesh_vert[start : start + count].astype(np.float64)
                    rotation = Rotation.from_quat(np.roll(mj_model.geom_quat[geom_id], -1)).as_matrix()
                    mj_world = (local @ rotation.T + mj_model.geom_pos[geom_id]) @ pose[:3, :3].T + pose[
                        :3, 3
                    ]
                    # MuJoCo welds duplicate mesh vertices, so the two clouds
                    # differ in length; the bounding box catches any offset or
                    # rotation, which is the failure mode of the conversion.
                    worst_mesh = max(
                        worst_mesh,
                        float(
                            max(
                                np.abs(urdf_world.min(0) - mj_world.min(0)).max(),
                                np.abs(urdf_world.max(0) - mj_world.max(0)).max(),
                            )
                        ),
                    )
        report[side] = {
            "link_frame_max_error_mm": worst_link * 1000.0,
            "role_frame_max_error_mm": worst_tip * 1000.0,
            "visual_mesh_max_error_mm": worst_mesh * 1000.0,
            "joints": len(joint_names),
            "links": len(tree["order"]) + len(ROLE_LINKS),
            "tip_offsets_mm": {
                finger: np.round(value * 1000.0, 3).tolist() for finger, value in tips.items()
            },
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--out", default=str(DEFAULT_ASSET_ROOT))
    parser.add_argument("--wuji-root", default=str(DEFAULT_WUJI_ROOT))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    if not args.verify_only:
        written = build(Path(args.source), out, Path(args.wuji_root))
        print(
            f"[xhand_assets] {len(written['meshes'])} meshes, {written['mjcf']}, {written['urdf']} -> {out}"
        )
        for side, quaternion in written["base_quat_wxyz"].items():
            print(
                f"[xhand_assets] {side} canonical base quat (w,x,y,z): {np.round(quaternion, 6).tolist()}"
            )
    for side, values in verify(out).items():
        print(
            f"[xhand_assets] {side}: "
            f"{values['links']} links / {values['joints']} joints; "
            f"link frames {values['link_frame_max_error_mm']:.2e} mm, "
            f"role frames {values['role_frame_max_error_mm']:.2e} mm, "
            f"visual meshes {values['visual_mesh_max_error_mm']:.2e} mm"
        )
        print(f"[xhand_assets] {side} tip offsets (mm): {values['tip_offsets_mm']}")


if __name__ == "__main__":
    main()
