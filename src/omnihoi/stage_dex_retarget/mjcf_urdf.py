"""Transcribe a MuJoCo hand model into an equivalent URDF.

Why this exists: three consumers of a robot hand need a URDF and cannot read an
MJCF -- the Wuji retargeter (Pinocchio), the Stage 8 planner (cuRobo) and
ManipTrans (IsaacGym) -- while several vendors publish an MJCF only.  The
Sharpa Wave hand is the case in point: MuJoCo Menagerie ships ``right_hand.xml``
and ``left_hand.xml`` with no URDF anywhere.

How it differs from :mod:`omnihoi.stage_dex_retarget.xhand_assets`, which also
writes a URDF from an MJCF: that module reads the *XML text*, which is fine for
the XHand because its MJCF is flat -- no ``<default>`` classes, explicit
inertials, one mesh per geom.  A vendor model like the Sharpa's is not flat: it
inherits geom and joint attributes through a four-level class tree, leaves the
palm with no ``<inertial>`` at all (MuJoCo infers it from a geom's ``mass``),
and decomposes that palm into 32 convex pieces.  Re-implementing MuJoCo's
defaults resolution and inertia inference to read such a file is exactly the
kind of second implementation that silently disagrees with the first.

So this module reads the **compiled** model instead.  ``mj_loadXML`` has already
resolved every class, computed every inertia and baked every frame, and the
resulting arrays (``body_pos``, ``body_quat``, ``body_ipos``, ``body_inertia``,
``jnt_axis``, ``geom_pos`` ...) are the same numbers the simulator integrates.
Transcribing those is therefore exact by construction, and :func:`verify`
closes the loop by comparing Pinocchio's forward kinematics on the URDF against
MuJoCo's on the MJCF at random configurations.

Scope and the assumptions it asserts rather than assumes:

* one joint per body, hinge or slide, with ``jnt_pos`` at the body origin --
  URDF gives a joint one frame, so a joint pivoting off its link origin would
  need a helper link.  Both hands transcribed here satisfy this; a model that
  does not raises instead of being silently misplaced.
* the root body becomes the URDF root link; a free joint on it is dropped,
  since a URDF root is floating by definition.
* mesh assets are copied next to the URDF and referenced relatively, so the
  file can be moved without dragging the MJCF's ``meshdir`` along.
* ``density``-only geoms contribute mass in MuJoCo; that mass is already inside
  the compiled ``body_mass`` we copy, so the URDF's dynamics match even though
  its individual ``<collision>`` tags carry no density.

Usage::

    python -m omnihoi.stage_dex_retarget.mjcf_urdf \
        --mjcf .../sharpa_wave/right_hand.xml --out <dir> --name sharpa_right
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

#: URDF needs an effort and a velocity on every actuated joint.  MuJoCo carries
#: a torque ceiling only when the model bothers to set ``actuatorfrcrange``, so
#: the fallbacks below are used when it does not.  They are deliberately loose:
#: the planner and the retargeter do not read them, and the replay MJCF -- not
#: the URDF -- is what sets the torque budget the physics actually sees.
DEFAULT_EFFORT_NM = 10.0
DEFAULT_VELOCITY_RAD_S = 3.14

_MJ_NONE = 0  # mjJNT_FREE=0, BALL=1, SLIDE=2, HINGE=3
_JNT_FREE, _JNT_BALL, _JNT_SLIDE, _JNT_HINGE = 0, 1, 2, 3


def _quat_to_rpy(quat_wxyz) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw of a MuJoCo (w, x, y, z) quaternion."""
    from scipy.spatial.transform import Rotation

    w, x, y, z = (float(v) for v in quat_wxyz)
    return Rotation.from_quat([x, y, z, w]).as_euler("xyz")


def _origin(pos, quat_wxyz=None, indent: str = "      ") -> str:
    rpy = np.zeros(3) if quat_wxyz is None else _quat_to_rpy(quat_wxyz)
    return (
        f'{indent}<origin xyz="{pos[0]:.9g} {pos[1]:.9g} {pos[2]:.9g}" '
        f'rpy="{rpy[0]:.9g} {rpy[1]:.9g} {rpy[2]:.9g}"/>'
    )


def mesh_files(mjcf_path: Path) -> dict[str, Path]:
    """Mesh asset name -> file on disk, resolved through ``compiler/meshdir``."""
    root = ET.parse(mjcf_path).getroot()
    compiler = root.find("compiler")
    mesh_dir = "" if compiler is None else (compiler.get("meshdir") or compiler.get("assetdir") or "")
    base = (mjcf_path.parent / mesh_dir).resolve()
    out = {}
    for mesh in root.iter("mesh"):
        if "file" in mesh.attrib:
            name = mesh.get("name") or Path(mesh.attrib["file"]).stem
            out[name] = (base / mesh.attrib["file"]).resolve()
    return out


def _inertia_tag(mass: float, ipos, iquat, diag) -> list[str]:
    """URDF <inertial> for MuJoCo's principal-axis representation.

    MuJoCo stores the inertia diagonalised, with ``iquat`` rotating the
    principal frame into the body frame; URDF wants the tensor in one frame.
    Rotating it here (``R diag R^T``) keeps the same rigid body rather than
    approximating it by dropping the off-diagonal terms.
    """
    from scipy.spatial.transform import Rotation

    w, x, y, z = (float(v) for v in iquat)
    rot = Rotation.from_quat([x, y, z, w]).as_matrix()
    tensor = rot @ np.diag(np.asarray(diag, float)) @ rot.T
    return [
        "    <inertial>",
        _origin(ipos, None, "      "),
        f'      <mass value="{mass:.9g}"/>',
        (
            f'      <inertia ixx="{tensor[0, 0]:.9g}" ixy="{tensor[0, 1]:.9g}" '
            f'ixz="{tensor[0, 2]:.9g}" iyy="{tensor[1, 1]:.9g}" '
            f'iyz="{tensor[1, 2]:.9g}" izz="{tensor[2, 2]:.9g}"/>'
        ),
        "    </inertial>",
    ]


def _geometry_tag(model, geom_id: int, mesh_rel: dict[int, str]) -> list[str] | None:
    """URDF <geometry> body for one MuJoCo geom, or None if untranscribable."""
    import mujoco

    gtype = int(model.geom_type[geom_id])
    size = model.geom_size[geom_id]
    if gtype == mujoco.mjtGeom.mjGEOM_MESH:
        rel = mesh_rel.get(int(model.geom_dataid[geom_id]))
        if rel is None:
            return None
        return [f'        <mesh filename="{rel}"/>']
    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        return [f'        <sphere radius="{size[0]:.9g}"/>']
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        return [f'        <box size="{2 * size[0]:.9g} {2 * size[1]:.9g} {2 * size[2]:.9g}"/>']
    if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return [f'        <cylinder radius="{size[0]:.9g}" length="{2 * size[1]:.9g}"/>']
    if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        # URDF has no capsule; a cylinder of the same axis length is the
        # closest primitive and is what every URDF exporter does.  Noted here
        # because it makes the URDF's collision hull slightly smaller at the
        # ends than the MJCF's.
        return [f'        <cylinder radius="{size[0]:.9g}" length="{2 * size[1]:.9g}"/>']
    return None


def transcribe(
    mjcf_path: Path,
    out_dir: Path,
    robot_name: str,
    mesh_subdir: str = "meshes",
    collision_group: int | None = None,
    strip_prefix: str | None = None,
) -> dict:
    """Write ``<out_dir>/<robot_name>.urdf`` plus its meshes.

    ``collision_group`` selects which MuJoCo geom group is treated as the
    collision set; the rest become visuals.  ``None`` uses MuJoCo's own
    contype/conaffinity, i.e. a geom that can collide is a collision geom.

    ``strip_prefix`` drops a leading string from every link and joint name (not
    from mesh files).  Stage 7 needs this: it looks links up by the name the
    URDF uses and adds the side prefix itself when addressing the MuJoCo contact
    model, so a URDF carrying ``right_``/``left_`` in its link names would make
    ``palm_link`` and the per-finger prefixes side-dependent, which the profile
    table has no room for.  The Shadow hand is authored this way already -- its
    URDF says ``palm`` while menagerie says ``rh_palm`` -- so stripping puts the
    new hands on the convention the code was written against.
    """

    def _strip(name: str) -> str:
        if strip_prefix and name.startswith(strip_prefix):
            return name[len(strip_prefix) :]
        return name

    import mujoco

    mjcf_path = Path(mjcf_path).resolve()
    out_dir = Path(out_dir)
    mesh_dir = out_dir / mesh_subdir
    mesh_dir.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    assets = mesh_files(mjcf_path)

    # Copy every mesh the model actually references, once, and remember the
    # relative path the URDF should use for it.
    mesh_rel: dict[int, str] = {}
    copied: list[str] = []
    for mesh_id in range(model.nmesh):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
        source = assets.get(name)
        if source is None or not source.is_file():
            continue
        target = mesh_dir / source.name
        if not target.is_file():
            shutil.copy2(source, target)
            copied.append(target.name)
        mesh_rel[mesh_id] = f"{mesh_subdir}/{source.name}"

    body_name = [
        _strip(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "") for i in range(model.nbody)
    ]
    # body 0 is MuJoCo's world; the model root is its only child here.
    roots = [i for i in range(1, model.nbody) if model.body_parentid[i] == 0]
    if len(roots) != 1:
        raise ValueError(f"{mjcf_path.name}: expected one root body, got {roots}")

    lines = [
        '<?xml version="1.0"?>',
        "<!-- Generated by omnihoi.stage_dex_retarget.mjcf_urdf from",
        f"     {mjcf_path}.  Edit the MJCF and regenerate; do not hand-edit. -->",
        f'<robot name="{robot_name}">',
    ]

    geoms_by_body: dict[int, list[int]] = {}
    for geom_id in range(model.ngeom):
        geoms_by_body.setdefault(int(model.geom_bodyid[geom_id]), []).append(geom_id)

    joints_written = []
    for body_id in range(1, model.nbody):
        name = body_name[body_id]
        lines.append(f'  <link name="{name}">')
        if float(model.body_mass[body_id]) > 0:
            lines += _inertia_tag(
                float(model.body_mass[body_id]),
                model.body_ipos[body_id],
                model.body_iquat[body_id],
                model.body_inertia[body_id],
            )
        for geom_id in geoms_by_body.get(body_id, []):
            geometry = _geometry_tag(model, geom_id, mesh_rel)
            if geometry is None:
                continue
            if collision_group is None:
                is_collision = bool(model.geom_contype[geom_id] or model.geom_conaffinity[geom_id])
            else:
                is_collision = int(model.geom_group[geom_id]) == collision_group
            tag = "collision" if is_collision else "visual"
            lines.append(f"    <{tag}>")
            lines.append(_origin(model.geom_pos[geom_id], model.geom_quat[geom_id], "      "))
            lines.append("      <geometry>")
            lines += geometry
            lines.append("      </geometry>")
            if tag == "visual":
                rgba = model.geom_rgba[geom_id]
                lines.append(f'      <material name="{name}_{geom_id}_mat">')
                lines.append(
                    f'        <color rgba="{rgba[0]:.4g} {rgba[1]:.4g} {rgba[2]:.4g} {rgba[3]:.4g}"/>'
                )
                lines.append("      </material>")
            lines.append(f"    </{tag}>")
        lines.append("  </link>")

        if body_id in roots:
            continue
        parent = body_name[int(model.body_parentid[body_id])]
        start = int(model.body_jntadr[body_id])
        count = int(model.body_jntnum[body_id])
        if count == 0:
            joint_name = f"{name}_fixed"
            jtype, axis, lower, upper, effort = "fixed", None, 0.0, 0.0, 0.0
        elif count == 1:
            jnt = start
            kind = int(model.jnt_type[jnt])
            if kind == _JNT_HINGE:
                jtype = "revolute"
            elif kind == _JNT_SLIDE:
                jtype = "prismatic"
            else:
                raise ValueError(
                    f"{name}: joint type {kind} has no URDF equivalent; a free "
                    "or ball joint cannot be transcribed into a URDF joint"
                )
            if np.linalg.norm(model.jnt_pos[jnt]) > 1e-9:
                raise ValueError(
                    f"{name}: joint sits {np.linalg.norm(model.jnt_pos[jnt]) * 1e3:.3f} "
                    "mm off the body origin; URDF gives a joint one frame, so "
                    "this model needs a helper link that this transcriber does "
                    "not write"
                )
            joint_name = _strip(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt))
            axis = model.jnt_axis[jnt]
            if bool(model.jnt_limited[jnt]):
                lower, upper = (float(v) for v in model.jnt_range[jnt])
            else:
                jtype, lower, upper = "continuous", 0.0, 0.0
            frange = model.jnt_actfrclimited[jnt] if hasattr(model, "jnt_actfrclimited") else False
            effort = float(abs(model.jnt_actfrcrange[jnt][1])) if frange else DEFAULT_EFFORT_NM
            if effort <= 0:
                effort = DEFAULT_EFFORT_NM
        else:
            raise ValueError(
                f"{name}: {count} joints on one body; URDF allows one joint per "
                "link, so this model needs helper links"
            )

        lines.append(f'  <joint name="{joint_name}" type="{jtype}">')
        lines.append(f'    <parent link="{parent}"/>')
        lines.append(f'    <child link="{name}"/>')
        lines.append(_origin(model.body_pos[body_id], model.body_quat[body_id], "    "))
        if axis is not None:
            lines.append(f'    <axis xyz="{axis[0]:.9g} {axis[1]:.9g} {axis[2]:.9g}"/>')
        if jtype in ("revolute", "prismatic"):
            lines.append(
                f'    <limit lower="{lower:.9g}" upper="{upper:.9g}" '
                f'effort="{effort:.9g}" '
                f'velocity="{DEFAULT_VELOCITY_RAD_S:.9g}"/>'
            )
        elif jtype == "continuous":
            lines.append(f'    <limit effort="{effort:.9g}" velocity="{DEFAULT_VELOCITY_RAD_S:.9g}"/>')
        lines.append("  </joint>")
        if jtype != "fixed":
            joints_written.append(joint_name)

    lines.append("</robot>")
    urdf_path = out_dir / f"{robot_name}.urdf"
    urdf_path.write_text("\n".join(lines) + "\n")
    return {
        "urdf": str(urdf_path),
        "meshes": len(mesh_rel),
        "copied": copied,
        "joints": joints_written,
        "root_link": body_name[roots[0]],
    }


def verify(
    mjcf_path: Path, urdf_path: Path, samples: int = 32, seed: int = 0, strip_prefix: str | None = None
) -> dict:
    """Compare Pinocchio FK on the URDF with MuJoCo FK on the MJCF.

    The two libraries order joints differently, so poses are compared by *link
    name* and expressed relative to the root link, which removes the free-root
    convention difference (MuJoCo's root body vs Pinocchio's universe).
    """
    import mujoco
    import pinocchio as pin

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    pmodel = pin.buildModelFromUrdf(str(urdf_path))
    pdata = pmodel.createData()

    def _s(name: str) -> str:
        if strip_prefix and name.startswith(strip_prefix):
            return name[len(strip_prefix) :]
        return name

    mj_joints = [
        _s(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in range(model.njnt)
        if int(model.jnt_type[j]) in (_JNT_HINGE, _JNT_SLIDE)
    ]
    pin_joints = [n for n in pmodel.names if n != "universe"]
    if sorted(mj_joints) != sorted(pin_joints):
        raise AssertionError(
            f"joint sets differ\n  mjcf: {sorted(mj_joints)}\n  urdf: {sorted(pin_joints)}"
        )

    root_body = next(i for i in range(1, model.nbody) if model.body_parentid[i] == 0)
    root_name = _s(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_body))
    shared = []
    for body_id in range(1, model.nbody):
        name = _s(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id))
        if pmodel.existFrame(name):
            shared.append((name, body_id, pmodel.getFrameId(name)))

    rng = np.random.default_rng(seed)
    worst_pos, worst_rot, worst_name = 0.0, 0.0, ""
    for _ in range(samples):
        q_mj = np.zeros(model.nq)
        q_pin = pin.neutral(pmodel)
        for jname in mj_joints:
            jid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, (strip_prefix or "") + jname if strip_prefix else jname
            )
            lo, hi = model.jnt_range[jid]
            if not bool(model.jnt_limited[jid]):
                lo, hi = -1.0, 1.0
            value = float(rng.uniform(lo, hi))
            q_mj[model.jnt_qposadr[jid]] = value
            q_pin[pmodel.idx_qs[pmodel.getJointId(jname)]] = value
        data.qpos[:] = q_mj
        mujoco.mj_forward(model, data)
        pin.forwardKinematics(pmodel, pdata, q_pin)
        pin.updateFramePlacements(pmodel, pdata)

        mj_root_R = data.xmat[root_body].reshape(3, 3)
        mj_root_p = data.xpos[root_body]
        pin_root = pdata.oMf[pmodel.getFrameId(root_name)]
        for name, body_id, frame_id in shared:
            mj_p = mj_root_R.T @ (data.xpos[body_id] - mj_root_p)
            mj_R = mj_root_R.T @ data.xmat[body_id].reshape(3, 3)
            placement = pin_root.actInv(pdata.oMf[frame_id])
            dp = float(np.linalg.norm(mj_p - placement.translation))
            dr = float(np.arccos(np.clip((np.trace(mj_R.T @ placement.rotation) - 1) / 2, -1, 1)))
            if dp > worst_pos:
                worst_pos, worst_name = dp, name
            worst_rot = max(worst_rot, dr)
    return {
        "links_compared": len(shared),
        "samples": samples,
        "max_position_mm": worst_pos * 1e3,
        "max_rotation_deg": float(np.degrees(worst_rot)),
        "worst_link": worst_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--mesh-subdir", default="meshes")
    parser.add_argument("--collision-group", type=int, default=None)
    parser.add_argument(
        "--strip-prefix", default=None, help="drop this leading string from link/joint names"
    )
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    report = transcribe(
        args.mjcf, args.out, args.name, args.mesh_subdir, args.collision_group, args.strip_prefix
    )
    print(f"[urdf] {report['urdf']}")
    print(
        f"[urdf] root link {report['root_link']}, "
        f"{len(report['joints'])} joints, {report['meshes']} meshes "
        f"({len(report['copied'])} copied)"
    )
    if not args.no_verify:
        check = verify(args.mjcf, Path(report["urdf"]), args.samples, strip_prefix=args.strip_prefix)
        print(
            f"[verify] {check['links_compared']} links x {check['samples']} "
            f"configs: max {check['max_position_mm']:.6f} mm / "
            f"{check['max_rotation_deg']:.6f} deg (worst {check['worst_link']})"
        )


if __name__ == "__main__":
    main()
