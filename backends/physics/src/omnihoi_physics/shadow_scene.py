from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import os

import coacd
import mujoco
import numpy as np
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation
import trimesh

from .config import SimulationConfig
from .geometry import xyzw_to_wxyz
from .shadow_data import ShadowTrajectory


# Add only enough inertia to stabilize a light hinge at the replay timestep.
OBJECT_HINGE_INERTIA_FLOOR = 1.0e-3
OBJECT_HINGE_ARMATURE_MIN = 3.0e-4
_HAND_CONTACT_BIT = 1
_DYNAMIC_OBJECT_CONTACT_BIT = 2
_STATIC_OBJECT_CONTACT_BIT = 4
_TABLE_CONTACT_BIT = 8
_ALL_CONTACT_BITS = (
    _HAND_CONTACT_BIT
    | _DYNAMIC_OBJECT_CONTACT_BIT
    | _STATIC_OBJECT_CONTACT_BIT
    | _TABLE_CONTACT_BIT
)


@dataclass(frozen=True)
class ShadowHandLayout:
    side: str
    root_body: str
    free_joint: str
    mocap_body: str
    actuator_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    contact_bodies: tuple[str, ...]


@dataclass(frozen=True)
class ShadowObjectLayout:
    name: str
    body: str
    free_joint: str | None
    geom_names: tuple[str, ...]
    dynamic: bool
    # Hinged child part: MuJoCo hinge joint name and the parent object's index
    # (both unset for independent rigid bodies).
    hinge_joint: str | None = None
    parent_index: int = -1


@dataclass(frozen=True)
class ShadowSceneLayout:
    hands: tuple[ShadowHandLayout, ...]
    objects: tuple[ShadowObjectLayout, ...]
    table_geom: str


@dataclass(frozen=True)
class BuiltShadowScene:
    model: mujoco.MjModel
    layout: ShadowSceneLayout


# MuJoCo's constraint arena.  1 GB covers every scene built so far; a scene with many
# objects and finely decomposed hands (XHand at 1 mm hulls, 11 objects) can overflow it and
# abort mid-rollout, so GAL_ARENA_BYTES raises it for that run.  Arena size is scratch memory
# for the solver: it changes what fits, never the physics.
def _arena_bytes() -> int:
    return int(os.environ.get("GAL_ARENA_BYTES", 1024 * 1024 * 1024))


def _hinge_own_inertia(model: mujoco.MjModel, joint: int) -> float:
    """Inertia of the hinged part about its own axis (the child is a single body)."""
    body = int(model.jnt_bodyid[joint])
    axis = np.asarray(model.jnt_axis[joint], dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.body_iquat[body])
    principal = np.asarray(model.body_inertia[body], dtype=np.float64)
    spin = float((rotation.reshape(3, 3).T @ axis) @ (principal * (rotation.reshape(3, 3).T @ axis)))
    offset = np.asarray(model.body_ipos[body], dtype=np.float64) - np.asarray(
        model.jnt_pos[joint], dtype=np.float64)
    lever = offset - (offset @ axis) * axis
    return spin + float(model.body_mass[body]) * float(lever @ lever)


def _top_up_object_hinge_inertia(
    model: mujoco.MjModel, object_layouts: list[ShadowObjectLayout]
) -> None:
    """Give each object hinge only as much armature as the integrator needs.

    Divergence is governed by the hinge's *total* inertia, not by the armature on its
    own, so a lid that already carries more than the floor needs none at all: the box
    lid (2e-2 kg m^2) and the laptop screen, mixer head and waffle-iron plate (~3e-3)
    keep their real inertia exactly, and only the light levers - capsule machine
    (2e-5), scissors and phone (~6e-5), ketchup cap - are topped up to the floor.
    """
    data = mujoco.MjData(model)
    changed = False
    for layout in object_layouts:
        if layout.hinge_joint is None:
            continue
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, layout.hinge_joint)
        if joint < 0:
            continue
        dof = int(model.jnt_dofadr[joint])
        model.dof_armature[dof] = max(
            OBJECT_HINGE_ARMATURE_MIN,
            OBJECT_HINGE_INERTIA_FLOOR - _hinge_own_inertia(model, joint))
        changed = True
    if changed:
        # dof_M0 / dof_invweight0 are derived from the armature and scale the solver
        mujoco.mj_setConst(model, data)


def build_shadow_scene(
    trajectory: ShadowTrajectory,
    right_hand_xml: str | Path,
    left_hand_xml: str | Path,
    *,
    simulation: SimulationConfig = SimulationConfig(),
    floor_height_m: float | None = None,
    collision_decomposition: str = "coacd",
    coacd_threshold_m: float = 0.0005,
    coacd_max_hulls: int = 32,
    hand_collision_geometry: str = "visual_mesh_coacd",
    hand_coacd_threshold_m: float = 0.0005,
    hand_coacd_max_hulls: int = 32,
    collision_cache_dir: str | Path | None = None,
    self_collision_envelope_bodies: tuple[str, ...] = (),
) -> BuiltShadowScene:
    """Build a bimanual Shadow scene with free active and fixed support objects.

    ``self_collision_envelope_bodies``: unprefixed hand body names that get one extra,
    initially inert geom ``gal_self_envelope_<body>`` = the convex hull of the body's
    visual meshes (in the body frame).  The keyframe optimiser flips self-collision
    bits on these envelopes instead of on the per-link CoACD hulls, so a fingertip
    made of 65 hulls (XHand shells + covers) does not test 65x65 hull pairs against
    its neighbours; hand-object contact keeps the CoACD hulls untouched."""

    if collision_decomposition not in {"coacd", "principal"}:
        raise ValueError("collision decomposition must be 'coacd' or 'principal'")
    if coacd_threshold_m <= 0.0:
        raise ValueError("CoACD threshold must be positive")
    if coacd_max_hulls < 1:
        raise ValueError("CoACD max hulls must be positive")
    if hand_collision_geometry not in {"visual_mesh_coacd", "menagerie_proxy"}:
        raise ValueError(
            "hand collision geometry must be visual_mesh_coacd or menagerie_proxy"
        )
    if hand_coacd_threshold_m <= 0.0:
        raise ValueError("hand CoACD threshold must be positive")
    if hand_coacd_max_hulls < 1:
        raise ValueError("hand CoACD max hulls must be positive")
    if floor_height_m is not None and not np.isfinite(floor_height_m):
        raise ValueError("floor height must be finite")
    cache_root = (
        Path(collision_cache_dir).expanduser().resolve()
        if collision_cache_dir is not None
        else Path(
            os.environ.get(
                "XDG_CACHE_HOME",
                str(Path.home() / ".cache"),
            )
        )
        / "omnihoi-physics"
        / "coacd"
    )
    hand_paths = {
        "right": Path(right_hand_xml).resolve(),
        "left": Path(left_hand_xml).resolve(),
    }
    for path in hand_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    scene = mujoco.MjSpec()
    scene.modelname = "omnihoi_physics_shadow"
    scene.memory = _arena_bytes()
    if floor_height_m is None:
        support_normal = np.asarray(
            trajectory.support_plane_normal, dtype=np.float64
        )
        support_offset = float(trajectory.support_plane_offset)
    else:
        support_normal = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        support_offset = float(floor_height_m)
    support_normal /= np.linalg.norm(support_normal)
    support_rotation, _ = Rotation.align_vectors(
        support_normal[None],
        np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
    )
    support_quaternion = xyzw_to_wxyz(support_rotation.as_quat())
    scene.option.timestep = simulation.timestep
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    scene.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    scene.option.iterations = simulation.solver_iterations
    scene.option.noslip_iterations = simulation.noslip_iterations
    scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    scene.option.impratio = simulation.friction_impedance_ratio
    scene.option.gravity = (-9.81 * support_normal).tolist()

    table = scene.worldbody.add_geom(
        name="gal_table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=(support_normal * support_offset).tolist(),
        quat=support_quaternion.tolist(),
        size=[2.0, 2.0, 0.05],
        rgba=[0.72, 0.72, 0.72, 1.0],
    )
    _configure_contact_geom(
        table,
        simulation,
        # Hand-table contact is disabled while objects still rest on the table.
        # The table is a fitted infinite plane standing in for a real
        # scene, so a hand that reaches slightly below the fitted height gets blocked
        # by geometry that does not exist in the source video, and the little and ring
        # fingers were measured 2-3 cm under it while the object was being grasped.
        # Removing the pairing needs both directions: MuJoCo pairs two geoms when
        # (contype1 & conaffinity2) or (contype2 & conaffinity1).
        contype=_TABLE_CONTACT_BIT,
        conaffinity=_DYNAMIC_OBJECT_CONTACT_BIT,
        margin=0.0,
    )

    hand_layouts = []
    for hand_index, side in enumerate(trajectory.hand_sides):
        path = hand_paths[side]
        child = mujoco.MjSpec.from_file(str(path))
        root_source = _hand_root_body(trajectory.robot_hand, side)
        _configure_shadow_actuators(child, simulation)
        if hand_collision_geometry == "visual_mesh_coacd":
            _replace_shadow_proxy_colliders(
                child,
                path.parent,
                root_body=root_source,
                threshold_m=hand_coacd_threshold_m,
                max_hulls=hand_coacd_max_hulls,
                cache_dir=cache_root,
            )
        if self_collision_envelope_bodies:
            _add_self_collision_envelopes(child, path.parent, self_collision_envelope_bodies)
        _scale_model_spec(child, float(trajectory.robot_scale[hand_index]))
        prefix = f"gal_h{hand_index}_"
        free_source = "gal_free"
        weld_site_source = "gal_weld_site"
        root = child.body(root_source)
        if root is None:
            raise ValueError(f"Shadow model {path} has no body {root_source!r}")
        root.add_freejoint(name=free_source)
        root.add_site(
            name=weld_site_source,
            pos=[0.0, 0.0, 0.0],
            quat=[1.0, 0.0, 0.0, 0.0],
            size=[0.001, 0.0, 0.0],
        )
        original_actuators = tuple(actuator.name for actuator in child.actuators)
        original_joints = tuple(
            joint.name
            for joint in child.joints
            if joint.name != free_source
        )
        expected_joints = trajectory.joint_names[hand_index]
        if original_joints != expected_joints:
            raise ValueError(
                f"{side} Shadow joint order differs from retarget output: "
                f"{original_joints} versus {expected_joints}"
            )
        for geom in child.geoms:
            parent_name = getattr(geom.parent, "name", "")
            if parent_name == root_source:
                geom.contype = 0
                geom.conaffinity = 0
                continue
            if int(geom.contype) == 0 and int(geom.conaffinity) == 0:
                continue
            _configure_contact_geom(
                geom,
                simulation,
                contype=_HAND_CONTACT_BIT,
                # no _TABLE_CONTACT_BIT: the hand passes through the table (see the
                # table geom above); hand-object contact is unaffected
                conaffinity=_DYNAMIC_OBJECT_CONTACT_BIT
                | _STATIC_OBJECT_CONTACT_BIT,
            )
        _make_mesh_paths_absolute(child, path.parent)
        frame = scene.worldbody.add_frame()
        scene.attach(child, prefix=prefix, frame=frame)

        mocap_name = f"gal_h{hand_index}_target"
        mocap_site_name = f"gal_h{hand_index}_target_site"
        mocap_body = scene.worldbody.add_body(name=mocap_name, mocap=True)
        mocap_body.add_site(
            name=mocap_site_name,
            pos=[0.0, 0.0, 0.0],
            quat=[1.0, 0.0, 0.0, 0.0],
            size=[0.001, 0.0, 0.0],
        )
        root_name = prefix + root_source
        free_name = prefix + free_source
        scene.add_equality(
            name=f"gal_h{hand_index}_weld",
            type=mujoco.mjtEq.mjEQ_WELD,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            name1=mocap_site_name,
            name2=prefix + weld_site_source,
            active=True,
            solimp=_full_solimp(simulation.weld_solimp),
            solref=list(simulation.weld_solref),
        )
        hand_layouts.append(
            ShadowHandLayout(
                side=side,
                root_body=root_name,
                free_joint=free_name,
                mocap_body=mocap_name,
                actuator_names=tuple(prefix + name for name in original_actuators),
                joint_names=tuple(prefix + name for name in original_joints),
                contact_bodies=tuple(
                    prefix + name
                    for name in _hand_contact_bodies(trajectory.robot_hand, side)
                ),
            )
        )

    object_layouts = []
    object_bodies = []
    for object_index, (
        name,
        mesh_path,
        mesh_scale,
        mass,
        dynamic,
    ) in enumerate(
        zip(
            trajectory.object_names,
            trajectory.object_mesh_paths,
            trajectory.object_mesh_scale,
            trajectory.object_mass,
            trajectory.object_dynamic,
            strict=True,
        )
    ):
        loaded = trimesh.load_mesh(mesh_path, process=True)
        if isinstance(loaded, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(loaded.geometry.values()))
        elif isinstance(loaded, trimesh.Trimesh):
            mesh = loaded
        else:
            raise TypeError(f"unsupported object mesh {mesh_path}")
        mesh = mesh.copy()
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(
            mesh_scale, dtype=np.float64
        )
        if not np.all(np.isfinite(mesh.vertices)) or len(mesh.faces) == 0:
            raise ValueError(f"invalid object mesh {mesh_path}")
        parts = (
            _coacd_parts(
                mesh,
                threshold_m=coacd_threshold_m,
                max_hulls=coacd_max_hulls,
                cache_dir=cache_root,
            )
            if collision_decomposition == "coacd"
            else _principal_axis_parts(mesh, coacd_max_hulls)
        )
        body_name = f"gal_object_{object_index}"
        parent_index = (
            int(trajectory.object_parent_index[object_index])
            if trajectory.articulated
            else -1
        )
        hinge_name = None
        if parent_index >= 0:
            # Child part: its body shares the parent body frame (the part meshes
            # are expressed in the parent's canonical frame) and moves only
            # through a limited hinge about the recorded axis/origin.
            if not dynamic:
                raise ValueError(f"hinged child object {name!r} must be dynamic")
            body = object_bodies[parent_index].add_body(name=body_name)
            hinge_name = f"gal_object_{object_index}_hinge"
            hinge = body.add_joint(
                name=hinge_name,
                type=mujoco.mjtJoint.mjJNT_HINGE,
                axis=np.asarray(trajectory.object_joint_axis[object_index], dtype=np.float64).tolist(),
                pos=np.asarray(trajectory.object_joint_origin[object_index], dtype=np.float64).tolist(),
            )
            joint_range = np.asarray(trajectory.object_joint_range[object_index], dtype=np.float64)
            if bool(getattr(scene.compiler, "degree", True)):
                joint_range = np.degrees(joint_range)
            hinge.range[:] = joint_range.tolist()
            hinge.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            hinge.frictionloss = float(trajectory.object_joint_frictionloss[object_index])
            hinge.damping[:] = [float(trajectory.object_joint_damping[object_index])] * 3
            hinge.armature = 0.0  # set after compile by _top_up_object_hinge_inertia
            free_name = None
        else:
            body = scene.worldbody.add_body(name=body_name)
            free_name = f"gal_object_{object_index}_free" if dynamic else None
            if dynamic:
                body.add_freejoint(name=free_name)
            else:
                body.pos = trajectory.object_position[0, object_index].tolist()
                body.quat = trajectory.object_quaternion[0, object_index].tolist()
        object_bodies.append(body)

        visual_mesh = scene.add_mesh(
            name=f"gal_object_{object_index}_visual_mesh",
            uservert=np.asarray(mesh.vertices, dtype=np.float64).reshape(-1).tolist(),
            userface=np.asarray(mesh.faces, dtype=np.int32).reshape(-1).tolist(),
        )
        # Visual-only geom: mass must be zero, otherwise MuJoCo's default
        # density adds mesh_volume * 1000 kg/m^3 on top of the collision
        # hulls that already carry the object mass (a 122 g bowl became 3 kg).
        body.add_geom(
            name=f"gal_object_{object_index}_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=visual_mesh.name,
            contype=0,
            conaffinity=0,
            mass=0.0,
            rgba=[0.35, 0.72, 0.42, 0.55 if not dynamic else 1.0],
            group=2,
        )

        volumes = np.asarray([max(float(part.volume), 0.0) for part in parts])
        fractions = (
            volumes / volumes.sum()
            if volumes.sum() > 1.0e-12
            else np.full(len(parts), 1.0 / len(parts))
        )
        geom_names = []
        contact_bit = (
            _DYNAMIC_OBJECT_CONTACT_BIT if dynamic else _STATIC_OBJECT_CONTACT_BIT
        )
        for part_index, (part, fraction) in enumerate(
            zip(parts, fractions, strict=True)
        ):
            part_mesh = scene.add_mesh(
                name=f"gal_object_{object_index}_collision_mesh_{part_index}",
                uservert=np.asarray(part.vertices, dtype=np.float64).reshape(-1).tolist(),
                userface=np.asarray(part.faces, dtype=np.int32).reshape(-1).tolist(),
            )
            geom_name = f"gal_object_{object_index}_collision_{part_index}"
            geom = body.add_geom(
                name=geom_name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=part_mesh.name,
                rgba=[0.35, 0.72, 0.42, 0.0],
                group=3,
            )
            if dynamic:
                geom.mass = float(mass * fraction)
            _configure_contact_geom(
                geom,
                simulation,
                contype=contact_bit,
                conaffinity=_HAND_CONTACT_BIT
                | _DYNAMIC_OBJECT_CONTACT_BIT
                | _STATIC_OBJECT_CONTACT_BIT
                | _TABLE_CONTACT_BIT,
            )
            geom_names.append(geom_name)
        object_layouts.append(
            ShadowObjectLayout(
                name=name,
                body=body_name,
                free_joint=free_name,
                geom_names=tuple(geom_names),
                dynamic=bool(dynamic),
                hinge_joint=hinge_name,
                parent_index=parent_index,
            )
        )

    model = scene.compile()
    _top_up_object_hinge_inertia(model, object_layouts)
    return BuiltShadowScene(
        model=model,
        layout=ShadowSceneLayout(
            hands=tuple(hand_layouts),
            objects=tuple(object_layouts),
            table_geom="gal_table",
        ),
    )


def _hand_root_body(robot_hand: str, side: str) -> str:
    """Body of the hand MJCF that receives the free joint and the weld site."""
    if robot_hand == "shadow":
        return "rh_forearm" if side == "right" else "lh_forearm"
    if robot_hand == "xhand":
        # vendor model re-rooted at the MANO-canonical hand frame by
        # omnihoi.stage_dex_retarget.xhand_assets; same name on both sides
        return "hand_base"
    if robot_hand == "inspire":
        return "base"
    if robot_hand in ("sharpa_wave", "wuji"):
        # omnihoi.stage_pd_replay.make_new_hand_replay_xml
        # wraps the vendor model in one geometry-free root (so the palm keeps its
        # contact hulls, which the collider builder skips on the root body) and
        # strips the side prefix, so the name is the same on both sides.
        return f"{robot_hand}_root"
    raise ValueError(f"unknown robot_hand {robot_hand!r}")


def _hand_contact_bodies(robot_hand: str, side: str) -> tuple[str, ...]:
    """Contact-link layout: per finger the shared palm then the phalanges.

    Shadow: palm + (proximal, middle, distal) -> 20 slots; XHand: palm +
    (proximal, distal) -> 15 slots (two phalanges per finger, the second one
    spanning the human middle and distal phalanx)."""
    if robot_hand == "shadow":
        return _shadow_contact_bodies(side)
    if robot_hand == "xhand":
        palm = "hand_link"
        fingers = (
            ("hand_thumb_rota_link1", "hand_thumb_rota_link2"),
            ("hand_index_rota_link1", "hand_index_rota_link2"),
            ("hand_mid_link1", "hand_mid_link2"),
            ("hand_ring_link1", "hand_ring_link2"),
            ("hand_pinky_link1", "hand_pinky_link2"),
        )
        return tuple(body for chain in fingers for body in (palm, *chain))
    if robot_hand == "inspire":
        # two contacting phalanges per finger -> 15 slots, like the XHand
        palm = "hand_base_link"
        fingers = (
            ("thumb_intermediate", "thumb_distal"),
            ("index_proximal", "index_intermediate"),
            ("middle_proximal", "middle_intermediate"),
            ("ring_proximal", "ring_intermediate"),
            ("pinky_proximal", "pinky_intermediate"),
        )
        return tuple(body for chain in fingers for body in (palm, *chain))
    if robot_hand == "sharpa_wave":
        palm = "hand_C_MC"
        fingers = (
            ("thumb_MC", "thumb_PP", "thumb_DP"),
            ("index_PP", "index_MP", "index_DP"),
            ("middle_PP", "middle_MP", "middle_DP"),
            ("ring_PP", "ring_MP", "ring_DP"),
            ("pinky_PP", "pinky_MP", "pinky_DP"),
        )
        return tuple(body for chain in fingers for body in (palm, *chain))
    if robot_hand == "wuji":
        # three moving phalanges per finger (link2/3/4) -> 20 slots; the vendor
        # numbers the fingers 1..5 thumb-to-little
        palm = "palm_link"
        fingers = tuple(
            tuple(f"finger{n}_link{k}" for k in (2, 3, 4)) for n in (1, 2, 3, 4, 5))
        return tuple(body for chain in fingers for body in (palm, *chain))
    raise ValueError(f"unknown robot_hand {robot_hand!r}")


def _shadow_contact_bodies(side: str) -> tuple[str, ...]:
    prefix = "rh_" if side == "right" else "lh_"
    palm = prefix + "palm"
    fingers = (
        ("thproximal", "thmiddle", "thdistal"),
        ("ffproximal", "ffmiddle", "ffdistal"),
        ("mfproximal", "mfmiddle", "mfdistal"),
        ("rfproximal", "rfmiddle", "rfdistal"),
        ("lfproximal", "lfmiddle", "lfdistal"),
    )
    return tuple(
        body
        for chain in fingers
        for body in (palm, *(prefix + suffix for suffix in chain))
    )


def _hand_collision_hull_budget(
    mesh: trimesh.Trimesh,
    maximum_hulls: int,
) -> int:
    hull_volume = abs(float(mesh.convex_hull.volume))
    if hull_volume <= 1.0e-15:
        return min(maximum_hulls, 8)
    volume_ratio = abs(float(mesh.volume)) / hull_volume
    if volume_ratio < 0.65:
        return maximum_hulls
    if volume_ratio < 0.80:
        return min(maximum_hulls, 8)
    return min(maximum_hulls, 4)


def _configure_shadow_actuators(
    spec: mujoco.MjSpec,
    simulation: SimulationConfig,
) -> None:
    for actuator in spec.actuators:
        actuator.gainprm[0] = simulation.position_kp
        actuator.biasprm[1] = -simulation.position_kp
        actuator.biasprm[2] = -simulation.position_kv
    for joint in spec.joints:
        joint.armature = simulation.joint_armature


def _replace_shadow_proxy_colliders(
    spec: mujoco.MjSpec,
    source_dir: Path,
    *,
    root_body: str,
    threshold_m: float,
    max_hulls: int,
    cache_dir: Path,
) -> None:
    """Use convex decompositions of the rendered Shadow links for contact."""

    # A geom references a mesh asset by its DECLARED NAME.  The Shadow and XHand models
    # name every mesh after its file stem, so keying by stem was equivalent there; the
    # Sharpa model does not (`right_thumb_elastomer` -> `thumb_elastomer.STL`, and two
    # different names may share one file), so key by name and keep the stem as fallback.
    mesh_by_name: dict[str, object] = {}
    for mesh in spec.meshes:
        if not mesh.file:
            continue
        mesh_by_name.setdefault(Path(mesh.file).stem, mesh)
        if mesh.name:
            mesh_by_name[mesh.name] = mesh
    visual_geoms = tuple(
        geom
        for geom in spec.geoms
        if geom.parent.name != root_body
        and int(geom.group) == 2
        and int(geom.type) == int(mujoco.mjtGeom.mjGEOM_MESH)
        and geom.meshname
    )
    if not visual_geoms:
        raise ValueError("Shadow model exposes no articulated visual mesh geoms")

    for geom in spec.geoms:
        if int(geom.contype) != 0 or int(geom.conaffinity) != 0:
            geom.contype = 0
            geom.conaffinity = 0

    parts_by_asset: dict[tuple[str, tuple[float, ...]], tuple[str, ...]] = {}
    mesh_root = (source_dir / spec.meshdir).resolve()
    # A body may carry several visual meshes (XHand: hand_link + ee/back covers);
    # the first keeps the historical name so Shadow scenes are unchanged.
    visuals_seen_per_body: dict[str, int] = {}
    for visual in visual_geoms:
        source_asset = mesh_by_name.get(visual.meshname)
        if source_asset is None:
            raise ValueError(
                f"Shadow visual geom references unknown mesh {visual.meshname!r}"
            )
        scale = tuple(float(value) for value in source_asset.scale)
        source_path = Path(source_asset.file)
        if not source_path.is_absolute():
            source_path = mesh_root / source_path
        key = (str(source_path.resolve()), scale)
        part_names = parts_by_asset.get(key)
        if part_names is None:
            loaded = trimesh.load_mesh(source_path, process=True)
            mesh = (
                trimesh.util.concatenate(tuple(loaded.geometry.values()))
                if isinstance(loaded, trimesh.Scene)
                else loaded
            )
            if not isinstance(mesh, trimesh.Trimesh):
                raise TypeError(f"unsupported Shadow visual mesh {source_path}")
            vertices = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(scale)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            if np.prod(scale) < 0.0:
                faces = faces[:, ::-1]
            metric_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                process=True,
            )
            parts = _coacd_parts(
                metric_mesh,
                threshold_m=threshold_m,
                max_hulls=_hand_collision_hull_budget(metric_mesh, max_hulls),
                cache_dir=cache_dir,
            )
            name_digest = hashlib.sha256(
                repr(key).encode()
            ).hexdigest()[:12]
            names = []
            for part_index, part in enumerate(parts):
                part_mesh = spec.add_mesh(
                    name=f"gal_hand_collision_{name_digest}_{part_index}",
                    uservert=np.asarray(part.vertices, dtype=np.float64)
                    .reshape(-1)
                    .tolist(),
                    userface=np.asarray(part.faces, dtype=np.int32)
                    .reshape(-1)
                    .tolist(),
                )
                names.append(part_mesh.name)
            part_names = tuple(names)
            parts_by_asset[key] = part_names

        body_name = visual.parent.name
        visual_ordinal = visuals_seen_per_body.get(body_name, 0)
        visuals_seen_per_body[body_name] = visual_ordinal + 1
        name_stem = (
            f"gal_visual_collision_{body_name}"
            if visual_ordinal == 0
            else f"gal_visual_collision_{body_name}_v{visual_ordinal}"
        )
        for part_index, part_name in enumerate(part_names):
            visual.parent.add_geom(
                name=f"{name_stem}_{part_index}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=part_name,
                pos=np.asarray(visual.pos, dtype=np.float64).tolist(),
                quat=np.asarray(visual.quat, dtype=np.float64).tolist(),
                group=3,
                contype=1,
                conaffinity=1,
                rgba=[0.95, 0.25, 0.1, 0.0],
            )


def _add_self_collision_envelopes(
    spec: mujoco.MjSpec,
    source_dir: Path,
    bodies: tuple[str, ...],
) -> None:
    """One inert convex-hull geom per listed body, hull of its visual meshes."""
    mesh_by_name = {Path(mesh.file).stem: mesh for mesh in spec.meshes if mesh.file}
    mesh_root = (source_dir / spec.meshdir).resolve()
    for body_name in bodies:
        body = spec.body(body_name)
        if body is None:
            raise ValueError(f"self-collision envelope: hand model has no body {body_name!r}")
        points = []
        for geom in body.geoms:
            if (
                int(geom.type) != int(mujoco.mjtGeom.mjGEOM_MESH)
                or int(geom.group) != 2
                or not geom.meshname
            ):
                continue
            asset = mesh_by_name.get(geom.meshname)
            if asset is None:
                raise ValueError(f"envelope: unknown mesh {geom.meshname!r} on {body_name}")
            source_path = Path(asset.file)
            if not source_path.is_absolute():
                source_path = mesh_root / source_path
            loaded = trimesh.load_mesh(source_path, process=True)
            mesh = (
                trimesh.util.concatenate(tuple(loaded.geometry.values()))
                if isinstance(loaded, trimesh.Scene)
                else loaded
            )
            vertices = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(
                [float(v) for v in asset.scale], dtype=np.float64
            )
            rotation = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rotation, np.asarray(geom.quat, dtype=np.float64))
            points.append(vertices @ rotation.reshape(3, 3).T + np.asarray(geom.pos, dtype=np.float64))
        if not points:
            raise ValueError(f"self-collision envelope: body {body_name!r} has no visual mesh")
        hull = trimesh.PointCloud(np.concatenate(points, axis=0)).convex_hull
        name = f"gal_self_envelope_{body_name}"
        asset = spec.add_mesh(
            name=name,
            uservert=np.asarray(hull.vertices, dtype=np.float64).reshape(-1).tolist(),
            userface=np.asarray(hull.faces, dtype=np.int32).reshape(-1).tolist(),
        )
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=asset.name,
            group=3,
            contype=0,
            conaffinity=0,
            density=0.0,
            rgba=[0.1, 0.4, 1.0, 0.0],
        )


def _configure_contact_geom(
    geom,
    simulation: SimulationConfig,
    *,
    contype: int,
    conaffinity: int,
    margin: float | None = None,
) -> None:
    geom.contype = int(contype)
    geom.conaffinity = int(conaffinity)
    geom.condim = 6
    geom.friction = list(simulation.friction)
    geom.solimp = _full_solimp(simulation.contact_solimp)
    geom.solref = list(simulation.contact_solref)
    geom.margin = simulation.contact_margin if margin is None else float(margin)


def _full_solimp(values: tuple[float, float, float]) -> list[float]:
    return [float(values[0]), float(values[1]), float(values[2]), 0.5, 2.0]


def _principal_axis_parts(
    mesh: trimesh.Trimesh,
    part_count: int,
) -> list[trimesh.Trimesh]:
    if part_count == 1 or mesh.is_convex:
        return [mesh.convex_hull]
    centered = np.asarray(mesh.vertices) - np.asarray(mesh.vertices).mean(axis=0)
    _, _, right = np.linalg.svd(centered, full_matrices=False)
    projection = np.asarray(mesh.triangles_center) @ right[0]
    boundaries = np.linspace(projection.min(), projection.max(), part_count + 1)
    parts = []
    for index in range(part_count):
        selected = (projection >= boundaries[index]) & (
            projection <= boundaries[index + 1]
            if index == part_count - 1
            else projection < boundaries[index + 1]
        )
        if not np.any(selected):
            continue
        part = mesh.submesh([np.flatnonzero(selected)], append=True, repair=False)
        if isinstance(part, trimesh.Trimesh) and len(part.faces):
            parts.append(part.convex_hull)
    if not parts:
        raise RuntimeError("principal-axis decomposition returned no components")
    return parts


def _coacd_parts(
    mesh: trimesh.Trimesh,
    *,
    threshold_m: float,
    max_hulls: int,
    cache_dir: Path,
) -> list[trimesh.Trimesh]:
    if mesh.is_convex:
        return [mesh.convex_hull]
    vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(vertices.tobytes())
    digest.update(faces.tobytes())
    digest.update(f"threshold={threshold_m:.12g};max_hulls={max_hulls};schema=2".encode())
    cache_path = cache_dir / f"{digest.hexdigest()}.npz"
    if cache_path.is_file():
        return _drop_degenerate_hulls(_load_cached_parts(cache_path))

    source = coacd.Mesh(
        vertices,
        np.asarray(faces, dtype=np.int32),
    )
    raw_parts = coacd.run_coacd(
        source,
        threshold=threshold_m,
        max_convex_hull=max_hulls,
        preprocess_mode="auto",
        max_ch_vertex=128,
        seed=0,
        real_metric=True,
    )
    parts = []
    for part_vertices, part_faces in raw_parts:
        candidate = trimesh.Trimesh(
            vertices=part_vertices,
            faces=part_faces,
            process=True,
        )
        vertices = np.asarray(candidate.vertices, dtype=np.float64)
        if len(vertices) < 4 or np.linalg.matrix_rank(vertices - vertices.mean(axis=0)) < 3:
            continue
        try:
            hull = candidate.convex_hull
        except QhullError:
            continue
        if len(hull.vertices) >= 4 and len(hull.faces) >= 4:
            parts.append(hull)
    if not parts:
        raise RuntimeError("CoACD returned no non-degenerate collision components")
    _save_cached_parts(cache_path, parts)
    return _drop_degenerate_hulls(parts)


# MuJoCo refuses a mesh whose volume is below mjMINVAL (1e-15 m^3) when it derives
# inertia from it.  CoACD occasionally emits such a sliver as one of many hulls on a
# thin shell (XHand finger-back covers); it carries no contact area worth keeping.
_MIN_HULL_VOLUME_M3 = 1.0e-15


def _drop_degenerate_hulls(parts: list[trimesh.Trimesh]) -> list[trimesh.Trimesh]:
    kept = [part for part in parts if abs(float(part.volume)) >= _MIN_HULL_VOLUME_M3]
    if not kept:
        raise RuntimeError("every collision hull is below the MuJoCo volume floor")
    return kept


def _save_cached_parts(path: Path, parts: list[trimesh.Trimesh]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex_offsets = np.concatenate(
        [np.asarray([0], dtype=np.int64), np.cumsum([len(part.vertices) for part in parts])]
    )
    face_offsets = np.concatenate(
        [np.asarray([0], dtype=np.int64), np.cumsum([len(part.faces) for part in parts])]
    )
    vertices = np.concatenate(
        [np.asarray(part.vertices, dtype=np.float64) for part in parts], axis=0
    )
    faces = np.concatenate(
        [np.asarray(part.faces, dtype=np.int64) for part in parts], axis=0
    )
    # per-process temp name: two workers decomposing identical meshes (XHand left/right
    # covers share geometry) otherwise race on the same temp file and one os.replace fails
    temporary = path.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez_compressed(
        temporary,
        schema_version=np.int32(1),
        vertices=vertices,
        faces=faces,
        vertex_offsets=vertex_offsets,
        face_offsets=face_offsets,
    )
    os.replace(temporary, path)


def _load_cached_parts(path: Path) -> list[trimesh.Trimesh]:
    with np.load(path, allow_pickle=False) as data:
        if int(np.asarray(data["schema_version"]).item()) != 1:
            raise ValueError(f"unsupported CoACD cache schema in {path}")
        vertices = np.asarray(data["vertices"], dtype=np.float64)
        faces = np.asarray(data["faces"], dtype=np.int64)
        vertex_offsets = np.asarray(data["vertex_offsets"], dtype=np.int64)
        face_offsets = np.asarray(data["face_offsets"], dtype=np.int64)
    if len(vertex_offsets) != len(face_offsets) or len(vertex_offsets) < 2:
        raise ValueError(f"invalid CoACD cache offsets in {path}")
    return [
        trimesh.Trimesh(
            vertices=vertices[vertex_offsets[index] : vertex_offsets[index + 1]],
            faces=faces[face_offsets[index] : face_offsets[index + 1]],
            process=False,
        )
        for index in range(len(vertex_offsets) - 1)
    ]


def _make_mesh_paths_absolute(spec: mujoco.MjSpec, source_dir: Path) -> None:
    mesh_root = (source_dir / spec.meshdir).resolve()
    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = str((mesh_root / mesh.file).resolve())
    spec.meshdir = ""


def _scale_model_spec(spec: mujoco.MjSpec, scale: float) -> None:
    factor = float(scale)
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"model scale must be positive and finite, got {factor}")
    if np.isclose(factor, 1.0):
        return
    for mesh in spec.meshes:
        mesh.scale[:] = np.asarray(mesh.scale, dtype=np.float64) * factor
        mesh.refpos[:] = np.asarray(mesh.refpos, dtype=np.float64) * factor
    for body in spec.bodies:
        body.pos[:] = np.asarray(body.pos, dtype=np.float64) * factor
        body.ipos[:] = np.asarray(body.ipos, dtype=np.float64) * factor
        if body.explicitinertial:
            body.mass = float(body.mass) * factor**3
            body.inertia[:] = np.asarray(body.inertia, dtype=np.float64) * factor**5
            full = np.asarray(body.fullinertia, dtype=np.float64)
            if np.isfinite(full).all():
                body.fullinertia[:] = full * factor**5
    for joint in spec.joints:
        joint.pos[:] = np.asarray(joint.pos, dtype=np.float64) * factor
    for geom in spec.geoms:
        geom.pos[:] = np.asarray(geom.pos, dtype=np.float64) * factor
        geom.size[:] = np.asarray(geom.size, dtype=np.float64) * factor
        fromto = np.asarray(geom.fromto, dtype=np.float64)
        if np.isfinite(fromto[0]):
            geom.fromto[:] = fromto * factor
        if np.isfinite(float(geom.mass)):
            geom.mass = float(geom.mass) * factor**3
        geom.margin = float(geom.margin) * factor
        geom.gap = float(geom.gap) * factor
    for site in spec.sites:
        site.pos[:] = np.asarray(site.pos, dtype=np.float64) * factor
        site.size[:] = np.asarray(site.size, dtype=np.float64) * factor
        fromto = np.asarray(site.fromto, dtype=np.float64)
        if np.isfinite(fromto[0]):
            site.fromto[:] = fromto * factor
    for tendon in spec.tendons:
        tendon.width = float(tendon.width) * factor
        tendon.margin = float(tendon.margin) * factor
        tendon_range = np.asarray(tendon.range, dtype=np.float64)
        if np.any(tendon_range):
            tendon.range[:] = tendon_range * factor
        springlength = np.asarray(tendon.springlength, dtype=np.float64)
        active = springlength >= 0.0
        springlength[active] *= factor
        tendon.springlength[:] = springlength
    for actuator in spec.actuators:
        lengthrange = np.asarray(actuator.lengthrange, dtype=np.float64)
        if np.any(lengthrange):
            actuator.lengthrange[:] = lengthrange * factor
        if float(actuator.cranklength) != 0.0:
            actuator.cranklength = float(actuator.cranklength) * factor
