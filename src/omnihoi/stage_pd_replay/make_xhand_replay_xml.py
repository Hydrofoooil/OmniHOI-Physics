"""Derive the XHand replay MJCFs from the vendor models extracted by Stage 7.

The replay scene builder (``build_shadow_scene``) rewrites every
actuator gain and joint armature from its config and re-derives contact hulls
from the visual meshes, so the vendor file needs only three changes to serve
as the replay model.  CAUTION (2026-09-09): that armature rewrite is a bug for
XHand -- ``shadow.toml``'s ``joint_armature = 0.001`` (tuned for Shadow, whose
own MJCF carries 0.0002) overwrites the vendor's ``armature="1.0"`` on every
XHand joint, a 1000x reduction that lets contact forces push joints past their
limits (up to 76.5 deg measured on real-task takes).  Every XHand replay before
the fix ran with 0.001; the per-hand value belongs in the hand profile.

* ``meshdir`` made absolute, so the file can live outside the asset root;
* the vendor collision geoms (group 3) dropped and replaced by SPIDER's
  hand-authored XHand collision primitives from
  SPIDER ( ``data/spider/spider/assets/robots/xhand/{right,left}.xml``):
  one palm box on ``hand_link``, three capsules on the thumb and two per other
  finger (12 per hand), copied verbatim -- the body frames of the vendor model
  and SPIDER's are identical, checked on both sides.  NOTE (2026-09-09): these
  primitives are NOT what the replay uses by default any more.  The XHand
  profile in ``omnihoi.robot_hand`` leaves ``hand_collision_geometry`` unset,
  which resolves to ``visual_mesh_coacd`` at the profile's 2 mm threshold with
  one convex fingertip envelope per link for self-collision
  (``self_collision_scheme=envelope_tips_palm``); validation 043 measured the
  SPIDER primitives protruding >2 mm beyond the real hand on 17% of the surface
  (Shadow/menagerie: 2%), so ``menagerie_proxy`` is kept only as an opt-in
  comparison scheme.  The 65-hulls-per-distal-link problem was the 0.5 mm
  threshold, fixed by the 2 mm profile value plus the envelopes, not by these
  primitives;
* a torque limit on every actuator.  The vendor MJCF has none (unbounded PD
  torque); the Shadow replay model carries menagerie's +-1 N m.  Robotera's
  XHand1 datasheet gives 15 N fingertip force; the first version applied the
  MCP lever (82.9 mm -> 1.25 N m) uniformly.  Since 2026-09-09 the default is
  the per-joint effort table of the bimanual UR5e+XHand URDFs (proximal 1.1,
  distal/abduction 0.4 N m, see ``URDF_JOINT_TORQUE_NM``); ``--torque-mode
  uniform`` regenerates the old XML (kept as ``xhand_{side}_replay_uniform125.xml``).

Usage::

    python -m omnihoi.stage_pd_replay.make_xhand_replay_xml \
        [--asset-root data/OmniHOI_assets/xhand] \
        [--out data/replay_assets]
"""

from __future__ import annotations

from omnihoi.resources import DATA_ROOT as _DATA_ROOT


import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

# SPIDER's XHand collision primitives (spider/assets/robots/xhand/{right,left}.xml,
# identical on both sides), keyed by the vendor body they sit on.  Names follow
# SPIDER: ``<finger>_0`` is the fingertip capsule, ``_1`` the proximal one.
SPIDER_XHAND_PRIMITIVES = (
    ("hand_link", "palm_0", {"type": "box", "size": "0.04 0.024 0.04", "pos": "0 0 -0.06"}),
    ("hand_thumb_bend_link", "thumb_2", {"type": "capsule", "size": "0.015", "fromto": "0 0 0 0.02 0 0"}),
    ("hand_thumb_rota_link1", "thumb_1", {"type": "capsule", "size": "0.02", "fromto": "0 0 0 0.055 0 0"}),
    ("hand_thumb_rota_link2", "thumb_0", {"type": "capsule", "size": "0.015", "fromto": "0 0 0 0.04 0 0"}),
    (
        "hand_index_rota_link1",
        "index_1",
        {"type": "capsule", "size": "0.012", "fromto": "0 0 0 0 0 -0.055"},
    ),
    ("hand_index_rota_link2", "index_0", {"type": "capsule", "size": "0.01", "fromto": "0 0 0 0 0 -0.03"}),
    ("hand_mid_link1", "middle_1", {"type": "capsule", "size": "0.012", "fromto": "0 0 0 0 0 -0.055"}),
    ("hand_mid_link2", "middle_0", {"type": "capsule", "size": "0.01", "fromto": "0 0 0 0 0 -0.03"}),
    ("hand_ring_link1", "ring_1", {"type": "capsule", "size": "0.012", "fromto": "0 0 0 0 0 -0.055"}),
    ("hand_ring_link2", "ring_0", {"type": "capsule", "size": "0.01", "fromto": "0 0 0 0 0 -0.03"}),
    ("hand_pinky_link1", "pinky_1", {"type": "capsule", "size": "0.012", "fromto": "0 0 0 0 0 -0.055"}),
    ("hand_pinky_link2", "pinky_0", {"type": "capsule", "size": "0.01", "fromto": "0 0 0 0 0 -0.03"}),
)

FINGERTIP_FORCE_N = 15.0
MCP_TO_TIP_M = 0.0829
JOINT_TORQUE_NM = round(FINGERTIP_FORCE_N * MCP_TO_TIP_M, 2)  # 1.24 -> written as 1.25

# Per-joint effort limits from the bimanual UR5e+XHand URDFs
# Effort limits from the vendor URDF.
# (thumb bend, thumb rota1, the four finger joint1) carry 1.1 N m, the distal / abduction joints
# 0.4 N m -- consistent with the same 15 N fingertip force acting on each joint's own lever, so the
# uniform 1.25 N m over-credited the distal joints ~3x.  right_hand_pinky_joint2 is 1.4 in both
# right-hand URDFs while every other distal joint on both hands, including the left pinky_joint2,
# is 0.4; the two right files derive from one source so this cannot be separated from a copied
# error at file level, and neither asset tree ships the hardware manual.  0.4 is used on both sides
# as an INFERRED value (mirror hardware, all other distal joints 0.4) pending the manual.  The
# vendor xhand_right.urdf effort=10 / velocity=3.14 contradicts these and looks like a placeholder.
# URDF velocity limits (8.63 / 14.38 rad/s) are not applied: position actuators have no velocity
# bound in MuJoCo and no consumer enforces one yet.
URDF_JOINT_TORQUE_NM = {
    "hand_thumb_bend_joint": 1.1,
    "hand_thumb_rota_joint1": 1.1,
    "hand_thumb_rota_joint2": 0.4,
    "hand_index_bend_joint": 0.4,
    "hand_index_joint1": 1.1,
    "hand_index_joint2": 0.4,
    "hand_mid_joint1": 1.1,
    "hand_mid_joint2": 0.4,
    "hand_ring_joint1": 1.1,
    "hand_ring_joint2": 0.4,
    "hand_pinky_joint1": 1.1,
    "hand_pinky_joint2": 0.4,  # inferred, see above
}


def derive(source: Path, output: Path, torque_nm: float, torque_mode: str = "per_joint") -> dict:
    tree = ET.parse(source)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is None:
        raise ValueError(f"{source}: no <compiler>")
    meshdir = Path(compiler.get("meshdir", "."))
    if not meshdir.is_absolute():
        meshdir = (source.parent / meshdir).resolve()
    compiler.set("meshdir", str(meshdir))
    dropped = 0
    bodies = {}
    for body in root.iter("body"):
        bodies[body.get("name")] = body
        for geom in list(body.findall("geom")):
            if geom.get("class") == "xhand_collision":
                body.remove(geom)
                dropped += 1
    side = "right" if "right" in source.stem else "left"
    added = 0
    for body_name, geom_name, attrs in SPIDER_XHAND_PRIMITIVES:
        body = bodies.get(body_name)
        if body is None:
            raise ValueError(f"{source}: no body {body_name!r} for SPIDER primitive {geom_name}")
        geom = ET.SubElement(body, "geom")
        geom.set("name", f"collision_hand_{side}_{geom_name}")
        for key, value in attrs.items():
            geom.set(key, value)
        # contype/conaffinity != 0 marks it as a contact geom for the replay builder's
        # proxy path, which rewrites the masks, condim, friction and solref itself.
        geom.set("contype", "1")
        geom.set("conaffinity", "1")
        geom.set("group", "3")
        geom.set("density", "0")
        geom.set("rgba", "0 1 0 0.3")
        added += 1
    actuators = root.find("actuator")
    if actuators is None:
        raise ValueError(f"{source}: no <actuator>")
    count = 0
    applied = {}
    for position in actuators.findall("position"):
        name = position.get("name")
        if torque_mode == "per_joint":
            if name not in URDF_JOINT_TORQUE_NM:
                raise ValueError(f"{source}: actuator {name!r} has no URDF effort entry")
            t = URDF_JOINT_TORQUE_NM[name]
        else:
            t = torque_nm
        position.set("forcerange", f"-{t:g} {t:g}")
        applied[name] = t
        count += 1
    if count != 12 or (torque_mode == "per_joint" and set(applied) != set(URDF_JOINT_TORQUE_NM)):
        raise ValueError(f"{source}: expected the 12 XHand position actuators, found {sorted(applied)}")
    torque_note = (
        "per-joint forcerange from the bimanual UR5e+XHand URDF effort limits "
        "(proximal 1.1 / distal+abduction 0.4 N m; pinky_joint2 0.4 inferred on both sides)"
        if torque_mode == "per_joint"
        else f"forcerange +-{torque_nm:g} N m on all 12 actuators "
        f"({FINGERTIP_FORCE_N:g} N fingertip force x {MCP_TO_TIP_M * 1000:.1f} mm MCP-to-tip lever)"
    )
    root.insert(
        0,
        ET.Comment(
            f" derived from {source} by omnihoi.stage_pd_replay.make_xhand_replay_xml: "
            f"absolute meshdir, vendor collision geoms dropped ({dropped}) and replaced by "
            f"SPIDER's {added} XHand collision primitives (palm box + finger capsules), "
            f"{torque_note} "
        ),
    )
    ET.indent(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output, encoding="unicode")
    return {
        "source": str(source),
        "output": str(output),
        "dropped_collision_geoms": dropped,
        "spider_primitives": added,
        "actuators": count,
        "torque_mode": torque_mode,
        "forcerange_nm": applied,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", default=f"{_DATA_ROOT}/OmniHOI_assets/xhand")
    parser.add_argument("--out", default=f"{_DATA_ROOT}/replay_assets")
    parser.add_argument(
        "--torque-mode",
        choices=("per_joint", "uniform"),
        default="per_joint",
        help="per_joint (default since 2026-09-09): URDF effort limits per actuator; "
        "uniform: --torque-nm on all 12 (the pre-2026-09-09 XML)",
    )
    parser.add_argument("--torque-nm", type=float, default=1.25, help="uniform mode only")
    parser.add_argument(
        "--suffix",
        default="",
        help="output name suffix, e.g. _uniform125 to keep the old XML beside the new one",
    )
    args = parser.parse_args()
    for side in ("right", "left"):
        info = derive(
            Path(args.asset_root) / f"xhand_{side}.xml",
            Path(args.out) / f"xhand_{side}_replay{args.suffix}.xml",
            args.torque_nm,
            args.torque_mode,
        )
        print(info)


if __name__ == "__main__":
    main()
