"""Derive replay models from SharpaWave and Wuji hand assets.

Wrap each palm in a separate root, preserve its collision geometry, and transfer
joint torque limits to the corresponding actuators.
"""

from __future__ import annotations

from omnihoi.resources import DATA_ROOT as _DATA_ROOT


import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_DEFAULT = Path(f"{_DATA_ROOT}/replay_assets")
SOURCES = {
    "sharpa_wave": {
        "mjcf": Path(f"{_DATA_ROOT}/mujoco_menagerie/sharpa_wave/{{side}}_hand.xml"),
        "root_body": "{side}_hand_C_MC",
        "wrapper": "{side}_sharpa_wave_root",
    },
    "wuji": {
        "mjcf": Path(f"{_DATA_ROOT}/OmniHOI_assets/wuji_hand/wuji_hand_{{side}}.xml"),
        "root_body": "{side}_palm_link",
        "wrapper": "{side}_wuji_root",
        # The vendor marks visuals group 1 and colliders group 0; the replay's
        # collider builder finds the meshes to decompose by group 2 (visual) and
        # 3 (collision), which is what the Shadow, XHand and Sharpa models use.
        # Renumbering here puts this hand on the pipeline's convention instead of
        # loosening a check whose job is to avoid decomposing the wrong geometry.
        "group_remap": {1: 2, 0: 3},
    },
}


def strip_side_prefix(root, side: str) -> None:
    """Drop ``{side}_`` from every MODEL name in a parsed MJCF, in place.

    Mesh asset names keep theirs: they are file identifiers and the left and
    right meshes genuinely differ.  Everything else -- bodies, joints, sites,
    actuators, contact exclusions -- loses it, so that one hand speaks one
    naming convention across its URDF, its contact model and its replay model.
    The XHand is arranged this way already; the alternative (prefixes
    everywhere) would force the Stage 7 profile's ``palm_link`` and per-finger
    prefixes to become side-dependent, which the profile table has no room for.
    """
    for tag in ("body", "joint", "site", "general", "position", "motor"):
        for element in root.iter(tag):
            for attribute in ("name", "joint", "site", "body1", "body2"):
                value = element.get(attribute)
                if value and value.startswith(f"{side}_"):
                    element.set(attribute, value[len(side) + 1 :])
    for element in root.iter("exclude"):
        for attribute in ("body1", "body2"):
            value = element.get(attribute)
            if value and value.startswith(f"{side}_"):
                element.set(attribute, value[len(side) + 1 :])


def joint_force_limits(mjcf_path: Path) -> dict[str, float]:
    """Per-joint torque ceiling (N m) off the COMPILED model.

    Reading the compiled model rather than the XML is what makes class-inherited
    limits (the Sharpa states its ceilings on five joint classes, not on the
    joints) come out right without reimplementing MuJoCo's defaults resolution.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    out = {}
    for jid in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if name is None:
            continue
        limited = bool(model.jnt_actfrclimited[jid])
        hi = float(model.jnt_actfrcrange[jid][1])
        if limited and hi > 0:
            out[name] = hi
    return out


def derive(hand: str, side: str, out_dir: Path) -> dict:
    spec = SOURCES[hand]
    source = Path(str(spec["mjcf"]).format(side=side))
    if not source.is_file():
        raise FileNotFoundError(source)
    limits = joint_force_limits(source)

    tree = ET.parse(source)
    root = tree.getroot()
    root.set("model", f"{hand}_{side}_replay")

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    meshdir = Path(compiler.get("meshdir", "."))
    if not meshdir.is_absolute():
        meshdir = (source.parent / meshdir).resolve()
    compiler.set("meshdir", str(meshdir) + "/")

    world = root.find("worldbody")
    # The source may be the vendor file (side-prefixed) or this hand's asset
    # root copy (already stripped), so accept either spelling of the root body.
    candidates = [spec["root_body"].format(side=side), spec["root_body"].format(side=side)[len(side) + 1 :]]
    vendor_root = next((b for b in world.findall("body") if b.get("name") in candidates), None)
    if vendor_root is None:
        raise SystemExit(f"{side}: no body named any of {candidates} at the model root")
    wrapper_name = spec["wrapper"].format(side=side)
    if world.find(f"./body[@name='{wrapper_name}']") is None:
        wrapper = ET.Element("body", {"name": wrapper_name})
        # A body that carries the free joint but no geom needs its own inertia,
        # otherwise the model is singular; keep it negligible against the palm.
        ET.SubElement(
            wrapper, "inertial", {"pos": "0 0 0", "mass": "1e-4", "diaginertia": "1e-8 1e-8 1e-8"}
        )
        world.remove(vendor_root)
        wrapper.append(vendor_root)
        world.append(wrapper)

    applied = {}
    actuator = root.find("actuator")
    if actuator is None:
        raise SystemExit(f"{side}: vendor model has no actuators to limit")
    for element in list(actuator):
        joint = element.get("joint")
        if joint is None:
            continue
        ceiling = limits.get(joint)
        if ceiling is None:
            raise SystemExit(
                f"{side}: joint {joint} has no actuatorfrcrange; a position "
                "actuator without a torque ceiling has unbounded torque and "
                "must not be replayed"
            )
        element.set("forcerange", f"-{ceiling:g} {ceiling:g}")
        element.set("forcelimited", "true")
        applied[joint] = ceiling

    strip_side_prefix(root, side)

    remap = spec.get("group_remap")
    if remap:
        for geom in root.iter("geom"):
            # MuJoCo's default group is 0, and the vendor leaves it implicit on
            # exactly the geoms that are the colliders, so a missing attribute
            # has to be read as 0 rather than skipped.
            current = int(geom.get("group", 0))
            if current in remap:
                geom.set("group", str(remap[current]))

    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{hand}_{side}_replay.xml"
    ET.indent(tree, space="  ")
    tree.write(output, encoding="unicode")

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(output))
    stripped_root = wrapper_name[len(side) + 1 :] if wrapper_name.startswith(f"{side}_") else wrapper_name
    return {
        "file": str(output),
        "nq": int(model.nq),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "root_body": stripped_root,
        "forcerange_nm": {k: round(v, 4) for k, v in sorted(applied.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hand", choices=sorted(SOURCES), required=True)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    report = {side: derive(args.hand, side, args.out) for side in ("right", "left")}
    for side, info in report.items():
        ceilings = list(info["forcerange_nm"].values())
        print(f"[{args.hand}:{side}] {info['file']}")
        print(
            f"    nq={info['nq']} nu={info['nu']} bodies={info['nbody']} "
            f"root={info['root_body']} torque {min(ceilings):g}-{max(ceilings):g} N m"
        )
    (args.out / f"{args.hand}_replay_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
