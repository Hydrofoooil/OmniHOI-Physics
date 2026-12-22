import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from omnihoi_physics.shadow_data import ShadowTrajectory
from scipy.spatial.transform import Rotation

from omnihoi.real_video.physics import optimizer_args
from omnihoi.resources import DATA_ROOT, PHYSICS_ROOT
from omnihoi.stage_pd_replay import optimize_keyframes

from . import initialize


def register(source, folder, primary):
    tr = ShadowTrajectory.from_npz(source)
    names = list(tr.object_names)
    tool = names.index(primary if primary in names else f"object_{primary}")
    p = tr.object_position.copy()
    q = tr.object_quaternion.copy()
    n = tr.support_plane_normal
    moving = tr.object_dynamic.copy()
    travel = np.linalg.norm(np.ptp(p, axis=0), axis=1)
    noisy = [i for i in range(len(names)) if i != tool and travel[i] > 0.85 and np.ptp(p[:, i] @ n) < 0.07]
    if not noisy:
        return source

    def vertices(i):
        mesh = trimesh.load(tr.object_mesh_paths[i], process=False, force="mesh")
        return np.asarray(mesh.vertices) * tr.object_mesh_scale[i]

    for i in noisy:
        rot = Rotation.from_quat(q[:, i], scalar_first=True)
        v = vertices(i)
        sample = v[:: max(1, len(v) // 1500)]
        thickness = np.ptp(rot.inv().apply(n) @ sample.T, axis=1)
        j = int(thickness.argmin())
        cloud = rot[j].apply(v)
        side = np.linalg.norm(np.ptp(cloud, axis=0))
        if thickness[j] > 0.32 * side:
            continue
        choices = []
        for k in range(len(names)):
            if k == tool or k == i or moving[k]:
                continue
            base = Rotation.from_quat(q[0, k], scalar_first=True).apply(vertices(k)) + p[0, k]
            top = (base @ n).max()
            width = np.linalg.norm(np.ptp(base, axis=0))
            if width < 0.48 * side or width > 4.0 * side or top - tr.support_plane_offset < 0.025:
                continue
            center = 0.5 * (base.max(0) + base.min(0) - cloud.max(0) - cloud.min(0))
            center += n * (top - (cloud @ n).min() - center @ n)
            error = np.quantile(np.linalg.norm(p[:, i] - center, axis=1), 0.2)
            choices.append(
                (error + 0.06 * abs(width - side) + abs(np.median(p[:, i] @ n) - top), k, center)
            )
        if choices:
            cost, _, center = min(choices)
            if cost < max(0.15, side):
                p[:, i] = center
                q[:, i] = q[j, i].copy()
                moving[i] = False
    if np.array_equal(tr.object_dynamic, moving):
        return source
    with np.load(source) as data:
        obs = dict(data)
    obs.update(
        object_position=p,
        object_quaternion=q,
        object_dynamic=moving,
        object_mesh_paths=np.asarray(tr.object_mesh_paths),
    )
    registered = folder / "scene.npz"
    np.savez(registered, **obs)
    shutil.copyfile(source.with_suffix(".keyframes.npz"), registered.with_suffix(".keyframes.npz"))
    return registered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-object", required=True)
    args = parser.parse_args()
    spec = {"tool": args.primary_object}
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output path for initialized hand keyframes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        source = register(args.input, Path(tmp), args.primary_object)

        def prepare(ctx, options, report):
            initialize(ctx, source, args.output, args.primary_object)

        command = [
            "--input",
            source,
            "--out-dir",
            tmp,
            "--config",
            PHYSICS_ROOT / "configs/shadow.toml",
            "--collision-cache",
            DATA_ROOT / ".cache/physics/coacd",
            "--tag",
            "initialization",
            *optimizer_args(spec, "xhand", 1),
        ]
        optimize_keyframes.main(argv=list(map(str, command)), inspect_scene=prepare)


if __name__ == "__main__":
    main()
