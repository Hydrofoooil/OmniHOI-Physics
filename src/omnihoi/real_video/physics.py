"""Build a physical scene from video, refine hand keyframes and evaluate the replay."""

from __future__ import annotations

from omnihoi.resources import DATA_ROOT as _DATA_ROOT, PHYSICS_ROOT


import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from omnihoi.real_video.registration import registrations
from omnihoi.real_video.workspace import DEFAULT_CONFIG, PHYSICS_PYTHON, HANDS, REPO, Workspace

OPTIMIZER_ARGS = [
    "--self-collision",
    "1",
    "--per-hand-cma",
    "--per-hand-sweeps",
    "1",
    "--root-rot-bound-deg",
    "10",
    "--workers",
    "16",
    "--population",
    "16",
    "--w-pen",
    "5",
    "--rot-scale-deg",
    "7.5",
    "--pos-scale-cm",
    "2",
    "--seed",
    "0",
]
FAR = np.array([0.0, 0.0, 10.0])
THREADS_1 = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def grasp_command(python, source, output, primary):
    return [
        python,
        "-u",
        "-m",
        "omnihoi.stage_dex_retarget.grasp",
        "--input",
        source,
        "--output",
        output,
        "--primary-object",
        primary,
    ]


def optimizer_args(spec: dict, hand: str, workers: int | None = None) -> list[str]:
    if hand != "xhand":
        args = OPTIMIZER_ARGS.copy()
        if workers is not None:
            args[args.index("--workers") + 1] = str(workers)
        return args

    import yaml

    config = yaml.safe_load((REPO / "configs/refinement.yaml").read_text())
    options = {**config, "workers": workers or 8, "primary-object": spec["tool"]}
    args = []
    for key, value in options.items():
        args.append(f"--{key}")
        if value is not True:
            args.append(str(value))
    return args


def sim3_apply(s: dict, p: np.ndarray) -> np.ndarray:
    return float(s["scale"]) * (np.asarray(p, np.float64) @ np.asarray(s["R"], np.float64).T) + np.asarray(
        s["t"], np.float64
    )


def interp_track(index: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """values [K, ...] at sorted frame indices -> [n, ...], linear inside, held outside."""
    flat = values.reshape(len(index), -1)
    out = np.stack([np.interp(np.arange(n), index, flat[:, j]) for j in range(flat.shape[1])], 1)
    return out.reshape((n,) + values.shape[1:])


def interp_poses(index: np.ndarray, poses: np.ndarray, n: int) -> np.ndarray:
    out = np.tile(np.eye(4), (n, 1, 1))
    out[:, :3, 3] = interp_track(index, poses[:, :3, 3], n)
    if len(index) == 1:
        out[:, :3, :3] = poses[0, :3, :3]
        return out
    slerp = Slerp(index.astype(np.float64), Rotation.from_matrix(poses[:, :3, :3]))
    t = np.clip(np.arange(n, dtype=np.float64), index[0], index[-1])
    out[:, :3, :3] = slerp(t).as_matrix()
    return out


def angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0))))


def _fib_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - i / n
    r = np.sqrt(np.clip(1 - z * z, 0, None))
    t = np.pi * (1 + 5**0.5) * i
    return np.stack([r * np.cos(t), r * np.sin(t), z], 1)


def _sym(S: np.ndarray, c: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = S
    M[:3, 3] = c - S @ c
    return M


def mesh_symmetries(mesh: trimesh.Trimesh, tol_frac: float) -> list[np.ndarray]:
    """Approximate self-symmetries of a mesh as 4x4 transforms in its own frame (rotations about axes
    through the surface centroid).  Axes are searched over the whole sphere (300 directions: a cup whose
    height equals its diameter has no meaningful principal axes); an axis whose 45/90/135/180 deg turns all
    keep the surface within tol_frac x (largest extent) (symmetric mean nearest-sample distance) is a
    ring axis (15 deg steps are added); otherwise its 90 or 180 deg turns are added when they pass."""
    pts = trimesh.sample.sample_surface(mesh, 2000, seed=0)[0]
    c = pts.mean(0)
    q = pts - c
    tree = cKDTree(q)
    tol = tol_frac * float(np.max(mesh.extents))

    def dev(S):
        qs = q @ S.T
        return 0.5 * (tree.query(qs)[0].mean() + cKDTree(qs).query(q)[0].mean())

    out = [np.eye(4)]
    for ax in _fib_sphere(300):
        d = {deg: dev(Rotation.from_rotvec(np.radians(deg) * ax).as_matrix()) for deg in (45, 90, 135, 180)}
        if max(d.values()) <= tol:
            degs = range(15, 360, 15)
        elif d[90] <= tol and d[180] <= tol:
            degs = (90, 180, 270)
        elif d[180] <= tol:
            degs = (180,)
        else:
            continue
        for deg in degs:
            S = Rotation.from_rotvec(np.radians(deg) * ax).as_matrix()
            if all(angle_deg(S, M[:3, :3]) > 5.0 for M in out):
                out.append(_sym(S, c))
    return out


def unwrap_symmetric(
    T: np.ndarray, k_i: np.ndarray, syms: list[np.ndarray], spike_deg: float, rest_cm: float
):
    """Rotation track of one moving object from independent per-frame registrations.
    1. equivalent poses: every frame may be replaced by T_k @ S for any self-symmetry S; the choice is the
       path of least total rotation over the whole sequence (Viterbi; frame 0 fixed), not a greedy nearest
       neighbour, which drifts to a symmetric twin (a box set down 180 deg turned);
    2. an object at rest does not turn: a frame less than rest_cm from the previous kept frame keeps the
       previous rotation (removes the spurious in-place turns of objects whose mesh symmetry SAM 3D blurred);
    3. rotation medoid over +-2 frames (a registration flipping between two modes keeps the majority);
    4. single-frame rotation spikes (> spike_deg from both neighbours) are dropped."""
    n, m = len(T), len(syms)
    cand = np.stack([[T[k] @ S for S in syms] for k in range(n)])  # [n, m, 4, 4]
    Rc = cand[:, :, :3, :3]
    cost = np.full((n, m), np.inf)
    back = np.zeros((n, m), int)
    cost[0, 0] = 0.0
    for k in range(1, n):
        # angle between every candidate pair of consecutive frames
        rel = np.einsum("aji,bjk->abik", Rc[k - 1], Rc[k])
        ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=2, axis2=3) - 1.0) / 2.0, -1.0, 1.0)))
        tot = cost[k - 1][:, None] + ang
        back[k] = np.argmin(tot, 0)
        cost[k] = tot[back[k], np.arange(m)]
    j = int(np.argmin(cost[-1]))
    pick = [j]
    for k in range(n - 1, 0, -1):
        j = int(back[k, j])
        pick.append(j)
    out = np.stack([cand[k, s] for k, s in enumerate(reversed(pick))])
    n_rest = 0
    for k in range(1, n):
        if np.linalg.norm(out[k, :3, 3] - out[k - 1, :3, 3]) * 100 < rest_cm:
            out[k, :3, :3] = out[k - 1, :3, :3]
            n_rest += 1
    R_in = out[:, :3, :3].copy()
    for k in range(n):
        win = list(range(max(0, k - 2), min(n, k + 3)))
        out[k, :3, :3] = R_in[min(win, key=lambda i: sum(angle_deg(R_in[i], R_in[j]) for j in win))]
    keep = np.ones(n, bool)
    for k in range(1, n - 1):
        if (
            angle_deg(out[k - 1][:3, :3], out[k][:3, :3]) > spike_deg
            and angle_deg(out[k + 1][:3, :3], out[k][:3, :3]) > spike_deg
        ):
            keep[k] = False
    if keep.sum() >= 2:
        return out[keep], k_i[keep], int((~keep).sum()), n_rest
    return out, k_i, 0, n_rest


def drop_isolated_spikes(frames: np.ndarray, positions: np.ndarray, max_jump_cm: float) -> list[bool]:
    """Keep-mask over per-frame object positions: an interior frame is a registration spike when it lies
    more than max_jump_cm off the time-linear interpolation of its two neighbours AND farther off than the
    neighbours are from each other (it leaves and comes back).  A fast monotonic motion is predicted by its
    neighbours and kept; so are both end frames.  (The rule before 2026-09-30, > max_jump_cm from the median
    of +-2 neighbours, dropped the real frames of fast lifts, above all the last ones, whose neighbours all
    lie behind them.)"""
    kk = np.asarray(frames, np.float64)
    keep = [True] * len(kk)
    for j in range(1, len(kk) - 1):
        w = (kk[j] - kk[j - 1]) / max(kk[j + 1] - kk[j - 1], 1e-9)
        dev = np.linalg.norm(positions[j] - ((1 - w) * positions[j - 1] + w * positions[j + 1])) * 100
        span = np.linalg.norm(positions[j + 1] - positions[j - 1]) * 100
        keep[j] = not (dev > max_jump_cm and dev > span)
    return keep


def build_inputs(ws: Workspace, task: str, root: Path, args) -> dict:
    spec = ws.spec(task)
    record = json.loads(ws.record(task).read_text())
    n = int(record["video"]["frame_count"])
    seq = json.loads((root / "_world" / "world_sequence.json").read_text())
    rows = sorted(seq["frames"], key=lambda r: int(r["frame_id"].split("_")[-1]))
    idx = np.array([int(r["frame_id"].split("_")[-1]) for r in rows])
    rep = root / "replay"
    (rep / "meshes").mkdir(parents=True, exist_ok=True)
    sam = json.loads((root / "_sam3d" / "objects.json").read_text())["objects"]

    objects, poses_all, placed, diag = [], [], [], {}
    for o in spec["objects"]:
        num = o["number"]
        have_all = [(k, r) for k, r in zip(idx, rows) if num in r["objects"]]
        if not have_all:
            raise SystemExit(f"{task}: object {num} has no world pose")
        mesh = trimesh.load(sam[num]["mesh_path"], force="mesh", process=False)
        have, stationary = registrations(root, num, have_all, mesh, args.min_iou, num == spec["tool"])
        keep = drop_isolated_spikes(
            np.array([k for k, _ in have]),
            np.stack([np.asarray(r["objects"][num]["pose_world"], np.float64)[:3, 3] for _, r in have]),
            args.max_jump_cm,
        )
        if sum(keep) >= 2:
            have = [h for h, ok in zip(have, keep) if ok]
        k_i = np.array([k for k, _ in have])
        T = np.stack([np.asarray(r["objects"][num]["pose_world"], np.float64) for _, r in have])
        ratio = float(np.median([r["objects"][num]["mesh_size_ratio"] for _, r in have]))
        mesh = trimesh.Trimesh(
            np.asarray(mesh.vertices, np.float64) * ratio, np.asarray(mesh.faces), process=False
        )
        mesh_path = rep / "meshes" / f"{num}.obj"
        mesh.export(mesh_path)
        p_med = np.median(T[:, :3, 3], 0)
        disp_cm = float(np.max(np.linalg.norm(T[:, :3, 3] - p_med, axis=1)) * 100)
        st_pose = (
            np.asarray(seq["static_objects_world"][num]["pose_world"], np.float64)
            if num in seq.get("static_objects_world", {})
            else None
        )
        R_ref = st_pose[:3, :3] if st_pose is not None else T[0, :3, :3]
        rot_raw_deg = float(max(angle_deg(R_ref, t[:3, :3]) for t in T))
        # moving or not is decided by translation only: independent per-frame registrations of a symmetric
        # object (cup, cylinder, block) jump by up to 180 deg about a symmetry axis while it stands still
        static = stationary or disp_cm < args.static_disp_cm
        syms = mesh_symmetries(mesh, args.sym_tol)
        if static:
            fixed = (
                st_pose
                if st_pose is not None
                else np.vstack([np.hstack([T[0, :3, :3], p_med[:, None]]), [0, 0, 0, 1]])
            )
            if stationary:
                fixed = T[int(np.argmin(np.linalg.norm(T[:, :3, 3] - p_med, axis=1)))].copy()
                fixed[:3, 3] = p_med
            poses = np.tile(fixed, (n, 1, 1))
            n_spikes = n_rest = 0
        else:
            T, k_i, n_spikes, n_rest = unwrap_symmetric(T, k_i, syms, args.spike_deg, args.rest_cm)
            poses = interp_poses(k_i, T, n)
        rot_deg = float(max(angle_deg(poses[0, :3, :3], p[:3, :3]) for p in poses))
        v0 = np.asarray(mesh.vertices) @ poses[0, :3, :3].T + poses[0, :3, 3]
        bottom0 = float(v0[:, 2].min())
        # the object starts resting on the table: a reconstruction a few mm into or above the plane would be
        # popped out of it or dropped onto it at t = 0, so the whole trajectory moves by one constant dz
        dz = -bottom0 if abs(bottom0) <= args.snap_table_mm / 1000.0 else 0.0
        poses[:, 2, 3] += dz
        diag[num] = {
            "frames_with_pose": int(len(have_all)),
            "frames_used": int(len(k_i)),
            "mesh_size_ratio_median": ratio,
            "extents_cm": np.round(np.sort(mesh.extents) * 100, 1).tolist(),
            "max_disp_from_median_cm": disp_cm,
            "max_rot_raw_deg": rot_raw_deg,
            "max_rot_after_unwrap_deg": rot_deg,
            "symmetry_rotations": len(syms),
            "rotation_spikes_dropped": int(n_spikes),
            "rest_frames_rotation_held": int(n_rest),
            "static": bool(static),
            "bottom_z_at_frame0_mm": bottom0 * 1000,
            "table_snap_dz_mm": dz * 1000,
            "centre_z_at_frame0_mm": float(poses[0, 2, 3] * 1000),
            "mass_kg": o["mass_kg"],
        }
        objects.append({"id": num, "mesh": str(mesh_path), "scale": 1.0, "mass_kg": o["mass_kg"]})
        poses_all.append(poses)
        placed.append(
            {
                "number": num,
                "name": o["name"],
                "role": o.get("role", "object"),
                "mesh": str(mesh_path),
                "static_in_sequence": bool(static),
            }
        )

    # hands: authoritative (Stage 6 near / Stage 4 far) hands of each sampled frame, into the world frame
    side_obs = {"right": {}, "left": {}}
    faces = None
    for k, r in zip(idx, rows):
        p = root / "4b_interaction_gate" / "real" / r["frame_id"] / "authoritative_hands.npz"
        if not p.is_file():
            continue
        d = np.load(p, allow_pickle=False)
        for h in range(len(d["hand_index"])):
            side = "right" if bool(d["is_right"][h]) else "left"
            side_obs[side][int(k)] = (
                sim3_apply(r["sim3_cam_to_world"], d["joints_cam"][h]),
                sim3_apply(r["sim3_cam_to_world"], d["verts_cam"][h]),
            )
            if faces is None or side == "right":
                faces = np.asarray(d["faces"][h], np.int64)
    hands = {}
    for side, obs in side_obs.items():
        if obs:
            ks = np.array(sorted(obs))
            hands[side] = (
                interp_track(ks, np.stack([obs[k][0] for k in ks]), n),
                interp_track(ks, np.stack([obs[k][1] for k in ks]), n),
            )
        diag[f"hand_{side}_frames"] = len(obs)
    for side, obs in side_obs.items():
        if not obs:
            # a side never seen (single-hand video): the other hand mirrored (x -> -x, a valid hand of this
            # side, so hand-frame construction downstream stays well posed) and moved 10 m away
            other = "left" if side == "right" else "right"
            mirror = np.array([-1.0, 1.0, 1.0])
            hands[side] = (hands[other][0] * mirror + FAR, hands[other][1] * mirror + FAR)

    # min hand-object distance per frame (object surface samples at the frame's pose)
    samples = [
        trimesh.sample.sample_surface(trimesh.load(ob["mesh"], force="mesh", process=False), 4000, seed=0)[
            0
        ]
        for ob in objects
    ]
    min_d = {}
    for side in ("right", "left"):
        dist = np.full(n, np.inf)
        for f in range(n):
            tree = cKDTree(hands[side][1][f])
            for s, poses in zip(samples, poses_all):
                w = s @ poses[f, :3, :3].T + poses[f, :3, 3]
                dist[f] = min(dist[f], float(tree.query(w)[0].min()))
        min_d[side] = (dist * 1000).astype(np.float32)
    K = np.asarray(record["fixed_camera"]["intrinsics_3x3"], np.float64)
    meta = {
        "dataset": "real_video",
        "sample_id": task,
        "sequence_id": task,
        "video": record["video"]["path"],
        "image_size": [record["fixed_camera"]["width"], record["fixed_camera"]["height"]],
        "objects": [{k: v for k, v in ob.items() if k != "mass_kg"} for ob in objects],
        "note": "Reconstruction bundle",
    }
    # the replay covers the keyframe span: the bundle starts at the first Stage 8 keyframe (the first hand
    # frame); build_input puts bundle rows on the Stage 8 clock from its first keyframe row (time contract)
    resolved = json.loads((root / "scene_input_resolved.json").read_text())
    s0 = min(int(f["frame_id"].split("_")[-1]) for f in resolved["frames"])
    diag["bundle_first_frame"] = s0
    np.savez_compressed(
        rep / "bundle_real.npz",
        frame_ids=np.arange(s0, n, dtype=np.int64),
        faces=faces,
        object_pose_ids=np.asarray([ob["id"] for ob in objects]),
        object_poses=np.stack(poses_all)[:, s0:],
        right_joints=hands["right"][0][s0:].astype(np.float32),
        right_verts=hands["right"][1][s0:].astype(np.float32),
        left_joints=hands["left"][0][s0:].astype(np.float32),
        left_verts=hands["left"][1][s0:].astype(np.float32),
        right_min_object_distance_mm=min_d["right"][s0:],
        left_min_object_distance_mm=min_d["left"][s0:],
        K=np.tile(K, (n - s0, 1, 1)),
        schema_version=np.int32(1),
        metadata_json=np.asarray(json.dumps(meta)),
    )

    # camera of the reference frame in the world frame: p_world = s R p_cam + t -> R_wc = R, centre = t
    ref = next((r for r in rows if r["frame_id"] == seq["reference_frame_id"]), rows[0])
    R_wc = np.asarray(ref["sim3_cam_to_world"]["R"], np.float64)
    q = Rotation.from_matrix(R_wc).as_quat()  # x y z w
    phys = {
        "schema_version": 2,
        "record_kind": "real_video_physics_record",
        "note": "Reconstructed world coordinates",
        "fixed_camera": {
            **record["fixed_camera"],
            "quat_wxyz_ros": [float(q[3]), float(q[0]), float(q[1]), float(q[2])],
            "position": np.asarray(ref["sim3_cam_to_world"]["t"], np.float64).tolist(),
            "frame": f"camera of {ref['frame_id']} in the world frame of _world/world_sequence.json",
        },
        "video": record["video"],
        "placed_objects": placed,
        "tool": spec["tool"],
        "scene_background": {
            "support_plane": {
                "normal_world": [0.0, 0.0, 1.0],
                "centre_world_m": [0.0, 0.0, 0.0],
                "height_world_m": 0.0,
                "source": "reconstructed_table_plane",
            }
        },
        "environment_glb": None,
        "articulations": [],
    }
    (rep / "physics_record.json").write_text(json.dumps(phys, indent=1))
    (rep / "masses.json").write_text(json.dumps({ob["id"]: ob["mass_kg"] for ob in objects}, indent=1))
    (rep / "bundle_real_diagnostics.json").write_text(json.dumps(diag, indent=1))
    for k, v in diag.items():
        print(f"[physics] {task} {k}: {v}", flush=True)
    return diag


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--hand", default="shadow", choices=HANDS)
    ap.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="machine .env (conda paths / env names), relative to the repo",
    )
    ap.add_argument("--tag", default="refined")
    ap.add_argument("--static-disp-cm", type=float, default=2.0)
    ap.add_argument(
        "--sym-tol",
        type=float,
        default=0.04,
        help="mesh self-symmetry tolerance (fraction of the largest extent)",
    )
    ap.add_argument(
        "--spike-deg", type=float, default=60.0, help="single-frame rotation spikes beyond this are dropped"
    )
    ap.add_argument(
        "--rest-cm",
        type=float,
        default=0.5,
        help="consecutive kept frames closer than this keep the rotation",
    )
    ap.add_argument(
        "--snap-table-mm",
        type=float,
        default=30.0,
        help="objects starting within this of the table are set on it",
    )
    ap.add_argument(
        "--min-iou",
        type=float,
        default=0.5,
        help="object poses with a lower visible silhouette IoU are dropped",
    )
    ap.add_argument(
        "--max-jump-cm", type=float, default=5.0, help="isolated position spikes beyond this are dropped"
    )
    ap.add_argument("--only-inputs", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="rebuild bundle/record/input even when present")
    return ap


def run(ws: Workspace, args) -> None:
    from omnihoi.config import load_config
    from omnihoi.utils.runner import run_in_conda

    task = args.task
    root = ws.root(task, args.hand)
    tool = ws.spec(task)["tool"]
    rep = root / "replay"
    inp = rep / "input_kf_world.npz"
    inputs = (inp, inp.with_suffix(".keyframes.npz"))
    t0 = time.time()
    print(f"=== [{task}/{args.hand}] physics {time.strftime('%F %T')} root {root}", flush=True)
    step = "setup"

    def run_physics(cmd: list) -> None:
        env = {
            **os.environ,
            **THREADS_1,
            "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(PHYSICS_ROOT / "src")]),
        }
        print("$ " + " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
        rc = subprocess.run([str(c) for c in cmd], cwd=REPO, env=env).returncode
        if rc != 0:
            raise RuntimeError(f"rc={rc}")

    try:
        if args.rebuild or not all(p.is_file() and p.stat().st_size for p in inputs):
            step = "bundle"
            build_inputs(ws, task, root, args)
            step = "build_input"
            config = args.config if os.path.isabs(args.config) else str(REPO / args.config)
            cfg = load_config(config)
            cmd = " ".join(
                shlex.quote(str(c))
                for c in [
                    "python",
                    "-m",
                    "omnihoi.stage_pd_replay.build_input",
                    "--root",
                    root,
                    "--bundle",
                    rep / "bundle_real.npz",
                    "--output",
                    inp,
                    "--task-record",
                    rep / "physics_record.json",
                    "--align-object",
                    tool,
                    "--masses",
                    rep / "masses.json",
                    "--park-missing-side",
                    "--share-objects",
                ]
            )
            print(f"$ [{cfg.wuji_retarget_env}] {cmd}", flush=True)
            run_in_conda(
                cfg.conda_sh,
                cfg.wuji_retarget_env,
                cmd,
                cwd=str(REPO),
                extra_env={
                    **THREADS_1,
                    "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(PHYSICS_ROOT / "src")]),
                },
            )
        if args.only_inputs:
            return
        kf = rep / f"kf_{args.tag}"
        kf.mkdir(parents=True, exist_ok=True)
        spec = ws.spec(task)
        if args.hand == "xhand":
            step = "initialize_grasp"
            prepared = kf / "initialization/input_kf.npz"
            run_physics(grasp_command(PHYSICS_PYTHON, inp, prepared, tool))
            inp = prepared
        solver_args = optimizer_args(spec, args.hand)
        (kf / "args.txt").write_text(" ".join(solver_args) + "\n")
        step = "optimize_keyframes"
        run_physics(
            [
                PHYSICS_PYTHON,
                "-m",
                "omnihoi.stage_pd_replay.optimize_keyframes",
                "--input",
                inp,
                "--out-dir",
                kf,
                "--config",
                PHYSICS_ROOT / "configs" / "shadow.toml",
                "--collision-cache",
                f"{_DATA_ROOT}/.cache/physics/coacd",
                "--tag",
                f"{task}/{args.hand}/kf_{args.tag}",
                *solver_args,
            ]
        )
        step = "score"
        from omnihoi.stage_pd_replay.replay_metrics import score_replay

        row = score_replay(root, kf, inp)
        (kf / "score.json").write_text(json.dumps(row, indent=1, default=str))
        print(
            f"[score] {task}/{args.hand}",
            {
                k: row.get(k)
                for k in (
                    "status",
                    "ate_success",
                    "ate_trans_rmse_cm",
                    "ate_rot_rmse_deg",
                    "moved_ratio",
                    "credibility_flags",
                    "credible_success",
                    "contact_recall",
                )
            },
            flush=True,
        )
    except (Exception, SystemExit) as error:  # noqa: BLE001 - every failure prints the marker the watchers grep for
        import traceback

        traceback.print_exc()
        raise SystemExit(
            f"PHYSICS FAILED at {step} ({type(error).__name__}: {error}) ({task}/{args.hand}) {time.strftime('%F %T')}"
        )
    print(
        f"=== [{task}/{args.hand}] PHYSICS DONE in {(time.time() - t0) / 60:.1f} min {time.strftime('%F %T')}",
        flush=True,
    )


def main() -> None:
    args = parser().parse_args()
    run(Workspace(args.workspace), args)


if __name__ == "__main__":
    main()
