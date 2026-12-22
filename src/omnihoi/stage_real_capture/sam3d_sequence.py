"""SAM 3D Objects reconstruction of every object of a sequence on the sequence-unit map (v14 object mesh
step, foho env; the SAM 3D inference itself runs in the sam3d env as a subprocess).

Each object is reconstructed ONCE, from one well-visible frame, by SAM 3D Objects fed with that frame's
raw MoGe-3 map already expressed in the sequence unit (raw x g_sequence x frame alignment scale --
exactly the map ``pose_sim3_fp`` registers the objects and Stage 4 the hands on).  SAM 3D's mesh position
and scale are proportional to the pointmap it is given, so the mesh inherits the hand-defined unit
directly: no object size is estimated anywhere else, and no per-object scale exists.  The mesh stays in
SAM 3D's own local frame.

Frame choice per object: among the frames whose object mask is at most 5 % occluded (hand masks
dilated 20 px, other objects 5 px), the one with the largest visible mask; if every frame is
occluded, the least occluded one.  Outlier frames are excluded first: a mask area outside [0.5, 2] x
the sequence median or a mask depth (raw map in the sequence unit) more than 25 % off the sequence
median means a wrong mask or a degenerate map on that frame (a mask of 365k px at 2.8 m where the plate
sits at 1.6 m gave a 3x too large reconstruction).  ``--frame-override N=FRAME`` replaces the choice for
object N (an object hidden most of the sequence: the guard then rejects exactly the frames where it is
fully visible).

SAM 3D is not bit-reproducible: the same ``depth_in.npz`` on the same GPU gives meshes that differ in a
few vertices (064), and everything registered on them follows.  An existing reconstruction is therefore
reused (``--force`` redoes it).

Outputs: ``<frame>/sam3d_<n>/`` (SAM 3D raw outputs + ``depth_in.npz``), ``_sam3d/<n>/mesh_scaled.obj``
(metric, the mesh ``pose_sim3_fp`` registers), ``_sam3d/<n>/mesh.glb`` (viewer), ``_sam3d/objects.json``.

    PYTHONPATH=src python -m omnihoi.stage_real_capture.sam3d_sequence --config <env> [--hyper <yaml>]
        [--gpu 0] [--force] [--frame-override obj=frame_000013]
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time

import cv2
import numpy as np
import trimesh

from omnihoi import layout
from omnihoi.camera import backproject_depth
from omnihoi.config import default_hyper_path, load_config, load_hyper
from omnihoi.io import glb_view
from omnihoi.stage_real_capture.meshes import MAX_FACES, decimate
from omnihoi.stage_real_capture.pose_sim3_fp import dilate, file_stat, sequence_hand_units

METHOD = "sam3d_sequence_unit_v1"
SCHEMA_VERSION = 1
DEFAULTS = {
    "hand_dilate_px": 20,  # hand masks dilated this much count as occluding the object
    "other_dilate_px": 5,  # other objects' masks likewise
    "occlusion_max": 0.05,  # frames with at most this occluded fraction are "unoccluded" candidates
    "area_band": [0.5, 2.0],  # outlier guard: mask area relative to the sequence median
    "depth_band": 0.25,  # outlier guard: |mask median depth / sequence median - 1| above this excludes the frame
}


# ----------------------------------------------------------------------------- frame choice
def choose_frame(
    cfg, frames: list[str], number: str, others: list[str], hand_units: dict, ocfg: dict
) -> tuple[dict, list[dict]]:
    rows = []
    for fid in frames:
        if fid not in hand_units:
            continue
        fdir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid)
        m = cv2.imread(os.path.join(fdir, f"object_mask_{number}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        mask = m > 127
        area = int(mask.sum())
        if area == 0:
            continue
        hand = np.zeros(mask.shape, bool)
        for name in os.listdir(fdir):
            if name.startswith("hand_mask_") and name.endswith(".png"):
                h = cv2.imread(os.path.join(fdir, name), cv2.IMREAD_GRAYSCALE)
                if h is not None and h.shape == mask.shape:
                    hand |= h > 127
        other = np.zeros(mask.shape, bool)
        for o in others:
            om = cv2.imread(os.path.join(fdir, f"object_mask_{o}.png"), cv2.IMREAD_GRAYSCALE)
            if om is not None and om.shape == mask.shape:
                other |= om > 127
        visible = int(
            (
                mask
                & ~dilate(hand, int(ocfg["hand_dilate_px"]))
                & ~dilate(other, int(ocfg["other_dilate_px"]))
            ).sum()
        )
        with np.load(os.path.join(fdir, "moge3_raw.npz"), allow_pickle=False) as raw:
            z = np.asarray(raw["z"], np.float64)[mask]
        z = z[np.isfinite(z) & (z > 0)]
        depth = float(np.median(z) * hand_units[fid][0]) if len(z) else float("nan")
        rows.append(
            {
                "frame_id": fid,
                "mask_area_px": area,
                "visible_px": visible,
                "uncovered_px": int((mask & ~hand & ~other).sum()),
                "occluded_frac": 1.0 - visible / area,
                "mask_depth_m": depth,
                "touches_border": bool(
                    mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
                ),
            }
        )
    if not rows:
        raise RuntimeError(f"object {number}: no frame with a mask and a sequence unit")
    # outlier guard: a wrong mask or a degenerate map shows as an area / depth far from the sequence
    med_area = float(np.median([r["mask_area_px"] for r in rows]))
    depths = [r["mask_depth_m"] for r in rows if np.isfinite(r["mask_depth_m"])]
    med_depth = float(np.median(depths)) if depths else float("nan")
    lo, hi = [float(v) for v in ocfg["area_band"]]
    for r in rows:
        r["area_ratio"] = r["mask_area_px"] / med_area
        r["depth_ratio"] = (
            r["mask_depth_m"] / med_depth if depths and np.isfinite(r["mask_depth_m"]) else 1.0
        )
        r["outlier"] = not (lo <= r["area_ratio"] <= hi) or abs(r["depth_ratio"] - 1.0) > float(
            ocfg["depth_band"]
        )
    sane = [r for r in rows if not r["outlier"]] or rows
    threshold = float(ocfg["occlusion_max"])
    for visibility in ("visible_px", "uncovered_px"):
        for r in rows:
            r["visible_px"] = r[visibility]
            r["occluded_frac"] = 1.0 - r["visible_px"] / r["mask_area_px"]
        clear = [r for r in sane if r["occluded_frac"] <= threshold]
        if clear:
            break
    if not clear:
        clear = [r for r in rows if r["occluded_frac"] <= threshold]
    if clear:
        best = max(clear, key=lambda r: r["visible_px"])
        rule = "largest visible mask among unoccluded frames"
    else:
        best = min(sane, key=lambda r: (r["occluded_frac"], -r["visible_px"]))
        rule = "least occluded frame (all occluded)"
    best = dict(
        best,
        rule=rule,
        n_outlier_frames=int(sum(r["outlier"] for r in rows)),
        sequence_median_area_px=med_area,
        sequence_median_depth_m=med_depth,
    )
    return best, rows


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--hyper", default=default_hyper_path())
    ap.add_argument(
        "--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"), help="GPU for the SAM 3D subprocess"
    )
    ap.add_argument("--objects", nargs="*", default=None, help="subset of object numbers")
    ap.add_argument(
        "--force", action="store_true", help="reconstruct again even when _sam3d/<n>/mesh_scaled.obj exists"
    )
    ap.add_argument(
        "--reregister",
        action="store_true",
        help="redo the frame choice and mesh export, reusing the SAM 3D outputs",
    )
    ap.add_argument(
        "--frame-override",
        nargs="*",
        default=[],
        metavar="NUMBER=FRAME_ID",
        help="reconstruct object NUMBER from FRAME_ID instead of the automatic choice",
    )
    args = ap.parse_args()
    overrides = dict(item.split("=", 1) for item in args.frame_override)
    t_start = time.time()
    cfg = load_config(args.config)
    hyper = load_hyper(args.hyper)
    scfg = {**DEFAULTS, **(hyper.get("sam3d_sequence") or {})}
    resolved = json.load(open(os.path.join(cfg.out_root, "scene_input_resolved.json")))
    frames = [str(f["frame_id"]) for f in resolved["frames"]]

    # objects of the sequence (union over frames)
    objects: dict[str, dict] = {}
    for fid in frames:
        p = os.path.join(
            layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid), "object_masks.json"
        )
        if not os.path.isfile(p):
            continue
        for e in json.load(open(p))["objects"]:
            objects.setdefault(
                str(e["number"]),
                {
                    "mesh_path": e["mesh_path"],
                    "geometry_name": e.get("geometry_name", ""),
                    "obj_id": int(e.get("obj_id", 0)),
                },
            )
    if not objects:
        raise RuntimeError("no object_masks.json in the sequence")
    numbers = [n for n in objects if not args.objects or n in set(args.objects)]

    hand_units, g_seq, seq_info = sequence_hand_units(cfg, frames)
    print(
        f"[sam3d_sequence] sequence unit g={g_seq:.4f} ({seq_info['n_samples']} hand samples); "
        f"objects {numbers}",
        flush=True,
    )

    from omnihoi.stage_real_capture.common import env_python

    py_sam3d = env_python(cfg, cfg.sam3d_env)
    repo_src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    out_dir = os.path.join(cfg.out_root, "_sam3d")
    os.makedirs(out_dir, exist_ok=True)
    doc_path = os.path.join(out_dir, "objects.json")
    doc = json.load(open(doc_path)) if os.path.isfile(doc_path) and not args.force else {"objects": {}}
    failures = []
    for n in numbers:
        entry_dir = os.path.join(out_dir, n)
        os.makedirs(entry_dir, exist_ok=True)
        final_mesh = os.path.join(entry_dir, "mesh_scaled.obj")
        if (
            not (args.force or args.reregister)
            and os.path.isfile(final_mesh)
            and n in doc["objects"]
            and doc["objects"][n].get("status") == "ok"
        ):
            print(f"[sam3d_sequence] {n}: present ({doc['objects'][n]['frame_id']}), skipped", flush=True)
            continue
        t0 = time.time()
        try:
            pick, rows = choose_frame(cfg, frames, n, [o for o in objects if o != n], hand_units, scfg)
            if n in overrides:
                row = next((r for r in rows if r["frame_id"] == overrides[n]), None)
                if row is None:
                    raise RuntimeError(f"--frame-override {n}={overrides[n]} is not a candidate frame")
                pick = dict(
                    row, rule=f"override (--frame-override; automatic choice was {pick['frame_id']})"
                )
            fid = pick["frame_id"]
            m_f = float(hand_units[fid][0])
            fdir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid)
            sam_dir = os.path.join(fdir, f"sam3d_{n}")
            os.makedirs(sam_dir, exist_ok=True)
            # Unproject with K_cv in sequence units, as in pose_sim3_fp.
            with np.load(os.path.join(fdir, "moge3_raw.npz"), allow_pickle=False) as raw:
                z_raw = np.asarray(raw["z"], np.float64)
                valid = (np.asarray(raw["valid"], np.uint8) > 0) & np.isfinite(z_raw) & (z_raw > 0)
                K = np.asarray(raw["K_cv"], np.float64)
                meta = {k: raw[k] for k in ("backend", "fov_source", "fov_x") if k in raw}
            hw = z_raw.shape
            z_m = z_raw * m_f
            pts = (
                backproject_depth(
                    K,
                    np.stack(np.meshgrid(np.arange(hw[1]), np.arange(hw[0])), -1)
                    .reshape(-1, 2)
                    .astype(np.float64),
                    np.where(valid, z_m, 1.0).reshape(-1),
                )
                .reshape(hw[0], hw[1], 3)
                .astype(np.float32)
            )
            pts[~valid] = np.nan
            depth_in = os.path.join(sam_dir, "depth_in.npz")
            np.savez_compressed(
                depth_in,
                points=pts,
                z=np.where(valid, z_m, np.inf).astype(np.float32),
                valid=valid.astype(np.uint8),
                K_cv=K,
                unit_metric_scale=np.asarray(m_f, np.float64),
                g_sequence=np.asarray(g_seq, np.float64),
                anchor_source=np.asarray("sequence_hand_unit"),
                **meta,
            )
            cmd = [
                py_sam3d,
                "-m",
                "omnihoi.stage_real_capture.reconstruct",
                "--config",
                args.config,
                "--sample",
                fid,
                "--object",
                n,
                "--depth-npz",
                depth_in,
            ]
            env = os.environ.copy()
            env.update(
                {
                    "CUDA_VISIBLE_DEVICES": str(args.gpu),
                    "HF_HOME": cfg.hf_home,
                    "HF_HUB_OFFLINE": "1",
                    "PYTHONHASHSEED": "0",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    "PYTHONPATH": os.pathsep.join(
                        [repo_src] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
                    ),
                }
            )
            print(
                f"[sam3d_sequence] {n}: frame {fid} ({pick['rule']}; visible {pick['visible_px']}/{pick['mask_area_px']} px), "
                f"metric scale {m_f:.4f}\n$ " + " ".join(shlex.quote(c) for c in cmd),
                flush=True,
            )
            log_path = os.path.join(sam_dir, "reconstruct.log")
            pose_json = os.path.join(sam_dir, "pose.json")
            reuse = (
                not args.force
                and os.path.isfile(pose_json)
                and os.path.realpath(json.load(open(pose_json)).get("depth_npz", ""))
                == os.path.realpath(depth_in)
            )
            if reuse:
                print(f"[sam3d_sequence] {n}: SAM 3D output present for {fid}, reused", flush=True)
            else:
                with open(log_path, "w") as log:
                    rc = subprocess.run(
                        cmd, cwd=os.path.dirname(repo_src), env=env, stdout=log, stderr=subprocess.STDOUT
                    ).returncode
                if rc != 0:
                    raise RuntimeError(f"reconstruct failed rc={rc}, see {log_path}")
            pose = json.load(open(pose_json))
            s_pred = float(np.asarray(pose["pose_l2c_cv"]["scale"], np.float64).mean())
            mesh = trimesh.load(pose["mesh_path"], force="mesh", process=False)
            if len(mesh.faces) == 0:
                raise RuntimeError("SAM 3D mesh has no faces")
            faces_raw = int(len(mesh.faces))
            metric = trimesh.Trimesh(
                np.asarray(mesh.vertices, np.float64) * s_pred, np.asarray(mesh.faces), process=False
            )
            metric = decimate(metric, MAX_FACES)
            metric = trimesh.Trimesh(
                np.asarray(metric.vertices, np.float64), np.asarray(metric.faces), process=False
            )
            metric.export(final_mesh + ".tmp.obj")
            os.replace(final_mesh + ".tmp.obj", final_mesh)
            glb_view.write_scene(
                os.path.join(entry_dir, "mesh.glb"),
                [glb_view.mesh_part(f"sam3d_{n}", metric.vertices, metric.faces, (240, 130, 30, 255))],
            )
            v = np.asarray(metric.vertices, np.float64)
            rms = float(np.sqrt(np.mean(np.sum((v - v.mean(0)) ** 2, 1))))
            ext_s = np.sort(np.asarray(metric.extents, np.float64))
            doc["objects"][n] = {
                "status": "ok",
                "mesh_path": final_mesh,
                "geometry_name": objects[n]["geometry_name"],
                "obj_id": objects[n]["obj_id"],
                "frame_id": fid,
                "frame_metric_scale": m_f,
                "frame_choice": pick,
                "frames_considered": len(rows),
                "sam3d": {
                    "scale": s_pred,
                    "faces_raw": faces_raw,
                    "faces": int(len(metric.faces)),
                    "seed": int(cfg.sam3d_seed),
                    "t_infer_s": pose.get("t_infer_s"),
                    "t_load_s": pose.get("t_load_s"),
                    "dir": sam_dir,
                    "pose_l2c_cv": pose["pose_l2c_cv"],
                },
                "extents_sorted_m": ext_s.tolist(),
                "rms_radius_m": rms,
                "seconds": round(time.time() - t0, 1),
            }
            print(
                f"[sam3d_sequence] {n}: extents {np.round(ext_s * 100, 1).tolist()} cm, RMS radius {rms * 100:.1f} cm | "
                f"{faces_raw} -> {len(metric.faces)} faces ({time.time() - t0:.0f}s)",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - report every object, fail at the end
            import traceback

            traceback.print_exc()
            doc["objects"][n] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
            failures.append(n)
        doc.update(
            {
                "schema_version": SCHEMA_VERSION,
                "method": METHOD,
                "sequence_unit": seq_info,
                "hyper": os.path.realpath(args.hyper),
                "sam3d_sequence": scfg,
                "inputs": {"frame_align": file_stat(os.path.join(cfg.out_root, "frame_align.json"))},
                "seconds": round(time.time() - t_start, 1),
            }
        )
        with open(doc_path + ".tmp", "w") as f:
            json.dump(doc, f, indent=2)
        os.replace(doc_path + ".tmp", doc_path)
    print(
        f"[sam3d_sequence] {len(numbers) - len(failures)}/{len(numbers)} objects reconstructed in {time.time() - t_start:.0f}s -> {doc_path}",
        flush=True,
    )
    if failures:
        raise SystemExit(f"[sam3d_sequence] failed objects: {failures}")


if __name__ == "__main__":
    main()
