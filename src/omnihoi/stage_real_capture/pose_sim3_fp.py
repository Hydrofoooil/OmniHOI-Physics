"""Per-frame object poses in the sequence unit: FoundationPose registration of the SAM 3D meshes on the
frame-aligned raw MoGe-3 map (the v14 object step, FoundationPose env).

The metric unit of the whole sequence comes from the hands, once (``sequence_hand_units``): the raw map of
every frame is related to the reference frame by the fixed-camera frame alignment (``frame_align.json``,
same-pixel Sim3 on static table pixels), the hand sizes of the first Stage 4 pass (``_hand_pass1``, both
hands, all frames) are multiplied by their frame's alignment scale, and ``g = 1 / median`` of those sizes is
the metric factor of the reference frame; frame f's map is ``raw x g x s_f``.  No per-frame or per-object
scale exists.  Every object of ``object_masks.json`` is then registered by FoundationPose from its mask on
that map, with the mesh ``sam3d_sequence`` reconstructed for it (``_sam3d/objects.json``, already in the
sequence unit), at scale 1.

Outputs per frame follow the tracker contract (``moge3.npz`` in the sequence unit, ``pose.json``,
``objects_fp.json``, ``pose_fp.json``, ``mask.png``/``object_mask.png``) so ``record`` and Stage 4 run
unchanged, plus ``pose_sim3_fp_overlay.png``; root marker ``sim3_fp_tracking<shard>.json``.

    PYTHONPATH=src python -m omnihoi.stage_real_capture.pose_sim3_fp --config <env> [--hyper <yaml>]
        [--frames f1 f2 ...] [--shard-tag _0] [--unit-object obj]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import trimesh

from omnihoi import layout
from omnihoi.camera import backproject_depth
from omnihoi.config import default_hyper_path, load_config, load_hyper
from omnihoi.render.scene import hard_depth_mask
from omnihoi.stage_real_capture.meshes import load_mesh, resolve_mesh

METHOD = "sim3_scale_then_foundationpose_v1"
SCHEMA_VERSION = 1
DEFAULTS = {
    "scale_quantum": 0.005,  # relative-scale mesh copies are shared at this granularity
    "min_iou_confident": 0.5,
}


def file_stat(path: str) -> list[int]:
    st = os.stat(path)
    return [int(st.st_mtime_ns), int(st.st_size)]


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0 or not mask.any():
        return mask.astype(bool)
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def silhouette(verts_cam: np.ndarray, faces: np.ndarray, K: np.ndarray, hw, device) -> np.ndarray:
    _, sil = hard_depth_mask(
        torch.as_tensor(verts_cam, dtype=torch.float32),
        torch.as_tensor(faces),
        K,
        hw,
        device=device,
        cull_backfaces=False,
    )
    return sil.cpu().numpy()


def visible_iou(sil: np.ndarray, mask: np.ndarray, vis: np.ndarray) -> tuple[float, float, int]:
    r, m = sil & vis, mask & vis
    inter = int((r & m).sum())
    return inter / max(int((r | m).sum()), 1), inter / max(int(r.sum()), 1), int(r.sum())


def scaled_mesh_path(
    out_root: str, number: str, mesh_path: str, factor: float, quantum: float
) -> tuple[str, float]:
    q = float(np.round(factor / quantum) * quantum) if quantum > 0 else float(factor)
    if abs(q - 1.0) < 1e-9:
        return mesh_path, 1.0
    d = os.path.join(out_root, "_sim3_meshes")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{number}_s{q:.3f}.ply")
    if not os.path.isfile(path):
        m = trimesh.load(mesh_path, force="mesh", process=False)
        trimesh.Trimesh(np.asarray(m.vertices) * q, np.asarray(m.faces), process=False).export(
            path + ".tmp.ply"
        )
        os.replace(path + ".tmp.ply", path)
    return path, q


def sequence_hand_units(cfg, all_frames: list[str]) -> tuple[dict, float, dict]:
    """The sequence unit: per frame ``(metric scale, pass-1 hand sizes)``, the reference-frame factor
    ``g_sequence`` and its provenance.  Reads ``frame_align.json`` and the Stage 4 pass-1 npz
    (``hand_scale``, ``is_right``); shared by ``pose_sim3_fp`` and ``sam3d_sequence`` so both work on
    exactly the same map."""
    align = json.load(open(os.path.join(cfg.out_root, "frame_align.json")))
    a_scale = {fid: float(a["scale"]) for fid, a in align["frames"].items()}
    used = []  # (frame, side, h_f, s_f)
    for f in all_frames:
        p4 = layout.stage4_npz(cfg.out_root, "real", f)
        if not os.path.isfile(p4) or f not in a_scale:
            continue
        with np.load(p4, allow_pickle=False) as d4:
            hs = np.asarray(d4["hand_scale"]).ravel()
            right = np.asarray(d4["is_right"]).ravel().astype(bool)
        for k in range(len(hs)):
            if np.isfinite(hs[k]) and hs[k] > 0:
                used.append((f, "right" if right[k] else "left", float(hs[k]), a_scale[f]))
    if not used:
        raise RuntimeError("sequence unit: no Stage 4 pass-1 hand with a frame alignment")
    g_seq = 1.0 / float(np.median([h * sc for _, _, h, sc in used]))
    hand_units = {}
    for f in all_frames:
        if f in a_scale:
            hand_units[f] = (g_seq * a_scale[f], [h for ff, _, h, _ in used if ff == f])
    seq_info = {
        "g_sequence": g_seq,
        "hands": "all",
        "n_samples": len(used),
        "n_samples_by_side": {sd: sum(1 for _, s, _, _ in used if s == sd) for sd in ("right", "left")},
        "reference_frame_id": align.get("reference_frame_id"),
        "alignment_scale_min_max": [min(a_scale.values()), max(a_scale.values())],
        "hand_size_in_reference_units_p10_50_90": [
            float(v) for v in np.percentile([h * sc for _, _, h, sc in used], [10, 50, 90])
        ],
    }
    return hand_units, g_seq, seq_info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--hyper", default=default_hyper_path())
    ap.add_argument("--frames", nargs="*", default=None, help="subset of frame ids (sharding)")
    ap.add_argument("--shard-tag", default="")
    ap.add_argument(
        "--unit-object",
        default=None,
        help="object number whose Sim3 scale defines the frame's units (default: the task's tool)",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    hyper = load_hyper(args.hyper)
    ocfg = {**DEFAULTS, **(hyper.get("object_sim3_fp") or {})}
    track_cfg = hyper.get("object_track") or {}
    fp_max_pixels = int(track_cfg.get("fp_max_pixels", 0))
    register_iterations = int(track_cfg.get("register_iterations", 5))
    hand_dilate_px = int(track_cfg.get("hand_dilate_px", 20))
    resolved = json.load(open(os.path.join(cfg.out_root, "scene_input_resolved.json")))
    all_frames = [str(f["frame_id"]) for f in resolved["frames"]]
    frames = [f for f in all_frames if not args.frames or f in set(args.frames)]
    unit = args.unit_object or resolved.get("simulation_object_id")

    repo = os.path.realpath(cfg.foundationpose_repo)
    for path in (repo, os.path.join(repo, "learning")):
        if path not in sys.path:
            sys.path.insert(0, path)
    torch.cuda.set_device(0)
    import nvdiffrast.torch as dr
    from estimater import FoundationPose
    from learning.training.predict_pose_refine import PoseRefinePredictor
    from learning.training.predict_score import ScorePredictor

    scorer, refiner, glctx = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
    meshes: dict[str, dict] = {}

    def ensure_mesh(number: str, path: str) -> dict:
        if number not in meshes:
            mesh_path, texture_path, _ = resolve_mesh(path)
            mesh = load_mesh(mesh_path, texture_path)
            np.random.seed(0)
            est = FoundationPose(
                model_pts=np.asarray(mesh.vertices),
                model_normals=np.asarray(mesh.vertex_normals),
                mesh=mesh,
                scorer=scorer,
                refiner=refiner,
                glctx=glctx,
                debug=0,
                debug_dir=os.path.join(cfg.out_root, "_fp_debug", f"sim3fp_{number}"),
            )
            meshes[number] = {
                "mesh": mesh,
                "path": mesh_path,
                "est": est,
                "V": np.asarray(mesh.vertices, np.float64),
                "F": np.asarray(mesh.faces, np.int64),
            }
        return meshes[number]

    rows = []
    t_start = time.time()
    hand_units, seq_unit, seq_info = sequence_hand_units(cfg, all_frames)
    print(
        f"[pose_sim3_fp] sequence unit: g={seq_unit:.4f} from {seq_info['n_samples']} hand(s) "
        f"(right/left {seq_info['n_samples_by_side']['right']}/{seq_info['n_samples_by_side']['left']}); "
        f"per-frame metric scale = g x alignment scale "
        f"({seq_info['alignment_scale_min_max'][0]:.3f}..{seq_info['alignment_scale_min_max'][1]:.3f})",
        flush=True,
    )
    # ---- object meshes: the SAM 3D reconstructions of sam3d_sequence
    sam_doc = json.load(open(os.path.join(cfg.out_root, "_sam3d", "objects.json")))
    sam_meshes = {str(n): e for n, e in sam_doc["objects"].items()}
    print(
        f"[pose_sim3_fp] {len(sam_meshes)} SAM 3D object(s) ("
        + ", ".join(f"{n}: {e.get('frame_id')}" for n, e in sam_meshes.items())
        + ")",
        flush=True,
    )

    def mesh_path_for(number: str) -> str:
        if number not in sam_meshes:
            raise RuntimeError(f"object {number} has no SAM 3D reconstruction in _sam3d/objects.json")
        return sam_meshes[number]["mesh_path"]

    for index, fid in enumerate(all_frames):
        if fid not in frames:
            continue
        fdir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid)
        t0 = time.time()
        with np.load(os.path.join(fdir, "moge3_raw.npz"), allow_pickle=False) as raw:
            z_raw = np.asarray(raw["z"], np.float64)
            valid_raw = np.asarray(raw["valid"], np.uint8) > 0
            K = np.asarray(raw["K_cv"], np.float64)
            normal_raw = np.asarray(raw["normal"], np.float32)
            raw_meta = {
                k: raw[k]
                for k in (
                    "fov_x",
                    "backend",
                    "fov_source",
                    "backend_schema",
                    "encoder",
                    "repo",
                    "repo_commit",
                    "checkpoint",
                    "checkpoint_size",
                    "checkpoint_mtime_ns",
                )
                if k in raw
            }
        hw = z_raw.shape
        valid = valid_raw & np.isfinite(z_raw) & (z_raw > 0)
        report = json.load(open(os.path.join(fdir, "object_masks.json")))
        objects = {}
        for e in report["objects"]:
            m = cv2.imread(e["mask_png"], cv2.IMREAD_GRAYSCALE)
            objects[str(e["number"])] = {
                "mask": (m > 127) if m is not None and m.shape == hw else np.zeros(hw, bool),
                "mesh_path": e["mesh_path"],
                "obj_id": int(e.get("obj_id", 0)),
                "geometry_name": e.get("geometry_name", ""),
            }
        hand_union = np.zeros(hw, bool)
        for name in sorted(os.listdir(fdir)):
            if name.startswith("hand_mask_") and name.endswith(".png"):
                m = cv2.imread(os.path.join(fdir, name), cv2.IMREAD_GRAYSCALE)
                if m is not None and m.shape == hw:
                    hand_union |= m > 127
        hand_dil = dilate(hand_union, hand_dilate_px)
        vis_by = {}
        for n in objects:
            others = np.zeros(hw, bool)
            for o, e in objects.items():
                if o != n:
                    others |= e["mask"]
            vis_by[n] = ~hand_dil & ~dilate(others, 5)
        rgb = cv2.imread(os.path.join(cfg.realimage_root, fid, "gen.png"), cv2.IMREAD_COLOR)[
            ..., ::-1
        ].copy()
        # FoundationPose input resolution (object_track.fp_max_pixels)
        fp_factor = 1
        if fp_max_pixels > 0:
            fp_factor = max(1, int(math.ceil(math.sqrt((hw[0] * hw[1]) / float(fp_max_pixels)))))
        if fp_factor > 1:
            fp_size = (hw[1] // fp_factor, hw[0] // fp_factor)
            rgb_fp = cv2.resize(rgb, fp_size, interpolation=cv2.INTER_AREA)
            K_fp = K.copy()
            K_fp[0, 0] /= fp_factor
            K_fp[1, 1] /= fp_factor
            K_fp[0, 2] = (K[0, 2] + 0.5) / fp_factor - 0.5
            K_fp[1, 2] = (K[1, 2] + 0.5) / fp_factor - 0.5
        else:
            fp_size, rgb_fp, K_fp = (hw[1], hw[0]), rgb, K

        def to_fp(full):
            return full if fp_factor == 1 else cv2.resize(full, fp_size, interpolation=cv2.INTER_NEAREST)

        # ---- per object: FoundationPose on the map in the sequence unit
        results = {}
        for n, obj in objects.items():
            md = ensure_mesh(n, mesh_path_for(n))
            m_n, hs = hand_units.get(fid, (seq_unit, []))
            entry = {
                "hand_unit": {
                    "metric_scale": m_n,
                    "hand_scales_pass1": hs,
                    "source": "sequence",
                    "sequence": seq_info,
                },
                "status": "ok",
            }
            depth = np.where(valid, z_raw * m_n, 0.0).astype(np.float32)
            depth_fp = to_fp(depth)
            est = md["est"]
            pose = np.asarray(
                est.register(
                    K=K_fp,
                    rgb=rgb_fp,
                    depth=depth_fp,
                    ob_mask=to_fp(obj["mask"].astype(np.uint8)) > 0,
                    iteration=register_iterations,
                ),
                np.float64,
            )
            if not np.isfinite(pose).all() or pose[2, 3] <= 0.0:
                # FoundationPose returns an all-zero pose when the masked depth has nothing to register
                # (079 frame 136: tool mask without valid depth); the object is absent from this frame
                results[n] = {"status": "fp_degenerate"}
                print(
                    f"[pose_sim3_fp] {fid} {n}: FoundationPose returned a degenerate pose (z={pose[2, 3]:.3f}); object skipped in this frame",
                    flush=True,
                )
                continue
            iou_r = visible_iou(
                silhouette(md["V"] @ pose[:3, :3].T + pose[:3, 3], md["F"], K, hw, "cuda"),
                obj["mask"],
                vis_by[n],
            )[0]
            fp_info = {"iou_register": float(iou_r), "z_register": float(pose[2, 3]), "chosen": "register"}
            entry.update({"metric_scale": m_n, "pose_metric": pose, "fp": fp_info})
            results[n] = entry
            print(
                f"[pose_sim3_fp] {fid} {n}: scale {m_n:.4f} | fp iou {iou_r:.2f} z {pose[2, 3]:.3f} m",
                flush=True,
            )
        ok = [n for n, r in results.items() if r["status"] == "ok"]
        if not ok:
            raise RuntimeError(f"{fid}: no object registered")
        unit_n = unit if unit in ok else ok[0]
        m_ref = results[unit_n]["metric_scale"]

        # ---- the frame's map in unit-object units
        z_ref = np.where(valid, z_raw * m_ref, np.inf).astype(np.float32)
        points = (
            backproject_depth(
                K,
                np.stack(np.meshgrid(np.arange(hw[1]), np.arange(hw[0])), -1)
                .reshape(-1, 2)
                .astype(np.float64),
                np.where(valid, z_raw * m_ref, 1.0).reshape(-1),
            )
            .reshape(hw[0], hw[1], 3)
            .astype(np.float32)
        )
        points[~valid] = np.nan
        np.savez_compressed(
            os.path.join(fdir, "moge3.npz"),
            points=points,
            z=z_ref,
            depth=z_ref,
            normal=normal_raw,
            valid=valid.astype(np.uint8),
            K_cv=K,
            depth_representation=np.asarray("metric_depth"),
            point_principal_source=np.asarray("camera_intrinsics"),
            anchor_source=np.asarray(f"sim3_unit_object:{unit_n}"),
            anchor_fit_domain=np.asarray("depth"),
            anchor_scale=np.asarray(m_ref, np.float64),
            anchor_shift=np.asarray(0.0, np.float64),
            **raw_meta,
        )
        # ---- pose.json (record's asset contract), then the tracker-contract files
        pose_json = os.path.join(fdir, "pose.json")
        pose_doc = {
            "image_hw": [int(hw[0]), int(hw[1])],
            "K_cv": K.tolist(),
            "fov_x": float(raw_meta.get("fov_x", 0.0)),
            "geometry_backend": "sam3d_objects",
            "mesh_source": "sam3d",
            "simulation_object_id": unit_n,
            "object_track_id": resolved.get("object_track_id"),
            "mesh_path": meshes[unit_n]["path"],
            "texture_path": None,
            "pose_source": METHOD,
            "objects": [
                {
                    "index": objects[n]["obj_id"],
                    "number": n,
                    "geometry_name": objects[n]["geometry_name"],
                    "mesh_path": meshes[n]["path"],
                    "texture_path": None,
                    "primary": n == unit_n,
                    "static_in_sequence": False,
                }
                for n in objects
            ],
        }
        with open(pose_json + ".tmp", "w") as f:
            json.dump(pose_doc, f, indent=2)
        os.replace(pose_json + ".tmp", pose_json)
        provenance = {
            "method": METHOD,
            "hyper": os.path.realpath(args.hyper),
            "object_sim3_fp": ocfg,
            "mesh_source": "sam3d",
            "inputs": {
                "pose_json": file_stat(pose_json),
                "raw_depth": file_stat(os.path.join(fdir, "moge3_raw.npz")),
                "sam3d_objects_json": file_stat(os.path.join(cfg.out_root, "_sam3d", "objects.json")),
            },
        }
        entries = []
        overlay = cv2.imread(os.path.join(cfg.realimage_root, fid, "gen.png"))
        for n, obj in objects.items():
            r = results[n]
            md = meshes[n]
            if r["status"] != "ok":
                continue
            factor = m_ref / r["metric_scale"]
            T = np.asarray(r["pose_metric"], np.float64).copy()
            T[:3, 3] *= factor
            mesh_out, q = scaled_mesh_path(
                cfg.out_root, n, md["path"], factor, float(ocfg["scale_quantum"])
            )
            sil = silhouette((q * md["V"]) @ T[:3, :3].T + T[:3, 3], md["F"], K, hw, "cuda")
            iou, mesh_in, vis_px = visible_iou(sil, obj["mask"], vis_by[n])
            quat = trimesh.transformations.quaternion_from_matrix(T)
            entries.append(
                {
                    "number": n,
                    "obj_id": obj["obj_id"],
                    "geometry_name": obj["geometry_name"],
                    "mesh_path": mesh_out,
                    "record_mesh_path": os.path.realpath(obj["mesh_path"]),
                    "mesh_source": "sam3d",
                    "sam3d": {k: sam_meshes[n].get(k) for k in ("frame_id", "rms_radius_m")},
                    "unit_factor": factor,
                    "unit_factor_exported": q,
                    "position": T[:3, 3].tolist(),
                    "quaternion_wxyz": quat.tolist(),
                    "pose_4x4": T.tolist(),
                    "mode": "sim3_fp",
                    "iou_visible": round(float(iou), 4),
                    "tracked_iou": round(float(iou), 4),
                    "mesh_in_mask": round(float(mesh_in), 4),
                    "visible_px": vis_px,
                    "mask_area_px": int(obj["mask"].sum()),
                    "moved_m": 0.0,
                    "adjacency_px": 0,
                    "adjacency_frac": 0.0,
                    "contact_score": 0.0,
                    "confident": bool(iou >= float(ocfg["min_iou_confident"])),
                    "contact": n == unit_n,
                    "primary": n == unit_n,
                    "notes": [],
                    "reregister_seed": None,
                    "infer_seconds": 0.0,
                    "hand_unit": r["hand_unit"],
                    "fp": r["fp"],
                    "metric_scale": r["metric_scale"],
                }
            )
            if overlay is not None:
                cs, _ = cv2.findContours(
                    obj["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(overlay, cs, -1, (0, 200, 0), 2)
                cs, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, cs, -1, (0, 0, 230), 2)
                c = T[:3, 3]
                u = K[0, 0] * c[0] / c[2] + K[0, 2]
                v = K[1, 1] * c[1] / c[2] + K[1, 2]
                cv2.putText(
                    overlay,
                    f"{n} m={r['metric_scale']:.3f} fp iou={iou:.2f} z={T[2, 3]:.2f}",
                    (int(u), int(v)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
        elapsed = time.time() - t0
        for e in entries:
            e["infer_seconds"] = round(elapsed / max(len(entries), 1), 3)
        contact_entry = next(e for e in entries if e["number"] == unit_n)
        objects_doc = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": fid,
            "sequence_index": index,
            "contact_object_id": unit_n,
            "held_object_id": unit_n,
            "contact_reason": "unit_object",
            "hand_present": bool(hand_union.any()),
            "pose_source": METHOD,
            "unit_object": unit_n,
            "unit_metric_scale": m_ref,
            "objects": entries,
            "provenance": provenance,
        }
        with open(os.path.join(fdir, "objects_fp.json.tmp"), "w") as f:
            json.dump(objects_doc, f, indent=2)
        os.replace(os.path.join(fdir, "objects_fp.json.tmp"), os.path.join(fdir, "objects_fp.json"))
        single = {
            "pose_source": METHOD,
            "position": contact_entry["position"],
            "quaternion_wxyz": contact_entry["quaternion_wxyz"],
            "pose_4x4": contact_entry["pose_4x4"],
            "K_cv": K.tolist(),
            "image_hw": [int(hw[0]), int(hw[1])],
            "scale_baked": contact_entry["unit_factor_exported"],
            "infer_seconds": elapsed,
            "iou_vs_mask": contact_entry["iou_visible"],
            "mesh_in_mask": contact_entry["mesh_in_mask"],
            "mesh_area_px": contact_entry["visible_px"],
            "mask_area_px": contact_entry["mask_area_px"],
            "contact_object_id": unit_n,
            "tracking": {
                "schema_version": 1,
                "mode": "sim3_fp",
                "sequence_index": index,
                "simulation_object_id": unit_n,
                "primary_object_id": unit_n,
                "mesh_path": contact_entry["mesh_path"],
                "depth_backend": "moge3",
                "confident": contact_entry["confident"],
            },
            "provenance": provenance,
        }
        with open(os.path.join(fdir, "pose_fp.json.tmp"), "w") as f:
            json.dump(single, f, indent=2)
        os.replace(os.path.join(fdir, "pose_fp.json.tmp"), os.path.join(fdir, "pose_fp.json"))
        for name in ("mask.png", "object_mask.png"):
            cv2.imwrite(os.path.join(fdir, name), objects[unit_n]["mask"].astype(np.uint8) * 255)
        if overlay is not None:
            cv2.imwrite(os.path.join(fdir, "pose_sim3_fp_overlay.png"), overlay)
        rows.append(
            {
                "frame_id": fid,
                "unit_object": unit_n,
                "unit_metric_scale": m_ref,
                "objects": {
                    e["number"]: {
                        "metric_scale": round(e["metric_scale"], 4),
                        "fp_iou": e["iou_visible"],
                        "z": round(e["position"][2], 4),
                    }
                    for e in entries
                },
            }
        )
        print(
            f"[pose_sim3_fp] {fid}: unit {unit_n} m={m_ref:.4f} | "
            + " ".join(
                f"{e['number']}:m{e['metric_scale']:.3f}/iou{e['iou_visible']:.2f}/z{e['position'][2]:.2f}"
                for e in entries
            )
            + f" ({elapsed:.1f}s)",
            flush=True,
        )
    marker = {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD,
        "frames": len(rows),
        "object_sim3_fp": ocfg,
        "sequence_unit": seq_info,
        "seconds": round(time.time() - t_start, 1),
        "rows": rows,
    }
    with open(os.path.join(cfg.out_root, f"sim3_fp_tracking{args.shard_tag}.json"), "w") as f:
        json.dump(marker, f, indent=2)
    print(f"[pose_sim3_fp] {len(rows)} frames in {time.time() - t_start:.0f}s", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
