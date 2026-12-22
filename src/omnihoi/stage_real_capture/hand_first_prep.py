"""Hand-first preparation (v14 chain, foho env, CPU): make a frame runnable by Stage 4 BEFORE any
object is registered, so the hand alone can fix the raw map's unit.

Per sampled frame: ``moge3.npz`` = the raw MoGe-3 map unprojected with the camera intrinsics (unit 1,
no anchoring), ``pose.json`` (the frame's assets), and tracker-contract ``objects_fp.json`` /
``pose_fp.json`` whose objects sit at a far dummy pose (50 m down the axis) so Stage 4 has the
record it requires while no object pixel or object-distance weight can influence the hand
(pass 1 runs Stage 4 with ``icp.object_weight_k: 0``, i.e. the unweighted fixed-pixel Sim3).

    PYTHONPATH=src python -m omnihoi.stage_real_capture.hand_first_prep --config <env> --unit-object obj
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from omnihoi import layout
from omnihoi.camera import backproject_depth
from omnihoi.config import load_config
from omnihoi.stage_real_capture.pose_sim3_fp import file_stat
from omnihoi.stage_real_capture.meshes import resolve_mesh

METHOD = "hand_first_dummy_objects_v1"
DUMMY_Z = 50.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--unit-object", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    resolved = json.load(open(os.path.join(cfg.out_root, "scene_input_resolved.json")))
    frames = [str(f["frame_id"]) for f in resolved["frames"]]
    for index, fid in enumerate(frames):
        fdir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid)
        with np.load(os.path.join(fdir, "moge3_raw.npz"), allow_pickle=False) as raw:
            z = np.asarray(raw["z"], np.float64)
            valid = (np.asarray(raw["valid"], np.uint8) > 0) & np.isfinite(z) & (z > 0)
            K = np.asarray(raw["K_cv"], np.float64)
            normal = np.asarray(raw["normal"], np.float32)
            meta = {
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
        hw = z.shape
        z_out = np.where(valid, z, np.inf).astype(np.float32)
        pts = (
            backproject_depth(
                K,
                np.stack(np.meshgrid(np.arange(hw[1]), np.arange(hw[0])), -1)
                .reshape(-1, 2)
                .astype(np.float64),
                np.where(valid, z, 1.0).reshape(-1),
            )
            .reshape(hw[0], hw[1], 3)
            .astype(np.float32)
        )
        pts[~valid] = np.nan
        np.savez_compressed(
            os.path.join(fdir, "moge3.npz"),
            points=pts,
            z=z_out,
            depth=z_out,
            normal=normal,
            valid=valid.astype(np.uint8),
            K_cv=K,
            depth_representation=np.asarray("metric_depth"),
            point_principal_source=np.asarray("camera_intrinsics"),
            anchor_source=np.asarray("raw_unit_1"),
            anchor_fit_domain=np.asarray("depth"),
            anchor_scale=np.asarray(1.0, np.float64),
            anchor_shift=np.asarray(0.0, np.float64),
            **meta,
        )
        rep = json.load(open(os.path.join(fdir, "object_masks.json")))
        objects = [
            {
                "number": str(e["number"]),
                "obj_id": int(e.get("obj_id", 0)),
                "geometry_name": e.get("geometry_name", ""),
                "mesh_path": resolve_mesh(e["mesh_path"])[0],
            }
            for e in rep["objects"]
        ]
        unit = (
            args.unit_object
            if any(o["number"] == args.unit_object for o in objects)
            else objects[0]["number"]
        )
        pose_json = os.path.join(fdir, "pose.json")
        pose_doc = {
            "image_hw": [int(hw[0]), int(hw[1])],
            "K_cv": K.tolist(),
            "fov_x": float(meta.get("fov_x", 0.0)),
            "geometry_backend": "placeholder",
            "simulation_object_id": unit,
            "object_track_id": resolved.get("object_track_id"),
            "mesh_path": next(o["mesh_path"] for o in objects if o["number"] == unit),
            "texture_path": None,
            "pose_source": METHOD,
            "objects": [
                {
                    "index": o["obj_id"],
                    "number": o["number"],
                    "geometry_name": o["geometry_name"],
                    "mesh_path": o["mesh_path"],
                    "texture_path": None,
                    "primary": o["number"] == unit,
                    "static_in_sequence": False,
                }
                for o in objects
            ],
        }
        with open(pose_json + ".tmp", "w") as f:
            json.dump(pose_doc, f, indent=2)
        os.replace(pose_json + ".tmp", pose_json)
        provenance = {"method": METHOD, "inputs": {"pose_json": file_stat(pose_json)}}
        T = np.eye(4)
        T[2, 3] = DUMMY_Z
        entries = []
        for o in objects:
            m = cv2.imread(os.path.join(fdir, f"object_mask_{o['number']}.png"), cv2.IMREAD_GRAYSCALE)
            entries.append(
                {
                    "number": o["number"],
                    "obj_id": o["obj_id"],
                    "geometry_name": o["geometry_name"],
                    "mesh_path": o["mesh_path"],
                    "record_mesh_path": o["mesh_path"],
                    "unit_factor": 1.0,
                    "unit_factor_exported": 1.0,
                    "position": T[:3, 3].tolist(),
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "pose_4x4": T.tolist(),
                    "mode": "dummy_far",
                    "iou_visible": 0.0,
                    "tracked_iou": 0.0,
                    "mesh_in_mask": 0.0,
                    "visible_px": 0,
                    "mask_area_px": int((m > 127).sum()) if m is not None else 0,
                    "moved_m": 0.0,
                    "adjacency_px": 0,
                    "adjacency_frac": 0.0,
                    "contact_score": 0.0,
                    "confident": False,
                    "contact": o["number"] == unit,
                    "primary": o["number"] == unit,
                    "notes": ["dummy far pose for the hand-first pass"],
                    "reregister_seed": None,
                    "infer_seconds": 0.0,
                    "metric_scale": 1.0,
                }
            )
        doc = {
            "schema_version": 1,
            "sample_id": fid,
            "sequence_index": index,
            "contact_object_id": unit,
            "held_object_id": unit,
            "contact_reason": "unit_object",
            "hand_present": any(n.startswith("hand_mask_") for n in os.listdir(fdir)),
            "pose_source": METHOD,
            "unit_object": unit,
            "unit_metric_scale": 1.0,
            "objects": entries,
            "provenance": provenance,
        }
        with open(os.path.join(fdir, "objects_fp.json.tmp"), "w") as f:
            json.dump(doc, f, indent=2)
        os.replace(os.path.join(fdir, "objects_fp.json.tmp"), os.path.join(fdir, "objects_fp.json"))
        c = next(e for e in entries if e["number"] == unit)
        single = {
            "pose_source": METHOD,
            "position": c["position"],
            "quaternion_wxyz": c["quaternion_wxyz"],
            "pose_4x4": c["pose_4x4"],
            "K_cv": K.tolist(),
            "image_hw": [int(hw[0]), int(hw[1])],
            "scale_baked": 1.0,
            "infer_seconds": 0.0,
            "iou_vs_mask": 0.0,
            "mesh_in_mask": 0.0,
            "mesh_area_px": 0,
            "mask_area_px": c["mask_area_px"],
            "contact_object_id": unit,
            "tracking": {
                "schema_version": 1,
                "mode": "dummy_far",
                "simulation_object_id": unit,
                "primary_object_id": unit,
                "mesh_path": c["mesh_path"],
                "depth_backend": "moge3",
                "confident": False,
            },
            "provenance": provenance,
        }
        with open(os.path.join(fdir, "pose_fp.json.tmp"), "w") as f:
            json.dump(single, f, indent=2)
        os.replace(os.path.join(fdir, "pose_fp.json.tmp"), os.path.join(fdir, "pose_fp.json"))
        m = cv2.imread(os.path.join(fdir, f"object_mask_{unit}.png"), cv2.IMREAD_GRAYSCALE)
        for name in ("mask.png", "object_mask.png"):
            cv2.imwrite(
                os.path.join(fdir, name),
                ((m > 127) if m is not None else np.zeros(hw, bool)).astype(np.uint8) * 255,
            )
    print(
        f"[hand_first_prep] {len(frames)} frames prepared (raw map, dummy objects, unit object {args.unit_object})",
        flush=True,
    )


if __name__ == "__main__":
    main()
