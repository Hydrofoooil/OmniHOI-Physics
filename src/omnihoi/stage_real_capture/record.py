"""Record step (foho env): assemble the per-frame pipeline record.

Reads pose.json (the frame's object meshes, camera K), pose_fp.json (the registered
pose of this frame's CONTACT object) and objects_fp.json (every tracked
object), and writes record.json in the exact contract of
omnihoi.io.record.load_record: camera identity (so T_obj_cam == tracked pose),
object_pose / obj_mesh for the contact object, bbox_world = axis-aligned
bounds of that mesh's local vertices. All other tracked objects are listed
under ``scene_objects`` for consumers that need the full scene.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import trimesh

from omnihoi import layout
from omnihoi.config import load_config


def run_one(cfg, sample_id: str, shared: dict | None = None) -> None:
    """One sample; ``shared`` carries models loaded once per process."""
    out_dir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id)
    pose_json = os.path.join(out_dir, "pose.json")
    if not os.path.exists(pose_json):
        raise FileNotFoundError(f"missing {pose_json}; run the object step first")
    pose = json.load(open(pose_json))
    geometry_backend = str(pose.get("geometry_backend", ""))
    # ``sam3d_objects``: a SAM 3D Objects reconstruction (every formal object mesh); ``placeholder``: the
    # sphere a video task's objects carry during the hand-first Stage 4 pass, parked 50 m away
    # (``simulation_asset`` in roots written before 2026-09-30, e.g. the 061/062 real-video roots).
    if geometry_backend not in ("sam3d_objects", "placeholder", "simulation_asset"):
        raise ValueError(f"{sample_id}: unsupported object geometry backend {geometry_backend!r}")

    pose_fp_json = os.path.join(out_dir, "pose_fp.json")
    objects_json = os.path.join(out_dir, "objects_fp.json")
    for path in (pose_fp_json, objects_json):
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing {path}; run the object step first")
    pose_fp = json.load(open(pose_fp_json))
    tracked = json.load(open(objects_json))
    # The pose files must descend from this pose.json: a reconstructed
    # pose.json next to GT-annotation pose files (or the reverse) would
    # silently mix the two object modes.
    stat = os.stat(pose_json)
    expected = [stat.st_mtime_ns, stat.st_size]
    seen = (pose_fp.get("provenance") or {}).get("inputs", {}).get("pose_json") or (
        pose_fp.get("provenance") or {}
    ).get("pose_seed")
    if isinstance(seen, (list, tuple)) and list(seen) != expected:
        raise RuntimeError(
            f"{sample_id}: pose_fp.json was produced from a different "
            f"pose.json ({list(seen)} != {expected}); rerun the object step"
        )
    contact_id = str(tracked["contact_object_id"])
    if str(pose_fp.get("contact_object_id")) != contact_id:
        raise RuntimeError(
            f"{sample_id}: pose_fp.json contact {pose_fp.get('contact_object_id')} "
            f"!= objects_fp.json contact {contact_id}"
        )
    by_number = {str(o["number"]): o for o in tracked["objects"]}
    contact = by_number[contact_id]

    mesh_src = contact["mesh_path"]
    if not mesh_src or not os.path.exists(mesh_src):
        raise FileNotFoundError(f"missing mesh {mesh_src}")
    mesh = trimesh.load(mesh_src, force="mesh", process=False)
    if len(mesh.faces) == 0:
        raise RuntimeError(f"{sample_id}: contact mesh has no faces")
    obj_path = os.path.realpath(mesh_src)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)

    # Scene frame = MoGe-K frame (FP's native frame, depth source matched).
    K_cv = np.asarray(pose["K_cv"], dtype=np.float64)
    h, w = pose["image_hw"]
    t_cv = np.asarray(pose_fp["position"], dtype=np.float64)
    q_cv = np.asarray(pose_fp["quaternion_wxyz"], dtype=np.float64)

    scene_objects = []
    for o in tracked["objects"]:
        scene_objects.append(
            {
                "number": str(o["number"]),
                "geometry_name": o.get("geometry_name", ""),
                "obj_mesh": os.path.realpath(o["mesh_path"]),
                "object_pose": {
                    "quaternion_wxyz": list(o["quaternion_wxyz"]),
                    "position": list(o["position"]),
                },
                "mode": o["mode"],
                "iou_visible": o["iou_visible"],
                "confident": bool(o["confident"]),
                "contact": bool(o["contact"]),
                "moved_m": o["moved_m"],
            }
        )

    record = {
        "sample_id": sample_id,
        "category": "real",
        "obj_mesh": obj_path,
        "geometry_backend": geometry_backend,
        "simulation_object_id": contact_id,
        "primary_object_id": pose.get("simulation_object_id"),
        "object_track_id": pose.get("object_track_id"),
        "contact_object_id": contact_id,
        "held_object_id": tracked.get("held_object_id"),
        "contact_reason": tracked.get("contact_reason"),
        "contact_confident": bool(contact["confident"]),
        "pose_source": str(pose_fp.get("pose_source", "foundationpose_track")),
        "object_pose": {
            "quaternion_wxyz": q_cv.tolist(),
            "position": t_cv.tolist(),
        },
        "bbox_world": {"min": bbox_min.tolist(), "max": bbox_max.tolist()},
        "camera": {
            "quat_wxyz_ros": [1.0, 0.0, 0.0, 0.0],
            "position": [0.0, 0.0, 0.0],
            "intrinsics_3x3": K_cv.tolist(),
            "width": int(w),
            "height": int(h),
        },
        "scene_objects": scene_objects,
    }
    record_json = os.path.join(out_dir, "record.json")
    with open(record_json + ".tmp", "w") as f:
        json.dump(record, f, indent=2)
    os.replace(record_json + ".tmp", record_json)
    print(
        f"[record] {sample_id}: contact={contact_id} "
        f"({contact['mode']}, iou={contact['iou_visible']}) "
        f"objects={len(scene_objects)} K={K_cv[0, 0]:.1f}x{K_cv[1, 1]:.1f} "
        f"t={t_cv.tolist()}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", required=True, nargs="+", help="one or more sample_ids; models load once")
    args = ap.parse_args()

    cfg = load_config(args.config)
    shared = None
    failures = []
    for sample_id in args.sample:
        try:
            run_one(cfg, sample_id, shared)
        except Exception as error:  # noqa: BLE001 - report every sample
            if len(args.sample) == 1:
                raise
            import traceback

            traceback.print_exc()
            failures.append(f"{sample_id}: {type(error).__name__}: {error}")
            print(f"[record] FAILED {sample_id}: {error}", flush=True)
    if failures:
        raise SystemExit(
            f"[record] {len(failures)}/{len(args.sample)} samples failed:\n" + "\n".join(failures)
        )


if __name__ == "__main__":
    main()
