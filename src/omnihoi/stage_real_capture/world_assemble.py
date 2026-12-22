"""Assemble object poses and Stage 4 hands in a common metric frame.

Use frame_align.json for the frame transforms, support_plane.json for the table and
hand_unit.sequence.g_sequence in objects_fp.json for the conversion to metres.
The origin is the fitted table centroid. The plane normal defines z, and the camera
view direction projected onto the plane defines x.

For static objects, use the median position and the orientation with the best
silhouette IoU. Retain per-frame poses for hands and tools. Write world_sequence.json,
world_sequence.glb and summary.md under <OUT_ROOT>/_world/.

    PYTHONPATH=src python -m omnihoi.stage_real_capture.world_assemble --config <env> [--tool tool_138] [--every 5]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import trimesh

from omnihoi import layout
from omnihoi.camera import backproject_depth
from omnihoi.config import load_config
from omnihoi.io import glb_view
from omnihoi.stage_real_capture.align_frames import dilate, load_frame

OUT_DIR = "_world"
RED, GREEN = np.array([239, 68, 68]), np.array([76, 175, 80])


def sim3(scale: float, R: np.ndarray, t: np.ndarray):
    return {"scale": float(scale), "R": np.asarray(R, np.float64), "t": np.asarray(t, np.float64)}


def apply(a: dict, p: np.ndarray) -> np.ndarray:
    return a["scale"] * (p @ a["R"].T) + a["t"]


def compose(b: dict, a: dict) -> dict:
    """b after a:  b(a(p)) = sb (Rb (sa Ra p + ta)) + tb."""
    return sim3(b["scale"] * a["scale"], b["R"] @ a["R"], b["scale"] * (b["R"] @ a["t"]) + b["t"])


def viewer_in(p: np.ndarray) -> np.ndarray:
    """World (z up) -> the GLB writer's camera-frame convention so that the viewer shows z up."""
    p = np.asarray(p, np.float64)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--tool", default=None, help="tool object number (default: objects_fp.json unit_object)"
    )
    ap.add_argument("--every", type=int, default=5, help="tool mesh drawn every k-th frame in the GLB")
    ap.add_argument("--cloud-stride", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(args.config)
    resolved = json.load(open(os.path.join(cfg.out_root, "scene_input_resolved.json")))
    frames = [str(f["frame_id"]) for f in resolved["frames"]]
    align = json.load(open(os.path.join(cfg.out_root, "frame_align.json")))
    plane = json.load(open(os.path.join(cfg.out_root, "support_plane.json")))
    n_up = np.asarray(plane["normal_up"], np.float64)
    c_pl = np.asarray(plane["point"], np.float64)
    out_dir = os.path.join(cfg.out_root, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    # ---- per frame: objects and hands into the reference units
    per = {}
    g_sequence = None
    tool = args.tool
    for fid in frames:
        a = align["frames"].get(fid)
        fdir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid)
        ofp = os.path.join(fdir, "objects_fp.json")
        if a is None or not os.path.isfile(ofp):
            continue
        doc = json.load(open(ofp))
        m = float(doc.get("unit_metric_scale", 1.0))
        for o in doc["objects"]:
            g_seq_doc = ((o.get("hand_unit") or {}).get("sequence") or {}).get("g_sequence")
            if g_seq_doc:
                g_sequence = float(g_seq_doc)
                break
        tool = tool or doc.get("unit_object") or doc.get("contact_object_id")
        A = sim3(a["scale"], a["R"], a["t"])
        C = compose(A, sim3(1.0 / m, np.eye(3), np.zeros(3)))  # frame units -> reference units
        objs = {}
        for o in doc["objects"]:
            T = np.asarray(o["pose_4x4"], np.float64)
            q = float(o.get("unit_factor_exported", 1.0))  # mesh scale in frame units
            objs[str(o["number"])] = {
                "R": C["R"] @ T[:3, :3],
                "t": apply(C, T[:3, 3][None])[0],
                "mesh_scale_ref": q * C["scale"],
                "iou": float(o.get("iou_visible", 0.0)),
                "mesh_path": o.get("record_mesh_path") or o.get("gt_mesh_path") or o["mesh_path"],
                "mask_px": int(o.get("mask_area_px", 0)),
            }
        hands = []
        s4p = layout.stage4_npz(cfg.out_root, "real", fid)
        if os.path.isfile(s4p):
            d = np.load(s4p, allow_pickle=False)
            for k in range(len(d["hand_index"])):
                hands.append(
                    {
                        "side": "right" if bool(d["is_right"][k]) else "left",
                        "verts": apply(C, np.asarray(d["verts_cam"][k], np.float64)),
                        "joints": apply(C, np.asarray(d["joints_cam"][k], np.float64)),
                        "faces": np.asarray(d["faces"][k]),
                        "scale_ref": float(d["hand_scale"][k]) * C["scale"],
                    }
                )
        per[fid] = {"objects": objs, "hands": hands, "C": C}
    if not per:
        raise RuntimeError("no frames with objects")
    numbers = sorted({n for f in per.values() for n in f["objects"]})
    if tool not in numbers:
        raise RuntimeError(f"tool {tool} not among {numbers}")
    others = [n for n in numbers if n != tool]

    # ---- global scale: the sequence unit the reconstruction defined (every frame's map is raw x g_seq x
    # alignment scale, so the reference frame's raw units x g_seq = metres); the hands' own factor is a diagnostic
    hand_g = [1.0 / h["scale_ref"] for f in per.values() for h in f["hands"] if h["scale_ref"] > 0]
    g_hands = float(np.median(hand_g)) if hand_g else 1.0
    if g_sequence is None:
        raise RuntimeError(
            "no hand_unit.sequence.g_sequence in the objects_fp.json files (run pose_sim3_fp)"
        )
    g = float(g_sequence)
    scale_source = "sequence unit (g_sequence)"

    # ---- world frame: z up, origin = table centre (centroid of the fitted table points; on the plane), x = camera axis on the plane
    origin = c_pl.copy()
    x_w = np.array([0.0, 0.0, 1.0]) - n_up[2] * n_up
    x_w /= np.linalg.norm(x_w)
    y_w = np.cross(n_up, x_w)
    R_w = np.stack([x_w, y_w, n_up])  # rows: world axes in reference coords
    W = sim3(g, R_w, -g * (R_w @ origin))  # reference units -> world metric

    def pose_world(R: np.ndarray, t: np.ndarray) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = R_w @ R
        T[:3, 3] = apply(W, t[None])[0]
        return T

    # ---- static (non-tool) objects: median position over frames, rotation from the best-IoU frame
    static = {}
    for n in others:
        fids = [fid for fid, f in per.items() if n in f["objects"]]
        pos = np.median(np.stack([per[fid]["objects"][n]["t"] for fid in fids]), 0)
        best_fid = max(fids, key=lambda fid: per[fid]["objects"][n]["iou"])
        static[n] = {
            "pose_world": pose_world(per[best_fid]["objects"][n]["R"], pos).tolist(),
            "rotation_frame": best_fid,
            "frames": len(fids),
        }
    seq = {
        "tool": tool,
        "global_scale": g,
        "global_scale_source": scale_source,
        "global_scale_from_hands": g_hands,
        "reference_frame_id": align["reference_frame_id"],
        "origin": "table centre (centroid of the fitted table points)",
        "plane": "z = 0, up = +z",
        "x_axis": "camera viewing axis projected onto the plane",
        "sim3_cam_to_world_note": "per frame: p_world = scale * R @ p_cam(frame units) + t; rotations R_world = R @ R_cam",
        "static_objects_world": static,
        "objects": numbers,
        "frames": [],
    }
    parts = []
    # table: the reference frame's own table points (context) and a quad
    ref = load_frame(cfg, align["reference_frame_id"])
    table = cv2.imread(os.path.join(cfg.out_root, "table_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    sel = (
        table
        & dilate(ref["objects"], int(align["band_px"]))
        & ~dilate(ref["hands"] | ref["objects"], int(align["moving_dilate_px"]))
        & ref["valid"]
    )
    sub = np.zeros_like(sel)
    cs = max(1, int(args.cloud_stride))
    sub[::cs, ::cs] = sel[::cs, ::cs]
    vv, uu = np.nonzero(sub)
    if len(uu):
        img = cv2.imread(os.path.join(cfg.realimage_root, align["reference_frame_id"], "gen.png"))
        pts = apply(
            W, backproject_depth(ref["K"], np.stack([uu, vv], 1).astype(np.float64), ref["z"][vv, uu])
        )
        col = (
            img[vv, uu][:, ::-1].astype(np.uint8)
            if img is not None
            else np.full((len(pts), 3), 150, np.uint8)
        )
        parts.append(glb_view.cloud_part("table_points_reference_frame", viewer_in(pts), col))
    half = 0.5
    quad_v = np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]], np.float64)
    parts.append(
        glb_view.mesh_part(
            "table_plane",
            viewer_in(quad_v),
            np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]]),
            (120, 120, 120, 90),
        )
    )
    meshes = {}
    for n in numbers:
        mp = next(f["objects"][n]["mesh_path"] for f in per.values() if n in f["objects"])
        meshes[n] = trimesh.load(mp, force="mesh", process=False)
    for n, st in static.items():
        m = meshes[n]
        T = np.asarray(st["pose_world"])
        parts.append(
            glb_view.mesh_part(
                f"static_{n}",
                viewer_in(np.asarray(m.vertices) @ T[:3, :3].T + T[:3, 3]),
                np.asarray(m.faces),
                (160, 80, 220),
            )
        )
    path_pts = []
    n_f = len(per)
    for i, fid in enumerate(sorted(per)):
        f = per[fid]
        frac = i / max(n_f - 1, 1)
        colour = tuple(int(v) for v in np.rint((1 - frac) * RED + frac * GREEN))
        S = compose(W, f["C"])  # camera frame (frame units) -> world metric
        row = {
            "frame_id": fid,
            "objects": {},
            "hands": [],
            "sim3_cam_to_world": {"scale": S["scale"], "R": S["R"].tolist(), "t": S["t"].tolist()},
        }
        for n, o in f["objects"].items():
            T = pose_world(o["R"], o["t"])
            row["objects"][n] = {
                "pose_world": T.tolist(),
                "mesh_size_ratio": o["mesh_scale_ref"] * g,
                "iou": o["iou"],
            }
            if n == tool:
                path_pts.append(T[:3, 3])
                if i % max(1, int(args.every)) == 0 or i == n_f - 1:
                    m = meshes[n]
                    parts.append(
                        glb_view.mesh_part(
                            f"tool_{n}_{fid}",
                            viewer_in(np.asarray(m.vertices) @ T[:3, :3].T + T[:3, 3]),
                            np.asarray(m.faces),
                            colour,
                        )
                    )
        for h in f["hands"]:
            vw = apply(W, h["verts"])
            jw = apply(W, h["joints"])
            row["hands"].append(
                {
                    "side": h["side"],
                    "hand_scale_world": h["scale_ref"] * g,
                    "joints_world": jw.tolist(),
                    "wrist_height_mm": float(jw[0, 2] * 1000.0),
                }
            )
            parts.append(glb_view.mesh_part(f"hand_{h['side']}_{fid}", viewer_in(vw), h["faces"], colour))
            np.save(os.path.join(out_dir, f"hand_{h['side']}_{fid}_verts_world.npy"), vw)
        seq["frames"].append(row)
    if path_pts:
        parts.append(
            glb_view.cloud_part(
                f"tool_{tool}_path",
                viewer_in(np.asarray(path_pts)),
                np.tile([255, 140, 0], (len(path_pts), 1)).astype(np.uint8),
            )
        )
    glb = os.path.join(out_dir, "world_sequence.glb")
    glb_view.write_scene(glb, parts)
    with open(os.path.join(out_dir, "world_sequence.json"), "w") as fh:
        json.dump(seq, fh, indent=2)
    # summary
    hs = [h["hand_scale_world"] for r in seq["frames"] for h in r["hands"]]
    sizes = [r["objects"][tool]["mesh_size_ratio"] for r in seq["frames"] if tool in r["objects"]]
    tool_h = [r["objects"][tool]["pose_world"][2][3] * 1000 for r in seq["frames"] if tool in r["objects"]]
    wr = [h["wrist_height_mm"] for r in seq["frames"] for h in r["hands"] if h["side"] == "right"]
    lines = [
        f"# world assembly: {os.path.basename(cfg.out_root)}",
        "",
        f"- tool `{tool}`; origin = table centre (centroid of the fitted table points, on the plane); reference frame {align['reference_frame_id']}",
        "- static objects (position = per-axis median over frames, rotation from the best-IoU frame): "
        + (
            ", ".join(
                f"`{n}` height of its origin above the plane {float(np.asarray(st['pose_world'])[2, 3] * 1000):.0f} mm (rotation from {st['rotation_frame']})"
                for n, st in static.items()
            )
            or "none"
        ),
        f"- global scale g = {g:.4f} (reference units -> metres; source: {scale_source}; the {len(hand_g)} hands alone would give {g_hands:.4f}); hand scale in world: median {np.median(hs):.3f}, p10/p90 {np.percentile(hs, 10):.3f}/{np.percentile(hs, 90):.3f}",
        f"- tool mesh size ratio in world (1 = the metric mesh): median {np.median(sizes):.3f}, p10/p90 {np.percentile(sizes, 10):.3f}/{np.percentile(sizes, 90):.3f}",
        f"- tool centre height above the table (mm): median {np.median(tool_h):.0f}, min {min(tool_h):.0f}, max {max(tool_h):.0f}",
        f"- right wrist height above the table (mm): median {np.median(wr) if wr else float('nan'):.0f}, min {min(wr) if wr else float('nan'):.0f}, max {max(wr) if wr else float('nan'):.0f}",
        f"- plane fit: {plane['n_points']} points, inliers {plane['inlier_frac']:.2f}, rms {plane['rms_inlier_mm']:.1f} mm",
        f"- GLB: `{glb}` (groups: table_plane, table_points_reference_frame, static_<object>, tool_*_<frame> every {args.every}, tool_*_path, hand_<side>_<frame>; red -> green = frame order)",
        "",
    ]
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))
    print(f"[world_assemble] done in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
