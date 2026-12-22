"""Support plane of a fixed-camera sequence from the aligned table clouds.

Every frame's table pixels (table mask ∩ band around the objects, minus the frame's dilated
hands/objects) are unprojected from the raw depth with the camera intrinsics, mapped into the reference
frame's units by ``frame_align.json`` and pooled; one plane is fitted robustly (RANSAC, then
least squares on the inliers, twice).  The normal is oriented against the camera's image-down
axis (OpenCV +y), i.e. "up"; the objects' mean height above it is only reported.

Writes ``<OUT_ROOT>/support_plane.json``: ``normal``, ``point`` (reference units), inlier
statistics and the per-frame median distance of that frame's table points to the plane.
foho env, CPU:

    PYTHONPATH=src python -m omnihoi.stage_real_capture.support_plane --config <env> [--stride 6]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np

from omnihoi import layout
from omnihoi.camera import backproject_depth
from omnihoi.config import load_config
from omnihoi.stage_real_capture.align_frames import dilate, load_frame

OUTPUT_JSON = "support_plane.json"


def apply_sim3(a: dict, p: np.ndarray) -> np.ndarray:
    return float(a["scale"]) * (p @ np.asarray(a["R"], np.float64).T) + np.asarray(a["t"], np.float64)


def fit_plane_lsq(p: np.ndarray):
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[-1]
    return n / np.linalg.norm(n), c


def ransac_plane(
    p: np.ndarray, thresh: float, iters: int, rng
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    best_inl, best = None, None
    for _ in range(int(iters)):
        i = rng.choice(len(p), 3, replace=False)
        a, b, c = p[i]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n = n / norm
        d = np.abs((p - a) @ n)
        inl = d < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl, best = inl, (n, a)
    return best[0], best[1], best_inl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--band-px", type=int, default=None, help="default: frame_align.json's band")
    ap.add_argument("--moving-dilate-px", type=int, default=None)
    ap.add_argument(
        "--ransac-thresh", type=float, default=0.01, help="inlier distance in reference units (~m)"
    )
    ap.add_argument("--ransac-iters", type=int, default=300)
    args = ap.parse_args()
    cfg = load_config(args.config)
    align = json.load(open(os.path.join(cfg.out_root, "frame_align.json")))
    band_px = int(args.band_px if args.band_px is not None else align["band_px"])
    moving_px = int(
        args.moving_dilate_px if args.moving_dilate_px is not None else align["moving_dilate_px"]
    )
    table = cv2.imread(os.path.join(cfg.out_root, "table_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    resolved = json.load(open(os.path.join(cfg.out_root, "scene_input_resolved.json")))
    frames = [str(f["frame_id"]) for f in resolved["frames"]]
    t0 = time.time()
    st = max(1, int(args.stride))
    pooled, per_frame_pts, obj_pts = [], {}, []
    for fid in frames:
        a = align["frames"].get(fid)
        if a is None:
            continue
        fr = load_frame(cfg, fid)
        sel = (
            table
            & dilate(fr["objects"], band_px)
            & ~dilate(fr["hands"] | fr["objects"], moving_px)
            & fr["valid"]
        )
        sub = np.zeros_like(sel)
        sub[::st, ::st] = sel[::st, ::st]
        vv, uu = np.nonzero(sub)
        if len(uu) < 50:
            continue
        p = apply_sim3(
            a, backproject_depth(fr["K"], np.stack([uu, vv], 1).astype(np.float64), fr["z"][vv, uu])
        )
        per_frame_pts[fid] = p
        pooled.append(p)
        # object positions of this frame (tracker contract, this frame's own units u = raw * m):
        # raw = u / m, then the frame's alignment
        ofp = os.path.join(
            layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid), "objects_fp.json"
        )
        if os.path.isfile(ofp):
            doc = json.load(open(ofp))
            m = float(doc.get("unit_metric_scale", 1.0))
            for o in doc["objects"]:
                obj_pts.append(apply_sim3(a, np.asarray(o["position"], np.float64)[None] / m)[0])
    if not pooled:
        raise RuntimeError("no table points")
    P = np.concatenate(pooled)
    rng = np.random.default_rng(0)
    n, c, inl = ransac_plane(P, float(args.ransac_thresh), int(args.ransac_iters), rng)
    for _ in range(2):
        n, c = fit_plane_lsq(P[inl])
        d = np.abs((P - c) @ n)
        inl = d < max(3.0 * np.median(d[inl]) * 1.4826, 0.002)
    n, c = fit_plane_lsq(P[inl])
    # "up" is the side opposite to the image's down axis (OpenCV +y): true for any camera that is
    # not rolled or pitched beyond 90 deg.  (The earlier rule -- the side the tracked objects lie on
    # -- flipped the world upside down on 054 tasks 030 and 141 where the objects' first-pass
    # positions sat below the fitted plane.)
    if n[1] > 0:
        n = -n
    d_all = (P - c) @ n
    rows = {
        fid: {
            "n_points": int(len(p)),
            "median_abs_mm": float(np.median(np.abs((p - c) @ n)) * 1000.0),
            "median_signed_mm": float(np.median((p - c) @ n) * 1000.0),
        }
        for fid, p in per_frame_pts.items()
    }
    report = {
        "normal_up": n.tolist(),
        "point": c.tolist(),
        "units": f"reference frame {align['reference_frame_id']} raw units",
        "n_points": int(len(P)),
        "inlier_frac": float(inl.mean()),
        "rms_inlier_mm": float(np.sqrt(np.mean(d_all[inl] ** 2)) * 1000.0),
        "median_abs_mm": float(np.median(np.abs(d_all)) * 1000.0),
        "objects_mean_height_mm": float(np.mean((np.asarray(obj_pts) - c) @ n) * 1000.0)
        if obj_pts
        else None,
        "camera_axis_dot_up": float(n[2]),
        "per_frame": rows,
        "stride": st,
        "band_px": band_px,
        "seconds": round(time.time() - t0, 1),
    }
    path = os.path.join(cfg.out_root, OUTPUT_JSON)
    with open(path + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(path + ".tmp", path)
    worst = max(rows.values(), key=lambda r: r["median_abs_mm"])["median_abs_mm"] if rows else float("nan")
    print(
        f"[support_plane] {len(P)} points from {len(rows)} frames: inliers {inl.mean():.2f}, rms {report['rms_inlier_mm']:.1f} mm, "
        f"per-frame median |d| up to {worst:.1f} mm; objects {report['objects_mean_height_mm']} mm above; up.z={n[2]:+.3f} -> {path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
