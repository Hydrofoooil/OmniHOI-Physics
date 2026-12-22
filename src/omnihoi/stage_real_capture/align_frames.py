"""Frame-to-frame registration of the raw MoGe-3 clouds of a fixed-camera sequence.

The camera does not move, so the same pixel of two frames is the same background point:
registering frame f to the reference frame r is one Sim3 fitted on same-pixel pairs of
STATIC pixels -- the table mask intersected with a band around the objects (the raw map's
warp is local, only the surroundings of the objects are consistent with them), minus the
dilated hand and object masks of both frames.  The fit is robust (residual trimming).  No
metric information is involved: everything ends up in the reference frame's raw units.

Writes ``<OUT_ROOT>/frame_align.json``: per frame ``scale, R, t`` such that
``p_ref = scale * R @ p_raw + t`` maps the frame's raw cloud (unprojected from ``z`` with the
camera intrinsics) into the reference frame's raw cloud, plus pair counts and the median residual
before/after (in reference units).  foho env, CPU:

    PYTHONPATH=src python -m omnihoi.stage_real_capture.align_frames --config <env>
        [--reference frame_000000] [--band-px 400] [--stride 4]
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
from omnihoi.stage_anchor.icp import robust_weighted_similarity

OUTPUT_JSON = "frame_align.json"
SCHEMA_VERSION = 1


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0 or not mask.any():
        return mask.astype(bool)
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def load_frame(cfg, fid: str):
    fdir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid)
    with np.load(os.path.join(fdir, "moge3_raw.npz"), allow_pickle=False) as d:
        z = np.asarray(d["z"], np.float64)
        valid = (np.asarray(d["valid"], np.uint8) > 0) & np.isfinite(z) & (z > 0)
        K = np.asarray(d["K_cv"], np.float64)
    hw = z.shape
    hands = np.zeros(hw, bool)
    objects = np.zeros(hw, bool)
    for name in sorted(os.listdir(fdir)):
        if name.endswith(".png") and (name.startswith("hand_mask_") or name.startswith("object_mask_")):
            m = cv2.imread(os.path.join(fdir, name), cv2.IMREAD_GRAYSCALE)
            if m is None or m.shape != hw:
                continue
            if name.startswith("hand_mask_"):
                hands |= m > 127
            else:
                objects |= m > 127
    return {"fid": fid, "z": z, "valid": valid, "K": K, "hands": hands, "objects": objects}


def static_pixels(table: np.ndarray, a: dict, b: dict, band_px: int, moving_px: int) -> np.ndarray:
    band = dilate(a["objects"] | b["objects"], band_px)
    moving = dilate(a["hands"] | a["objects"] | b["hands"] | b["objects"], moving_px)
    return table & band & ~moving & a["valid"] & b["valid"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--reference", default=None, help="reference frame id (default: first sampled frame)")
    ap.add_argument("--band-px", type=int, default=400)
    ap.add_argument("--moving-dilate-px", type=int, default=30)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--trim", type=float, default=0.2)
    ap.add_argument("--rounds", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(args.config)
    resolved = json.load(open(os.path.join(cfg.out_root, "scene_input_resolved.json")))
    frames = [str(f["frame_id"]) for f in resolved["frames"]]
    ref_id = args.reference or frames[0]
    table = cv2.imread(os.path.join(cfg.out_root, "table_mask.png"), cv2.IMREAD_GRAYSCALE)
    if table is None:
        raise FileNotFoundError("table_mask.png missing; run table_mask first")
    table = table > 127
    t0 = time.time()
    ref = load_frame(cfg, ref_id)
    K = ref["K"]
    st = max(1, int(args.stride))
    out = {}
    for fid in frames:
        if fid == ref_id:
            out[fid] = {
                "scale": 1.0,
                "R": np.eye(3).tolist(),
                "t": [0.0, 0.0, 0.0],
                "n_pairs": 0,
                "medres_before_mm": 0.0,
                "medres_after_mm": 0.0,
                "status": "reference",
            }
            continue
        fr = load_frame(cfg, fid)
        sel = static_pixels(table, fr, ref, int(args.band_px), int(args.moving_dilate_px))
        sub = np.zeros_like(sel)
        sub[::st, ::st] = sel[::st, ::st]
        vv, uu = np.nonzero(sub)
        if len(uu) < 500:
            out[fid] = {
                "scale": 1.0,
                "R": np.eye(3).tolist(),
                "t": [0.0, 0.0, 0.0],
                "n_pairs": int(len(uu)),
                "medres_before_mm": float("nan"),
                "medres_after_mm": float("nan"),
                "status": "too_few_static_pixels",
            }
            print(f"[align_frames] {fid}: only {len(uu)} static pixels; identity kept", flush=True)
            continue
        uv = np.stack([uu, vv], 1).astype(np.float64)
        src = backproject_depth(K, uv, fr["z"][vv, uu])
        tgt = backproject_depth(K, uv, ref["z"][vv, uu])
        before = float(np.median(np.linalg.norm(src - tgt, axis=1)) * 1000.0)
        fit = robust_weighted_similarity(src, tgt, float(args.trim), int(args.rounds), None)
        if fit["solution"] is None:
            out[fid] = {
                "scale": 1.0,
                "R": np.eye(3).tolist(),
                "t": [0.0, 0.0, 0.0],
                "n_pairs": int(len(uu)),
                "medres_before_mm": before,
                "medres_after_mm": before,
                "status": f"fit_failed:{fit.get('abort')}",
            }
            print(f"[align_frames] {fid}: fit failed ({fit.get('abort')}); identity kept", flush=True)
            continue
        s, R, t = fit["solution"]
        after = float(np.median(np.linalg.norm(s * (src @ R.T) + t - tgt, axis=1)) * 1000.0)
        rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        out[fid] = {
            "scale": float(s),
            "R": np.asarray(R).tolist(),
            "t": np.asarray(t).tolist(),
            "n_pairs": int(len(uu)),
            "medres_before_mm": before,
            "medres_after_mm": after,
            "rotation_deg": rot_deg,
            "translation_m": float(np.linalg.norm(t)),
            "status": "ok",
        }
        print(
            f"[align_frames] {fid} -> {ref_id}: {len(uu)} pairs, s={s:.4f} rot {rot_deg:.2f} deg |t| {np.linalg.norm(t):.3f} "
            f"| medres {before:.1f} -> {after:.1f} mm",
            flush=True,
        )
    report = {
        "schema_version": SCHEMA_VERSION,
        "reference_frame_id": ref_id,
        "band_px": int(args.band_px),
        "moving_dilate_px": int(args.moving_dilate_px),
        "stride": st,
        "trim": float(args.trim),
        "rounds": int(args.rounds),
        "frames": out,
        "seconds": round(time.time() - t0, 1),
    }
    path = os.path.join(cfg.out_root, OUTPUT_JSON)
    with open(path + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(path + ".tmp", path)
    ok = [v for v in out.values() if v["status"] == "ok"]
    print(
        f"[align_frames] {len(ok)}/{len(frames) - 1} frames aligned; median residual after "
        f"{np.median([v['medres_after_mm'] for v in ok]) if ok else float('nan'):.1f} mm -> {path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
