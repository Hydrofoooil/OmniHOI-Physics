"""Support-surface (table) mask of a fixed-camera sequence.

SAM 3.1 text grounding ("table | desk | tablecloth") on a few sampled frames; per frame the
largest detection is taken and the frames' masks are united (the camera and the table do not
move, so one sequence-level mask suffices; pixels under a hand or object in one frame are
covered by another).  Consumers subtract the frame's own hand/object masks.

Outputs in OUT_ROOT: ``table_mask.png`` (255 = table), ``table_mask.json``,
``table_mask_overlay.png``.  foho env, one GPU:

    PYTHONPATH=src python -m omnihoi.stage_real_capture.table_mask --config <env>
        [--prompts "table|desk|tablecloth"] [--frames f1 f2 ...] [--thresh 0.3]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np

from omnihoi.config import load_config
from omnihoi.stage_real_capture.mask_text import _object_detection_gates, run_text
from omnihoi.stage_targets.hand_mask import build_sam3, sam3_encode

OUTPUT_PNG = "table_mask.png"
OUTPUT_JSON = "table_mask.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts", default="table|desk|tablecloth")
    ap.add_argument(
        "--frames", nargs="*", default=None, help="default: first, middle and last sampled frame"
    )
    ap.add_argument("--thresh", type=float, default=0.3)
    args = ap.parse_args()
    cfg = load_config(args.config)
    resolved = json.load(open(os.path.join(cfg.out_root, "scene_input_resolved.json")))
    frames = [str(f["frame_id"]) for f in resolved["frames"]]
    chosen = (
        list(args.frames)
        if args.frames
        else list(dict.fromkeys([frames[0], frames[len(frames) // 2], frames[-1]]))
    )
    prompts = [p.strip() for p in args.prompts.split("|") if p.strip()]
    t0 = time.time()
    sam = build_sam3(cfg.sam3_root, "cuda", cfg.sam3_checkpoint)
    union = None
    rows = []
    first_image = None
    for fid in chosen:
        image = cv2.imread(os.path.join(cfg.realimage_root, fid, "gen.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"{fid}: gen.png missing")
        if first_image is None:
            first_image = image
        sam3_encode(sam, image)
        best = None
        with _object_detection_gates(sam, float(args.thresh)):
            for prompt in prompts:
                masks, boxes, scores = run_text(sam, prompt, thresh=float(args.thresh))
                for mask, score in zip(masks, scores):
                    area = int(mask.sum())
                    if best is None or area > best[0]:
                        best = (area, prompt, float(score), mask.astype(bool))
        if best is None:
            rows.append({"frame_id": fid, "found": False})
            print(f"[table_mask] {fid}: no table detection", flush=True)
            continue
        area, prompt, score, mask = best
        union = mask if union is None else (union | mask)
        rows.append({"frame_id": fid, "found": True, "prompt": prompt, "score": score, "area_px": area})
        print(f"[table_mask] {fid}: '{prompt}' score {score:.2f} area {area} px", flush=True)
    if union is None:
        raise RuntimeError("no frame produced a table mask")
    cv2.imwrite(os.path.join(cfg.out_root, OUTPUT_PNG), union.astype(np.uint8) * 255)
    overlay = first_image.copy()
    overlay[union] = (0.55 * overlay[union] + np.array([0, 110, 0]) * 0.45).astype(np.uint8)
    cv2.imwrite(os.path.join(cfg.out_root, "table_mask_overlay.png"), overlay)
    report = {
        "prompts": prompts,
        "thresh": float(args.thresh),
        "frames": rows,
        "area_px": int(union.sum()),
        "image_hw": [int(union.shape[0]), int(union.shape[1])],
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(cfg.out_root, OUTPUT_JSON), "w") as f:
        json.dump(report, f, indent=2)
    print(
        f"[table_mask] union {report['area_px']} px from {sum(r['found'] for r in rows)} frames -> {OUTPUT_PNG}",
        flush=True,
    )
    os._exit(0)


if __name__ == "__main__":
    main()
