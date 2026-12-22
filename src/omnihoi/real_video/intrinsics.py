"""MoGe-3 self-estimated camera of a real video (moge3 env, one GPU).

MoGe-3 runs without a field of view on three evenly spaced frames of the prepared
video, the focal length is the median of the per-frame estimates, and the principal point is the image
centre (what MoGe assumes when it builds its point map).  Written to K/<task>.json; present files are
kept unless --force.

    CUDA_VISIBLE_DEVICES=<g> <moge3 python> -m omnihoi.real_video.intrinsics --workspace <dir> --tasks a,b
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import torch

from omnihoi.real_video.workspace import Workspace
from omnihoi.stage_real_capture.moge3 import MODEL_ID, REFINE_STEPS, USE_FP16, load_model


def sample_frames(video, n: int) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for idx in sorted(set(np.linspace(0, total - 1, n).astype(int).tolist())):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if ok:
            out.append((idx, img))
    cap.release()
    return out


def estimate(model, video, n_frames: int, device) -> dict:
    est = []
    for idx, img in sample_frames(video, n_frames):
        rgb = np.ascontiguousarray(img[..., ::-1])
        h, w = rgb.shape[:2]
        t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            res = model.infer(t, fov_x=None, refine_steps=REFINE_STEPS, use_fp16=USE_FP16)
        intr = res["intrinsics"]
        intr = (intr.squeeze(0) if intr.ndim == 3 else intr).detach().cpu().numpy()
        est.append(
            {
                "frame": int(idx),
                "fx": float(intr[0, 0] * w),
                "fy": float(intr[1, 1] * h),
                "cx": float(intr[0, 2] * w),
                "cy": float(intr[1, 2] * h),
                "w": int(w),
                "h": int(h),
            }
        )
    if not est:
        raise RuntimeError(f"{video}: no frame could be read")
    fx = float(np.median([e["fx"] for e in est]))
    w, h = est[0]["w"], est[0]["h"]
    return {
        "intrinsics_3x3": [[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]],
        "width": w,
        "height": h,
        "source": f"moge3_self_estimated_median_of_{len(est)}_frames",
        "note": "MoGe-3 run without being told the field of view; principal point at the image centre",
        "horizontal_fov_deg": float(np.degrees(2 * np.arctan(w / (2 * fx)))),
        "est_spread": max(e["fx"] for e in est) / min(e["fx"] for e in est),
        "frames": est,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--tasks", required=True, help="comma-separated")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ws = Workspace(a.workspace)
    todo = [t for t in a.tasks.split(",") if a.force or not ws.intrinsics(t).is_file()]
    if not todo:
        print(f"[intrinsics] present for {a.tasks}", flush=True)
        return
    device = torch.device("cuda")
    ckpt = os.environ.get("MOGE3_CHECKPOINT", "").strip()
    if not ckpt:
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download(repo_id=MODEL_ID, repo_type="model", filename="model.pt")
    model = load_model(ckpt, device)
    for task in todo:
        doc = estimate(model, ws.video(task), a.frames, device)
        path = ws.intrinsics(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1))
        print(
            f"[intrinsics] {task}: fx {doc['intrinsics_3x3'][0][0]:.1f} px, hfov {doc['horizontal_fov_deg']:.1f} deg, "
            f"spread {doc['est_spread']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
