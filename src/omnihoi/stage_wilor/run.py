"""Stage 1 [wilor env]: run the FULL WiLoR stack on every frame image.

YOLO hand detector -> ViT backbone -> MANO head -> RefineNet ->
cam_crop_to_full. The MANO parameters, weak-perspective camera and detector
21-keypoint observations are kept in one npz per sample (all detected hands
stacked along axis 0).

The inference loop replicates
  v2p/pipeline/hoi_pipeline/stages/stage_c_wilor.py
which itself replicates WiLoR's demo.py, including the three left-hand flip
conventions (dataset input flip / vertex-x flip / pred_cam[:,1] flip). That
code is copied, never imported — v2p stays untouched.

Camera convention of the stored arrays (identical to demo.py's renderer):
  K_wilor = [[focal_full, 0, W/2], [0, focal_full, H/2], [0, 0, 1]]
  uv = project(K_wilor, verts + cam_t)
focal_full is WiLoR's fake long focal length (~12500 px here), NOT the
simulator's real focal length — never mix the two without rescaling.

  python -m omnihoi.stage_wilor.run --config configs/mine.env [--force]

Output: <OUT_ROOT>/1_wilor_mano_camera/<category>/<sample_id>.npz
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import torch

from omnihoi import layout
from omnihoi.config import load_config
from omnihoi.manifest import load_manifest

# v2p config.yaml [wilor] — kept here so this stage has no v2p dependency
CONF_THRESH = 0.3
RESCALE_FACTOR = 2.0


def setup_wilor(wilor_root: str) -> dict:
    """Load detector + WiLoR from the upstream repo.

    model_config.yaml resolves MANO.DATA_DIR to the relative path 'mano_data',
    so the repo root has to be the working directory (demo.py assumes this).
    """
    os.chdir(wilor_root)
    sys.path.insert(0, wilor_root)
    from ultralytics import YOLO
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.models import load_wilor
    from wilor.utils import recursive_to
    from wilor.utils.renderer import cam_crop_to_full

    model, model_cfg = load_wilor(
        checkpoint_path=os.path.join(wilor_root, "pretrained_models", "wilor_final.ckpt"),
        cfg_path=os.path.join(wilor_root, "pretrained_models", "model_config.yaml"),
    )
    detector = YOLO(os.path.join(wilor_root, "pretrained_models", "detector.pt"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return {
        "model": model.to(device).eval(),
        "model_cfg": model_cfg,
        "detector": detector.to(device),
        "device": device,
        "recursive_to": recursive_to,
        "ViTDetDataset": ViTDetDataset,
        "cam_crop_to_full": cam_crop_to_full,
    }


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def detect_hands(ctx: dict, img_bgr: np.ndarray) -> list[dict]:
    result = ctx["detector"](img_bgr, conf=CONF_THRESH, verbose=False)[0]
    kps_all = result.keypoints.data.cpu().numpy() if result.keypoints is not None else None
    out = []
    for i, det in enumerate(result):
        box = det.boxes.data.cpu().detach().squeeze().numpy()
        out.append(
            {
                "bbox": box[:4].tolist(),
                "conf": float(det.boxes.conf.cpu().item()),
                "is_right": float(det.boxes.cls.cpu().item()),
                "kps": None if kps_all is None else kps_all[i].tolist(),
            }
        )
    return out


def select_hands(dets: list[dict]) -> list[tuple[int, float]]:
    """Policy 'both': best right + best left.

    If the detector reports both hands on the SAME side, take the top-2
    non-overlapping detections and fit each with its DETECTED side —
    image generators really do draw two left (or two right) hands, and
    forcing an anatomical R+L prior produced wrong fits in v2p.
    """
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["conf"])
    rights = [i for i in order if dets[i]["is_right"] == 1.0]
    lefts = [i for i in order if dets[i]["is_right"] == 0.0]
    if rights and lefts:
        return [(rights[0], 1.0), (lefts[0], 0.0)]
    picked = [order[0]]
    for i in order[1:]:
        if _iou(dets[i]["bbox"], dets[picked[0]]["bbox"]) < 0.5:
            picked.append(i)
            break
    return [(i, dets[i]["is_right"]) for i in picked]


def reconstruct(ctx: dict, img_bgr: np.ndarray, det: dict, side: float) -> dict:
    """Crop + regress one detected hand (demo.py:80-102)."""
    if det["kps"] is None:
        raise RuntimeError("WiLoR detector did not return its 21 pose keypoints")
    model, model_cfg = ctx["model"], ctx["model_cfg"]
    dataset = ctx["ViTDetDataset"](
        model_cfg, img_bgr, np.stack([det["bbox"]]), np.array([side]), rescale_factor=RESCALE_FACTOR
    )
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)))
    batch = ctx["recursive_to"](batch, ctx["device"])
    with torch.no_grad():
        out = model(batch)

    # left hands are fed mirrored, so the crop-space camera's x offset flips back
    multiplier = 2 * batch["right"] - 1
    pred_cam = out["pred_cam"]
    pred_cam[:, 1] = multiplier * pred_cam[:, 1]
    focal_full = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * batch["img_size"].float().max()
    cam_t = (
        ctx["cam_crop_to_full"](
            pred_cam,
            batch["box_center"].float(),
            batch["box_size"].float(),
            batch["img_size"].float(),
            focal_full,
        )
        .detach()
        .cpu()
        .numpy()[0]
    )

    is_right = float(batch["right"][0].cpu().numpy())
    verts = out["pred_vertices"][0].detach().cpu().numpy()
    joints = out["pred_keypoints_3d"][0].detach().cpu().numpy()
    verts[:, 0] = (2 * is_right - 1) * verts[:, 0]  # undo the mirror
    joints[:, 0] = (2 * is_right - 1) * joints[:, 0]
    faces = np.asarray(model.mano.faces, dtype=np.int64)
    if is_right == 0:
        faces = faces[:, [0, 2, 1]]  # winding follows the mirror

    mano = {k: v[0].detach().cpu().numpy() for k, v in out["pred_mano_params"].items()}
    return {
        # MANO parameters — rotation matrices, RIGHT-hand (mirrored) space
        "global_orient": mano["global_orient"].reshape(1, 3, 3).astype(np.float32),
        "hand_pose": mano["hand_pose"].reshape(15, 3, 3).astype(np.float32),
        "betas": mano["betas"].reshape(10).astype(np.float32),
        # posed geometry — raw MANO frame metres (wrist is not the origin), mirror undone
        "verts": verts.astype(np.float32),
        "joints": joints.astype(np.float32),
        "faces": faces.astype(np.int32),
        # weak-perspective camera
        "cam_t": cam_t.astype(np.float64),
        "pred_cam": pred_cam[0].detach().cpu().numpy().astype(np.float64),
        "box_center": batch["box_center"][0].cpu().numpy().astype(np.float64),
        "box_size": np.float64(batch["box_size"][0].cpu().numpy()),
        "focal_full": np.float64(focal_full.item()),
        "img_w": np.int32(batch["img_size"][0, 0].item()),
        "img_h": np.int32(batch["img_size"][0, 1].item()),
        # provenance
        "is_right": np.float32(is_right),
        "det_conf": np.float32(det["conf"]),
        "det_bbox": np.asarray(det["bbox"], dtype=np.float32),
        "det_kps": np.asarray(det["kps"], dtype=np.float32),
        "det_side": np.float32(det["is_right"]),
    }


PER_HAND_KEYS = [
    "global_orient",
    "hand_pose",
    "betas",
    "verts",
    "joints",
    "faces",
    "cam_t",
    "pred_cam",
    "box_center",
    "box_size",
    "is_right",
    "det_conf",
    "det_bbox",
    "det_kps",
    "det_side",
]
SHARED_KEYS = ["focal_full", "img_w", "img_h"]


def pack(results: list[dict], dets: list[dict], sel_idx: list[int], key: str) -> dict:
    """Stack per-hand arrays on axis 0; hand i of the npz is hand_<i> of v2p."""
    out = {k: np.stack([r[k] for r in results]) for k in PER_HAND_KEYS}
    out.update({k: results[0][k] for k in SHARED_KEYS})
    out["n_hands"] = np.int32(len(results))
    out["selected_det"] = np.asarray(sel_idx, dtype=np.int32)
    out["all_det_bbox"] = np.asarray([d["bbox"] for d in dets], dtype=np.float32)
    out["all_det_conf"] = np.asarray([d["conf"] for d in dets], dtype=np.float32)
    out["all_det_side"] = np.asarray([d["is_right"] for d in dets], dtype=np.float32)
    out["sample_key"] = np.array(key)
    return out


def joint_bbox_frac(res: dict) -> float:
    """Sanity check: fraction of the 21 projected joints inside the detection box.

    Uses exactly the camera the npz claims, so a low number means the stored
    camera and the stored geometry disagree — i.e. a packing bug, not a WiLoR
    quality problem.
    """
    p = res["joints"] + res["cam_t"]
    f = float(res["focal_full"])
    u = f * p[:, 0] / p[:, 2] + float(res["img_w"]) / 2
    v = f * p[:, 1] / p[:, 2] + float(res["img_h"]) / 2
    x1, y1, x2, y2 = res["det_bbox"]
    inside = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
    return float(inside.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", default=None, help="category/sample_id")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    samples = load_manifest(cfg.manifest_path, sample_key=args.sample)
    todo = [
        s
        for s in samples
        if args.force or not os.path.exists(layout.wilor_npz(cfg.out_root, s["category"], s["sample_id"]))
    ]
    print(f"{len(todo)}/{len(samples)} samples to run", flush=True)
    if not todo:
        return

    ctx = setup_wilor(cfg.wilor_root)  # chdir's into the WiLoR repo

    n_hands = n_fail = 0
    worst = (1.0, "")
    for s in todo:
        out_path = layout.wilor_npz(cfg.out_root, s["category"], s["sample_id"])
        img = cv2.imread(s["gen_png"])
        if img is None:
            if os.path.exists(out_path):
                os.remove(out_path)
            print(f"FAIL {s['key']}: gen.png unreadable", flush=True)
            n_fail += 1
            continue
        dets = detect_hands(ctx, img)
        if not dets:
            if os.path.exists(out_path):
                os.remove(out_path)
            print(f"FAIL {s['key']}: no hand detected", flush=True)
            n_fail += 1
            continue
        sels = select_hands(dets)
        results = [reconstruct(ctx, img, dets[i], side) for i, side in sels]

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez_compressed(out_path, **pack(results, dets, [i for i, _ in sels], s["key"]))
        n_hands += len(results)

        fracs = [joint_bbox_frac(r) for r in results]
        if min(fracs) < worst[0]:
            worst = (min(fracs), s["key"])
        sides = "".join("R" if r["is_right"] else "L" for r in results)
        print(
            f"ok {s['key']} hands={sides} dets={len(dets)} "
            f"conf={[round(float(r['det_conf']), 2) for r in results]} "
            f"in_box={[round(f, 2) for f in fracs]}",
            flush=True,
        )

    print(
        f"done: {len(todo) - n_fail} samples, {n_hands} hands, {n_fail} failed; "
        f"worst joints-in-box = {worst[0]:.2f} ({worst[1]})",
        flush=True,
    )


if __name__ == "__main__":
    main()
