"""Stage 4 [foho env]: register MANO hands in the object camera frame.

Every frame pairs the visible MANO surface with the anchored MoGe hand cloud at
shared pixels. The hand cloud is back-projected from the upstream per-frame
depth (`0_real_capture/.../moge3.npz`, consumed with s = 1, t = 0): that is the
depth map FoundationPose placed the object in, so hand and object share one
depth frame and no per-hand depth refit exists. Hand masks are the SAM 3.1
text-prompt instances written by stage_real_capture.mask_text, matched to
WiLoR detections one-to-one. The solver (stage_anchor.icp) computes one
object-distance weight vector from the robust prefit scale, then reuses it
while solving a full Sim3 across all residual-trimming rounds. It makes no
hand-object contact assumption and therefore uses the same path for every
frame.

Colours:
  photo RGB   anchored MoGe scene cloud
  green       object mesh of record.json
  orange      registered right hand
  blue        registered left hand

  python -m omnihoi.stage_hand_align.run --config configs/mine.env

Output: <OUT_ROOT>/4_MoGe_obj_hand_align/<category>/<sample_id>.glb/.npz
        <OUT_ROOT>/4_MoGe_obj_hand_align/align_report.csv
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os

import cv2
import numpy as np

from omnihoi import layout
from omnihoi.config import default_hyper_path, load_config, load_hyper
from omnihoi.io import glb_view
from omnihoi.io.record import load_record
from omnihoi.io.wilor_npz import load_sample_hands
from omnihoi.manifest import load_manifest
from omnihoi.stage_anchor.hand_cloud import build_hand_cloud
from omnihoi.stage_anchor.icp import STAGE4_REGISTRATION_METHOD, run_icp, scale_points, transform
from omnihoi.stage_moge_align.run import load_moge, moge_path
from omnihoi.stage_targets.hand_mask import (
    clip_to_box,
    drop_small_components,
    fill_small_holes,
    resolve_sam3_checkpoint,
    sam3_model_provenance,
    wrist_cut,
)

PROJECT_ROOT_OMNIHOI = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

STAGE4_SCHEMA_VERSION = 3
OBJ_COLOR_RIGHT = (1.00, 0.35, 0.05)
OBJ_COLOR_LEFT = (0.05, 0.55, 1.00)


def load_stage3_report(cfg) -> dict[str, dict]:
    path = os.path.join(layout.stage_root(cfg.out_root, layout.STAGE_MOGE_ALIGN), "align_report.csv")
    with open(path, newline="") as f:
        return {row["key"]: row for row in csv.DictReader(f)}


def text_hand_masks(
    cfg, sample: dict, hands, image_hw: tuple[int, int], hand_box_dilate_frac: float, wrist_cut_cfg: dict
):
    """Match the Stage 0 SAM 3.1 text hand instances to WiLoR detections.

    The masks come from `0_real_capture/<sample>/hand_mask_<i>.png` written by
    stage_real_capture.mask_text; Stage 4 never runs a segmenter itself.
    """
    out_dir = layout.sample_dir(
        cfg.out_root, layout.STAGE_REAL_CAPTURE, sample["category"], sample["sample_id"]
    )
    report_path = os.path.join(out_dir, "mask_text_report.json")
    if not os.path.exists(report_path):
        raise FileNotFoundError(
            f"{sample['key']}: Stage4 requires {report_path}; run Stage 0 for "
            "this frame with omnihoi.real_video.run"
        )
    report = json.load(open(report_path))
    candidates = []
    H, W = image_hw
    for row in report.get("hands", []):
        mask_path = os.path.join(out_dir, f"hand_mask_{row['index']}.png")
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (H, W):
            continue
        candidates.append(
            {"index": int(row["index"]), "box": np.asarray(row["box_xyxy"], np.float64), "mask": mask > 127}
        )
    if not candidates:
        raise RuntimeError(f"{sample['key']}: SAM3.1 text masks found no hand instances")
    # 2026-09-22: WiLoR occasionally returns two detections of the SAME side in one frame
    # (frame_000094 of taco_empty_bowl_cup_20231006_266: two "left" hands).  Every downstream stage
    # assumes one hand per side and the retargeter rejects the frame outright, so keep the most
    # confident detection of each side here, where hands are already being matched and dropped.
    keep = {}
    for hand in sorted(hands, key=lambda h: -float(h.det_conf)):
        keep.setdefault(bool(hand.is_right), int(hand.index))
    if len(keep) != len(hands):
        same_side = sorted(int(h.index) for h in hands if int(h.index) not in keep.values())
        print(
            f"  {sample['key']}: drop same-side duplicate WiLoR hands {same_side} "
            f"(keeping the most confident detection per side)",
            flush=True,
        )
        hands = [h for h in hands if int(h.index) in keep.values()]
    matched_hands = sorted(hands, key=lambda hand: -float(hand.det_conf))[: len(candidates)]
    matched_indices = {int(hand.index) for hand in matched_hands}
    dropped = sorted(int(hand.index) for hand in hands if int(hand.index) not in matched_indices)
    if dropped:
        print(
            f"  {sample['key']}: drop unmatched WiLoR hands {dropped}; "
            f"SAM3.1={len(candidates)} WiLoR={len(hands)}",
            flush=True,
        )

    def box_iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    masks, unused = {}, set(range(len(candidates)))
    for hand in matched_hands:
        det = np.asarray(hand.det_bbox, np.float64)
        det_center = (det[:2] + det[2:]) / 2.0
        best = max(
            unused,
            key=lambda i: (
                box_iou(det, candidates[i]["box"]),
                -float(
                    np.linalg.norm((candidates[i]["box"][:2] + candidates[i]["box"][2:]) / 2.0 - det_center)
                ),
            ),
        )
        unused.remove(best)
        mask = candidates[best]["mask"].astype(np.uint8)
        mask = clip_to_box(mask, hand.det_bbox, hand_box_dilate_frac)
        mask = drop_small_components(mask, 0.01)
        mask = fill_small_holes(mask, 0.01)
        if hand.det_kps is not None:
            mask = wrist_cut(
                mask, hand.det_kps, float(wrist_cut_cfg["margin_px"]), float(wrist_cut_cfg["min_conf"])
            )
        if mask.sum() == 0:
            # 2026-09-22: an empty mask after box clipping / component cleanup / wrist cut means SAM 3.1
            # segmented no hand pixels the WiLoR detection can own; drop that hand for this frame the same
            # way an unmatched hand is dropped above (the caller still fails if NO hand remains).
            print(
                f"  {sample['key']}#h{hand.index}: matched SAM3.1 hand mask empty after cleanup; "
                f"hand dropped for this frame",
                flush=True,
            )
            continue
        masks[hand.index] = mask
        print(
            f"  {sample['key']}#h{hand.index}: SAM3.1 text "
            f"mask {candidates[best]['index']} area={int(mask.sum())}",
            flush=True,
        )
    return masks


def _file_signature(path: str) -> tuple[int, int]:
    stat = os.stat(path)
    return stat.st_mtime_ns, stat.st_size


def alignment_provenance(
    cfg, sample: dict, base_scene: str, s1_path: str, hyper_path: str, mask_provenance: dict
) -> dict:
    moge_source = moge_path(cfg, sample)
    if not os.path.exists(moge_source):
        moge_source = ""
    paths = {
        "base_scene": base_scene,
        "stage1_npz": s1_path,
        "gen_png": sample["gen_png"],
        "record_json": sample["record_json"],
        "hyper_yaml": hyper_path,
        "stage4_runner": os.path.abspath(__file__),
        "stage4_registration_core": os.path.join(
            PROJECT_ROOT_OMNIHOI, "src", "omnihoi", "stage_anchor", "icp.py"
        ),
    }
    rw_dir = layout.sample_dir(
        cfg.out_root, layout.STAGE_REAL_CAPTURE, sample["category"], sample["sample_id"]
    )
    report = os.path.join(rw_dir, "mask_text_report.json")
    if os.path.exists(report):
        paths["realworld_hand_mask_report"] = report
    if os.path.isdir(rw_dir):
        for name in sorted(os.listdir(rw_dir)):
            if name.startswith("hand_mask_") and name.endswith(".png"):
                stem = os.path.splitext(name)[0]
                paths[f"realworld_{stem}"] = os.path.join(rw_dir, name)
    out = {
        "stage4_schema_version": STAGE4_SCHEMA_VERSION,
        "stage4_registration_method": STAGE4_REGISTRATION_METHOD,
        "moge_source": moge_source,
        **mask_provenance,
        **paths,
    }
    for name, path in paths.items():
        mtime_ns, size = _file_signature(path)
        out[name + "_mtime_ns"] = mtime_ns
        out[name + "_size"] = size
    if moge_source:
        mtime_ns, size = _file_signature(moge_source)
    else:
        mtime_ns, size = -1, -1
    out["moge_source_mtime_ns"] = mtime_ns
    out["moge_source_size"] = size
    return out


def alignment_is_current(path: str) -> bool:
    """A Stage 4 result is reused whenever its npz exists.

    The provenance recorded inside the npz (input paths, mtimes, SAM3
    identity, runner) is kept for the logs but is not compared: whether a
    result is stale is a judgement for the WORKLOG, and ``--force`` rebuilds.
    """
    return os.path.isfile(path) and os.path.getsize(path) > 0


def alignment_report_rows(path: str) -> list[dict]:
    """Recover report rows from a current alignment commit marker."""
    with np.load(path, allow_pickle=False) as data:
        rows = []
        for offset, hand_index in enumerate(data["hand_index"]):
            rows.append(
                {
                    "key": str(data["sample_key"].item()),
                    "hand": int(hand_index),
                    "side": "R" if bool(data["is_right"][offset]) else "L",
                    "status": "registered",
                    "stage4_schema_version": int(data["schema_version"].item()),
                    "registration_method": str(data["provenance_stage4_registration_method"].item()),
                    "hand_scale": float(data["hand_scale"][offset]),
                    "scale_source": str(data["scale_source"][offset]),
                    "weight_length_update": str(data["weight_length_update"][offset]),
                    "registration_rounds": int(data["registration_rounds"][offset]),
                    "weighted_rounds": int(data["weighted_rounds"][offset]),
                    "registration_abort": str(data["registration_abort"][offset]),
                    "rms_mm": float(data["rms_m"][offset]) * 1000.0,
                    "median_mm": float(data["median_m"][offset]) * 1000.0,
                    "coverage": float(data["coverage"][offset]),
                    "kps_median_px": float(data["kps_median_px"][offset]),
                    "n_pairs": int(data["n_pairs"][offset]),
                    "n_inliers": int(data["n_inliers"][offset]),
                    "object_weight_half_mm": float(data["object_weight_half_mm"][offset]),
                    "scale_prefit": float(data["scale_prefit"][offset]),
                    "scale_final": float(data["scale_final"][offset]),
                    "weight_min": float(data["weight_min"][offset]),
                    "weight_median": float(data["weight_median"][offset]),
                    "weight_max": float(data["weight_max"][offset]),
                    "anchor_scale": float(data["anchor_scale"][offset]),
                    "anchor_shift": float(data["anchor_shift"][offset]),
                    "anchor_band_px": int(data["anchor_band_px"][offset]),
                    "anchor_source": str(data["anchor_source"][offset]),
                }
            )
    return rows


def append_hands(base_scene: str, out_scene: str, hands: list[dict]) -> None:
    """Stage 3's scene with the registered hands added, as one GLB.

    Reading the base back rather than rebuilding it keeps Stage 3 and Stage 4
    showing literally the same cloud, which is what made the OBJ era copy the
    file before appending.
    """
    glb_view.append_scene(
        base_scene,
        out_scene,
        [
            glb_view.mesh_part(
                f"hand_{hand['index']}_{'R' if hand['is_right'] else 'L'}",
                hand["verts_cam"],
                hand["faces"],
                OBJ_COLOR_RIGHT if hand["is_right"] else OBJ_COLOR_LEFT,
            )
            for hand in hands
        ],
    )


def save_alignment(
    path: str, sample_key: str, hands: list[dict], sam_masks: dict[int, np.ndarray], provenance: dict
) -> None:
    if not hands:
        return
    masks = np.stack([sam_masks[h["index"]] for h in hands]).astype(np.uint8)
    values = {
        "schema_version": np.int32(STAGE4_SCHEMA_VERSION),
        "sample_key": np.array(sample_key),
        "frame": np.array("camera"),
        "transform_model": np.array("p_cam = R_HI @ (wrist + hand_scale * (p_hand - wrist)) + t_HI"),
        "n_hands": np.int32(len(hands)),
        "hand_index": np.asarray([h["index"] for h in hands], np.int32),
        "is_right": np.asarray([h["is_right"] for h in hands], np.uint8),
        "sam_masks": masks,
        "sam_union_mask": np.any(masks.astype(bool), axis=0).astype(np.uint8),
        "T_HI": np.stack([h["T_HI"] for h in hands]),
        "hand_scale": np.asarray([h["hand_scale"] for h in hands], np.float64),
        "scale_source": np.asarray([h["scale_source"] for h in hands]),
        "weight_length_update": np.asarray([h["weight_length_update"] for h in hands]),
        "rms_m": np.asarray([h["rms_m"] for h in hands], np.float64),
        "median_m": np.asarray([h["median_m"] for h in hands], np.float64),
        "coverage": np.asarray([h["coverage"] for h in hands], np.float64),
        "kps_median_px": np.asarray([h["kps_median_px"] for h in hands], np.float64),
        "registration_rounds": np.asarray([h["registration_rounds"] for h in hands], np.int32),
        "weighted_rounds": np.asarray([h["weighted_rounds"] for h in hands], np.int32),
        "n_pairs": np.asarray([h["n_pairs"] for h in hands], np.int32),
        "n_inliers": np.asarray([h["n_inliers"] for h in hands], np.int32),
        "object_weight_half_mm": np.asarray([h["object_weight_half_mm"] for h in hands], np.float64),
        "scale_prefit": np.asarray([h["scale_prefit"] for h in hands], np.float64),
        "scale_final": np.asarray([h["scale_final"] for h in hands], np.float64),
        "weight_min": np.asarray([h["weight_min"] for h in hands], np.float64),
        "weight_median": np.asarray([h["weight_median"] for h in hands], np.float64),
        "weight_max": np.asarray([h["weight_max"] for h in hands], np.float64),
        "weight_round_scale_in": np.stack([h["weight_trace"]["scale_in"] for h in hands]),
        "weight_round_scale_out": np.stack([h["weight_trace"]["scale_out"] for h in hands]),
        "weight_round_length_unit_m": np.stack([h["weight_trace"]["length_unit_m"] for h in hands]),
        "weight_round_min": np.stack([h["weight_trace"]["weight_min"] for h in hands]),
        "weight_round_median": np.stack([h["weight_trace"]["weight_median"] for h in hands]),
        "weight_round_max": np.stack([h["weight_trace"]["weight_max"] for h in hands]),
        "weight_round_inliers_before": np.stack([h["weight_trace"]["inliers_before"] for h in hands]),
        "weight_round_inliers_after": np.stack([h["weight_trace"]["inliers_after"] for h in hands]),
        "verts_cam": np.stack([h["verts_cam"] for h in hands]),
        "joints_cam": np.stack([h["joints_cam"] for h in hands]),
        "faces": np.stack([h["faces"] for h in hands]),
        "registration_abort": np.asarray([h["registration_abort"] or "" for h in hands]),
        "anchor_scale": np.asarray([h["anchor_scale"] for h in hands], np.float64),
        "anchor_shift": np.asarray([h["anchor_shift"] for h in hands], np.float64),
        "anchor_band_px": np.asarray([h["anchor_band_px"] for h in hands], np.int32),
        "anchor_source": np.asarray([h["anchor_source"] for h in hands]),
        "global_orient": np.stack([h["global_orient"] for h in hands]),
        "hand_pose": np.stack([h["hand_pose"] for h in hands]),
        "betas": np.stack([h["betas"] for h in hands]),
    }
    values.update({"provenance_" + key: np.asarray(value) for key, value in provenance.items()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(f, **values)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--hyper", default=default_hyper_path())
    ap.add_argument("--sample", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--no-scene",
        "--no-obj",
        dest="no_scene",
        action="store_true",
        help="skip the inspection scene GLB (old spelling --no-obj still accepted)",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    hyper = load_hyper(args.hyper)
    samples = load_manifest(cfg.manifest_path, sample_key=args.sample)
    root4 = layout.stage_root(cfg.out_root, layout.STAGE_MOGE_OBJ_HAND_ALIGN)
    os.makedirs(root4, exist_ok=True)
    report_path = os.path.join(root4, "align_report.csv")
    stage3 = load_stage3_report(cfg)

    from omnihoi.utils.sys_paths import setup_foho_third_party

    setup_foho_third_party(cfg.foho_root)
    from omnihoi.stage_targets.object_render import load_object_cam
    import torch

    # Hand masks were produced by SAM 3.1 in stage_real_capture.mask_text; the
    # same checkout/checkpoint identity is recorded here without loading it.
    mask_provenance = sam3_model_provenance(
        os.path.realpath(os.path.expanduser(cfg.sam3_root)), resolve_sam3_checkpoint(cfg.sam3_checkpoint)
    )
    rows = []
    cached_rows = []

    for s in samples:
        key = s["key"]
        base_scene = layout.sample_file(
            cfg.out_root, layout.STAGE_MOGE_ALIGN, s["category"], s["sample_id"], glb_view.GLB_SUFFIX
        )
        out_scene = layout.sample_file(
            cfg.out_root,
            layout.STAGE_MOGE_OBJ_HAND_ALIGN,
            s["category"],
            s["sample_id"],
            glb_view.GLB_SUFFIX,
        )
        out_npz = layout.stage4_npz(cfg.out_root, s["category"], s["sample_id"])
        fit = stage3.get(key)
        if fit is None or fit.get("ok") != "True" or not os.path.exists(base_scene):
            for path in (out_scene, out_npz, out_scene + ".tmp", out_npz + ".tmp"):
                if os.path.exists(path):
                    os.remove(path)
            print(f"SKIP {key}: no Stage 3 base scene", flush=True)
            rows.append({"key": key, "hand": -1, "status": "no_stage3_base"})
            continue

        s1_path = layout.wilor_npz(cfg.out_root, s["category"], s["sample_id"])
        if (
            not args.force
            and (args.no_scene or os.path.exists(out_scene))
            and alignment_is_current(out_npz)
        ):
            cached_rows.extend(alignment_report_rows(out_npz))
            print(f"skip (current): {key}", flush=True)
            continue

        hands = load_sample_hands(s1_path)
        if any(h.det_kps is None for h in hands):
            raise RuntimeError(f"{key}: Stage 1 lacks det_kps; rerun S1 first")

        # Keep sample records inside their own output directory.
        _rec_real = os.path.realpath(s["record_json"])
        _root_real = os.path.realpath(cfg.out_root)
        if not _rec_real.startswith(_root_real + os.sep):
            raise RuntimeError(
                f"{key}: manifest record_json {s['record_json']} lies outside OUT_ROOT "
                f"{cfg.out_root}; rebuild the manifest for this root before Stage 4"
            )
        rec = load_record(s["record_json"])
        H, W = rec.camera.height, rec.camera.width
        moge = load_moge(cfg, s)
        masks = text_hand_masks(
            cfg,
            s,
            hands,
            (H, W),
            hyper["targets"]["hand_mask_box_dilate_frac"],
            hyper["targets"]["wrist_cut"],
        )
        hands = [hand for hand in hands if int(hand.index) in masks]
        if not hands:
            raise RuntimeError(f"{key}: no matched hand remains for Stage4")
        bundle = {"moge_depth": moge["depth"], "moge_valid": moge["valid"]}
        for hi, mask in masks.items():
            bundle[f"M_h_{hi}"] = mask
        # the object-distance weights of the registration need the posed mesh
        obj_v, _ = load_object_cam(rec)
        aligned = []

        for hand in hands:
            cloud = build_hand_cloud(bundle, hand.index, rec.camera.K, hyper)
            if (hand.img_h, hand.img_w) != (H, W):
                raise ValueError(
                    f"{key}#h{hand.index}: WiLoR image size {hand.img_w}x{hand.img_h} != record {W}x{H}"
                )
            K_wilor = np.array(
                [
                    [hand.focal_full, 0.0, hand.img_w / 2.0],
                    [0.0, hand.focal_full, hand.img_h / 2.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            with torch.autocast("cuda", enabled=False):
                result = run_icp(
                    hand.verts,
                    hand.faces,
                    cloud,
                    K_wilor,
                    hand.cam_t,
                    (H, W),
                    hyper,
                    obj_v,
                    device=args.device,
                    scale_pivot=hand.joints[0],
                    joints=hand.joints,
                    K_kps=rec.camera.K,
                    kps_xy=hand.det_kps[:, :2],
                    kps_w=hand.det_kps[:, 2],
                )
            wrist = hand.joints[0]
            verts_cam = transform(result["T"], scale_points(hand.verts, wrist, result["hand_scale"]))
            joints_cam = transform(result["T"], scale_points(hand.joints, wrist, result["hand_scale"]))
            rms = float(result.get("rms_m", np.inf))
            median = float(result.get("median_m", np.inf))
            coverage = float(result.get("coverage", 0.0))
            kps_median_px = float(result.get("kps_median_px", np.inf))
            item = {
                "index": hand.index,
                "is_right": hand.is_right,
                "T_HI": result["T"],
                "hand_scale": result["hand_scale"],
                "scale_source": result["scale_source"],
                "weight_length_update": result["weight_length_update"],
                "registration_rounds": result["registration_rounds"],
                "weighted_rounds": result["weighted_rounds"],
                "registration_abort": result["registration_abort"],
                "n_pairs": result["n_pairs"],
                "n_inliers": result["n_inliers"],
                "object_weight_half_mm": result["object_weight_half_mm"],
                "scale_prefit": result["scale_round_a"],
                "scale_final": result["scale_round_b"],
                "weight_min": result["weight_min"],
                "weight_median": result["weight_median"],
                "weight_max": result["weight_max"],
                "weight_trace": result["weight_trace"],
                "rms_m": rms,
                "median_m": median,
                "coverage": coverage,
                "kps_median_px": kps_median_px,
                "verts_cam": verts_cam,
                "joints_cam": joints_cam,
                "faces": hand.faces,
                # the MANO parameters that were actually registered, so the
                # hand can be rebuilt from the npz alone
                "global_orient": hand.global_orient,
                "hand_pose": hand.hand_pose,
                "betas": hand.betas,
                # the cloud is the upstream depth verbatim; the anchor fields
                # stay in the npz so its schema is unchanged for readers
                "anchor_scale": 1.0,
                "anchor_shift": 0.0,
                "anchor_band_px": 0,
                "anchor_source": "upstream",
            }
            aligned.append(item)
            rows.append(
                {
                    "key": key,
                    "hand": hand.index,
                    "side": "R" if hand.is_right else "L",
                    "status": "registered",
                    "stage4_schema_version": STAGE4_SCHEMA_VERSION,
                    "registration_method": STAGE4_REGISTRATION_METHOD,
                    "hand_scale": result["hand_scale"],
                    "scale_source": result["scale_source"],
                    "weight_length_update": result["weight_length_update"],
                    "registration_rounds": result["registration_rounds"],
                    "weighted_rounds": result["weighted_rounds"],
                    "registration_abort": result["registration_abort"],
                    "rms_mm": rms * 1000,
                    "median_mm": median * 1000,
                    "coverage": coverage,
                    "kps_median_px": kps_median_px,
                    "n_pairs": result["n_pairs"],
                    "n_inliers": result["n_inliers"],
                    "n_cloud": len(cloud["points"]),
                    "object_weight_half_mm": result["object_weight_half_mm"],
                    "scale_prefit": result["scale_round_a"],
                    "scale_final": result["scale_round_b"],
                    "weight_min": result["weight_min"],
                    "weight_median": result["weight_median"],
                    "weight_max": result["weight_max"],
                    "anchor_scale": 1.0,
                    "anchor_shift": 0.0,
                    "anchor_band_px": 0,
                    "anchor_source": "upstream",
                }
            )
            print(
                f"  {key}#h{hand.index}: "
                f"{result['scale_source']} scale={result['hand_scale']:.3f} "
                f"rms={rms * 1000:.1f}mm cov={coverage:.2f} "
                f"pairs={result['n_pairs']}->{result['n_inliers']}",
                flush=True,
            )

        if not args.no_scene:
            append_hands(base_scene, out_scene, aligned)
        provenance = alignment_provenance(cfg, s, base_scene, s1_path, args.hyper, mask_provenance)
        save_alignment(out_npz, key, aligned, masks, provenance)
        print(f"ok {key}: appended {len(aligned)} hands -> {out_scene}", flush=True)

    refreshed_keys = {row["key"] for row in rows}
    manifest_keys = {sample["key"] for sample in samples}
    fields = [
        "key",
        "hand",
        "side",
        "status",
        "stage4_schema_version",
        "registration_method",
        "hand_scale",
        "scale_source",
        "weight_length_update",
        "registration_rounds",
        "weighted_rounds",
        "registration_abort",
        "rms_mm",
        "median_mm",
        "coverage",
        "kps_median_px",
        "n_pairs",
        "n_inliers",
        "n_cloud",
        "object_weight_half_mm",
        "scale_prefit",
        "scale_final",
        "weight_min",
        "weight_median",
        "weight_max",
        "anchor_scale",
        "anchor_shift",
        "anchor_band_px",
        "anchor_source",
    ]
    lock_path = report_path + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(report_path):
            with open(report_path, newline="") as f:
                merged = list(csv.DictReader(f))
        else:
            merged = []
        if not args.sample:
            merged = [row for row in merged if row.get("key") in manifest_keys]
        merged = [row for row in merged if row.get("key") not in refreshed_keys] + rows
        present = {(row.get("key"), str(row.get("hand", ""))) for row in merged}
        for row in cached_rows:
            identity = (row.get("key"), str(row.get("hand", "")))
            if identity not in present:
                merged.append(row)
                present.add(identity)
        merged.sort(key=lambda row: (row.get("key", ""), int(row.get("hand") or -1)))
        tmp_report = report_path + f".tmp.{os.getpid()}"
        try:
            with open(tmp_report, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(merged)
            os.replace(tmp_report, report_path)
        finally:
            if os.path.exists(tmp_report):
                os.remove(tmp_report)
        fcntl.flock(lock, fcntl.LOCK_UN)
    print(f"\n{len(merged)} report rows -> {report_path}")


if __name__ == "__main__":
    main()
