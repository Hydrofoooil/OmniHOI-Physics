"""Video branch, per-frame step (foho env): SAM 3.1 text segmentation of hands.

Every instance of `hand_prompt` (default "hand") on ONE image is kept as
hand_mask_<i>.png; the boxes/scores go to mask_text_report.json. Object masks
are NOT produced here any more: they come from the sequence-level
`mask_video_track` (stable identities across frames), and the per-frame
`mask.png` / `object_mask.png` of the contact object are written by
`pose_fp_track`.

Input: <REALIMAGE_ROOT>/<sample_id>/gen.png + prompt.json ({"hand_prompt": "hand"})
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import torch

from omnihoi import layout
from omnihoi.config import load_config
from omnihoi.stage_targets.hand_mask import build_sam3, sam3_encode


def run_text(sam, prompt: str, thresh: float = 0.5):
    """One text grounding pass; returns (masks, boxes_xyxy, scores)."""
    with torch.inference_mode(), sam.autocast():
        _, outputs = sam.model.add_prompt(
            inference_state=sam.state, frame_idx=0, text_str=prompt, output_prob_thresh=thresh
        )
    masks = np.asarray(outputs["out_binary_masks"]).astype(bool)
    boxes = np.asarray(outputs["out_boxes_xywh"]).reshape(-1, 4)
    scores = np.asarray(outputs["out_probs"]).reshape(-1)
    h = int(sam.state["orig_height"])
    w = int(sam.state["orig_width"])
    boxes_xyxy = np.stack(
        [
            boxes[:, 0] * w,
            boxes[:, 1] * h,
            (boxes[:, 0] + boxes[:, 2]) * w,
            (boxes[:, 1] + boxes[:, 3]) * h,
        ],
        axis=1,
    )
    return masks, boxes_xyxy, scores


OBJECT_DETECTION_THRESH = 0.3

# Fall back to generic prompts if the object description has no matches.
GENERIC_OBJECT_PROMPTS = (
    "object",
    "held object",
    "wooden object",
    "toy",
    "tool",
    "utensil",
    "container",
    "bottle",
    "stick",
)

# A held object touches the fingers.  A detection whose nearest pixels sit
# farther than this from the distal hand region is something else in the
# scene, so the frame is reported as ungrounded rather than reconstructed on
# the wrong object.
# A frame the strict gate refuses can be retried with a wider radius, the same
# way the object prompt falls back to generic words: the override names a
# fallback tier for frames that would otherwise have no reconstruction at all,
# and runs that use it must say so, since a looser radius admits detections a
# strict pass would have called a different object.
MAX_DISTAL_HAND_DIST_PX = float(os.environ.get("OMNIHOI_MAX_DISTAL_HAND_DIST_PX", "60.0"))


class _object_detection_gates:
    """Temporarily lower the tracker's new-object gates on ``sam.model``."""

    def __init__(self, sam, thresh: float):
        self.model = sam.model
        self.thresh = thresh

    def __enter__(self):
        self.saved = (self.model.new_det_thresh, self.model.score_threshold_detection)
        self.model.new_det_thresh = self.thresh
        self.model.score_threshold_detection = self.thresh
        return self

    def __exit__(self, *exc):
        (self.model.new_det_thresh, self.model.score_threshold_detection) = self.saved
        return False


def segment_object(
    sam,
    out_dir: str,
    sample_id: str,
    candidates: list,
    hand_union: np.ndarray,
    hand_boxes: np.ndarray,
    image_hw: tuple[int, int],
    generic: tuple = GENERIC_OBJECT_PROMPTS,
) -> dict:
    """Pick the held object with text prompts and write mask.png.

    Only the single-image branch needs this: the video branch gets identity-
    stable object masks from ``mask_video_track`` instead.  The held object
    sits at the distal end of a hand while the forearm enters from an image
    boundary, so the quarter of hand pixels farthest from every image edge is
    taken as the distal hand region and each candidate is scored by its
    distance to it plus direct hand-box overlap.  Every candidate prompt is
    run (object name, aliases, generic head noun) and all detections compete
    on that association score.
    """
    h, w = image_hw
    if hand_union.any():
        hand_y, hand_x = np.nonzero(hand_union)
        edge_depth = np.minimum.reduce([hand_x, w - 1 - hand_x, hand_y, h - 1 - hand_y])
        distal_threshold = np.quantile(edge_depth, 0.75)
        distal_hand = np.zeros((h, w), np.uint8)
        distal_hand[hand_y[edge_depth >= distal_threshold], hand_x[edge_depth >= distal_threshold]] = 1
        distal_distance = cv2.distanceTransform(1 - distal_hand, cv2.DIST_L2, 5)
    else:
        distal_distance = np.zeros((h, w), np.float32)

    def detect(prompts: list) -> list:
        with _object_detection_gates(sam, OBJECT_DETECTION_THRESH):
            return [(prompt, run_text(sam, prompt, thresh=OBJECT_DETECTION_THRESH)) for prompt in prompts]

    prompt_results = detect(list(candidates))
    tier = "named"
    if not any(len(scores) for _, (_, _, scores) in prompt_results):
        prompt_results = detect(list(generic))
        tier = "generic"
    detections = []
    for prompt, (masks, boxes, scores) in prompt_results:
        for mask, box, score in zip(masks, boxes, scores):
            area = int(mask.sum())
            if area < 200:
                continue
            distances = distal_distance[mask]
            count = min(100, len(distances))
            distal_mean = float(np.partition(distances, count - 1)[:count].mean())
            x0, y0, x1, y1 = box
            box_area = max(float((x1 - x0) * (y1 - y0)), 1.0)
            box_overlap = 0.0
            for hand_box in hand_boxes:
                hx0, hy0, hx1, hy1 = hand_box
                intersection = max(0.0, min(x1, hx1) - max(x0, hx0)) * max(0.0, min(y1, hy1) - max(y0, hy0))
                box_overlap = max(box_overlap, intersection / box_area)
            association = box_overlap - distal_mean / 200.0 + 0.05 * float(score)
            detections.append(
                (
                    {
                        "prompt": prompt,
                        "box_xyxy": box.tolist(),
                        "score": float(score),
                        "area_px": area,
                        "hand_box_overlap": round(box_overlap, 3),
                        "distal_hand_dist_px": round(distal_mean, 1),
                        "association_score": round(association, 4),
                    },
                    mask,
                )
            )
    detections.sort(key=lambda item: -item[0]["association_score"])
    if not detections:
        raise RuntimeError(
            f"{sample_id}: no object found for candidates {candidates} or generic prompts {list(generic)}"
        )

    best, best_mask = detections[0]
    if best["distal_hand_dist_px"] > MAX_DISTAL_HAND_DIST_PX:
        raise RuntimeError(
            f"{sample_id}: best detection {best['prompt']!r} sits "
            f"{best['distal_hand_dist_px']}px from the distal hand "
            f"(limit {MAX_DISTAL_HAND_DIST_PX}px); no held object grounded"
        )
    for name in ("object_mask.png", "mask.png"):
        if not cv2.imwrite(os.path.join(out_dir, name), best_mask.astype(np.uint8) * 255):
            raise RuntimeError(f"failed to write {out_dir}/{name}")
    ys, xs = np.nonzero(best_mask)
    pad = 8
    box_pad = [
        max(float(xs.min() - pad), 0.0),
        max(float(ys.min() - pad), 0.0),
        min(float(xs.max() + pad), float(w)),
        min(float(ys.max() + pad), float(h)),
    ]
    return {
        "object_source": "sam3_1_text_prompt",
        "object_prompt_tier": tier,
        "object_generic_prompts": list(generic),
        "object_detection_thresh": OBJECT_DETECTION_THRESH,
        "object_detections": [row for row, _ in detections],
        "object_selected": best,
        "box_xyxy": box_pad,
    }


def run_one(cfg, sample_id: str, shared: dict | None = None) -> None:
    """One sample; ``shared`` carries models loaded once per process."""
    sample_dir_in = os.path.join(cfg.realimage_root, sample_id)
    gen = os.path.join(sample_dir_in, "gen.png")
    prompt_json = os.path.join(sample_dir_in, "prompt.json")
    if not os.path.exists(gen):
        raise FileNotFoundError(f"missing {gen}")
    if not os.path.exists(prompt_json):
        raise FileNotFoundError(
            f'missing {prompt_json}; add {{"object_candidates": [...], "hand_prompt": "hand"}}}}'
        )
    out_dir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id)
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(out_dir):
        if name.startswith("hand_mask_") and name.endswith(".png"):
            os.remove(os.path.join(out_dir, name))

    image = cv2.imread(gen)
    h, w = image.shape[:2]
    prompt_cfg = json.load(open(prompt_json))
    hand_prompt = prompt_cfg.get("hand_prompt", "hand")
    allow_no_hand = bool(prompt_cfg.get("allow_no_hand", False))
    candidates = list(prompt_cfg["object_candidates"])

    sam = (
        shared["sam"]
        if shared and "sam" in shared
        else build_sam3(cfg.sam3_root, "cuda", cfg.sam3_checkpoint)
    )
    sam3_encode(sam, image)

    # hands: keep every instance
    hand_masks, hand_boxes, hand_scores = run_text(sam, hand_prompt)
    hand_rows = []
    for i, (mask, box, score) in enumerate(zip(hand_masks, hand_boxes, hand_scores)):
        cv2.imwrite(os.path.join(out_dir, f"hand_mask_{i}.png"), mask.astype(np.uint8) * 255)
        hand_rows.append(
            {"index": i, "box_xyxy": box.tolist(), "score": float(score), "area_px": int(mask.sum())}
        )
    hand_union = np.any(hand_masks, axis=0) if len(hand_masks) else np.zeros((h, w), bool)
    if not hand_union.any() and not allow_no_hand:
        raise RuntimeError(f"{sample_id}: no hand found by {hand_prompt!r}")

    report = {
        "hand_prompt": hand_prompt,
        "allow_no_hand": allow_no_hand,
        "hands": hand_rows,
        "object_candidates": candidates,
        "object_source": "mask_video_track",
    }
    if bool(prompt_cfg.get("segment_object", False)):
        report.update(segment_object(sam, out_dir, sample_id, candidates, hand_union, hand_boxes, (h, w)))
    with open(os.path.join(out_dir, "mask_text_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    selected = report.get("object_selected")
    print(
        f"[mask_text] {sample_id}: hands={len(hand_rows)}"
        + (
            f" object={selected['prompt']!r} score={selected['score']:.3f} area={selected['area_px']}px"
            if selected
            else " (objects come from mask_video_track)"
        ),
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", required=True, nargs="+", help="one or more sample_ids; models load once")
    args = ap.parse_args()

    cfg = load_config(args.config)
    shared = {"sam": build_sam3(cfg.sam3_root, "cuda", cfg.sam3_checkpoint)}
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
            print(f"[mask_text] FAILED {sample_id}: {error}", flush=True)
    if failures:
        raise SystemExit(
            f"[mask_text] {len(failures)}/{len(args.sample)} samples failed:\n" + "\n".join(failures)
        )


if __name__ == "__main__":
    main()
