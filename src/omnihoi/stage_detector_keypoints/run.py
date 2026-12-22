"""Stage 2: draw Stage-1 detector keypoints on the frame images (inspection only).

  python -m omnihoi.stage_detector_keypoints.run --config configs/mine.env

Output: <OUT_ROOT>/2_detector keypoints/<category>/<sample_id>.png
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from omnihoi import layout
from omnihoi.config import load_config
from omnihoi.io.wilor_npz import load_sample_hands
from omnihoi.manifest import load_manifest

# WiLoR detector uses the common 21-joint hand order: wrist, then four joints
# along thumb, index, middle, ring and little finger.
HAND_EDGES = tuple(
    (chain[i], chain[i + 1])
    for chain in (
        (0, 1, 2, 3, 4),
        (0, 5, 6, 7, 8),
        (0, 9, 10, 11, 12),
        (0, 13, 14, 15, 16),
        (0, 17, 18, 19, 20),
    )
    for i in range(4)
)
COLOR_RIGHT = (0, 140, 255)  # BGR orange
COLOR_LEFT = (255, 150, 0)  # BGR blue
COLOR_OUTLINE = (25, 25, 25)


def draw_hand(image: np.ndarray, hand) -> None:
    if hand.det_kps is None or hand.det_kps.shape != (21, 3):
        raise ValueError(f"hand {hand.index}: expected det_kps (21,3)")
    xy = np.rint(hand.det_kps[:, :2]).astype(np.int32)
    conf = hand.det_kps[:, 2]
    color = COLOR_RIGHT if hand.is_right else COLOR_LEFT
    scale = max(image.shape[:2]) / 640.0
    line = max(2, int(round(2 * scale)))
    radius = max(3, int(round(4 * scale)))

    for a, b in HAND_EDGES:
        pa, pb = tuple(xy[a]), tuple(xy[b])
        cv2.line(image, pa, pb, COLOR_OUTLINE, line + 2, cv2.LINE_AA)
        cv2.line(image, pa, pb, color, line, cv2.LINE_AA)

    for i, point in enumerate(xy):
        p = tuple(point)
        if conf[i] >= 0.5:
            cv2.circle(image, p, radius + 2, COLOR_OUTLINE, -1, cv2.LINE_AA)
            cv2.circle(image, p, radius, color, -1, cv2.LINE_AA)
        else:
            cv2.circle(image, p, radius + 1, COLOR_OUTLINE, 2, cv2.LINE_AA)
            cv2.circle(image, p, radius, color, 1, cv2.LINE_AA)

    x1, y1, x2, y2 = np.rint(hand.det_bbox).astype(int)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, line, cv2.LINE_AA)
    side = "R" if hand.is_right else "L"
    label = f"h{hand.index} {side}"
    font_scale = max(0.45, 0.55 * scale)
    text_line = max(1, int(round(2 * scale)))
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_line)
    ty = max(th + 6, y1 - 7)
    cv2.rectangle(image, (x1, ty - th - 6), (x1 + tw + 8, ty + 3), COLOR_OUTLINE, -1)
    cv2.putText(
        image, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, text_line, cv2.LINE_AA
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    samples = load_manifest(cfg.manifest_path, sample_key=args.sample)
    written = 0

    for sample in samples:
        out_path = layout.sample_file(
            cfg.out_root, layout.STAGE_DETECTOR_KEYPOINTS, sample["category"], sample["sample_id"], ".png"
        )
        if os.path.exists(out_path) and not args.force:
            print(f"skip (exists): {sample['key']}", flush=True)
            continue
        image = cv2.imread(sample["gen_png"])
        if image is None:
            raise FileNotFoundError(sample["gen_png"])
        hands = load_sample_hands(layout.wilor_npz(cfg.out_root, sample["category"], sample["sample_id"]))
        for hand in hands:
            draw_hand(image, hand)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if not cv2.imwrite(out_path, image):
            raise RuntimeError(f"failed to write {out_path}")
        written += 1
        print(f"ok {sample['key']}: {len(hands)} hands -> {out_path}", flush=True)

    print(f"\nwritten={written}")


if __name__ == "__main__":
    main()
