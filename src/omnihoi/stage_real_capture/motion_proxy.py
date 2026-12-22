"""Per-frame hand motion proxy for adaptive keyframe sampling [wilor env].

Runs the Stage 1 WiLoR stack (YOLO hand detector + MANO regressor) on every
frame of a source video and writes one JSON with, per frame and per hand side,
the 21 MANO joints (raw MANO frame, wrist not at origin), the detector box
centre and box size in pixels, plus the derived per-hand motion signals. The
signals are provenance only: the selector recomputes them from the raw
observations below, so changing the scoring never invalidates this cache. No frame images
are written; the video is decoded sequentially so frame index ``n`` matches
the ffmpeg/cv2 decode order used by the frame extractor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from omnihoi.stage_real_capture.adaptive_sampling import SAMPLING_MODE, hand_motion_signals
from omnihoi.stage_wilor.run import detect_hands, reconstruct, select_hands, setup_wilor

SCHEMA_VERSION = 2


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--wilor-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    video_path = Path(args.video).expanduser().resolve()
    output_path = Path(args.out).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    video_sha256 = file_sha256(video_path)
    checkpoint = Path(args.wilor_root) / "pretrained_models" / "wilor_final.ckpt"
    detector = Path(args.wilor_root) / "pretrained_models" / "detector.pt"
    for path in (checkpoint, detector):
        if not path.is_file():
            raise FileNotFoundError(path)

    started = time.time()
    context = setup_wilor(args.wilor_root)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot decode video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    observations = []
    frames = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        detections = detect_hands(context, frame)
        picked = select_hands(detections) if detections else []
        observation = {}
        record = {"source_frame_index": index, "hands": {}}
        for detection_index, side in picked:
            detection = detections[detection_index]
            if detection.get("kps") is None:
                continue
            result = reconstruct(context, frame, detection, side)
            side_name = "right" if float(result["is_right"]) == 1.0 else "left"
            if side_name in observation:
                continue
            joints = np.asarray(result["joints"], np.float64)
            centre = np.asarray(result["box_center"], np.float64)
            size = float(result["box_size"])
            observation[side_name] = {"joints": joints, "center2d": centre, "size2d": size}
            record["hands"][side_name] = {
                "joints": np.round(joints, 6).tolist(),
                "center2d": np.round(centre, 3).tolist(),
                "size2d": round(size, 3),
                "det_conf": float(result["det_conf"]),
            }
        observations.append(observation)
        frames.append(record)
        index += 1
    capture.release()
    if index < 2:
        raise RuntimeError(f"video has fewer than two decodable frames: {video_path}")
    # Stored for provenance at the unit stencil; the selector recomputes
    # the signal at the stencil the sampling ratio implies.
    signals = hand_motion_signals(observations, stencil=1)
    combined = np.sum(list(signals.values()), axis=0) if signals else np.zeros(index, dtype=np.float64)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "video": {
            "path": str(video_path),
            "sha256": video_sha256,
            "frame_count": index,
            "fps": fps,
        },
        "wilor": {
            "root": str(Path(args.wilor_root).resolve()),
            "checkpoint_size": checkpoint.stat().st_size,
            "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
            "detector_size": detector.stat().st_size,
            "detector_mtime_ns": detector.stat().st_mtime_ns,
        },
        "scoring_mode": SAMPLING_MODE,
        "motion_signal": [round(float(value), 8) for value in combined],
        "motion_signals": {
            side: [round(float(value), 8) for value in values] for side, values in signals.items()
        },
        "frames_with_hands": int(sum(1 for value in observations if value)),
        "frames": frames,
        "elapsed_s": time.time() - started,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False))
    os.replace(temporary, output_path)
    print(
        f"[motion_proxy] {index} frames, {payload['frames_with_hands']} with hands, "
        f"motion total {float(combined.sum()):.3f} "
        f"({', '.join('%s %.3f' % (side, float(values.sum())) for side, values in sorted(signals.items())) or 'no hands'}), "
        f"{payload['elapsed_s']:.1f}s -> "
        f"{output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
