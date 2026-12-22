"""Read Stage 1's per-sample WiLoR result (``1_wilor_mano_camera/.../<sample>.npz``).

Semantics (verified against WiLoR's MANO wrapper):
  - verts/joints: raw MANO-frame metres (wrist is not the origin), left-hand
    x-mirror ALREADY undone
  - global_orient (1,3,3) / hand_pose (15,3,3) / betas (10): rotation-matrix
    MANO params in the RIGHT-hand (mirrored) space — NOT undone for left hands
  - cam_t: full-image weak-perspective translation under the fake intrinsics
    K_wilor = [[focal_full,0,W/2],[0,focal_full,H/2],[0,0,1]] (focal_full=12500,
    vs the sim's 733) — never mix the two without rescaling
  - legacy single-hand files named hand.npz exist in 3 samples: glob
    hand_[0-9]*.npz only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WilorHand:
    index: int  # hand index within the sample
    is_right: bool
    det_conf: float
    det_bbox: np.ndarray  # (4,) x1y1x2y2 full-image
    det_kps: np.ndarray | None  # (21,3) xy+confidence, if saved by numbered S1
    verts: np.ndarray  # (778,3) raw MANO frame, side-corrected
    joints: np.ndarray  # (21,3) raw MANO frame, side-corrected
    faces: np.ndarray  # (1538,3) winding already flipped for left hands
    cam_t: np.ndarray  # (3,) full-image translation under focal_full
    focal_full: float
    img_w: int
    img_h: int
    global_orient: np.ndarray  # (1,3,3) rotmat, right-hand space
    hand_pose: np.ndarray  # (15,3,3) rotmat, right-hand space
    betas: np.ndarray  # (10,)


def load_sample_hands(path: str) -> list[WilorHand]:
    """Read numbered stage-1's one-NPZ-per-sample format."""
    d = np.load(path)
    n = int(d["n_hands"])
    det_kps = np.asarray(d["det_kps"], dtype=np.float64) if "det_kps" in d else None
    return [
        WilorHand(
            index=i,
            is_right=bool(float(d["is_right"][i]) > 0.5),
            det_conf=float(d["det_conf"][i]),
            det_bbox=np.asarray(d["det_bbox"][i], dtype=np.float64),
            det_kps=None if det_kps is None else det_kps[i],
            verts=np.asarray(d["verts"][i], dtype=np.float64),
            joints=np.asarray(d["joints"][i], dtype=np.float64),
            faces=np.asarray(d["faces"][i], dtype=np.int64),
            cam_t=np.asarray(d["cam_t"][i], dtype=np.float64),
            focal_full=float(d["focal_full"]),
            img_w=int(d["img_w"]),
            img_h=int(d["img_h"]),
            global_orient=np.asarray(d["global_orient"][i], dtype=np.float64),
            hand_pose=np.asarray(d["hand_pose"][i], dtype=np.float64),
            betas=np.asarray(d["betas"][i], dtype=np.float64),
        )
        for i in range(n)
    ]
