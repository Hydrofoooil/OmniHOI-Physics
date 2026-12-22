"""Target hand point cloud: erode(M_h) pixels back-projected along the record
camera's K rays with the upstream MoGe depth taken verbatim (s = 1, t = 0: the
map FoundationPose placed the object in). Camera frame, metres. Never uses
MoGe's own xyz.

There is deliberately no depth-MAD rejection here. It used to drop the fingers
that extend away from the camera, which sit several MADs behind the palm yet
carry most of the depth signal registration needs.

`anchor.hand_far_cut_m` is the one exception, and it is one-sided and far
outside any real hand: points more than that distance BEHIND the cloud's own
median are dropped, nothing in front of the median is ever touched. It exists
because a motion-blurred hand gets a mask that spills onto whatever is behind
it, and with MEASURED depth those spilled pixels carry the true background
distance instead of a smoothed-over guess. Measured on E019's RGBD sweeping
take, right hand, sampled over the fast-sweep frames:

  * a clean hand cloud reaches 26 mm behind its median at p95, 77 mm at p99
    and 111 mm at p99.9 -- the whole hand is ~30-40 mm deep (p10-p90);
  * a blur-contaminated cloud reaches 126 mm at p95, with 14-21 % of its
    pixels sitting >100 mm behind the median.  That is the table.
  * eroding the mask does NOT fix it: at a 17 px kernel (36 % of the cloud
    thrown away) 3.1 % of the contaminated pixels survive, because the blur
    halo also shows through the gaps between the fingers.
  * the resulting Sim3 stretched the hand to scale 2.95 and slid it toward
    the table: registration rms 100-210 mm, wrist jumps up to 350 mm/frame.

At 0.10 m the cut removes 99.94 % of that contamination while keeping 99.5 %
of a clean frame's points. On the MoGe runs it is very nearly inert -- E017
sweeping 0.022 %, E016 hammering 0.657 %, E015 scooping 0.003 % of points
removed -- because an estimated depth map is smooth across the mask and never
produces the 15 cm step a real sensor sees. Set it to 0 to disable.
"""

from __future__ import annotations

import cv2
import numpy as np

from omnihoi.camera import backproject_depth


def build_hand_cloud(bundle: dict, hand_index: int, K: np.ndarray, hyper: dict) -> dict:
    """Points and their pixels; empty when fewer than 50 pixels survive."""
    a = hyper["anchor"]
    M_h = bundle[f"M_h_{hand_index}"].astype(bool)
    diag = float(np.sqrt(M_h.sum())) if M_h.any() else 0.0
    ke = max(3, int(a["hand_erode_frac"] * diag) | 1)
    core = cv2.erode(M_h.astype(np.uint8), np.ones((ke, ke), np.uint8)).astype(bool)
    core &= bundle["moge_valid"] > 0

    vs, us = np.nonzero(core)
    if len(us) < 50:
        return {"points": np.zeros((0, 3)), "pixels": np.zeros((0, 2))}
    z = bundle["moge_depth"][vs, us]

    # One-sided rejection of background that a blurred mask spilled onto; see
    # the module docstring for the measurement behind the default.
    far_cut = float(a["hand_far_cut_m"])
    if far_cut > 0.0:
        keep = (z - float(np.median(z))) <= far_cut
        if int(keep.sum()) >= 50:
            vs, us, z = vs[keep], us[keep], z[keep]

    uv = np.stack([us, vs], axis=1).astype(np.float64)
    return {"points": backproject_depth(K, uv, z), "pixels": uv}
