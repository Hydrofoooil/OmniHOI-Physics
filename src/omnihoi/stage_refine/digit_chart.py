"""A full-rank local rotation chart in MANO's rest frame.

Use the same reference flexion axes as the polyline repair. All three
rotation axes remain optimizable. For a hinge-like joint a unit chart step
expresses a larger flexion than twist, while opposition at the thumb base
is deliberately isotropic. No contact or image targets enter the chart.
"""

from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch


def digit_basis(joints, mean, factors):
    from omnihoi.stage_mano_repair.repair import (
        finger_rows,
        FINGER_NAMES,
        FINGER_CHAINS,
        POSE_MEAN_AXIS_MIN_DEG,
    )

    palm = np.cross(joints[5] - joints[0], joints[17] - joints[0])
    palm /= np.linalg.norm(palm)
    basis = np.zeros((15, 3, 3), np.float64)
    for name in FINGER_NAMES:
        chain = FINGER_CHAINS[name]
        for k, row in enumerate(finger_rows(name)):
            bone = joints[chain[k + 2]] - joints[chain[k + 1]]
            bone /= np.linalg.norm(bone)
            bend = mean[row]
            fast = np.linalg.norm(bend)
            if np.degrees(fast) >= POSE_MEAN_AXIS_MIN_DEG:
                flex = bend / fast
            else:
                flex = np.cross(palm, bone)
                flex /= np.linalg.norm(flex)
                if flex @ bend < 0:
                    flex *= -1.0
            lateral = np.cross(bone, flex)
            lateral /= np.linalg.norm(lateral)
            roll = np.cross(flex, lateral)
            free = name == "thumb" and k == 0
            two = k == 0 or (name == "thumb" and k == 1)
            # Local MRP coordinates have a factor four at the origin.
            gain = np.array([factors[0], factors[1] if two else factors[2], factors[3]])
            if free:
                basis[row] = np.eye(3) * factors[4] / 4.0
            else:
                basis[row] = np.stack([flex, lateral, roll], axis=1) * (gain / 4.0)
    if not (np.linalg.det(basis) > 1.0e-8).all():
        raise ValueError("invalid MANO basis")
    return basis


@lru_cache(maxsize=2)
@torch.no_grad()
def chart_for(mano, factors):
    ref = mano.mano.pose_mean
    eye = torch.eye(3, dtype=ref.dtype, device=ref.device).view(1, 1, 3, 3)
    _, j = mano(eye, eye.expand(1, 15, 3, 3).contiguous(), ref.new_zeros((1, 10)))
    basis = digit_basis(
        j[0].cpu().numpy().astype(np.float64),
        ref.cpu().numpy()[3:].reshape(15, 3).astype(np.float64),
        factors,
    )
    return torch.as_tensor(basis, device=ref.device, dtype=ref.dtype)
