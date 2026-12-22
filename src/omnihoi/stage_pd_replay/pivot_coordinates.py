"""Optional CMA-ES preconditioner for a free wrist.

All proposed offsets are represented in the original coordinates before
interpolation, simulation and scoring. The optimizer alone uses centered
coordinates where changing the wrist orientation tends to preserve contact.
Only the reference trajectory and previous solution enter this transform.
"""

from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation


class WristPivot:
    def __init__(self, reference, levers, extent_m, radius_rad, amount):
        if not 0.0 <= amount <= 1.0 or extent_m <= 0.0:
            raise ValueError("pivot fraction must be in [0,1] and the translation bound positive")
        self.levers = np.asarray(levers, dtype=np.float64).reshape(-1, 3).copy()
        self.levers *= np.minimum(
            1.0, 0.12 / np.maximum(1e-12, np.linalg.norm(self.levers, axis=1, keepdims=True))
        )
        self.radius = radius_rad
        self.units = amount / extent_m
        self.base = self._turn(reference)

    def _turn(self, trial):
        rows = np.asarray(trial, dtype=np.float64).reshape(len(self.levers), -1)
        return Rotation.from_rotvec(rows[:, -3:] * self.radius).apply(self.levers)

    def __call__(self, trial):
        mapped = np.array(trial, dtype=np.float64, copy=True)
        delta = self.units * (self.base - self._turn(mapped))
        view = mapped.reshape(len(self.levers), -1)[:, -6:-3]
        view[:] = np.clip(view + delta, -1.0, 1.0)
        return mapped


def at_keyframe(trajectory, index, hands, x0, context, amount):
    if not amount:
        return lambda x: x
    assigned = trajectory.hand_object_assignment[hands]
    lever = trajectory.object_position[index, assigned] - trajectory.hand_qpos[index, hands, :3]
    if not np.isfinite(lever).all() or np.any(assigned < 0):
        raise ValueError("Wrist pivot requires a finite assigned object pose")
    return WristPivot(x0, lever, context["trans_bound"], context["rot_bound"], amount)
