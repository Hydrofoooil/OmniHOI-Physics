"""Numerical routines for the existing damped chain projection."""

from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation


def box_solve(matrix, rhs, lower, upper):
    """Minimize 1/2 x^T A x - b^T x in a box, A symmetric positive definite.

    A joint that is already at a physical limit cannot supply the displacement
    requested by the unconstrained normal equations. Re-solve for the other
    columns instead of accepting the error after clipping. Use a primal active
    set, and permit releasing a bound when its dual has the wrong sign.
    """
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    if np.any(lower > upper):
        raise ValueError("invalid joint interval")
    n = len(rhs)
    solution = np.linalg.solve(matrix, rhs)
    if np.all((lower <= solution) & (solution <= upper)):
        return solution
    active = np.zeros(n, np.int8)
    fixed = lower == upper
    active[fixed] = -1
    x = np.clip(np.zeros(n), lower, upper)
    for _ in range(5 * n + 10):
        free = active == 0
        goal = x.copy()
        if np.any(free):
            a = matrix[free]
            b = rhs[free] - a[:, ~free] @ x[~free]
            goal[free] = np.linalg.solve(a[:, free], b)
        high = (goal > upper) & free
        low = (goal < lower) & free
        if np.any(high | low):
            step = goal - x
            t = np.full(n, np.inf)
            t[high] = (upper[high] - x[high]) / step[high]
            t[low] = (lower[low] - x[low]) / step[low]
            i = int(np.argmin(t))
            x = np.clip(x + np.clip(t[i], 0.0, 1.0) * step, lower, upper)
            active[i] = 1 if high[i] else -1
            x[i] = upper[i] if high[i] else lower[i]
            continue
        x = goal
        dual = (matrix @ x - rhs) * active
        dual[fixed] = 0.0
        j = int(np.argmax(dual))
        if dual[j] <= 1.0e-11 * max(np.linalg.norm(rhs), 1.0e-7):
            return np.clip(x, lower, upper)
        active[j] = 0
    # Degenerate constraints can cause numerical cycling in the active set.
    # A feasible iterate can still be tested by the same geometric line search.
    return np.clip(x, lower, upper)


def tangent_add(x, delta):
    """Compose the free wrist on the right as in MuJoCo's mj_integratePos."""
    result = x + delta
    result[3:6] = (Rotation.from_rotvec(x[3:6]) * Rotation.from_rotvec(delta[3:6])).as_rotvec()
    return result
