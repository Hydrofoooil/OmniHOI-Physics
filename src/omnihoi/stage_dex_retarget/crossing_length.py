"""Differential of the length from a surface entry to the fingertip."""

import numpy as np


def tail_jacobian(points, jacobian, first, alpha):
    """Length variation of a sampled chain, holding the entry fraction fixed.

    A skeleton bone may be rigid but the distance between two measured
    keypoints on adjacent links can change as the joint rotates.
    """
    offsets = np.diff(points[first:], axis=0)
    directions = offsets / np.maximum(np.linalg.norm(offsets, axis=1, keepdims=True), 1.0e-12)
    directions[0] *= 1.0 - alpha
    return np.einsum("kc,kcn->n", directions, np.diff(jacobian[first:], axis=0))
