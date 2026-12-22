"""Viewer convention for the inspection OBJ files.

Every numeric product — NPZ parameters, point clouds consumed by later stages,
and the OBJ/USD pairs handed to Isaac — stays in the true OpenCV camera frame,
where +Y points down. Only the OBJ files that exist purely to be opened in a
3D viewer are re-expressed in the +Y-up convention that viewer expects.

That re-expression must be a ROTATION, not a mirror. OpenCV's camera frame is
X right, Y down, Z into the scene; a Y-up viewer is X right, Y up, Z back
toward the eye. Negating Y and Z is exactly a 180 degree turn about X, which
maps one to the other, keeps determinant +1, and leaves the scene the same way
round as the photograph.

Until 2026-08-03 this negated Y alone. That is determinant -1, a reflection:
measured on the mixed-product chirality of (index MCP, pinky MCP, middle tip)
about the wrist, it reversed the sign on 104 of 104 registered hands, so every
right hand was exported as an anatomical left hand. Nothing numeric was
affected -- no consumer of the NPZs passes through here -- but the OBJ files
written before that date are mirrored and must be regenerated, not trusted.
"""

from __future__ import annotations

import numpy as np

VIEW_AXIS_SIGNS = np.array([1.0, -1.0, -1.0], dtype=np.float64)


def view_points(points: np.ndarray) -> np.ndarray:
    """Camera-frame points -> viewer frame (+Y up), by rotation."""
    return np.asarray(points, dtype=np.float64) * VIEW_AXIS_SIGNS


def view_faces(faces: np.ndarray) -> np.ndarray:
    """Triangle winding for the viewer frame.

    Kept as the counterpart of view_points so the two can never drift apart:
    winding must be reversed exactly when VIEW_AXIS_SIGNS has an odd number of
    negatives, or the viewer shades every surface inside-out. The current signs
    have two, so the original winding is correct.
    """
    faces = np.asarray(faces)
    if np.prod(VIEW_AXIS_SIGNS) < 0:
        return faces[:, [0, 2, 1]]
    return faces
