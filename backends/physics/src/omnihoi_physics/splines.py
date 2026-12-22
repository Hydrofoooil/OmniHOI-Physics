from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


def keyframe_indices(frame_count: int, interval: int) -> IntArray:
    if frame_count < 2:
        raise ValueError("frame_count must be at least two")
    if interval < 1:
        raise ValueError("keyframe interval must be positive")
    indices = np.arange(0, frame_count, interval, dtype=np.int64)
    if indices[-1] != frame_count - 1:
        indices = np.concatenate([indices, np.asarray([frame_count - 1], dtype=np.int64)])
    if indices.size < 4:
        raise ValueError(
            f"The four-keyframe schedule needs at least 4 keyframes; got {indices.size} "
            f"from {frame_count} frames at interval {interval}"
        )
    return indices
