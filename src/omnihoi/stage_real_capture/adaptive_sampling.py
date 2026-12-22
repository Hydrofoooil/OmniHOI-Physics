"""Motion-adaptive keyframe selection by cumulative interpolation-error arc length.

Keyframes exist so that the frames *between* them can be recovered by
interpolation, so the quantity to equalize between neighbouring keyframes is the
interpolation error, not the distance travelled. For piecewise interpolation
that error scales with the second derivative of the trajectory, and equalizing
it over a budget of ``round(frame_count * sampling_ratio)`` keyframes means
placing them at equal increments of the integral of ``|second derivative|^(1/2)``
(constant-velocity transport interpolates exactly and needs no keyframes;
direction reversals and start/stop transients need many). That integral is the
"arc length" below.

Four properties of this module follow from that:

* the per-frame score is the magnitude of a discrete *second* difference, taken
  to the power 1/2, rather than a first difference (frame-to-frame motion), and
  it is measured at the keyframe spacing the budget implies, not at the frame
  scale, because content finer than that spacing cannot be recovered wherever
  the keyframes are put;
* the hand's motion enters as three physically separate channels - whole-hand
  translation in metres, whole-hand rotation in radians (from the six
  palm-rigid joints, so finger bending cannot masquerade as turning), and
  finger flexion in radians (the bend at each of the fifteen finger joints) -
  each divided by its own scale before a weighted sum, so the mixing is
  explicit rather than an accident of units. Every finger DOF is revolute, so
  all three channels are the natural unit of the motion they measure;
* the trajectories are smoothed before differencing, because second differences
  amplify the per-frame regressor jitter that dominates raw WiLoR output
  (measured high-frequency ratio 1.51 against 1.7 for pure noise);
* each hand keeps its own arc length and its own keyframes, because Stage 8
  plans each side independently; the selection is the union of the per-hand
  picks driven by one shared arc-length quantum, so a hand that is holding still
  does not pay for the other hand's keyframes.

A maximum frame gap still guarantees coverage of stretches with no motion at
all, and the returned count is exactly the requested budget.
"""

from __future__ import annotations

import math

import numpy as np

SAMPLING_MODE = "adaptive_curvature_arc_length_v2"
# v1 measured finger flexion as joint displacement in metres and picks different
# frames; the first-difference (speed) selector both replaced is older still.
# Both stay readable when loading resolved inputs written before 2026-09-05.
LEGACY_SAMPLING_MODES = ("adaptive_curvature_arc_length", "adaptive_arc_length")
SMOOTHING_WINDOW = 9
SMOOTHING_POLYORDER = 2
HAND_SIDES = ("right", "left")
# 21-joint OpenPose order (wrist, thumb..pinky, proximal->tip): the wrist plus
# the five proximal joints move rigidly with the palm, so they carry the whole
# hand's orientation without picking up finger flexion.
PALM_JOINTS = (0, 1, 5, 9, 13, 17)
# The same order read as five chains wrist -> MCP -> PIP -> DIP -> tip, which is
# what turns joint positions into the three bend angles of each finger.
FINGER_CHAINS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)
# Per-channel scales that turn each channel into the same unit before they are
# added: "one Stage 8 waypoint tolerance band of deviation". Each is that band
# for the quantity it divides - the root position band for translation, the
# root orientation band for rotation, the finger joint band for flexion.
TRANSLATION_SCALE_M = 0.005
ROTATION_SCALE_RAD = 0.05
FLEXION_SCALE_RAD = 0.05
CHANNEL_NAMES = ("translation", "rotation", "flexion")
# The weights target a 20% / 50% / 30% split of the accumulated motion,
# emphasizing changes in wrist orientation. Calibrated on
# all 380 hand-sides of the 190 GT tasks that have bundles (their gt_hands.npz
# trajectories at stencil 5); the shares are data-dependent, so these weights
# hit the split at the median side (19.2% / 48.1% / 28.9%) rather than on every
# sequence - p10..p90 spans 12-32% / 39-57% / 18-44%. The three medians cannot
# all equal their target at once because per-side medians need not sum to one.
# Divided by the scales these read as an exchange rate: one degree of palm
# rotation counts the same as 1.1 degrees of finger bend or 4.7 mm of wrist
# travel. A sweep of the whole simplex (validation 041) moves the held-out
# interpolation error by at most 12% and ranks this split 5th of 29, so the
# exact numbers matter much less than the rotation-heavy direction.
CHANNEL_WEIGHTS = (0.3731, 1.0, 0.903)


def _savgol_smooth(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Savitzky-Golay smoothing of a ``(T, D)`` trajectory along time.

    Equivalent to ``scipy.signal.savgol_filter(..., mode="interp")`` but written
    against numpy alone, because this module is imported in the WiLoR
    environment as well. The window shrinks to fit short segments and smoothing
    is skipped entirely when there is nothing to fit.
    """
    values = np.asarray(values, dtype=np.float64)
    count = values.shape[0]
    window = int(window)
    if window % 2 == 0:
        window -= 1
    window = min(window, count if count % 2 == 1 else count - 1)
    if count < 3 or window < 3:
        return values.copy()
    polyorder = max(1, min(int(polyorder), window - 1))
    half = window // 2
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    design = np.vander(offsets, polyorder + 1, increasing=True)
    fit = np.linalg.pinv(design)
    smoothed = np.empty_like(values)
    centre = fit[0]
    for column in range(values.shape[1]):
        smoothed[:, column] = np.convolve(values[:, column], centre[::-1], mode="same")
    # The convolution pads with zeros, so refit both ends: one polynomial per
    # end window, evaluated at each edge frame's true offset from that window's
    # centre (this is what "interp" edge handling means).
    for start, targets in ((0, range(half)), (count - window, range(count - half, count))):
        coefficients = fit @ values[start : start + window]
        for index in targets:
            offset = float(index - (start + half))
            basis = np.vander([offset], polyorder + 1, increasing=True)
            smoothed[index] = (basis @ coefficients)[0]
    return smoothed


def _second_difference(values: np.ndarray, stencil: int) -> np.ndarray:
    """``x[t+h] - 2x[t] + x[t-h]`` for a ``(T, ...)`` trajectory, 0 at the ends.

    The stencil ``h`` sets the time scale the curvature is measured at, and it
    must match the keyframe spacing the budget implies: twice this quantity is
    exactly the error of predicting frame ``t`` by interpolating the frames one
    keyframe-gap away on each side, which is what the selection is trying to
    equalize. Measuring at ``h = 1`` instead scores content at the frame scale,
    which a keyframe every ``h`` frames cannot resolve no matter where the
    keyframes go, and concentrating on it measurably loses to uniform spacing.
    """
    values = np.asarray(values, dtype=np.float64)
    count = values.shape[0]
    stencil = max(1, int(stencil))
    curvature = np.zeros_like(values)
    if count >= 2 * stencil + 1:
        curvature[stencil : count - stencil] = (
            values[2 * stencil :] - 2.0 * values[stencil : count - stencil] + values[: count - 2 * stencil]
        )
    return curvature


def _second_difference_norms(values: np.ndarray, stencil: int) -> np.ndarray:
    """Norm of the stencil-``h`` second difference of a ``(T, D)`` trajectory."""
    return np.linalg.norm(_second_difference(values, stencil), axis=-1)


def _palm_rotations(joints: np.ndarray) -> np.ndarray:
    """Per-frame palm orientation of a ``(T, 21, 3)`` root-relative trajectory.

    Kabsch alignment of the six palm-rigid joints onto the run's first frame.
    Only differences of these rotations are ever used, and the Frobenius norm is
    invariant under a constant rotation on either side, so the choice of
    reference frame does not affect the signal.
    """
    palm = np.asarray(joints, dtype=np.float64)[:, PALM_JOINTS, :]
    palm = palm - palm.mean(axis=1, keepdims=True)
    reference = palm[0]
    correlation = np.einsum("ij,tik->tjk", reference, palm)
    left, _, right = np.linalg.svd(correlation)
    flip = np.sign(np.linalg.det(np.einsum("tij,tkj->tik", right, left)))
    scaling = np.tile(np.eye(3), (len(palm), 1, 1))
    scaling[:, 2, 2] = flip
    return np.einsum("tji,tjk,tlk->til", right, scaling, left)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


def _joint_rotation_vectors(joints: np.ndarray) -> np.ndarray:
    """Bend at each of the 15 finger joints of a ``(T, 21, 3)`` trajectory.

    For every joint this is the minimal rotation taking the parent bone
    direction onto the child bone direction, as a rotation vector: its norm is
    the bend angle in radians and its axis separates flexion from abduction.
    One joint contributes exactly one rotation however far down the chain it
    sits, which is what makes the channel weigh knuckles and fingertips
    equally - measuring the joints' *positions* instead would weigh a knuckle
    about 6.6 times a fingertip, because rotating it sweeps every joint below
    it. The vector goes smoothly to zero for a straight joint, so there is no
    small-angle singularity to guard against.

    The bend angles do not depend on how the hand is oriented but the axes do,
    so pass joints that have already been taken into the palm frame; feeding
    camera-frame joints leaks whole-hand rotation into the result.
    """
    vectors = []
    for chain in FINGER_CHAINS:
        bones = _unit(
            np.stack(
                [joints[:, child] - joints[:, parent] for parent, child in zip(chain, chain[1:])], axis=1
            )
        )
        parent, child = bones[:, :-1], bones[:, 1:]
        axis = np.cross(parent, child)
        angle = np.arctan2(
            np.linalg.norm(axis, axis=-1), np.clip(np.sum(parent * child, axis=-1), -1.0, 1.0)
        )
        vectors.append(_unit(axis) * angle[..., None])
    return np.concatenate(vectors, axis=1)


def stencil_for_ratio(sampling_ratio: float) -> int:
    """Keyframe spacing implied by a sampling ratio, in source frames."""
    ratio = float(sampling_ratio)
    if not np.isfinite(ratio) or not 0.0 < ratio <= 1.0:
        raise ValueError(f"sampling_ratio must be in (0, 1]: {sampling_ratio}")
    return max(1, int(round(1.0 / ratio)))


def _presence_runs(present: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous ``[start, stop)`` index runs where a hand is observed."""
    runs = []
    start = None
    for index, flag in enumerate(present):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(present)))
    return runs


def hand_motion_signals(
    frames: list[dict],
    *,
    stencil: int = 1,
    smoothing_window: int = SMOOTHING_WINDOW,
    smoothing_polyorder: int = SMOOTHING_POLYORDER,
    channel_weights: tuple[float, float, float] = CHANNEL_WEIGHTS,
    hand_length_floor_m: float = 1e-3,
    box_floor_px: float = 1.0,
    return_channels: bool = False,
):
    """Per-hand, per-frame interpolation-error score from hand observations.

    ``frames[t]`` maps a side name to ``{"joints": (21, 3), "center2d": (2,),
    "size2d": float}`` plus an optional ``"root_position": (3,)`` giving the
    wrist in metres; a side missing from a frame ends its observation run.

    The score is built from three physically separate channels, each smoothed
    along time and then differenced at the keyframe spacing: whole-hand
    translation (metres), whole-hand rotation (radians, from the palm-rigid
    joints), and finger flexion (metres, what is left of the joint motion once
    the palm rotation is removed). Each is divided by its own scale so the three
    are in the same unit before the weighted sum, and the square root of that
    sum is the frame's score, so equal sums of the score mean equal
    interpolation error. Returns one non-negative array per side, zero-padded to
    the full frame count; with ``return_channels`` also the raw per-channel
    arrays in their own physical units.
    """
    count = len(frames)
    sides = []
    for frame in frames:
        for side in frame or {}:
            if side not in sides:
                sides.append(side)
    stencil = max(1, int(stencil))
    weights = [float(value) for value in channel_weights]
    if len(weights) != 3 or any(value < 0.0 for value in weights):
        raise ValueError("channel_weights must be three non-negative numbers")
    signals = {side: np.zeros(count, dtype=np.float64) for side in sides}
    channels = {side: {name: np.zeros(count, dtype=np.float64) for name in CHANNEL_NAMES} for side in sides}
    for side in sides:
        present = np.array([side in (frame or {}) for frame in frames], dtype=bool)
        for start, stop in _presence_runs(present):
            length = stop - start
            if length < 2 * max(1, int(stencil)) + 1:
                continue
            joints = np.zeros((length, 21, 3), dtype=np.float64)
            centres = np.zeros((length, 2), dtype=np.float64)
            sizes = np.zeros(length, dtype=np.float64)
            metric_roots = np.zeros((length, 3), dtype=np.float64)
            has_metric_root = True
            for offset, index in enumerate(range(start, stop)):
                observation = frames[index][side]
                raw = np.asarray(observation["joints"], dtype=np.float64)
                if raw.shape != (21, 3):
                    raise ValueError("hand joints must have shape (21, 3)")
                joints[offset] = raw - raw[0]
                centres[offset] = np.asarray(observation["center2d"], dtype=np.float64)
                sizes[offset] = float(observation["size2d"])
                root = observation.get("root_position")
                if root is None:
                    has_metric_root = False
                else:
                    metric_roots[offset] = np.asarray(root, dtype=np.float64)
            roots = metric_roots if has_metric_root else None
            joints = _savgol_smooth(
                joints.reshape(length, 63), smoothing_window, smoothing_polyorder
            ).reshape(length, 21, 3)
            centres = _savgol_smooth(centres, smoothing_window, smoothing_polyorder)
            hand_length = np.maximum(
                np.linalg.norm(joints, axis=-1).max(axis=-1), float(hand_length_floor_m)
            )
            sizes = np.maximum(sizes, float(box_floor_px))

            # Channel 1, whole-hand translation, in metres. With a metric wrist
            # position it is
            # that position; otherwise the detector box gives image-plane
            # motion, converted to metres by using the hand itself as the ruler
            # (box size in pixels spans roughly one hand length in metres).
            if roots is not None:
                roots = _savgol_smooth(roots, smoothing_window, smoothing_polyorder)
                translation = _second_difference_norms(roots, stencil)
            else:
                translation = _second_difference_norms(centres, stencil) * hand_length / sizes

            # Channel 2, whole-hand rotation, in radians. The palm orientation
            # is differenced as a matrix; for the small angles between three
            # neighbouring keyframes the Frobenius norm is sqrt(2) times the
            # angle.
            rotations = _palm_rotations(joints)
            rotation = np.linalg.norm(
                _second_difference(rotations.reshape(length, 9), stencil), axis=-1
            ) / math.sqrt(2.0)

            # Channel 3, finger flexion, in radians: the bend at each finger
            # joint. The bend *angle* is already blind to how the hand is
            # oriented, but its axis is not - it turns with the hand - so the
            # joints are taken into the palm frame first, exactly as the
            # rotation channel requires them not to be.
            angles = _joint_rotation_vectors(np.einsum("tij,tjk->tik", joints, rotations))
            flexion = np.mean(
                np.linalg.norm(
                    _second_difference(angles.reshape(length, -1), stencil).reshape(length, -1, 3), axis=-1
                ),
                axis=-1,
            )

            magnitude = (
                weights[0] * translation / TRANSLATION_SCALE_M
                + weights[1] * rotation / ROTATION_SCALE_RAD
                + weights[2] * flexion / FLEXION_SCALE_RAD
            )
            for name, values in zip(CHANNEL_NAMES, (translation, rotation, flexion)):
                channels[side][name][start:stop] = values
            if not np.isfinite(magnitude).all() or np.any(magnitude < 0.0):
                raise ValueError(f"non-finite motion score for {side} at frames [{start}, {stop})")
            signals[side][start:stop] = np.sqrt(magnitude)
    return (signals, channels) if return_channels else signals


def observations_from_proxy_frames(frames: list[dict]) -> list[dict]:
    """Convert a motion-proxy JSON ``frames`` list into observation dicts."""
    observations = []
    for frame in frames:
        observation = {}
        for side, hand in (frame.get("hands") or {}).items():
            observation[side] = {
                "joints": np.asarray(hand["joints"], dtype=np.float64),
                "center2d": np.asarray(hand["center2d"], dtype=np.float64),
                "size2d": float(hand["size2d"]),
            }
        observations.append(observation)
    return observations


def default_max_gap(sampling_ratio: float) -> int:
    return max(2, int(math.ceil(2.0 / float(sampling_ratio))))


def _validate_signals(signals: dict[str, np.ndarray]) -> tuple[dict, int]:
    if not isinstance(signals, dict):
        raise TypeError("signals must be a mapping from side name to array")
    prepared = {}
    count = None
    for side, values in signals.items():
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if count is None:
            count = len(array)
        elif len(array) != count:
            raise ValueError("per-hand signals must share one frame count")
        if not np.isfinite(array).all() or np.any(array < 0.0):
            raise ValueError(f"motion signal for {side} must be finite and >= 0")
        prepared[side] = array
    return prepared, int(count or 0)


def observed_brackets(frames: list[dict]) -> dict[str, tuple[int, int]]:
    """First and last frame each side was observed in.

    Taken from the observations, never inferred from the score array: a
    curvature score is legitimately zero wherever the motion is smooth, so a
    zero score says nothing about whether the hand was visible.
    """
    brackets: dict[str, tuple[int, int]] = {}
    for index, frame in enumerate(frames):
        for side in frame or {}:
            first, last = brackets.get(side, (index, index))
            brackets[side] = (min(first, index), max(last, index))
    return brackets


def _fallback_bracket(values: np.ndarray, count: int, stencil: int) -> tuple[int, int]:
    """Bracket guess for callers that pass no observations.

    A stencil-h second difference is undefined for the first and last h frames
    of a run, so widening the scored range by h recovers the observed range when
    the hand is moving at both ends of it; a hand that enters or leaves during
    smooth motion is bracketed late or early by up to one keyframe gap.
    """
    observed = np.flatnonzero(values > 0.0)
    if not len(observed):
        return 0, count - 1
    stencil = max(1, int(stencil))
    return (max(0, int(observed[0]) - stencil), min(count - 1, int(observed[-1]) + stencil))


def _picks_for_quantum(
    signals: dict[str, np.ndarray],
    quantum: float,
    count: int,
    stencil: int = 1,
    brackets: dict[str, tuple[int, int]] | None = None,
) -> set[int]:
    """Union of every hand's own equal-arc-length picks at one quantum.

    A shared quantum makes each hand's keyframe count proportional to its own
    total arc length, which is exactly the allocation that equalizes the
    interpolation error per segment across both hands. Each hand also keeps the
    first and last frame it was observed in, so a hand that appears midway
    through the video still brackets its own motion.
    """
    picked: set[int] = {0, count - 1}
    for side, values in signals.items():
        cumulative = np.cumsum(values)
        total = float(cumulative[-1])
        if total <= 0.0:
            continue
        first, last = (brackets or {}).get(side) or _fallback_bracket(values, count, stencil)
        picked.update((first, last))
        if quantum <= 0.0:
            picked.update(range(first, last + 1))
            continue
        # A quantum finer than one frame's worth of arc length cannot add
        # distinct picks, so cap the level count at the frame count; without
        # this a near-zero quantum expands into a level array of unbounded size.
        level_count = min(int(math.floor(total / quantum)), count)
        levels = np.arange(1, level_count + 1) * quantum
        if len(levels):
            crossings = np.searchsorted(cumulative, levels, side="left")
            picked.update(int(value) for value in np.clip(crossings, 0, count - 1))
    return picked


def _quantum_for_budget(
    signals: dict[str, np.ndarray],
    budget: int,
    count: int,
    stencil: int = 1,
    brackets: dict[str, tuple[int, int]] | None = None,
) -> float:
    """Smallest shared quantum whose union of picks fits inside ``budget``."""
    totals = [float(np.sum(values)) for values in signals.values()]
    high = max(totals) if totals else 0.0
    if high <= 0.0:
        return 0.0
    # One frame's worth of arc length for the busiest hand: any finer quantum
    # picks every frame it moved in, which is already the maximum useful.
    low = high / float(max(count, 2))
    if len(_picks_for_quantum(signals, low, count, stencil, brackets)) <= budget:
        return low
    high *= 2.0
    for _ in range(64):
        middle = 0.5 * (low + high)
        if len(_picks_for_quantum(signals, middle, count, stencil, brackets)) <= budget:
            high = middle
        else:
            low = middle
    return high


def select_frames_by_arc_length(
    signals: dict[str, np.ndarray],
    sampling_ratio: float,
    max_gap_frames: int | None = None,
    brackets: dict[str, tuple[int, int]] | None = None,
) -> np.ndarray:
    """Choose ``round(N * ratio)`` frame indices at equal interpolation error.

    ``signals`` holds one per-frame score array per hand (see
    ``hand_motion_signals``) and ``brackets`` the frames each hand was first and
    last observed in (see ``observed_brackets``), which are kept as keyframes so
    every hand brackets its own motion. The first and last frames of the video
    are always kept. Gaps
    longer than ``max_gap_frames`` are subdivided so that motionless stretches
    stay covered, and the budget is then trimmed or topped up so the returned
    count is exactly ``round(N * ratio)``. Returns strictly increasing indices.
    """
    signals, count = _validate_signals(signals)
    if count < 2:
        return np.arange(count, dtype=np.int64)
    ratio = float(sampling_ratio)
    if not np.isfinite(ratio) or not 0.0 < ratio <= 1.0:
        raise ValueError(f"sampling_ratio must be in (0, 1]: {sampling_ratio}")
    if max_gap_frames is None:
        max_gap_frames = default_max_gap(ratio)
    max_gap_frames = int(max_gap_frames)
    if max_gap_frames < 1:
        raise ValueError("max_gap_frames must be at least one")
    target_count = min(count, max(2, int(round(count * ratio))))
    # Signals are built at the stencil this ratio implies (both call sites use
    # stencil_for_ratio), and a stencil-h second difference is undefined for the
    # first and last h frames of an observation run, so the same h recovers the
    # frames each hand entered and left on.
    stencil = stencil_for_ratio(ratio)
    active = {side: values for side, values in signals.items() if float(np.sum(values)) > 0.0}

    def largest_gap(indices: list[int]) -> tuple[int, int]:
        gaps = [(right - left, left) for left, right in zip(indices, indices[1:])]
        return max(gaps)

    def arc_length_pick(budget: int) -> list[int]:
        if active:
            quantum = _quantum_for_budget(active, budget, count, stencil, brackets)
            picked = _picks_for_quantum(active, quantum, count, stencil, brackets)
        else:
            picked = set(int(value) for value in np.rint(np.linspace(0, count - 1, budget)))
            picked.update((0, count - 1))
        ordered = sorted(picked)
        while len(ordered) < budget:
            gap, left = largest_gap(ordered)
            if gap < 2:
                break
            ordered.append(left + gap // 2)
            ordered = sorted(set(ordered))
        return ordered

    def cap_gaps(ordered: list[int]) -> list[int]:
        filled = [ordered[0]]
        for left, right in zip(ordered, ordered[1:]):
            gap = right - left
            if gap > max_gap_frames:
                pieces = int(math.ceil(gap / max_gap_frames))
                for piece in range(1, pieces):
                    filled.append(left + int(round(piece * gap / pieces)))
            filled.append(right)
        return sorted(set(filled))

    # The gap cap adds frames in static stretches; shrink the arc-length budget
    # until the capped selection fits the requested count, then top up the
    # largest remaining gaps so the count is exactly round(N * ratio).
    budget = target_count
    result = cap_gaps(arc_length_pick(budget))
    for _ in range(32):
        if len(result) <= target_count or budget <= 2:
            break
        budget = max(2, budget - (len(result) - target_count))
        result = cap_gaps(arc_length_pick(budget))
    while len(result) < target_count:
        gap, left = largest_gap(result)
        if gap < 2:
            break
        result = sorted(set(result + [left + gap // 2]))
    result = np.asarray(result, dtype=np.int64)
    if result[0] != 0 or result[-1] != count - 1 or np.any(np.diff(result) < 1):
        raise RuntimeError("adaptive frame selection produced an invalid index set")
    return result


def sampling_record(
    signals: dict[str, np.ndarray],
    selected: np.ndarray,
    sampling_ratio: float,
    max_gap_frames: int,
    motion_source: str,
    *,
    channels: dict[str, dict[str, np.ndarray]] | None = None,
    channel_weights: tuple[float, float, float] = CHANNEL_WEIGHTS,
    brackets: dict[str, tuple[int, int]] | None = None,
) -> dict:
    """Serializable description of one adaptive selection for provenance."""
    signals, count = _validate_signals(signals)
    selected = np.asarray(selected, dtype=np.int64)
    stencil = stencil_for_ratio(sampling_ratio)
    gaps = np.diff(selected) if len(selected) > 1 else np.asarray([], np.int64)
    combined = np.sum(list(signals.values()), axis=0) if signals else np.zeros(count, dtype=np.float64)
    hands = {}
    for side, values in signals.items():
        observed = np.flatnonzero(values > 0.0)
        first, last = (brackets or {}).get(side) or _fallback_bracket(values, count, stencil)
        hands[side] = {
            "motion_total": float(values.sum()),
            "first_observed_frame": int(first) if len(observed) else -1,
            "last_observed_frame": int(last) if len(observed) else -1,
            "scored_frame_count": int(len(observed)),
            "selected_in_bracket": int(np.sum((selected >= first) & (selected <= last)))
            if len(observed)
            else 0,
            "motion_signal": [float(value) for value in values],
        }
        if channels and side in channels:
            # Totals in each channel's own physical unit (metres, radians,
            # metres) plus the share each contributes to the weighted sum, so a
            # run's provenance shows what actually drove the keyframe placement.
            scales = (TRANSLATION_SCALE_M, ROTATION_SCALE_RAD, FLEXION_SCALE_RAD)
            totals = {name: float(np.sum(channels[side][name])) for name in CHANNEL_NAMES}
            weighted = {
                name: weight * totals[name] / scale
                for name, weight, scale in zip(CHANNEL_NAMES, channel_weights, scales)
            }
            budget = sum(weighted.values())
            hands[side]["channel_totals"] = totals
            hands[side]["channel_shares"] = {
                name: (weighted[name] / budget if budget > 0.0 else 0.0) for name in CHANNEL_NAMES
            }
    return {
        "mode": SAMPLING_MODE,
        "sampling_ratio": float(sampling_ratio),
        "max_gap_frames": int(max_gap_frames),
        "motion_source": str(motion_source),
        "smoothing_window": int(SMOOTHING_WINDOW),
        "smoothing_polyorder": int(SMOOTHING_POLYORDER),
        "channel_names": list(CHANNEL_NAMES),
        "channel_weights": [float(value) for value in channel_weights],
        "channel_scales": {
            "translation_m": TRANSLATION_SCALE_M,
            "rotation_rad": ROTATION_SCALE_RAD,
            "flexion_rad": FLEXION_SCALE_RAD,
        },
        "source_frame_count": int(count),
        "selected_count": int(len(selected)),
        "gap_min": int(gaps.min()) if len(gaps) else 0,
        "gap_max": int(gaps.max()) if len(gaps) else 0,
        "motion_total": float(combined.sum()),
        "motion_signal": [float(value) for value in combined],
        "hands": hands,
        "selected_source_frame_indices": [int(value) for value in selected],
    }
