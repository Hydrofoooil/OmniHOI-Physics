"""Stage 4 fixed-pixel object-weighted Sim3 registration.

The visible MANO surface is paired once with the per-hand anchored MoGe cloud
at shared pixels. A robust unweighted prefit fixes the registered bone-length
unit and object-distance weights ``w = exp(-k d / l_prefit)``; all weighted
rounds reuse them while solving uniform scale, rotation, and translation. This
geometry does not assume hand-object contact. ``icp.object_weight_k = 0`` (the
real-video pass 1, whose objects are far placeholders) makes every weight 1.

The prefit Sim3 replaces the weighted one when the weighted solve degenerates
(all weights underflow) or its scale leaves ``1 +- icp.max_scale_drift`` of the
prefit scale; ``registration_abort`` then says which.
"""

from __future__ import annotations

import numpy as np
import torch

from omnihoi.camera import backproject_depth, project_points
from omnihoi.render.scene import hard_depth_mask

MIN_PAIRS = 30
STAGE4_REGISTRATION_METHOD = "object_weighted_moge_fixed_pixel_sim3_v3"


def scale_points(pts: np.ndarray, pivot: np.ndarray, scale: float) -> np.ndarray:
    """Uniformly scale points about the MANO wrist, never the camera origin."""
    return pivot + float(scale) * (pts - pivot)


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def fixed_pixel_pairs(
    verts_wilor_cam: np.ndarray, faces: np.ndarray, cloud: dict, K_wilor: np.ndarray, image_hw, device
) -> tuple:
    """Pair visible WiLoR surface and MoGe points that share an image pixel.

    Cull back faces to avoid matching interior triangles visible through the open wrist.
    """
    depth, mask = hard_depth_mask(
        torch.as_tensor(verts_wilor_cam, dtype=torch.float32),
        torch.as_tensor(faces),
        K_wilor,
        image_hw,
        device=device,
        cull_backfaces=True,
    )
    depth = depth.cpu().numpy()
    mask = mask.cpu().numpy()

    uv = cloud["pixels"].astype(np.int64)
    in_bounds = (uv[:, 0] >= 0) & (uv[:, 0] < image_hw[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < image_hw[0])
    hit = np.zeros(len(uv), dtype=bool)
    hit[in_bounds] = mask[uv[in_bounds, 1], uv[in_bounds, 0]]
    coverage = float(hit.mean()) if len(hit) else 0.0
    if hit.sum() == 0:
        return None, None, coverage

    pixels = cloud["pixels"][hit]
    z_mano = depth[uv[hit, 1], uv[hit, 0]]
    mano_surface = backproject_depth(K_wilor, pixels, z_mano)
    return mano_surface, cloud["points"][hit], coverage


def object_distances(target: np.ndarray, object_verts: np.ndarray, object_faces=None) -> np.ndarray:
    """Each MoGe point's distance to the object surface, metres.

    A KD-tree over an at-most-8000-point probe bounds memory and runtime.
    """
    from scipy.spatial import cKDTree

    probe = np.asarray(object_verts, dtype=np.float64)
    if object_faces is not None:
        # True point-to-surface distances. A vertex probe overestimates
        # distances near large triangles and areas with sparse tessellation.
        import igl

        d2, _, _ = igl.point_mesh_squared_distance(
            np.ascontiguousarray(target, dtype=np.float64),
            probe,
            np.ascontiguousarray(object_faces, dtype=np.int64),
        )
        return np.sqrt(np.maximum(d2, 0.0))
    probe = probe[:: max(1, len(probe) // 8000)]
    d, _ = cKDTree(probe).query(target, k=1)
    return d


def weighted_similarity_step(src: np.ndarray, tgt: np.ndarray, weights: np.ndarray | None = None):
    """Weighted Umeyama solve for ``tgt ~= scale * R * src + t``."""
    source = np.asarray(src, dtype=np.float64)
    target = np.asarray(tgt, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < MIN_PAIRS:
        raise ValueError("weighted Sim3 points must be matching (N,3) arrays")
    values = (
        np.ones(len(source), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    )
    if values.shape != (len(source),) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("weighted Sim3 weights are invalid")
    total = float(values.sum())
    if total <= 1e-18:
        return None
    normalised = (values / total)[:, None]
    source_mean = (normalised * source).sum(0)
    target_mean = (normalised * target).sum(0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_variance = float((normalised[:, 0] * np.sum(source_centered**2, axis=1)).sum())
    if source_variance <= 1e-18:
        return None
    covariance = target_centered.T @ (normalised * source_centered)
    try:
        U, singular, Vt = np.linalg.svd(covariance)
    except np.linalg.LinAlgError:
        return None
    sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(U @ Vt) < 0:
        sign[-1] = -1.0
    rotation = U @ np.diag(sign) @ Vt
    scale = float(np.dot(singular, sign) / source_variance)
    translation = target_mean - scale * (rotation @ source_mean)
    if (
        scale <= 0
        or not np.isfinite(scale)
        or not np.isfinite(rotation).all()
        or not np.isfinite(translation).all()
    ):
        return None
    return scale, rotation, translation


def robust_weighted_similarity(
    src: np.ndarray, tgt: np.ndarray, trim_frac: float, n_rounds: int, weights: np.ndarray | None = None
) -> dict:
    """Refit weighted Sim3 while trimming only by geometric residual."""
    if not 0.0 <= float(trim_frac) < 1.0:
        raise ValueError("Sim3 trim_frac must lie in [0,1)")
    source = np.asarray(src, dtype=np.float64)
    target = np.asarray(tgt, dtype=np.float64)
    values = None if weights is None else np.asarray(weights, dtype=np.float64)
    keep = np.ones(len(source), dtype=bool)
    solution = None
    residual = np.full(len(source), np.inf, dtype=np.float64)
    abort = None
    rounds = 0
    for round_index in range(max(1, int(n_rounds))):
        if int(keep.sum()) < MIN_PAIRS:
            abort = f"round {round_index}: {int(keep.sum())} pairs"
            break
        solution = weighted_similarity_step(
            source[keep], target[keep], None if values is None else values[keep]
        )
        if solution is None:
            abort = f"round {round_index}: degenerate weighted Sim3 solve"
            break
        scale, rotation, translation = solution
        residual = np.linalg.norm(scale * (source @ rotation.T) + translation - target, axis=1)
        threshold = float(np.quantile(residual, 1.0 - float(trim_frac)))
        next_keep = residual <= threshold
        rounds = round_index + 1
        if np.array_equal(next_keep, keep):
            break
        keep = next_keep
    if solution is None:
        return {
            "solution": None,
            "rounds": rounds,
            "abort": abort,
            "inliers": keep,
            "residual": residual,
        }
    final = weighted_similarity_step(source[keep], target[keep], None if values is None else values[keep])
    if final is not None:
        solution = final
    elif abort is None:
        abort = "final weighted Sim3 inlier solve was degenerate"
    scale, rotation, translation = solution
    residual = np.linalg.norm(scale * (source @ rotation.T) + translation - target, axis=1)
    threshold = float(np.quantile(residual, 1.0 - float(trim_frac)))
    return {
        "solution": solution,
        "rounds": rounds,
        "abort": abort,
        "inliers": residual <= threshold,
        "residual": residual,
    }


def _empty_similarity_trace(n_rounds: int) -> dict:
    return {
        "scale_in": np.full(n_rounds, np.nan, dtype=np.float64),
        "scale_out": np.full(n_rounds, np.nan, dtype=np.float64),
        "length_unit_m": np.full(n_rounds, np.nan, dtype=np.float64),
        "weight_min": np.full(n_rounds, np.nan, dtype=np.float64),
        "weight_median": np.full(n_rounds, np.nan, dtype=np.float64),
        "weight_max": np.full(n_rounds, np.nan, dtype=np.float64),
        "inliers_before": np.full(n_rounds, -1, dtype=np.int64),
        "inliers_after": np.full(n_rounds, -1, dtype=np.int64),
    }


def fixed_prefit_object_weighted_similarity(
    src: np.ndarray,
    tgt: np.ndarray,
    object_distance: np.ndarray,
    index_distal_m: float,
    prefit_scale: float,
    trim_frac: float,
    n_rounds: int,
    object_weight_k: float,
) -> dict:
    """Reuse the prefit bone-length unit and object weights in every round."""
    if not 0.0 <= float(trim_frac) < 1.0:
        raise ValueError("Sim3 trim_frac must lie in [0,1)")
    rounds_requested = int(n_rounds)
    if rounds_requested <= 0:
        raise ValueError("Sim3 n_rounds must be positive")
    source = np.asarray(src, dtype=np.float64)
    target = np.asarray(tgt, dtype=np.float64)
    distance = np.asarray(object_distance, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < MIN_PAIRS:
        raise ValueError("fixed-weight Sim3 points must be matching (N,3) arrays")
    if distance.shape != (len(source),) or not np.isfinite(distance).all() or np.any(distance < 0):
        raise ValueError("fixed-weight Sim3 object distances are invalid")
    base_length = float(index_distal_m)
    scale_authority = float(prefit_scale)
    coefficient = float(object_weight_k)
    if not np.isfinite(base_length) or base_length <= 0:
        raise ValueError("fixed-weight Sim3 index-distal length must be positive")
    if not np.isfinite(scale_authority) or scale_authority <= 0:
        raise ValueError("fixed-weight Sim3 prefit scale must be positive")
    if not np.isfinite(coefficient) or coefficient < 0:
        raise ValueError("fixed-weight Sim3 coefficient is invalid")

    length_unit = max(base_length * scale_authority, 1e-9)
    weights = np.exp(-coefficient * distance / length_unit)
    trace = _empty_similarity_trace(rounds_requested)
    keep = np.ones(len(source), dtype=bool)
    residual = np.full(len(source), np.inf, dtype=np.float64)
    solution = None
    abort = None
    rounds = 0
    for round_index in range(rounds_requested):
        if int(keep.sum()) < MIN_PAIRS:
            abort = f"round {round_index}: {int(keep.sum())} pairs"
            break
        trace["scale_in"][round_index] = scale_authority
        trace["length_unit_m"][round_index] = length_unit
        trace["weight_min"][round_index] = float(weights.min())
        trace["weight_median"][round_index] = float(np.median(weights))
        trace["weight_max"][round_index] = float(weights.max())
        trace["inliers_before"][round_index] = int(keep.sum())
        candidate = weighted_similarity_step(source[keep], target[keep], weights[keep])
        if candidate is None:
            abort = f"round {round_index}: degenerate weighted Sim3 solve"
            break
        solution = candidate
        scale, rotation, translation = solution
        trace["scale_out"][round_index] = scale
        residual = np.linalg.norm(scale * (source @ rotation.T) + translation - target, axis=1)
        threshold = float(np.quantile(residual, 1.0 - float(trim_frac)))
        keep = residual <= threshold
        trace["inliers_after"][round_index] = int(keep.sum())
        rounds = round_index + 1

    return {
        "solution": solution,
        "rounds": rounds,
        "abort": abort,
        "inliers": keep,
        "residual": residual,
        "weights": weights,
        "length_unit_m": length_unit,
        "trace": trace,
    }


def compose_similarity(
    T: np.ndarray, pivot: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """Encode a camera-frame Sim3 as wrist scale plus one SE3 placement."""
    base_rotation = np.asarray(T, dtype=np.float64)[:3, :3]
    base_translation = np.asarray(T, dtype=np.float64)[:3, 3]
    wrist = np.asarray(pivot, dtype=np.float64)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation @ base_rotation
    result[:3, 3] = (
        float(scale) * (rotation @ base_translation)
        + translation
        + (float(scale) - 1.0) * (rotation @ base_rotation @ wrist)
    )
    return result


def run_sim3_registration(
    verts: np.ndarray,
    faces: np.ndarray,
    cloud: dict,
    K_wilor: np.ndarray,
    cam_t: np.ndarray,
    image_hw,
    object_verts: np.ndarray,
    trim_frac: float,
    n_rounds: int,
    object_weight_k: float,
    hyper_max_scale_drift: float = 0.0,
    device="cuda",
    scale_pivot: np.ndarray | None = None,
    joints: np.ndarray | None = None,
    K_kps: np.ndarray | None = None,
    kps_xy: np.ndarray | None = None,
    kps_w: np.ndarray | None = None,
    object_faces=None,
) -> dict:
    """Run fixed-pixel object-weighted Sim3 registration."""
    if joints is None:
        raise ValueError("Stage4 Sim3 registration requires MANO joints")
    pivot = (
        np.zeros(3, dtype=np.float64) if scale_pivot is None else np.asarray(scale_pivot, dtype=np.float64)
    )
    camera_translation = np.asarray(cam_t, dtype=np.float64)
    T_wilor = np.eye(4, dtype=np.float64)
    T_wilor[:3, 3] = camera_translation
    source, target, coverage = fixed_pixel_pairs(
        np.asarray(verts) + camera_translation, faces, cloud, K_wilor, image_hw, device
    )
    n_pairs = 0 if source is None else len(source)
    if source is None or n_pairs < MIN_PAIRS:
        return {
            "T": T_wilor,
            "hand_scale": 1.0,
            "scale_source": "none",
            "weight_length_update": "fixed_prefit_scale",
            "registration_rounds": 0,
            "weighted_rounds": 0,
            "registration_abort": f"{n_pairs} fixed-pixel pairs",
            "n_pairs": int(n_pairs),
            "n_inliers": 0,
            "coverage": coverage,
            "rms_m": float("inf"),
            "median_m": float("inf"),
            "object_weight_half_mm": float("nan"),
            "scale_round_a": float("nan"),
            "scale_round_b": float("nan"),
            "weight_min": float("nan"),
            "weight_median": float("nan"),
            "weight_max": float("nan"),
            "weight_trace": _empty_similarity_trace(max(1, int(n_rounds))),
            "kps_median_px": _kps_score(joints, pivot, 1.0, T_wilor, K_kps, kps_xy, kps_w),
        }
    prefit = robust_weighted_similarity(source, target, trim_frac, n_rounds)
    if prefit["solution"] is None:
        fit = {
            **prefit,
            "weights": np.ones(n_pairs, dtype=np.float64),
            "length_unit_m": float("nan"),
            "trace": _empty_similarity_trace(max(1, int(n_rounds))),
        }
        scale_prefit = float("nan")
        half_mm = float("nan")
    else:
        scale_prefit = float(prefit["solution"][0])
        joint_values = np.asarray(joints, dtype=np.float64)
        index_distal_m = float(np.linalg.norm(joint_values[8] - joint_values[7]))
        distances = object_distances(target, object_verts, object_faces)
        coefficient = max(float(object_weight_k), 0.0)
        fit = fixed_prefit_object_weighted_similarity(
            source, target, distances, index_distal_m, scale_prefit, trim_frac, n_rounds, coefficient
        )
        length_unit = float(fit["length_unit_m"])
        half_mm = (
            1000.0 * length_unit * float(np.log(2.0) / coefficient)
            if coefficient > 0 and np.isfinite(length_unit)
            else float("inf")
        )
    weights = fit["weights"]

    # The object-exponential weighting concentrates the fit on the few hand
    # points nearest the object.  When those are the only ones left -- a
    # motion-blurred hand, a mask that lost the palm -- the weighted solve is
    # ill-conditioned in SCALE: a small cluster can be explained at almost any
    # size by sliding the hand along the ray, and it runs away.  The UNWEIGHTED
    # robust prefit above uses every pair and does not have that failure mode.
    # Measured on E019/E020's RGBD sweeping takes, right hand, 127 frames each:
    # the prefit scale stayed inside 0.76-1.05 on every single frame while the
    # weighted refit reached 0.41-1.39 (sweeping_0) and 0.33-1.82 (sweeping_1).
    # The clean control is the LEFT hand, which is never blurred: its weighted
    # scale never left +-18 % of its own prefit in any run, so a +-30 % cap is
    # 1.7x the largest honest excursion ever observed.  Frames it catches have
    # median registration rms 30-46 mm against 8-10 mm for the rest.
    # Falling back to the prefit keeps a real depth-aligned Sim3 (same robust
    # trimmed solver, same pairs) and only gives up the contact-region emphasis.
    scale_drift_fallback = ""
    # The weighted rounds can also fail outright: with the object far from the hand every weight
    # underflows (exp(-k d / l) ~ 1e-55 on 054 task 011 frame 267, where FoundationPose had lost the
    # spoon) and the weighted solve is degenerate.  Returning the raw WiLoR placement there put the
    # hand 15 m from the camera and cost the whole trajectory (Stage 8 rejected the keyframe).  The
    # unweighted prefit on the same pairs is a real depth-aligned Sim3; use it (2026-09-20).
    if fit["solution"] is None and prefit["solution"] is not None:
        scale_drift_fallback = (
            f"weighted solve aborted ({fit['abort']}); fell back to the unweighted prefit Sim3"
        )
        fit = {
            **fit,
            "solution": prefit["solution"],
            "inliers": prefit["inliers"],
            "residual": prefit["residual"],
            "rounds": prefit["rounds"],
        }
    drift_cap = float(hyper_max_scale_drift)
    if (
        drift_cap > 0.0
        and fit["solution"] is not None
        and prefit["solution"] is not None
        and np.isfinite(scale_prefit)
        and scale_prefit > 0.0
    ):
        ratio = float(fit["solution"][0]) / scale_prefit
        if not (1.0 / (1.0 + drift_cap)) <= ratio <= (1.0 + drift_cap):
            scale_drift_fallback = (
                f"weighted scale {float(fit['solution'][0]):.3f} is {ratio:.2f}x "
                f"the robust prefit {scale_prefit:.3f} (cap {drift_cap:.2f}); "
                "fell back to the unweighted prefit Sim3"
            )
            fit = {
                **fit,
                "solution": prefit["solution"],
                "inliers": prefit["inliers"],
                "residual": prefit["residual"],
                "rounds": prefit["rounds"],
            }

    if fit["solution"] is None:
        scale = 1.0
        T_result = T_wilor
    else:
        scale, rotation, translation = fit["solution"]
        T_result = compose_similarity(T_wilor, pivot, scale, rotation, translation)
    inliers = fit["inliers"]
    retained = fit["residual"][inliers]
    return {
        "T": T_result,
        "hand_scale": float(scale),
        "scale_source": ("robust_prefit_sim3" if scale_drift_fallback else "object_weighted_moge_sim3"),
        "weight_length_update": "fixed_prefit_scale",
        "registration_rounds": int(fit["rounds"]),
        "weighted_rounds": int(fit["rounds"]),
        "registration_abort": (scale_drift_fallback or fit["abort"]),
        "n_pairs": int(n_pairs),
        "n_inliers": int(inliers.sum()),
        "coverage": coverage,
        "rms_m": (float(np.sqrt(np.mean(retained**2))) if len(retained) else float("inf")),
        "median_m": (float(np.median(retained)) if len(retained) else float("inf")),
        "object_weight_half_mm": half_mm,
        "scale_round_a": scale_prefit,
        "scale_round_b": float(scale),
        "weight_min": float(weights.min()),
        "weight_median": float(np.median(weights)),
        "weight_max": float(weights.max()),
        "weight_trace": fit["trace"],
        "kps_median_px": _kps_score(joints, pivot, scale, T_result, K_kps, kps_xy, kps_w),
    }


def _kps_score(
    joints: np.ndarray | None,
    pivot: np.ndarray,
    scale: float,
    T: np.ndarray,
    K: np.ndarray | None,
    kps_xy: np.ndarray | None,
    kps_w: np.ndarray | None,
):
    """Measure the detector keypoint residual for logging."""
    if joints is None or K is None or kps_xy is None:
        return None
    transformed = transform(T, scale_points(joints, pivot, scale))
    if np.any(transformed[:, 2] <= 1e-4):
        return float("inf")
    valid = np.ones(len(transformed), bool) if kps_w is None else kps_w > 0
    if valid.sum() < 5:
        valid = np.ones(len(transformed), bool)
    uv = project_points(K, transformed)
    return float(np.median(np.linalg.norm(uv[valid] - kps_xy[valid], axis=1)))


def run_icp(
    verts: np.ndarray,
    faces: np.ndarray,
    cloud: dict,
    K_wilor: np.ndarray,
    cam_t: np.ndarray,
    image_hw,
    hyper: dict,
    object_verts: np.ndarray,
    device="cuda",
    scale_pivot: np.ndarray | None = None,
    joints: np.ndarray | None = None,
    K_kps: np.ndarray | None = None,
    kps_xy: np.ndarray | None = None,
    kps_w: np.ndarray | None = None,
    object_faces=None,
) -> dict:
    """Solve the Stage 4 fixed-prefit-weight Sim3 registration."""
    icp = hyper["icp"]
    return run_sim3_registration(
        verts,
        faces,
        cloud,
        K_wilor,
        cam_t,
        image_hw,
        object_verts,
        trim_frac=float(icp["trim_frac"]),
        n_rounds=int(icp["rounds"]),
        object_weight_k=float(icp["object_weight_k"]),
        hyper_max_scale_drift=float(icp["max_scale_drift"]),
        device=device,
        scale_pivot=scale_pivot,
        joints=joints,
        K_kps=K_kps,
        kps_xy=kps_xy,
        kps_w=kps_w,
        object_faces=object_faces,
    )
