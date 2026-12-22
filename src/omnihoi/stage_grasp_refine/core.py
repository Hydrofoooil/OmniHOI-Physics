"""Formal Stage 6 grasp refinement: one block of Adam updates on theta and T_h.

Beta, hand scale and the MANO global orientation stay frozen.  The objective is
the fingerwise hand-object well (``stage_refine.losses_grasp``, each finger's
term routed to its own three MANO pose rows), self-penetration (plus
inter-hand penetration when two hands are optimised together), a fixed theta
anchor and a bone-length-normalised T_h anchor.  All distances are in units of
the hand's own index distal phalanx ``l`` measured on its Stage 5 joints.  This
module also owns the object SDF cache and the Stage 6 output writers.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from omnihoi.io import glb_view
from omnihoi.mano_layer import ManoLayer, rot6d_to_rotmat
from omnihoi.stage_pose_refine.core import COLOR_LEFT, COLOR_OBJECT, COLOR_RIGHT
from omnihoi.stage_pose_refine.provenance import file_token
from omnihoi.stage_refine.finger_gradients import routed_finger_gradient
from omnihoi.stage_refine.losses_grasp import FINGER_GRASP_STATS_OFF, finger_grasp_loss
from omnihoi.stage_refine.losses_physics import (
    FINGER_NAMES,
    FingerSurfaceQuadrature,
    ObjectSurfaceSampler,
    closed_hand_face_finger_ids,
    closed_hand_faces,
    theta_finger_masks,
)
from omnihoi.stage_refine.losses_prior import prior_losses
from omnihoi.stage_refine.losses_selfpen import InterHandPenetration, SelfPenetration
from omnihoi.stage_refine.param_state import BlockMinimum, HandState, apply_schedule, build_optimizer
from omnihoi.stage_refine.precision import full_precision_matmul


SDF_CACHE_SCHEMA = 1


def validate_hyper(hyper: dict) -> None:
    refine = hyper["refine"]
    lambdas = hyper["lambdas"]
    steps = int(refine["steps_total"])
    if steps <= 0:
        raise ValueError("refine.steps_total must be positive")
    if not 0 <= int(refine["cosine_tail_from"]) <= steps:
        raise ValueError("refine.cosine_tail_from must be in [0, steps_total]")
    for key in ("lr_Th", "lr_theta", "lr_beta", "grasp_d0_l", "grasp_lambda_attract", "grasp_lambda_pen"):
        if float(refine[key]) < 0:
            raise ValueError(f"refine.{key} must be non-negative")
    for key in (
        "grasp_sigma_c_l",
        "grasp_sigma_p_l",
        "contact_report_m",
        "sdf_voxel_m",
        "sdf_margin_m",
        "grasp_area_softness_l",
    ):
        if float(refine[key]) <= 0:
            raise ValueError(f"refine.{key} must be positive")
    for key in ("selfpen_sample_points", "object_surface_points"):
        if int(refine[key]) <= 0:
            raise ValueError(f"refine.{key} must be positive")
    for key, value in lambdas.items():
        if float(value) < 0:
            raise ValueError(f"lambdas.{key} must be non-negative")
    if float(refine.get("lr_beta", 0.0)) != 0.0 or int(refine["unlock_beta_at"]) <= steps:
        raise ValueError("grasp refinement must freeze beta")
    if str(refine["Th_rot_mode"]) not in ("free", "locked"):
        raise ValueError("refine.Th_rot_mode must be free or locked")


def hyper_for_hand_count(hyper: dict, n_hands: int) -> dict:
    """Resolve inter-hand penetration for a supported sample hand count."""
    if n_hands not in (1, 2):
        raise ValueError(f"Stage 6 supports one or two hands, got {n_hands}")
    if n_hands == 2 or not hyper["refine"]["inter_hand_penetration"]:
        return hyper
    return {
        **hyper,
        "refine": {
            **hyper["refine"],
            "inter_hand_penetration": False,
        },
    }


def resolved_config(hyper: dict, stage5_path: Path, stage5_fingerprint: str) -> dict:
    validate_hyper(hyper)
    refine = hyper["refine"]
    lambdas = hyper["lambdas"]
    T_h_frozen = refine["unlock_Th_at"] > refine["steps_total"]
    return {
        "source_stage": "formal 5_pose_refine",
        "source_stage5": str(stage5_path),
        "source_stage5_fingerprint": stage5_fingerprint,
        "steps": refine["steps_total"],
        "lr_Th": refine["lr_Th"],
        "lr_theta": refine["lr_theta"],
        "cosine_tail_from": refine["cosine_tail_from"],
        "optimised_parameters": ["theta"] if T_h_frozen else ["theta", "T_HI"],
        "frozen_parameters": (
            ["beta", "T_HI", "hand_scale", "global_orient"]
            if T_h_frozen
            else ["beta", "hand_scale", "global_orient"]
        ),
        "losses": {
            "grasp": lambdas["grasp"],
            "self_pen": lambdas["self_pen"],
            "theta_init": lambdas["theta_init"],
            "Th_reg": lambdas["Th_reg"],
            "all_image_losses": 0.0,
        },
        "numerics": {
            "forward_objective": "mean of the five finger wells",
            "theta_gradient_routing": ("each L_f/5 updates only that finger's three MANO pose rows"),
            "T_h_gradient_routing": (
                "disabled; T_h frozen" if T_h_frozen else "full weighted total with weight 1"
            ),
            "T_h_dof": ("locked" if T_h_frozen else "free rotation plus xyz camera-frame translation"),
            "T_h_regularizer": "||t - t0||^2 / l^2 + ||R - R0||_F^2",
            "T_h_translation_unit": ("per-hand formal Stage 5 index distal phalanx l"),
            "gradient_clipping": False,
        },
        "grasp": {
            "distance_unit": "per-hand formal Stage 5 index distal phalanx l",
            "repulsion_d0_l": refine["grasp_d0_l"],
            "sigma_c_l": refine["grasp_sigma_c_l"],
            "sigma_p_l": refine["grasp_sigma_p_l"],
            "lambda_attract": refine["grasp_lambda_attract"],
            "lambda_pen": refine["grasp_lambda_pen"],
            "aggregation": "mean of five finger losses",
            "attraction": (
                "lambda_attract * area_mean_pad_f((relu(phi) / sigma_c) * log1p(relu(phi) / sigma_c))"
            ),
            "repulsion": ("lambda_pen * exp(ST_hard(S_f)) * area_mean_f((relu(-phi - d0) / sigma_p)^2)"),
            "finger_area": (
                "S_f = object-surface samples inside the wrist-closed hand "
                "and nearest to an unambiguous face of finger f, times the "
                "per-sample area, over l^2; hard forward, sigmoid "
                "straight-through backward"
            ),
            "softness_l": refine["grasp_area_softness_l"],
            "object_surface_points": refine["object_surface_points"],
            "object_surface_seed": refine["object_surface_seed"],
            "contact_report_mm": refine["contact_report_m"] * 1000.0,
            "finger_order": list(FINGER_NAMES),
        },
        "self_pen": {
            "surface_samples": refine["selfpen_sample_points"],
            "sample_seed": refine["selfpen_seed"],
            "inter_hand_enabled": refine["inter_hand_penetration"],
            "combined_definition": (
                "intra-hand finger-capsule mean depth + inter-hand exp(S)*mean-depth directional mean"
                if refine["inter_hand_penetration"]
                else "intra-hand finger-capsule mean depth only"
            ),
            "inter_hand_area_normalization": ("each source hand's formal Stage 5 index distal length l^2"),
        },
        "sdf": {
            "voxel_mm": refine["sdf_voxel_m"] * 1000.0,
            "margin_mm": refine["sdf_margin_m"] * 1000.0,
            "cache_schema": SDF_CACHE_SCHEMA,
            "sign_check_role": "diagnostic only",
        },
        "obj": {
            "contents": "Object mesh + final hands only",
            "stage5_comparison_hands": False,
        },
    }


def _temp_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, value = tempfile.mkstemp(prefix=path.name + ".tmp.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    return Path(value)


def write_npz_atomic(path: Path, payload: dict) -> None:
    tmp = _temp_path(path)
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _sdf_fingerprint(sample: dict, record, voxel_m: float, margin_m: float) -> str:
    parts = [
        f"sdf_cache_schema={SDF_CACHE_SCHEMA}",
        f"voxel_m={voxel_m:.17g}",
        f"margin_m={margin_m:.17g}",
        file_token(sample["record_json"]),
        file_token(record.obj_mesh_path),
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def load_or_build_sdf(
    cache_path: Path,
    sample: dict,
    record,
    object_verts: np.ndarray,
    object_faces: np.ndarray,
    voxel_m: float,
    margin_m: float,
    device: str,
) -> tuple[dict, bool, str]:
    fingerprint = _sdf_fingerprint(sample, record, voxel_m=voxel_m, margin_m=margin_m)
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                stored = str(data["input_fingerprint"].item())
                pack = {
                    name: np.asarray(data[name])
                    for name in data.files
                    if name not in ("input_fingerprint", "cache_schema")
                }
            if stored == fingerprint and np.isfinite(pack["sdf"]).all():
                pack["sign_ok"] = bool(pack["sign_ok"])
                return pack, True, fingerprint
        except (KeyError, OSError, ValueError, TypeError):
            pass

    from omnihoi.stage_refine.sdf_grid import build_sdf_grid

    print(f"[grasp] building object SDF: {sample['key']}", flush=True)
    pack = build_sdf_grid(object_verts, object_faces, voxel_m=voxel_m, margin_m=margin_m, device=device)
    payload = {
        **pack,
        "input_fingerprint": np.asarray(fingerprint),
        "cache_schema": np.int32(SDF_CACHE_SCHEMA),
    }
    write_npz_atomic(cache_path, payload)
    pack["sign_ok"] = bool(pack["sign_ok"])
    return pack, False, fingerprint


def _theta_max_deg(state: HandState) -> float:
    with torch.no_grad():
        rotation = rot6d_to_rotmat(state.theta_6d)
        initial = rot6d_to_rotmat(state.theta_init)
        delta = rotation @ initial.transpose(-1, -2)
        cosine = (delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5
        angle = torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0))).max()
    return float(angle)


def _group_lr(optimizer: torch.optim.Adam, name: str) -> float:
    for group in optimizer.param_groups:
        if group["name"] == name:
            return float(group["lr"])
    raise KeyError(f"{name} optimizer group missing")


def _T_h_deltas(state: HandState) -> tuple[float, float]:
    current = state.T_h()
    initial_rotation = rot6d_to_rotmat(state.Th_rot6d_init).detach().cpu().numpy().astype(np.float64)
    initial_translation = state.Th_trans_init.detach().cpu().numpy().astype(np.float64)
    relative = current[:3, :3] @ initial_rotation.T
    cosine = np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
    rotation_deg = float(np.degrees(np.arccos(cosine)))
    translation_mm = float(np.linalg.norm(current[:3, 3] - initial_translation)) * 1000.0
    return translation_mm, rotation_deg


def _T_h_regularizer(state: HandState, translation_unit_m: float) -> torch.Tensor:
    if not np.isfinite(translation_unit_m) or translation_unit_m <= 0.0:
        raise ValueError(f"T_h regularizer needs a positive bone length, got {translation_unit_m}")
    rotation = state.rotation()
    rotation_init = rot6d_to_rotmat(state.Th_rot6d_init)
    translation_delta = (state.Th_trans - state.Th_trans_init) / translation_unit_m
    return (translation_delta**2).sum() + ((rotation - rotation_init) ** 2).sum()


def _record(
    step: int,
    hand,
    optimizer,
    values: dict,
    stats: dict,
    hyper: dict,
    state: HandState,
    grasp_enabled: bool,
    distances_m: dict,
) -> dict:
    lambdas = hyper["lambdas"]
    grasp_raw = float(values["grasp"].detach())
    self_pen_raw = float(values["self_pen"].detach())
    intra_self_pen_raw = float(values.get("intra_self_pen", values["self_pen"]).detach())
    inter_hand_pen_raw = float(values.get("inter_hand_pen", values["self_pen"].new_zeros(())).detach())
    theta_raw = float(values["theta_init"].detach())
    Th_reg_raw = float(values["Th_reg"].detach())
    T_trans_delta_mm, T_rot_delta_deg = _T_h_deltas(state)
    T_trans_delta_l = T_trans_delta_mm / (distances_m["index_distal_m"] * 1000.0)
    row = {
        "step": int(step),
        "hand": int(hand.index),
        "side": "R" if hand.is_right else "L",
        "total": (
            lambdas["grasp"] * grasp_raw
            + lambdas["self_pen"] * self_pen_raw
            + lambdas["theta_init"] * theta_raw
            + lambdas["Th_reg"] * Th_reg_raw
        ),
        "grasp": grasp_raw,
        "weighted_grasp": lambdas["grasp"] * grasp_raw,
        "grasp_attract": float(stats["grasp_attract"]),
        "grasp_attract_scaled": float(stats["grasp_attract_scaled"]),
        "grasp_repel": float(stats["grasp_repel"]),
        "grasp_s_pen": float(stats["grasp_s_pen"]),
        "grasp_exp_s_pen": float(stats["grasp_exp_s_pen"]),
        "grasp_pen_area_cm2": float(stats["grasp_pen_area_cm2"]),
        "grasp_cross_area_cm2": float(stats["grasp_cross_area_cm2"]),
        "grasp_n_object_inside_finger": int(stats["grasp_n_object_inside_finger"]),
        "grasp_n_finger_inside": int(stats["grasp_n_finger_inside"]),
        "grasp_finger_surface_cm2": float(stats["grasp_finger_surface_cm2"]),
        "grasp_repel_weight": float(stats["grasp_repel_weight"]),
        "grasp_repel_scaled": float(stats["grasp_repel_scaled"]),
        "self_pen": self_pen_raw,
        "weighted_self_pen": lambdas["self_pen"] * self_pen_raw,
        "intra_self_pen": intra_self_pen_raw,
        "weighted_intra_self_pen": (lambdas["self_pen"] * intra_self_pen_raw),
        "inter_hand_pen": inter_hand_pen_raw,
        "weighted_inter_hand_pen": (lambdas["self_pen"] * inter_hand_pen_raw),
        "theta_init": theta_raw,
        "weighted_theta_init": lambdas["theta_init"] * theta_raw,
        "Th_reg": Th_reg_raw,
        "weighted_Th_reg": lambdas["Th_reg"] * Th_reg_raw,
        "grasp_enabled": int(grasp_enabled),
        "n_pad_samples": sum(int(stats[f"finger_{name}_n_pad_points"]) for name in FINGER_NAMES),
        "index_distal_mm": distances_m["index_distal_m"] * 1000.0,
        "grasp_area_ref_m2": distances_m["area_ref_m2"],
        "grasp_area_ref_cm2": distances_m["area_ref_m2"] * 1e4,
        "grasp_d0_mm": distances_m["d0_m"] * 1000.0,
        "grasp_sigma_c_mm": distances_m["sigma_c_m"] * 1000.0,
        "grasp_sigma_p_mm": distances_m["sigma_p_m"] * 1000.0,
        "grasp_area_softness_mm": (distances_m["area_softness_m"] * 1000.0),
        "grasp_pad_near_frac": float(stats["grasp_pad_near_frac"]),
        "grasp_n_pad_near": int(stats["grasp_n_pad_near"]),
        "grasp_inside_frac": float(stats["grasp_inside_frac"]),
        "grasp_max_pen_mm": float(stats["grasp_max_pen_mm"]),
        "grasp_over_d0_mm": float(stats["grasp_over_d0_mm"]),
        "grasp_median_pad_phi_mm": float(stats["grasp_median_pad_phi_mm"]),
        "max_selfpen_mm": float(stats["max_selfpen_mm"]),
        "n_selfpen": int(stats["n_selfpen"]),
        "max_intra_selfpen_mm": float(stats.get("max_intra_selfpen_mm", stats["max_selfpen_mm"])),
        "n_intra_selfpen": int(stats.get("n_intra_selfpen", stats["n_selfpen"])),
        "max_inter_hand_pen_mm": float(stats.get("max_inter_hand_pen_mm", 0.0)),
        "inter_hand_pen_area_cm2": float(stats.get("inter_hand_pen_area_cm2", 0.0)),
        "n_inter_hand_pen": int(stats.get("n_inter_hand_pen", 0)),
        "a_in_b_area_cm2": float(stats.get("a_in_b_area_cm2", 0.0)),
        "b_in_a_area_cm2": float(stats.get("b_in_a_area_cm2", 0.0)),
        "n_a_in_b": int(stats.get("n_a_in_b", 0)),
        "n_b_in_a": int(stats.get("n_b_in_a", 0)),
        "a_in_b_mean_depth_mm": float(stats.get("a_in_b_mean_depth_mm", 0.0)),
        "b_in_a_mean_depth_mm": float(stats.get("b_in_a_mean_depth_mm", 0.0)),
        "a_in_b_scaled_area": float(stats.get("a_in_b_scaled_area", 0.0)),
        "b_in_a_scaled_area": float(stats.get("b_in_a_scaled_area", 0.0)),
        "a_in_b_exp_area": float(stats.get("a_in_b_exp_area", 1.0)),
        "b_in_a_exp_area": float(stats.get("b_in_a_exp_area", 1.0)),
        "a_in_b_loss_mm": float(stats.get("a_in_b_loss_mm", 0.0)),
        "b_in_a_loss_mm": float(stats.get("b_in_a_loss_mm", 0.0)),
        "theta_max_deg": _theta_max_deg(state),
        "T_trans_delta_mm": T_trans_delta_mm,
        "T_trans_delta_l": T_trans_delta_l,
        "T_rot_delta_deg": T_rot_delta_deg,
        "lr_Th": _group_lr(optimizer, "Th"),
        "lr_theta": _group_lr(optimizer, "theta"),
    }
    for name in FINGER_NAMES:
        for field in (
            "loss",
            "attract",
            "attract_scaled",
            "repel",
            "area_cm2",
            "cross_area_cm2",
            "cross_n_points",
            "scaled_area",
            "exp_area",
            "repel_scaled",
            "surface_cm2",
            "inside_frac",
            "near_frac",
            "mean_pen_mm",
            "max_pen_mm",
            "n_points",
            "n_pad_points",
        ):
            key = f"finger_{name}_{field}"
            row[key] = stats[key]
    return row


def _isolated_theta_gradient(
    finger_losses: torch.Tensor,
    base_loss: torch.Tensor,
    theta: torch.Tensor,
    masks: torch.Tensor,
    grasp_weight: float,
    retain_graph: bool = False,
    verts: torch.Tensor | None = None,
    coupled: bool = False,
) -> torch.Tensor:
    """Five row-isolated finger gradients plus the shared base gradient.

    With ``verts`` (the routed vertices the finger losses were built from) the
    five per-finger backward passes collapse into one batched VJP through MANO,
    see ``stage_refine.finger_gradients``; the two-hand path, whose finger
    losses also depend on the other hand, runs one backward per finger.
    """
    if finger_losses.shape != (len(FINGER_NAMES),):
        raise ValueError(f"finger_losses must have shape ({len(FINGER_NAMES)},), got {finger_losses.shape}")
    if masks.shape != (len(FINGER_NAMES), theta.shape[0], 1):
        raise ValueError(f"unexpected theta mask shape {masks.shape}")

    finger_gradient = torch.zeros_like(theta)
    if grasp_weight != 0.0 and finger_losses.requires_grad:
        if coupled:
            # Take the exact gradient of the mean in Eq. grasp. An adjacent
            # finger can affect the same triangle through MANO skinning.
            (finger_gradient,) = torch.autograd.grad(
                grasp_weight * finger_losses.mean(), theta, retain_graph=True
            )
        elif verts is not None:
            weights = [grasp_weight / len(FINGER_NAMES)] * len(FINGER_NAMES)
            finger_gradient = routed_finger_gradient(
                finger_losses, weights, verts, theta, masks, retain_graph=True
            )
        else:
            for finger, loss_f in enumerate(finger_losses):
                (grad_f,) = torch.autograd.grad(
                    grasp_weight * loss_f / len(FINGER_NAMES), theta, retain_graph=True
                )
                finger_gradient.add_(grad_f * masks[finger])

    base_gradient = torch.zeros_like(theta)
    if base_loss.requires_grad:
        (base_gradient,) = torch.autograd.grad(base_loss, theta, retain_graph=retain_graph)
    return finger_gradient + base_gradient


def _T_h_gradients(
    total: torch.Tensor, state: HandState, weight: float, retain_graph: bool = True
) -> dict[str, torch.Tensor]:
    named = (("Th_rot6d", state.Th_rot6d), ("Th_trans", state.Th_trans))
    active = [(name, parameter) for name, parameter in named if parameter.requires_grad]
    if not active:
        return {}
    gradients = torch.autograd.grad(
        weight * total, [parameter for _, parameter in active], retain_graph=retain_graph, allow_unused=True
    )
    return {
        name: torch.zeros_like(parameter) if gradient is None else gradient
        for (name, parameter), gradient in zip(active, gradients)
    }


def _distances(stage5_joints: np.ndarray, refine: dict, hand_index: int) -> dict:
    """Per-hand length unit ``l``: the index distal phalanx on the Stage 5 joints
    (OpenPose-21 joints 7 = DIP, 8 = tip).  Rigid placement cancels in the
    difference, so ``l`` carries the hand's frozen shape and registered scale."""
    index_distal_m = float(np.linalg.norm(stage5_joints[8] - stage5_joints[7]))
    if not np.isfinite(index_distal_m) or index_distal_m <= 0:
        raise RuntimeError(f"h{hand_index}: invalid index distal length {index_distal_m}")
    # a_f is dimensionless within exp(). Express the enclosed surface
    # area in squared distal-length units by default. The optional scales
    # use the same penetration distance unit as the energy in Eq. grasp.
    unit = refine.get("grasp_area_unit", "distal")
    sigma = float(refine["grasp_sigma_p_l"]) * index_distal_m
    area_unit = {"distal": index_distal_m**2, "distal_sigma": index_distal_m * sigma, "sigma": sigma**2}[
        unit
    ]
    return {
        "index_distal_m": index_distal_m,
        "area_ref_m2": area_unit,
        "d0_m": float(refine["grasp_d0_l"]) * index_distal_m,
        "sigma_c_m": float(refine["grasp_sigma_c_l"]) * index_distal_m,
        "sigma_p_m": float(refine["grasp_sigma_p_l"]) * index_distal_m,
        "area_softness_m": (float(refine["grasp_area_softness_l"]) * index_distal_m),
    }


def _grasp_terms(
    verts,
    quadrature,
    sdf_pack,
    sdf_t,
    distances_m,
    refine,
    object_surface_sampler,
    closed_faces,
    closed_face_fingers,
):
    return finger_grasp_loss(
        verts,
        quadrature,
        sdf_pack,
        sdf_t,
        d0_m=distances_m["d0_m"],
        sigma_c_m=distances_m["sigma_c_m"],
        sigma_p_m=distances_m["sigma_p_m"],
        lambda_attract=float(refine["grasp_lambda_attract"]),
        lambda_pen=float(refine["grasp_lambda_pen"]),
        area_ref_m2=distances_m["area_ref_m2"],
        contact_report_m=float(refine["contact_report_m"]),
        area_softness_m=distances_m["area_softness_m"],
        object_surface_sampler=object_surface_sampler,
        closed_faces=closed_faces,
        closed_face_finger_ids=closed_face_fingers,
    )


def _backward_scale(total: torch.Tensor) -> float:
    """Condition extreme exp(area) gradients before squaring in Adam.

    A common positive scalar preserves the descent direction, including
    the ratio of attraction, penetration and priors. The energy itself and
    the best-iterate test are unscaled. Leave normal updates untouched.
    """
    value = abs(float(total.detach()))
    return 1.0 if value <= 1.0e9 else 1.0e9 / value


def _optimise_hand(
    hand,
    slot: int,
    stage5: dict,
    mano: ManoLayer,
    sdf_pack: dict,
    object_surface_sampler: ObjectSurfaceSampler | None,
    hyper: dict,
    cfg,
    device: str,
):
    theta_prior = (
        np.asarray(stage5["stage6_theta_prior_6d"][slot]) if "stage6_theta_prior_6d" in stage5 else None
    )
    T_prior = np.asarray(stage5["stage6_T_HI_prior"][slot]) if "stage6_T_HI_prior" in stage5 else None
    state = HandState(
        hand,
        np.asarray(stage5["T_HI"][slot]),
        mano,
        device=device,
        hand_scale=float(stage5["hand_scale"][slot]),
        theta_6d_init=np.asarray(stage5["theta_6d"][slot]),
        betas_init=np.asarray(stage5["betas"][slot]),
        theta_6d_prior=theta_prior,
        T_HI_prior=T_prior,
    )
    if not np.array_equal(state.faces.detach().cpu().numpy(), stage5["faces"][slot]):
        raise RuntimeError(f"h{hand.index}: Stage 5 face topology changed")

    with torch.no_grad():
        initial_verts, _ = state()
        init_error_mm = (
            float(np.max(np.abs(initial_verts.detach().cpu().numpy() - stage5["verts_cam"][slot]))) * 1000.0
        )
        saved_global = np.asarray(stage5["global_orient"][slot])
        global_error = float(np.max(np.abs(state.global_orient.detach().cpu().numpy()[0] - saved_global)))
    if init_error_mm > 0.1 or global_error != 0.0:
        raise RuntimeError(
            f"h{hand.index}: rebuilt Stage 5 mismatch "
            f"(verts {init_error_mm:.4f} mm, global {global_error:.3e})"
        )

    refine = hyper["refine"]
    distances_m = _distances(np.asarray(stage5["joints_cam"][slot], np.float64), refine, hand.index)
    index_distal_m = distances_m["index_distal_m"]
    if refine.get("surface_quadrature", False):
        from omnihoi.stage_refine.quadrature import FingerQuadrature

        quadrature = FingerQuadrature(
            state.faces,
            cfg.mano_data_dir,
            device,
            full_chain=refine.get("surface_quadrature") == "chain",
            rule=refine.get("surface_rule", "interior"),
        )
    else:
        quadrature = FingerSurfaceQuadrature(state.faces.cpu(), cfg.mano_data_dir)
    hand_closed_faces = closed_hand_faces(state.faces, device)
    hand_closed_face_fingers = closed_hand_face_finger_ids(state.faces, cfg.mano_data_dir, device)
    if refine.get("surface_quadrature") == "chain":
        hand_closed_face_fingers[: len(state.faces)] = quadrature.face_digit
    theta_masks = theta_finger_masks(device, state.theta_6d.dtype)
    sdf_t = torch.as_tensor(
        sdf_pack.get("_device_sdf", sdf_pack["sdf"]), dtype=torch.float32, device=device
    )
    grasp_enabled = bool(hyper["lambdas"]["grasp"] > 0)

    selfpen = None
    if hyper["lambdas"]["self_pen"] > 0:
        selfpen = SelfPenetration(
            state.faces,
            cfg.mano_data_dir,
            n_points=int(refine["selfpen_sample_points"]),
            seed=int(refine["selfpen_seed"]),
            radius_scale=refine.get("selfpen_radius_scale", 1.0),
            tail_fraction=refine.get("selfpen_tail_fraction", 0.0),
            geometry=refine.get("selfpen_geometry", "capsule"),
        ).to(device)
    optimizer = build_optimizer(state, hyper)
    best = BlockMinimum(hyper, optimizer)

    T0 = state.T_h().copy()
    beta0 = state.betas.detach().cpu().numpy().copy()
    global0 = state.global_orient.detach().cpu().numpy().copy()
    scale0 = float(state.hand_scale)

    last_geometry: dict = {}

    def evaluate():
        verts, joints = state.routed(1.0, 0.0, 1.0)
        last_geometry["verts"] = verts
        zero = state.theta_6d.new_zeros(())
        if grasp_enabled:
            grasp, finger_losses, grasp_stats = _grasp_terms(
                verts,
                quadrature,
                sdf_pack,
                sdf_t,
                distances_m,
                refine,
                object_surface_sampler,
                hand_closed_faces,
                hand_closed_face_fingers,
            )
        else:
            grasp = zero
            finger_losses = state.theta_6d.new_zeros(len(FINGER_NAMES))
            grasp_stats = dict(FINGER_GRASP_STATS_OFF)
        if selfpen is not None:
            self_pen, selfpen_stats = selfpen(verts, joints)
        else:
            self_pen = zero
            selfpen_stats = {"max_selfpen_mm": 0.0, "n_selfpen": 0}
        priors = prior_losses(state, hyper)
        theta_init = priors["theta_init"]
        Th_reg = _T_h_regularizer(state, index_distal_m)
        total = (
            hyper["lambdas"]["grasp"] * grasp
            + hyper["lambdas"]["self_pen"] * self_pen
            + hyper["lambdas"]["theta_init"] * theta_init
            + hyper["lambdas"]["Th_reg"] * Th_reg
        )
        base_loss = hyper["lambdas"]["self_pen"] * self_pen + hyper["lambdas"]["theta_init"] * theta_init
        values = {
            "grasp": grasp,
            "self_pen": self_pen,
            "theta_init": theta_init,
            "Th_reg": Th_reg,
        }
        return (total, finger_losses, base_loss, values, {**grasp_stats, **selfpen_stats})

    with torch.no_grad():
        initial_total = evaluate()[0]

    rows = []
    steps = int(refine["steps_total"])
    for update in range(steps):
        apply_schedule(optimizer, state, update, hyper)
        optimizer.zero_grad(set_to_none=True)
        total, finger_losses, base_loss, values, stats = evaluate()
        best.observe(total)
        if not torch.isfinite(total):
            raise RuntimeError(f"h{hand.index}: non-finite objective before update {update + 1}")
        rows.append(
            _record(update, hand, optimizer, values, stats, hyper, state, grasp_enabled, distances_m)
        )
        scale = _backward_scale(total)
        if scale != 1.0:
            finger_losses = finger_losses * scale
            base_loss = base_loss * scale
        T_h_grads = _T_h_gradients(
            total if scale == 1.0 else total * scale, state, float(hyper["routing"]["total"]["T_h"])
        )
        state.theta_6d.grad = _isolated_theta_gradient(
            finger_losses,
            base_loss,
            state.theta_6d,
            theta_masks,
            float(hyper["lambdas"]["grasp"]),
            verts=last_geometry.get("verts"),
            coupled=hyper["refine"].get("coupled_grasp", False),
        )
        for name, gradient in T_h_grads.items():
            getattr(state, name).grad = gradient
        gradients = [state.theta_6d.grad, *T_h_grads.values()]
        if not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise RuntimeError(
                f"h{hand.index}: non-finite theta/T_h gradient "
                f"before update {update + 1}, total={float(total.detach())}"
            )
        optimizer.step()

    with torch.no_grad():
        total, _, _, values, stats = evaluate()
        if best.rollback(total):
            total, _, _, values, stats = evaluate()
        if not torch.isfinite(total):
            raise RuntimeError(f"h{hand.index}: non-finite final objective")
        rows.append(
            _record(steps, hand, optimizer, values, stats, hyper, state, grasp_enabled, distances_m)
        )
        final_verts, final_joints = state()
        final_pose = rot6d_to_rotmat(state.theta_6d)

    T_final = state.T_h()
    T_delta = float(np.max(np.abs(T_final - T0)))
    T_trans_delta_mm, T_rot_delta_deg = _T_h_deltas(state)
    T_trans_delta_l = T_trans_delta_mm / (index_distal_m * 1000.0)
    beta_delta = float(np.max(np.abs(state.betas.detach().cpu().numpy() - beta0)))
    global_delta = float(np.max(np.abs(state.global_orient.detach().cpu().numpy() - global0)))
    scale_delta = abs(float(state.hand_scale) - scale0)
    if any(value != 0.0 for value in (beta_delta, global_delta, scale_delta)):
        raise RuntimeError(
            f"h{hand.index}: frozen state changed "
            f"(beta={beta_delta:.3e}, global={global_delta:.3e}, "
            f"scale={scale_delta:.3e})"
        )

    result = {
        "hand_index": int(hand.index),
        "stage5_slot": int(slot),
        "is_right": bool(hand.is_right),
        "grasp_enabled": grasp_enabled,
        "n_pad_samples": sum(int(stats[f"finger_{name}_n_pad_points"]) for name in FINGER_NAMES),
        "finger_area_cm2": np.asarray(
            [stats[f"finger_{name}_area_cm2"] for name in FINGER_NAMES], np.float64
        ),
        "finger_cross_area_cm2": np.asarray(
            [stats[f"finger_{name}_cross_area_cm2"] for name in FINGER_NAMES], np.float64
        ),
        "finger_mean_pen_mm": np.asarray(
            [stats[f"finger_{name}_mean_pen_mm"] for name in FINGER_NAMES], np.float64
        ),
        "finger_max_pen_mm": np.asarray(
            [stats[f"finger_{name}_max_pen_mm"] for name in FINGER_NAMES], np.float64
        ),
        "intra_self_pen": float(values["self_pen"].detach()),
        "inter_hand_pen": 0.0,
        "max_intra_selfpen_mm": float(stats["max_selfpen_mm"]),
        "n_intra_selfpen": int(stats["n_selfpen"]),
        "max_inter_hand_pen_mm": 0.0,
        "inter_hand_pen_area_cm2": 0.0,
        "n_inter_hand_pen": 0,
        "a_in_b_area_cm2": 0.0,
        "b_in_a_area_cm2": 0.0,
        "n_a_in_b": 0,
        "n_b_in_a": 0,
        "a_in_b_mean_depth_mm": 0.0,
        "b_in_a_mean_depth_mm": 0.0,
        "a_in_b_scaled_area": 0.0,
        "b_in_a_scaled_area": 0.0,
        "a_in_b_exp_area": 1.0,
        "b_in_a_exp_area": 1.0,
        "a_in_b_loss_mm": 0.0,
        "b_in_a_loss_mm": 0.0,
        "index_distal_m": distances_m["index_distal_m"],
        "grasp_area_ref_m2": distances_m["area_ref_m2"],
        "grasp_d0_m": distances_m["d0_m"],
        "grasp_sigma_c_m": distances_m["sigma_c_m"],
        "grasp_sigma_p_m": distances_m["sigma_p_m"],
        "grasp_area_softness_m": distances_m["area_softness_m"],
        "initial_total": float(initial_total),
        "init_rebuild_max_mm": init_error_mm,
        "T_delta": T_delta,
        "T_trans_delta_mm": T_trans_delta_mm,
        "T_trans_delta_l": T_trans_delta_l,
        "T_rot_delta_deg": T_rot_delta_deg,
        "beta_delta": beta_delta,
        "global_delta": global_delta,
        "scale_delta": scale_delta,
        "verts_cam": final_verts.detach().cpu().numpy().astype(np.float64),
        "joints_cam": final_joints.detach().cpu().numpy().astype(np.float64),
        "theta_6d": state.theta_6d.detach().cpu().numpy().astype(np.float64),
        "hand_pose": final_pose.detach().cpu().numpy().astype(np.float64),
        "betas": state.betas.detach().cpu().numpy().astype(np.float64),
        "global_orient": state.global_orient.detach().cpu().numpy()[0].astype(np.float64),
        "T_HI": T_final.astype(np.float64),
        "stage5_T_HI": np.asarray(stage5["T_HI"][slot], np.float64).copy(),
        "hand_scale": float(stage5["hand_scale"][slot]),
        "faces": state.faces.detach().cpu().numpy().astype(np.int64),
    }
    return rows, result


def _prepare_joint_hand(
    hand, slot: int, stage5: dict, mano: ManoLayer, sdf_pack: dict, hyper: dict, cfg, device: str
) -> dict:
    theta_prior = (
        np.asarray(stage5["stage6_theta_prior_6d"][slot]) if "stage6_theta_prior_6d" in stage5 else None
    )
    T_prior = np.asarray(stage5["stage6_T_HI_prior"][slot]) if "stage6_T_HI_prior" in stage5 else None
    state = HandState(
        hand,
        np.asarray(stage5["T_HI"][slot]),
        mano,
        device=device,
        hand_scale=float(stage5["hand_scale"][slot]),
        theta_6d_init=np.asarray(stage5["theta_6d"][slot]),
        betas_init=np.asarray(stage5["betas"][slot]),
        theta_6d_prior=theta_prior,
        T_HI_prior=T_prior,
    )
    if not np.array_equal(state.faces.detach().cpu().numpy(), stage5["faces"][slot]):
        raise RuntimeError(f"h{hand.index}: Stage 5 face topology changed")

    with torch.no_grad():
        initial_verts, _ = state()
        init_error_mm = (
            float(np.max(np.abs(initial_verts.detach().cpu().numpy() - stage5["verts_cam"][slot]))) * 1000.0
        )
        saved_global = np.asarray(stage5["global_orient"][slot])
        global_error = float(np.max(np.abs(state.global_orient.detach().cpu().numpy()[0] - saved_global)))
    if init_error_mm > 0.1 or global_error != 0.0:
        raise RuntimeError(
            f"h{hand.index}: rebuilt Stage 5 mismatch "
            f"(verts {init_error_mm:.4f} mm, global {global_error:.3e})"
        )

    refine = hyper["refine"]
    distances_m = _distances(np.asarray(stage5["joints_cam"][slot], np.float64), refine, hand.index)
    if refine.get("surface_quadrature", False):
        from omnihoi.stage_refine.quadrature import FingerQuadrature

        quadrature = FingerQuadrature(
            state.faces,
            cfg.mano_data_dir,
            device,
            full_chain=refine.get("surface_quadrature") == "chain",
            rule=refine.get("surface_rule", "interior"),
        )
    else:
        quadrature = FingerSurfaceQuadrature(state.faces.cpu(), cfg.mano_data_dir)
    closed_faces = closed_hand_faces(state.faces, device)
    closed_face_fingers = closed_hand_face_finger_ids(state.faces, cfg.mano_data_dir, device)
    if refine.get("surface_quadrature") == "chain":
        closed_face_fingers[: len(state.faces)] = quadrature.face_digit
    selfpen = (
        SelfPenetration(
            state.faces,
            cfg.mano_data_dir,
            n_points=int(refine["selfpen_sample_points"]),
            seed=int(refine["selfpen_seed"]),
            radius_scale=refine.get("selfpen_radius_scale", 1.0),
            tail_fraction=refine.get("selfpen_tail_fraction", 0.0),
            geometry=refine.get("selfpen_geometry", "capsule"),
        ).to(device)
        if hyper["lambdas"]["self_pen"] > 0
        else None
    )
    return {
        "hand": hand,
        "slot": slot,
        "state": state,
        "distances_m": distances_m,
        "quadrature": quadrature,
        "closed_faces": closed_faces,
        "closed_face_fingers": closed_face_fingers,
        "theta_masks": theta_finger_masks(device, state.theta_6d.dtype),
        "sdf_t": torch.as_tensor(
            sdf_pack.get("_device_sdf", sdf_pack["sdf"]), dtype=torch.float32, device=device
        ),
        "grasp_enabled": bool(hyper["lambdas"]["grasp"] > 0),
        "selfpen": selfpen,
        "optimizer": build_optimizer(state, hyper),
        "T0": state.T_h().copy(),
        "beta0": state.betas.detach().cpu().numpy().copy(),
        "global0": state.global_orient.detach().cpu().numpy().copy(),
        "scale0": float(state.hand_scale),
        "init_error_mm": init_error_mm,
    }


def _evaluate_joint_hands(
    contexts: list[dict],
    inter_hand: InterHandPenetration,
    object_surface_sampler: ObjectSurfaceSampler | None,
    sdf_pack: dict,
    hyper: dict,
):
    refine = hyper["refine"]
    geometries = [context["state"].routed(1.0, 0.0, 1.0) for context in contexts]
    inter_pen, inter_stats = inter_hand(geometries[0][0], geometries[1][0])
    evaluations = []
    for context, (verts, joints) in zip(contexts, geometries):
        state = context["state"]
        zero = state.theta_6d.new_zeros(())
        distances_m = context["distances_m"]
        if context["grasp_enabled"]:
            grasp, finger_losses, grasp_stats = _grasp_terms(
                verts,
                context["quadrature"],
                sdf_pack,
                context["sdf_t"],
                distances_m,
                refine,
                object_surface_sampler,
                context["closed_faces"],
                context["closed_face_fingers"],
            )
        else:
            grasp = zero
            finger_losses = state.theta_6d.new_zeros(len(FINGER_NAMES))
            grasp_stats = dict(FINGER_GRASP_STATS_OFF)
        if context["selfpen"] is not None:
            intra_pen, intra_stats = context["selfpen"](verts, joints)
        else:
            intra_pen = zero
            intra_stats = {"max_selfpen_mm": 0.0, "n_selfpen": 0}
        combined_pen = intra_pen + inter_pen
        priors = prior_losses(state, hyper)
        theta_init = priors["theta_init"]
        Th_reg = _T_h_regularizer(state, distances_m["index_distal_m"])
        total = (
            hyper["lambdas"]["grasp"] * grasp
            + hyper["lambdas"]["self_pen"] * combined_pen
            + hyper["lambdas"]["theta_init"] * theta_init
            + hyper["lambdas"]["Th_reg"] * Th_reg
        )
        base_loss = (
            hyper["lambdas"]["self_pen"] * combined_pen + hyper["lambdas"]["theta_init"] * theta_init
        )
        max_intra = float(intra_stats["max_selfpen_mm"])
        max_inter = float(inter_stats["max_inter_hand_pen_mm"])
        stats = {
            **grasp_stats,
            **inter_stats,
            "max_intra_selfpen_mm": max_intra,
            "n_intra_selfpen": int(intra_stats["n_selfpen"]),
            "max_selfpen_mm": max(max_intra, max_inter),
            "n_selfpen": (int(intra_stats["n_selfpen"]) + int(inter_stats["n_inter_hand_pen"])),
        }
        values = {
            "grasp": grasp,
            "self_pen": combined_pen,
            "intra_self_pen": intra_pen,
            "inter_hand_pen": inter_pen,
            "theta_init": theta_init,
            "Th_reg": Th_reg,
        }
        evaluations.append(
            {
                "total": total,
                "finger_losses": finger_losses,
                "base_loss": base_loss,
                "values": values,
                "stats": stats,
                "verts": verts,
                "joints": joints,
            }
        )
    return evaluations


def _finalise_joint_hand(context: dict, evaluation: dict, stage5: dict) -> dict:
    state = context["state"]
    hand = context["hand"]
    stats = evaluation["stats"]
    final_verts = evaluation["verts"]
    final_joints = evaluation["joints"]
    final_pose = rot6d_to_rotmat(state.theta_6d)
    T_final = state.T_h()
    T_delta = float(np.max(np.abs(T_final - context["T0"])))
    T_trans_delta_mm, T_rot_delta_deg = _T_h_deltas(state)
    index_distal_m = context["distances_m"]["index_distal_m"]
    beta_delta = float(np.max(np.abs(state.betas.detach().cpu().numpy() - context["beta0"])))
    global_delta = float(np.max(np.abs(state.global_orient.detach().cpu().numpy() - context["global0"])))
    scale_delta = abs(float(state.hand_scale) - context["scale0"])
    if any(value != 0.0 for value in (beta_delta, global_delta, scale_delta)):
        raise RuntimeError(
            f"h{hand.index}: frozen state changed "
            f"(beta={beta_delta:.3e}, global={global_delta:.3e}, "
            f"scale={scale_delta:.3e})"
        )
    return {
        "hand_index": int(hand.index),
        "stage5_slot": int(context["slot"]),
        "is_right": bool(hand.is_right),
        "grasp_enabled": context["grasp_enabled"],
        "n_pad_samples": sum(int(stats[f"finger_{name}_n_pad_points"]) for name in FINGER_NAMES),
        "finger_area_cm2": np.asarray(
            [stats[f"finger_{name}_area_cm2"] for name in FINGER_NAMES], np.float64
        ),
        "finger_cross_area_cm2": np.asarray(
            [stats[f"finger_{name}_cross_area_cm2"] for name in FINGER_NAMES], np.float64
        ),
        "finger_mean_pen_mm": np.asarray(
            [stats[f"finger_{name}_mean_pen_mm"] for name in FINGER_NAMES], np.float64
        ),
        "finger_max_pen_mm": np.asarray(
            [stats[f"finger_{name}_max_pen_mm"] for name in FINGER_NAMES], np.float64
        ),
        "index_distal_m": context["distances_m"]["index_distal_m"],
        "grasp_area_ref_m2": context["distances_m"]["area_ref_m2"],
        "grasp_d0_m": context["distances_m"]["d0_m"],
        "grasp_sigma_c_m": context["distances_m"]["sigma_c_m"],
        "grasp_sigma_p_m": context["distances_m"]["sigma_p_m"],
        "grasp_area_softness_m": context["distances_m"]["area_softness_m"],
        "intra_self_pen": float(evaluation["values"]["intra_self_pen"].detach()),
        "inter_hand_pen": float(evaluation["values"]["inter_hand_pen"].detach()),
        "max_intra_selfpen_mm": float(stats["max_intra_selfpen_mm"]),
        "n_intra_selfpen": int(stats["n_intra_selfpen"]),
        "max_inter_hand_pen_mm": float(stats["max_inter_hand_pen_mm"]),
        "inter_hand_pen_area_cm2": float(stats["inter_hand_pen_area_cm2"]),
        "n_inter_hand_pen": int(stats["n_inter_hand_pen"]),
        "a_in_b_area_cm2": float(stats["a_in_b_area_cm2"]),
        "b_in_a_area_cm2": float(stats["b_in_a_area_cm2"]),
        "n_a_in_b": int(stats["n_a_in_b"]),
        "n_b_in_a": int(stats["n_b_in_a"]),
        "a_in_b_mean_depth_mm": float(stats["a_in_b_mean_depth_mm"]),
        "b_in_a_mean_depth_mm": float(stats["b_in_a_mean_depth_mm"]),
        "a_in_b_scaled_area": float(stats["a_in_b_scaled_area"]),
        "b_in_a_scaled_area": float(stats["b_in_a_scaled_area"]),
        "a_in_b_exp_area": float(stats["a_in_b_exp_area"]),
        "b_in_a_exp_area": float(stats["b_in_a_exp_area"]),
        "a_in_b_loss_mm": float(stats["a_in_b_loss_mm"]),
        "b_in_a_loss_mm": float(stats["b_in_a_loss_mm"]),
        "initial_total": context["initial_total"],
        "init_rebuild_max_mm": context["init_error_mm"],
        "T_delta": T_delta,
        "T_trans_delta_mm": T_trans_delta_mm,
        "T_trans_delta_l": T_trans_delta_mm / (index_distal_m * 1000.0),
        "T_rot_delta_deg": T_rot_delta_deg,
        "beta_delta": beta_delta,
        "global_delta": global_delta,
        "scale_delta": scale_delta,
        "verts_cam": final_verts.detach().cpu().numpy().astype(np.float64),
        "joints_cam": final_joints.detach().cpu().numpy().astype(np.float64),
        "theta_6d": state.theta_6d.detach().cpu().numpy().astype(np.float64),
        "hand_pose": final_pose.detach().cpu().numpy().astype(np.float64),
        "betas": state.betas.detach().cpu().numpy().astype(np.float64),
        "global_orient": state.global_orient.detach().cpu().numpy()[0].astype(np.float64),
        "T_HI": T_final.astype(np.float64),
        "stage5_T_HI": np.asarray(stage5["T_HI"][context["slot"]], np.float64).copy(),
        "hand_scale": float(stage5["hand_scale"][context["slot"]]),
        "faces": state.faces.detach().cpu().numpy().astype(np.int64),
    }


def _optimise_sample_joint(
    sample: dict,
    hands,
    stage5: dict,
    mano: ManoLayer,
    sdf_pack: dict,
    object_surface_sampler: ObjectSurfaceSampler | None,
    hyper: dict,
    cfg,
    device: str,
) -> dict:
    if len(hands) != 2:
        raise ValueError("inter-hand penetration requires exactly two hands")
    started = time.perf_counter()
    slots = {int(index): slot for slot, index in enumerate(stage5["hand_index"])}
    if len(slots) != len(hands):
        raise RuntimeError(f"Stage 1 has {len(hands)} hands, Stage 5 has {len(slots)}")
    contexts = []
    for hand in hands:
        if hand.index not in slots:
            raise RuntimeError(f"Stage 5 is missing hand {hand.index}")
        contexts.append(
            _prepare_joint_hand(hand, slots[hand.index], stage5, mano, sdf_pack, hyper, cfg, device)
        )
    inter_hand = InterHandPenetration(
        contexts[0]["state"].faces,
        contexts[0]["closed_faces"],
        contexts[1]["state"].faces,
        contexts[1]["closed_faces"],
        area_ref_a_m2=contexts[0]["distances_m"]["area_ref_m2"],
        area_ref_b_m2=contexts[1]["distances_m"]["area_ref_m2"],
        area_softness_a_m=contexts[0]["distances_m"]["area_softness_m"],
        area_softness_b_m=contexts[1]["distances_m"]["area_softness_m"],
    ).to(device)

    with torch.no_grad():
        initial = _evaluate_joint_hands(contexts, inter_hand, object_surface_sampler, sdf_pack, hyper)
    for context, evaluation in zip(contexts, initial):
        context["initial_total"] = float(evaluation["total"])

    rows = []
    steps = int(hyper["refine"]["steps_total"])
    best = BlockMinimum(hyper, *(c["optimizer"] for c in contexts))
    for update in range(steps):
        for context in contexts:
            apply_schedule(context["optimizer"], context["state"], update, hyper)
            context["optimizer"].zero_grad(set_to_none=True)
        evaluations = _evaluate_joint_hands(contexts, inter_hand, object_surface_sampler, sdf_pack, hyper)
        combined = sum(item["total"] for item in evaluations)
        best.observe(combined)
        scale = _backward_scale(combined)
        if not all(torch.isfinite(item["total"]) for item in evaluations):
            raise RuntimeError(f"non-finite joint objective before update {update + 1}")
        for context, evaluation in zip(contexts, evaluations):
            rows.append(
                _record(
                    update,
                    context["hand"],
                    context["optimizer"],
                    evaluation["values"],
                    evaluation["stats"],
                    hyper,
                    context["state"],
                    context["grasp_enabled"],
                    context["distances_m"],
                )
            )
        for context, evaluation in zip(contexts, evaluations):
            context["T_h_grads"] = _T_h_gradients(
                evaluation["total"] if scale == 1.0 else evaluation["total"] * scale,
                context["state"],
                float(hyper["routing"]["total"]["T_h"]),
                retain_graph=True,
            )
            context["theta_grasp_grad"] = _isolated_theta_gradient(
                evaluation["finger_losses"] if scale == 1.0 else evaluation["finger_losses"] * scale,
                evaluation["base_loss"].new_zeros(()),
                context["state"].theta_6d,
                context["theta_masks"],
                float(hyper["lambdas"]["grasp"]),
                retain_graph=True,
                coupled=hyper["refine"].get("coupled_grasp", False),
            )
        base_total = sum(evaluation["base_loss"] for evaluation in evaluations)
        base_theta_gradients = torch.autograd.grad(
            base_total if scale == 1.0 else base_total * scale,
            [context["state"].theta_6d for context in contexts],
            retain_graph=False,
        )
        for context, base_gradient in zip(contexts, base_theta_gradients):
            context["state"].theta_6d.grad = context["theta_grasp_grad"] + base_gradient
            for name, gradient in context["T_h_grads"].items():
                getattr(context["state"], name).grad = gradient
            gradients = [context["state"].theta_6d.grad, *context["T_h_grads"].values()]
            if not all(torch.isfinite(gradient).all() for gradient in gradients):
                raise RuntimeError(
                    f"h{context['hand'].index}: non-finite joint gradient before update {update + 1}"
                )
        for context in contexts:
            context["optimizer"].step()

    with torch.no_grad():
        final = _evaluate_joint_hands(contexts, inter_hand, object_surface_sampler, sdf_pack, hyper)
        if best.rollback(sum(item["total"] for item in final)):
            final = _evaluate_joint_hands(contexts, inter_hand, object_surface_sampler, sdf_pack, hyper)
    results = []
    for context, evaluation in zip(contexts, final):
        if not torch.isfinite(evaluation["total"]):
            raise RuntimeError(f"h{context['hand'].index}: non-finite final joint objective")
        rows.append(
            _record(
                steps,
                context["hand"],
                context["optimizer"],
                evaluation["values"],
                evaluation["stats"],
                hyper,
                context["state"],
                context["grasp_enabled"],
                context["distances_m"],
            )
        )
        result = _finalise_joint_hand(context, evaluation, stage5)
        results.append(result)
        hand_rows = [row for row in rows if int(row["hand"]) == int(context["hand"].index)]
        first, last = hand_rows[0], hand_rows[-1]
        print(
            f"h{context['hand'].index}{'R' if context['hand'].is_right else 'L'}: "
            f"total {first['total']:.6f}->{last['total']:.6f}  "
            f"grasp {first['grasp']:.6f}->{last['grasp']:.6f}  "
            f"inter {first['max_inter_hand_pen_mm']:.2f}->"
            f"{last['max_inter_hand_pen_mm']:.2f} mm  "
            f"T_h {result['T_trans_delta_l']:.3f} l/"
            f"{result['T_rot_delta_deg']:.2f} deg",
            flush=True,
        )
    return {
        "rows": rows,
        "results": results,
        "elapsed_s": time.perf_counter() - started,
    }


def optimise_sample(
    sample: dict,
    hands,
    stage5: dict,
    mano: ManoLayer,
    sdf_pack: dict,
    object_surface_sampler: ObjectSurfaceSampler | None,
    hyper: dict,
    cfg,
    device: str,
) -> dict:
    hyper = hyper_for_hand_count(hyper, len(hands))
    started = time.perf_counter()
    rows = []
    results = []
    slots = {int(index): slot for slot, index in enumerate(stage5["hand_index"])}
    hand_indices = {int(hand.index) for hand in hands}
    if set(slots) != hand_indices:
        raise RuntimeError(f"Stage 1 hands {sorted(hand_indices)}, Stage 5 hands {sorted(slots)}")

    with full_precision_matmul():
        if hyper["refine"]["inter_hand_penetration"]:
            return _optimise_sample_joint(
                sample, hands, stage5, mano, sdf_pack, object_surface_sampler, hyper, cfg, device
            )
        for hand in hands:
            if hand.index not in slots:
                raise RuntimeError(f"Stage 5 is missing hand {hand.index}")
            hand_rows, result = _optimise_hand(
                hand, slots[hand.index], stage5, mano, sdf_pack, object_surface_sampler, hyper, cfg, device
            )
            rows.extend(hand_rows)
            results.append(result)
            first, last = hand_rows[0], hand_rows[-1]
            print(
                f"h{hand.index}{'R' if hand.is_right else 'L'}: "
                f"total {first['total']:.6f}->{last['total']:.6f}  "
                f"grasp {first['grasp']:.6f}->{last['grasp']:.6f}  "
                f"cross area {first['grasp_cross_area_cm2']:.2f}->"
                f"{last['grasp_cross_area_cm2']:.2f} cm2  "
                f"near {100 * first['grasp_pad_near_frac']:.2f}%->"
                f"{100 * last['grasp_pad_near_frac']:.2f}%  "
                f"maxpen {first['grasp_max_pen_mm']:.2f}->"
                f"{last['grasp_max_pen_mm']:.2f} mm  "
                f"T_h {result['T_trans_delta_l']:.3f} l/"
                f"{result['T_rot_delta_deg']:.2f} deg",
                flush=True,
            )
    return {
        "rows": rows,
        "results": results,
        "elapsed_s": time.perf_counter() - started,
    }


def write_plot(
    path: Path, rows: list[dict], *, title: str = "Stage 6 blocks", xlabel: str = "completed Adam updates"
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = [
        ("total", "Weighted total", "loss"),
        ("grasp", "Raw finger-isolated grasp", "loss"),
        ("Th_reg", "Rigid placement regularizer", "loss"),
        ("grasp_pen_area_cm2", "Finger surface inside object", "cm²"),
        ("grasp_cross_area_cm2", "Object surface inside fingers", "cm²"),
        ("grasp_pad_near_frac", "Pad samples within ±5 mm", "fraction"),
        ("grasp_max_pen_mm", "Maximum hand-object penetration", "mm"),
        ("max_selfpen_mm", "Maximum combined self-penetration", "mm"),
        ("max_intra_selfpen_mm", "Maximum intra-hand penetration", "mm"),
        ("max_inter_hand_pen_mm", "Maximum inter-hand penetration", "mm"),
        ("inter_hand_pen_area_cm2", "Inter-hand penetrating surface", "cm²"),
        ("a_in_b_scaled_area", "A-in-B area / source bone length²", "S"),
        ("b_in_a_scaled_area", "B-in-A area / source bone length²", "S"),
        ("a_in_b_loss_mm", "A-in-B exp(S) × mean depth", "mm"),
        ("b_in_a_loss_mm", "B-in-A exp(S) × mean depth", "mm"),
        ("theta_max_deg", "Maximum joint drift", "degrees"),
        ("T_trans_delta_l", "Rigid translation drift / index distal length", "l"),
        ("T_rot_delta_deg", "Rigid rotation drift", "degrees"),
    ]
    fig, axes = plt.subplots(len(specs), 1, figsize=(10, 2.65 * len(specs)), sharex=True)
    for hand_index in sorted({int(row["hand"]) for row in rows}):
        subset = [row for row in rows if int(row["hand"]) == hand_index]
        side = subset[0]["side"]
        colour = "#E66100" if side == "R" else "#0072B2"
        for axis, (key, panel_title, unit) in zip(axes, specs):
            axis.plot(
                [row["step"] for row in subset],
                [row[key] for row in subset],
                color=colour,
                linewidth=1.8,
                label=f"h{hand_index}{side}",
            )
            axis.set_title(panel_title)
            axis.set_ylabel(unit)
            axis.grid(True, linewidth=0.6, alpha=0.25)
    for axis in axes:
        axis.legend(frameon=False)
    axes[-1].set_xlabel(xlabel)
    fig.suptitle(title, fontsize=13, y=0.998)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    tmp = _temp_path(path)
    try:
        fig.savefig(tmp, dpi=160, bbox_inches="tight")
        os.replace(tmp, path)
    finally:
        plt.close(fig)
        tmp.unlink(missing_ok=True)


def write_scene(
    path: Path, object_verts: np.ndarray, object_faces: np.ndarray, results: list[dict]
) -> None:
    """Export the object mesh and final hands as GLB."""
    parts = [glb_view.mesh_part("object_mesh", object_verts, object_faces, COLOR_OBJECT)]
    for result in results:
        side = "R" if result["is_right"] else "L"
        parts.append(
            glb_view.mesh_part(
                f"final_{result['hand_index']}_{side}",
                result["verts_cam"],
                result["faces"],
                COLOR_RIGHT if result["is_right"] else COLOR_LEFT,
            )
        )
    glb_view.write_scene(path, parts)


def result_payload(
    sample: dict,
    record,
    stage5: dict,
    results: list[dict],
    source_fingerprint: str,
    sdf_fingerprint: str,
    config: dict,
) -> dict:
    return {
        "sample_key": np.asarray(sample["key"]),
        "hand_index": np.asarray([result["hand_index"] for result in results], np.int32),
        "is_right": np.asarray([result["is_right"] for result in results], np.uint8),
        "grasp_enabled": np.asarray([result["grasp_enabled"] for result in results], np.uint8),
        "index_distal_m": np.asarray([result["index_distal_m"] for result in results], np.float64),
        "grasp_area_ref_m2": np.asarray([result["grasp_area_ref_m2"] for result in results], np.float64),
        "grasp_d0_m": np.asarray([result["grasp_d0_m"] for result in results], np.float64),
        "grasp_sigma_c_m": np.asarray([result["grasp_sigma_c_m"] for result in results], np.float64),
        "grasp_sigma_p_m": np.asarray([result["grasp_sigma_p_m"] for result in results], np.float64),
        "grasp_area_softness_m": np.asarray(
            [result["grasp_area_softness_m"] for result in results], np.float64
        ),
        "finger_order": np.asarray(FINGER_NAMES),
        "finger_area_cm2": np.stack([result["finger_area_cm2"] for result in results]),
        "finger_cross_area_cm2": np.stack([result["finger_cross_area_cm2"] for result in results]),
        "finger_mean_pen_mm": np.stack([result["finger_mean_pen_mm"] for result in results]),
        "finger_max_pen_mm": np.stack([result["finger_max_pen_mm"] for result in results]),
        "intra_self_pen": np.asarray([result["intra_self_pen"] for result in results], np.float64),
        "inter_hand_pen": np.asarray(results[0]["inter_hand_pen"], dtype=np.float64),
        "max_intra_selfpen_mm": np.asarray(
            [result["max_intra_selfpen_mm"] for result in results], np.float64
        ),
        "n_intra_selfpen": np.asarray([result["n_intra_selfpen"] for result in results], np.int32),
        "max_inter_hand_pen_mm": np.asarray(results[0]["max_inter_hand_pen_mm"], dtype=np.float64),
        "inter_hand_pen_area_cm2": np.asarray(results[0]["inter_hand_pen_area_cm2"], dtype=np.float64),
        "n_inter_hand_pen": np.asarray(results[0]["n_inter_hand_pen"], dtype=np.int32),
        "a_in_b_area_cm2": np.asarray(results[0]["a_in_b_area_cm2"], dtype=np.float64),
        "b_in_a_area_cm2": np.asarray(results[0]["b_in_a_area_cm2"], dtype=np.float64),
        "n_a_in_b": np.asarray(results[0]["n_a_in_b"], dtype=np.int32),
        "n_b_in_a": np.asarray(results[0]["n_b_in_a"], dtype=np.int32),
        "a_in_b_mean_depth_mm": np.asarray(results[0]["a_in_b_mean_depth_mm"], dtype=np.float64),
        "b_in_a_mean_depth_mm": np.asarray(results[0]["b_in_a_mean_depth_mm"], dtype=np.float64),
        "a_in_b_scaled_area": np.asarray(results[0]["a_in_b_scaled_area"], dtype=np.float64),
        "b_in_a_scaled_area": np.asarray(results[0]["b_in_a_scaled_area"], dtype=np.float64),
        "a_in_b_exp_area": np.asarray(results[0]["a_in_b_exp_area"], dtype=np.float64),
        "b_in_a_exp_area": np.asarray(results[0]["b_in_a_exp_area"], dtype=np.float64),
        "a_in_b_loss_mm": np.asarray(results[0]["a_in_b_loss_mm"], dtype=np.float64),
        "b_in_a_loss_mm": np.asarray(results[0]["b_in_a_loss_mm"], dtype=np.float64),
        "inter_hand_metric_scope": np.asarray("sample_pair"),
        "verts_cam": np.stack([result["verts_cam"] for result in results]),
        "joints_cam": np.stack([result["joints_cam"] for result in results]),
        "verts_world": np.stack([record.camera.cam_to_world(result["verts_cam"]) for result in results]),
        "joints_world": np.stack([record.camera.cam_to_world(result["joints_cam"]) for result in results]),
        "theta_6d": np.stack([result["theta_6d"] for result in results]),
        "hand_pose": np.stack([result["hand_pose"] for result in results]),
        "betas": np.stack([result["betas"] for result in results]),
        "global_orient": np.stack([result["global_orient"] for result in results]),
        "T_HI": np.stack([result["T_HI"] for result in results]),
        "stage5_T_HI": np.stack([result["stage5_T_HI"] for result in results]),
        "hand_scale": np.asarray([result["hand_scale"] for result in results]),
        "faces": np.stack([result["faces"] for result in results]),
        "stage5_verts_cam": np.stack([stage5["verts_cam"][result["stage5_slot"]] for result in results]),
        "stage5_joints_cam": np.stack([stage5["joints_cam"][result["stage5_slot"]] for result in results]),
        "source_stage5_fingerprint": np.asarray(source_fingerprint),
        "sdf_fingerprint": np.asarray(sdf_fingerprint),
        "config_json": np.asarray(json.dumps(config, ensure_ascii=False)),
    }


def make_summary(
    sample: dict, run: dict, config: dict, sdf_pack: dict, sdf_cache_path: Path, sdf_cache_hit: bool
) -> dict:
    hands = []
    for result in run["results"]:
        curve = [row for row in run["rows"] if int(row["hand"]) == result["hand_index"]]
        first, last = curve[0], curve[-1]
        hands.append(
            {
                "hand": result["hand_index"],
                "side": "R" if result["is_right"] else "L",
                "grasp_enabled": result["grasp_enabled"],
                "n_pad_samples": result["n_pad_samples"],
                "index_distal_mm": result["index_distal_m"] * 1000.0,
                "grasp_area_ref_m2": result["grasp_area_ref_m2"],
                "grasp_area_ref_cm2": result["grasp_area_ref_m2"] * 1e4,
                "grasp_d0_mm": result["grasp_d0_m"] * 1000.0,
                "grasp_sigma_c_mm": result["grasp_sigma_c_m"] * 1000.0,
                "grasp_sigma_p_mm": result["grasp_sigma_p_m"] * 1000.0,
                "grasp_area_softness_mm": (result["grasp_area_softness_m"] * 1000.0),
                "initial_total": result["initial_total"],
                "init_rebuild_max_mm": result["init_rebuild_max_mm"],
                "T_max_abs_delta": result["T_delta"],
                "T_trans_delta_mm": result["T_trans_delta_mm"],
                "T_trans_delta_l": result["T_trans_delta_l"],
                "T_rot_delta_deg": result["T_rot_delta_deg"],
                "frozen_beta_max_abs_delta": result["beta_delta"],
                "frozen_global_orient_max_abs_delta": result["global_delta"],
                "frozen_scale_abs_delta": result["scale_delta"],
                "total_start": first["total"],
                "total_end": last["total"],
                "grasp_start": first["grasp"],
                "grasp_end": last["grasp"],
                "grasp_attract_start": first["grasp_attract"],
                "grasp_attract_end": last["grasp_attract"],
                "grasp_attract_scaled_start": first["grasp_attract_scaled"],
                "grasp_attract_scaled_end": last["grasp_attract_scaled"],
                "grasp_repel_start": first["grasp_repel"],
                "grasp_repel_end": last["grasp_repel"],
                "pen_area_cm2_start": first["grasp_pen_area_cm2"],
                "pen_area_cm2_end": last["grasp_pen_area_cm2"],
                "cross_area_cm2_start": first["grasp_cross_area_cm2"],
                "cross_area_cm2_end": last["grasp_cross_area_cm2"],
                "n_object_inside_finger_start": first["grasp_n_object_inside_finger"],
                "n_object_inside_finger_end": last["grasp_n_object_inside_finger"],
                "s_pen_start": first["grasp_s_pen"],
                "s_pen_end": last["grasp_s_pen"],
                "exp_s_pen_start": first["grasp_exp_s_pen"],
                "exp_s_pen_end": last["grasp_exp_s_pen"],
                "repel_weight_start": first["grasp_repel_weight"],
                "repel_weight_end": last["grasp_repel_weight"],
                "repel_scaled_start": first["grasp_repel_scaled"],
                "repel_scaled_end": last["grasp_repel_scaled"],
                "n_finger_inside_start": first["grasp_n_finger_inside"],
                "n_finger_inside_end": last["grasp_n_finger_inside"],
                "finger_surface_cm2_start": first["grasp_finger_surface_cm2"],
                "finger_surface_cm2_end": last["grasp_finger_surface_cm2"],
                "pad_near_frac_start": first["grasp_pad_near_frac"],
                "pad_near_frac_end": last["grasp_pad_near_frac"],
                "inside_frac_start": first["grasp_inside_frac"],
                "inside_frac_end": last["grasp_inside_frac"],
                "max_pen_mm_start": first["grasp_max_pen_mm"],
                "max_pen_mm_end": last["grasp_max_pen_mm"],
                "over_d0_mm_start": first["grasp_over_d0_mm"],
                "over_d0_mm_end": last["grasp_over_d0_mm"],
                "median_pad_phi_mm_start": first["grasp_median_pad_phi_mm"],
                "median_pad_phi_mm_end": last["grasp_median_pad_phi_mm"],
                "self_pen_start": first["self_pen"],
                "self_pen_end": last["self_pen"],
                "intra_self_pen_start": first["intra_self_pen"],
                "intra_self_pen_end": last["intra_self_pen"],
                "inter_hand_pen_start": first["inter_hand_pen"],
                "inter_hand_pen_end": last["inter_hand_pen"],
                "max_selfpen_mm_start": first["max_selfpen_mm"],
                "max_selfpen_mm_end": last["max_selfpen_mm"],
                "max_intra_selfpen_mm_start": first["max_intra_selfpen_mm"],
                "max_intra_selfpen_mm_end": last["max_intra_selfpen_mm"],
                "n_intra_selfpen_start": first["n_intra_selfpen"],
                "n_intra_selfpen_end": last["n_intra_selfpen"],
                "max_inter_hand_pen_mm_start": first["max_inter_hand_pen_mm"],
                "max_inter_hand_pen_mm_end": last["max_inter_hand_pen_mm"],
                "inter_hand_pen_area_cm2_start": first["inter_hand_pen_area_cm2"],
                "inter_hand_pen_area_cm2_end": last["inter_hand_pen_area_cm2"],
                "n_inter_hand_pen_start": first["n_inter_hand_pen"],
                "n_inter_hand_pen_end": last["n_inter_hand_pen"],
                "a_in_b_area_cm2_start": first["a_in_b_area_cm2"],
                "a_in_b_area_cm2_end": last["a_in_b_area_cm2"],
                "b_in_a_area_cm2_start": first["b_in_a_area_cm2"],
                "b_in_a_area_cm2_end": last["b_in_a_area_cm2"],
                "n_a_in_b_start": first["n_a_in_b"],
                "n_a_in_b_end": last["n_a_in_b"],
                "n_b_in_a_start": first["n_b_in_a"],
                "n_b_in_a_end": last["n_b_in_a"],
                "a_in_b_mean_depth_mm_start": first["a_in_b_mean_depth_mm"],
                "a_in_b_mean_depth_mm_end": last["a_in_b_mean_depth_mm"],
                "b_in_a_mean_depth_mm_start": first["b_in_a_mean_depth_mm"],
                "b_in_a_mean_depth_mm_end": last["b_in_a_mean_depth_mm"],
                "a_in_b_scaled_area_start": first["a_in_b_scaled_area"],
                "a_in_b_scaled_area_end": last["a_in_b_scaled_area"],
                "b_in_a_scaled_area_start": first["b_in_a_scaled_area"],
                "b_in_a_scaled_area_end": last["b_in_a_scaled_area"],
                "a_in_b_exp_area_start": first["a_in_b_exp_area"],
                "a_in_b_exp_area_end": last["a_in_b_exp_area"],
                "b_in_a_exp_area_start": first["b_in_a_exp_area"],
                "b_in_a_exp_area_end": last["b_in_a_exp_area"],
                "a_in_b_loss_mm_start": first["a_in_b_loss_mm"],
                "a_in_b_loss_mm_end": last["a_in_b_loss_mm"],
                "b_in_a_loss_mm_start": first["b_in_a_loss_mm"],
                "b_in_a_loss_mm_end": last["b_in_a_loss_mm"],
                "theta_init_start": first["theta_init"],
                "theta_init_end": last["theta_init"],
                "Th_reg_start": first["Th_reg"],
                "Th_reg_end": last["Th_reg"],
                "theta_max_deg": last["theta_max_deg"],
                "fingers": {
                    name: {
                        field: {
                            "start": first[f"finger_{name}_{field}"],
                            "end": last[f"finger_{name}_{field}"],
                        }
                        for field in (
                            "loss",
                            "attract",
                            "attract_scaled",
                            "repel",
                            "area_cm2",
                            "cross_area_cm2",
                            "cross_n_points",
                            "scaled_area",
                            "exp_area",
                            "repel_scaled",
                            "surface_cm2",
                            "inside_frac",
                            "near_frac",
                            "mean_pen_mm",
                            "max_pen_mm",
                        )
                    }
                    for name in FINGER_NAMES
                },
            }
        )
    return {
        "sample": sample["key"],
        "elapsed_s": float(run["elapsed_s"]),
        "inter_hand_penetration": {
            "enabled": bool(config["self_pen"]["inter_hand_enabled"]),
            "metric_scope": "sample_pair",
            "note": (
                "The same shared pair metric is repeated in both hand curves; aggregate it once per sample."
            ),
        },
        "config": config,
        "sdf": {
            "cache_path": str(sdf_cache_path),
            "cache_hit": bool(sdf_cache_hit),
            "sign_ok": bool(sdf_pack["sign_ok"]),
            "probe_frac_neg": float(sdf_pack["probe_frac_neg"]),
            "grid_disagree_frac": float(sdf_pack["grid_disagree_frac"]),
            "counts_xyz": [int(value) for value in sdf_pack["counts"]],
            "voxel_mm": float(sdf_pack["voxel_m"]) * 1000.0,
            "margin_mm": float(sdf_pack["margin_m"]) * 1000.0,
        },
        "hands": hands,
    }
