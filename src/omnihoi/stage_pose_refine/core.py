"""Formal Stage 5 pose refinement: one block of guarded-ROI Adam updates.

The Stage 4 rigid placement, hand scale and MANO global orientation stay
frozen; only finger rotations (theta) and MANO shape (beta) move.  The
objective is the depth-ordering term (routed per finger to that finger's three
MANO pose rows), finger self-penetration, and fixed theta/beta anchors.  Every
step is an unconditional Adam update.  The hand is rendered in an
aspect-preserving crop around its mask and projection (the ordinal domain is
still built on the full image first); a hand that leaves the crop's guard band
is rerun on the full image.  The block length comes from the alternating
schedule (``stage_alternating_refine``).
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from omnihoi.io import glb_view
from omnihoi.mano_layer import ManoLayer, rot6d_to_rotmat
from omnihoi.render.scene import HandRenderer
from omnihoi.stage_pose_refine.acceleration import (
    Stage5ROIOverflow,
    assert_roi_contains,
    build_stage5_roi,
    crop_camera_K,
    crop_ordinal_pack,
    full_image_roi,
)
from omnihoi.stage_refine.finger_gradients import routed_finger_gradient
from omnihoi.stage_refine.losses_ord import OrdinalPack, fingerwise_ord_losses, ord_loss
from omnihoi.stage_refine.losses_physics import FINGER_NAMES, face_finger_ids, theta_finger_masks
from omnihoi.stage_refine.losses_prior import prior_losses
from omnihoi.stage_refine.losses_selfpen import SelfPenetration
from omnihoi.stage_refine.param_state import BlockMinimum, HandState, apply_schedule, build_optimizer
from omnihoi.stage_refine.precision import full_precision_matmul

COLOR_OBJECT = (0.30, 0.75, 0.30)
COLOR_RIGHT = (1.00, 0.35, 0.05)
COLOR_LEFT = (0.05, 0.55, 1.00)
COLOR_STAGE4 = (0.58, 0.58, 0.58)


def validate_hyper(hyper: dict) -> None:
    """Fail fast on settings that would violate the Stage 5 state boundary."""
    r = hyper["refine"]
    if int(r["steps_total"]) <= 0:
        raise ValueError("refine.steps_total must be positive")
    if not 0 <= int(r["cosine_tail_from"]) <= int(r["steps_total"]):
        raise ValueError("refine.cosine_tail_from must be in [0, steps_total]")
    if float(r["lr_theta"]) < 0 or float(r["lr_beta"]) < 0:
        raise ValueError("theta/beta learning rates must be non-negative")
    if float(r.get("lr_Th", 0.0)) != 0.0:
        raise ValueError("Stage 5 freezes T_h: refine.lr_Th must be 0")
    if int(r.get("unlock_Th_at", int(r["steps_total"]) + 1)) <= int(r["steps_total"]):
        raise ValueError("Stage 5 freezes T_h for the complete run")
    if str(r.get("Th_rot_mode", "locked")) != "locked":
        raise ValueError("Stage 5 freezes the rigid rotation")
    if int(r.get("finger_min_pixels", 32)) <= 0:
        raise ValueError("refine.finger_min_pixels must be positive")
    for key, value in hyper["lambdas"].items():
        if not np.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"lambdas.{key} must be finite and non-negative")
    for loss in ("ord", "self_pen"):
        route = hyper["routing"][loss]
        gains = [float(route.get(name, 0.0)) for name in ("theta", "beta", "T_h")]
        if not all(np.isfinite(gain) and gain >= 0.0 for gain in gains):
            raise ValueError(f"routing.{loss} gains must be finite and non-negative")
        if gains[2] != 0.0:
            raise ValueError(f"routing.{loss}.T_h must be 0 in Stage 5")
    roi = hyper.get("roi") or {}
    margin, guard = int(roi.get("margin_px", -1)), int(roi.get("guard_px", -1))
    if margin <= 0 or guard < 0 or guard >= margin:
        raise ValueError("roi requires 0 <= guard_px < margin_px")


def resolved_config(hyper: dict, *, source_stage4: str) -> dict:
    """Return the machine-readable formal Stage 5 settings."""
    validate_hyper(hyper)
    r = hyper["refine"]
    lam = hyper["lambdas"]
    ord_route = hyper["routing"]["ord"]
    sp_route = hyper["routing"]["self_pen"]
    ord_weight = float(lam["ord"])
    sp_weight = float(lam["self_pen"])
    return {
        "source_stage4": source_stage4,
        "steps": int(r["steps_total"]),
        "lr_theta": float(r["lr_theta"]),
        "lr_beta": float(r["lr_beta"]),
        "cosine_tail_from": int(r["cosine_tail_from"]),
        "ord": {
            "theta": ord_weight * float(ord_route["theta"]),
            "beta": ord_weight * float(ord_route["beta"]),
            "T_h": ord_weight * float(ord_route.get("T_h", 0.0)),
            "penalty": "sigmoid",
            "scale_mm": float(r.get("ord_scale_m", 0.005)) * 1000.0,
            "erode_px": int(r.get("ord_erode_px", 4)),
        },
        "self_pen": {
            "theta": sp_weight * float(sp_route["theta"]),
            "beta": sp_weight * float(sp_route["beta"]),
            "T_h": sp_weight * float(sp_route.get("T_h", 0.0)),
            "sample_points": int(r.get("selfpen_sample_points", 2000)),
            "seed": int(r.get("selfpen_seed", 0)),
        },
        "theta_init": {
            "theta": float(lam["theta_init"]),
            "beta": 0.0,
            "T_h": 0.0,
        },
        "beta_init": {
            "theta": 0.0,
            "beta": float(lam["beta_reg"]),
            "T_h": 0.0,
        },
        "fingerwise_theta": {
            "finger_order": list(FINGER_NAMES),
            "min_pixels": int(r.get("finger_min_pixels", 32)),
            "pixel_mean": "within_finger",
            "finger_mean": "active_fingers_only",
            "theta_routing": "matching_three_mano_rows",
            "beta_routing": "whole_hand",
        },
        "roi": dict(hyper["roi"]),
        "all_unlisted_losses": 0.0,
    }


def _routing(hyper: dict, loss: str) -> tuple[float, float, float]:
    route = hyper["routing"][loss]
    return (float(route["theta"]), float(route["beta"]), float(route.get("T_h", 0.0)))


def _drift(state: HandState) -> tuple[float, float]:
    with torch.no_grad():
        R = rot6d_to_rotmat(state.theta_6d)
        R0 = rot6d_to_rotmat(state.theta_init)
        delta = R @ R0.transpose(-1, -2)
        cos = (delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5
        theta_max = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0))).max()
        beta_l2 = torch.linalg.norm(state.betas - state.betas_init)
    return float(theta_max), float(beta_l2)


def _activity_lr(opt: torch.optim.Adam, name: str) -> float:
    for group in opt.param_groups:
        if group["name"] == name:
            return float(group["lr"])
    raise KeyError(name)


def _pixel_finger_ids(face_ids: torch.Tensor, face_labels: torch.Tensor) -> torch.Tensor:
    """Map visible raster faces to finger ids; background/palm/seams stay -1."""
    pixel_labels = torch.full_like(face_ids, -1)
    valid = face_ids >= 0
    pixel_labels[valid] = face_labels[face_ids[valid]]
    return pixel_labels


def _fingerwise_theta_gradient(
    finger_data: dict, theta: torch.Tensor, masks: torch.Tensor, hyper: dict, verts: torch.Tensor
) -> torch.Tensor:
    """Mean over the active fingers of each finger's ordinal loss, routed to
    that finger's own theta rows (one batched VJP through MANO, see
    ``stage_refine.finger_gradients``)."""
    gradient = torch.zeros_like(theta)
    losses = finger_data["ord_losses"]
    active = finger_data["ord_active"]
    n_active = int(active.sum())
    weight = float(hyper["lambdas"]["ord"])
    if n_active == 0 or weight == 0.0:
        return gradient
    weights = [weight / n_active if bool(active[finger]) else 0.0 for finger in range(len(losses))]
    gradient.add_(routed_finger_gradient(losses, weights, verts, theta, masks, retain_graph=True))
    return gradient


def _record(step: int, hand, opt, values: dict, hyper: dict, state: HandState) -> dict:
    lam = hyper["lambdas"]
    theta_max, beta_l2 = _drift(state)
    ord_raw = float(values["ord"].detach())
    sp_raw = float(values["self_pen"].detach())
    theta_raw = float(values["theta_init"].detach())
    beta_raw = float(values["beta_init"].detach())
    ord_stats, sp_stats = values["ord_stats"], values["sp_stats"]
    row = {
        "step": int(step),
        "hand": int(hand.index),
        "side": "R" if hand.is_right else "L",
        "total": (
            float(lam["ord"]) * ord_raw
            + float(lam["self_pen"]) * sp_raw
            + float(lam["theta_init"]) * theta_raw
            + float(lam["beta_reg"]) * beta_raw
        ),
        "ord": ord_raw,
        "weighted_ord": float(lam["ord"]) * ord_raw,
        "self_pen": sp_raw,
        "weighted_self_pen": float(lam["self_pen"]) * sp_raw,
        "theta_init": theta_raw,
        "weighted_theta_init": float(lam["theta_init"]) * theta_raw,
        "beta_init": beta_raw,
        "weighted_beta_init": float(lam["beta_reg"]) * beta_raw,
        "n_ord": int(ord_stats["n_ord"]),
        "n_ord_y_pos": int(ord_stats["n_ord_y_pos"]),
        "n_ord_y_neg": int(ord_stats["n_ord_y_neg"]),
        "ord_viol_frac": float(ord_stats["ord_viol_frac"]),
        "ord_signed_mm": float(ord_stats["ord_signed_mm"]),
        "ord_sum": float(ord_stats["ord_sum"]),
        "max_selfpen_mm": float(sp_stats["max_selfpen_mm"]),
        "n_selfpen": int(sp_stats["n_selfpen"]),
        "theta_max_deg": theta_max,
        "beta_l2": beta_l2,
        "lr_theta": _activity_lr(opt, "theta"),
        "lr_beta": _activity_lr(opt, "beta"),
    }
    finger_data = values["finger_data"]
    losses = finger_data["ord_losses"].detach()
    counts = finger_data["ord_counts"].detach()
    active = finger_data["ord_active"].detach()
    row["n_ord_active_fingers"] = int(active.sum())
    for finger, name in enumerate(FINGER_NAMES):
        row[f"ord_{name}"] = float(losses[finger])
        row[f"n_ord_{name}"] = int(counts[finger])
        row[f"ord_{name}_active"] = int(active[finger])
    return row


def optimise_hand(
    hand,
    hand_slot: int,
    stage4: dict,
    mano: ManoLayer,
    object_depth: np.ndarray,
    hyper: dict,
    cfg,
    device: str,
    force_full_image: bool = False,
):
    """Optimise one hand; return its loss curve, final state and render ROI."""
    masks = [np.asarray(mask).astype(bool) for mask in stage4["sam_masks"]]
    mask = masks[hand_slot]
    other_masks = [m for k, m in enumerate(masks) if k != hand_slot]
    ordinal_full = OrdinalPack.from_masks(mask, other_masks, object_depth, hyper, device)
    theta_init = np.asarray(stage4["theta_6d"][hand_slot]) if "theta_6d" in stage4 else None
    betas_init = np.asarray(stage4["betas"][hand_slot]) if "betas" in stage4 else None
    theta_prior = (
        np.asarray(stage4["stage5_theta_prior_6d"][hand_slot])
        if "stage5_theta_prior_6d" in stage4
        else None
    )
    betas_prior = (
        np.asarray(stage4["stage5_betas_prior"][hand_slot]) if "stage5_betas_prior" in stage4 else None
    )
    state = HandState(
        hand,
        stage4["T_HI"][hand_slot],
        mano,
        device=device,
        hand_scale=float(stage4["hand_scale"][hand_slot]),
        theta_6d_init=theta_init,
        betas_init=betas_init,
        theta_6d_prior=theta_prior,
        betas_prior=betas_prior,
    )
    r = hyper["refine"]
    full_K = np.asarray(hyper["camera_K"], dtype=np.float64)
    with torch.no_grad():
        initial_roi_verts, _ = state()
    if force_full_image:
        roi = full_image_roi(mask.shape)
    else:
        roi = build_stage5_roi(
            mask, initial_roi_verts, full_K, int(hyper["roi"]["margin_px"]), int(hyper["roi"]["guard_px"])
        )
    ordinal_pack = crop_ordinal_pack(ordinal_full, roi)
    renderer = HandRenderer(
        state.faces,
        crop_camera_K(full_K, roi),
        (roi.height, roi.width),
        1.0e-5 * roi.soft_sigma_scale,
        device=device,
    )
    selfpen = SelfPenetration(
        state.faces,
        cfg.mano_data_dir,
        n_points=int(r.get("selfpen_sample_points", 2000)),
        seed=int(r.get("selfpen_seed", 0)),
        radius_scale=r.get("selfpen_radius_scale", 1.0),
        tail_fraction=r.get("selfpen_tail_fraction", 0.0),
        geometry=r.get("selfpen_geometry", "capsule"),
    ).to(device)
    ord_routing = _routing(hyper, "ord")
    sp_routing = _routing(hyper, "self_pen")
    finger_min_pixels = int(r.get("finger_min_pixels", 32))
    theta_masks = theta_finger_masks(device, state.theta_6d.dtype)
    face_labels = face_finger_ids(state.faces, cfg.mano_data_dir, device)

    with torch.no_grad():
        initial_verts, _ = state()
        init_error_mm = (
            float(np.max(np.abs(initial_verts.detach().cpu().numpy() - stage4["verts_cam"][hand_slot])))
            * 1000.0
        )
    if init_error_mm > 0.1:
        raise RuntimeError(
            f"h{hand.index}: rebuilt hand differs from formal Stage 4 by {init_error_mm:.4f} mm"
        )

    T0 = state.T_h().copy()
    scale0 = float(state.hand_scale)
    last_geometry: dict = {}
    lam = hyper["lambdas"]

    def evaluate():
        verts_ord, _ = state.routed(*ord_routing)
        last_geometry["verts"] = verts_ord
        assert_roi_contains(verts_ord, full_K, roi)
        soft = renderer.soft_sil(verts_ord.detach())
        depth, mask_h, _, ord_face_ids = renderer.geometry_with_face_ids(verts_ord)
        ord_pixel_fingers = _pixel_finger_ids(ord_face_ids, face_labels)
        ordinal, ord_stats = ord_loss(depth, mask_h, soft, ordinal_pack)
        ord_finger_losses, ord_counts, ord_active = fingerwise_ord_losses(
            depth, mask_h, soft, ordinal_pack, ord_pixel_fingers, finger_min_pixels, len(FINGER_NAMES)
        )
        sp, sp_stats = selfpen(*state.routed(*sp_routing))
        priors = prior_losses(state, hyper)
        total = (
            float(lam["ord"]) * ordinal
            + float(lam["self_pen"]) * sp
            + float(lam["theta_init"]) * priors["theta_init"]
            + float(lam["beta_reg"]) * priors["beta_reg"]
        )
        return total, {
            "ord": ordinal,
            "self_pen": sp,
            "theta_init": priors["theta_init"],
            "beta_init": priors["beta_reg"],
            "ord_stats": ord_stats,
            "sp_stats": sp_stats,
            "finger_data": {
                "ord_losses": ord_finger_losses,
                "ord_counts": ord_counts,
                "ord_active": ord_active,
            },
        }

    optimizer = build_optimizer(state, hyper)
    best = BlockMinimum(hyper, optimizer)
    rows = []
    steps = int(r["steps_total"])
    for update in range(steps):
        apply_schedule(optimizer, state, update, hyper)
        optimizer.zero_grad()
        total, values = evaluate()
        if not torch.isfinite(total):
            raise RuntimeError(f"h{hand.index}: non-finite objective before update {update + 1}")
        best.observe(total)
        rows.append(_record(update, hand, optimizer, values, hyper, state))
        finger_gradient = _fingerwise_theta_gradient(
            values["finger_data"], state.theta_6d, theta_masks, hyper, verts=last_geometry["verts"]
        )
        (beta_gradient,) = torch.autograd.grad(total, state.betas, retain_graph=True)
        base_theta_loss = (
            float(lam["self_pen"]) * values["self_pen"] + float(lam["theta_init"]) * values["theta_init"]
        )
        (base_gradient,) = torch.autograd.grad(base_theta_loss, state.theta_6d, retain_graph=False)
        state.theta_6d.grad = finger_gradient + base_gradient
        state.betas.grad = beta_gradient
        if not (torch.isfinite(state.theta_6d.grad).all() and torch.isfinite(state.betas.grad).all()):
            raise RuntimeError(f"h{hand.index}: non-finite theta/beta gradient before update {update + 1}")
        optimizer.step()

    with torch.no_grad():
        total, values = evaluate()
        if best.rollback(total):
            total, values = evaluate()
        if not torch.isfinite(total):
            raise RuntimeError(f"h{hand.index}: non-finite final objective")
        rows.append(_record(steps, hand, optimizer, values, hyper, state))
        final_verts, final_joints = state()
        final_pose = rot6d_to_rotmat(state.theta_6d)

    T_delta = float(np.max(np.abs(state.T_h() - T0)))
    scale_delta = abs(float(state.hand_scale) - scale0)
    if T_delta != 0.0 or scale_delta != 0.0:
        raise RuntimeError(
            f"h{hand.index}: frozen placement changed (T {T_delta:.3e}, scale {scale_delta:.3e})"
        )
    result = {
        "hand_index": int(hand.index),
        "stage4_slot": int(hand_slot),
        "is_right": bool(hand.is_right),
        "init_rebuild_max_mm": init_error_mm,
        "T_delta": T_delta,
        "scale_delta": scale_delta,
        "n_domain": int(ordinal_pack.n_domain),
        "n_domain_y_pos": int(ordinal_pack.n_domain_y_pos),
        "verts_cam": final_verts.detach().cpu().numpy().astype(np.float64),
        "joints_cam": final_joints.detach().cpu().numpy().astype(np.float64),
        "theta_6d": state.theta_6d.detach().cpu().numpy().astype(np.float64),
        "hand_pose": final_pose.detach().cpu().numpy().astype(np.float64),
        "betas": state.betas.detach().cpu().numpy().astype(np.float64),
        "global_orient": state.global_orient.detach().cpu().numpy()[0].astype(np.float64),
        "T_HI": np.asarray(stage4["T_HI"][hand_slot], np.float64).copy(),
        "hand_scale": float(stage4["hand_scale"][hand_slot]),
        "faces": state.faces.detach().cpu().numpy().astype(np.int64),
    }
    render_roi = {
        "xyxy": [roi.x0, roi.y0, roi.x1, roi.y1],
        "full_image_hw": [roi.full_height, roi.full_width],
        "area_fraction": (roi.width * roi.height / float(roi.full_width * roi.full_height)),
        "fallback_full_image": bool(force_full_image),
    }
    return rows, result, render_roi


def optimise_sample(
    sample: dict,
    hands,
    stage4: dict,
    mano: ManoLayer,
    object_depth: np.ndarray,
    hyper: dict,
    cfg,
    device: str,
) -> dict:
    """Run one Stage 5 block for every Stage 4 hand in one sample."""
    validate_hyper(hyper)
    hyper = dict(hyper)
    started = time.perf_counter()
    all_rows: list[dict] = []
    results: list[dict] = []
    render_rois: list[dict] = []
    with full_precision_matmul():
        if len(hands) != int(stage4["n_hands"]):
            raise RuntimeError(f"Stage 1 has {len(hands)} hands, Stage 4 has {int(stage4['n_hands'])}")
        slots = {int(hi): k for k, hi in enumerate(stage4["hand_index"])}
        for hand in hands:
            if hand.index not in slots:
                raise RuntimeError(f"Stage 4 is missing hand {hand.index}")
            try:
                rows, result, render_roi = optimise_hand(
                    hand, slots[hand.index], stage4, mano, object_depth, hyper, cfg, device
                )
            except Stage5ROIOverflow as error:
                print(f"h{hand.index}: ROI guard fallback to full image: {error}", flush=True)
                rows, result, render_roi = optimise_hand(
                    hand,
                    slots[hand.index],
                    stage4,
                    mano,
                    object_depth,
                    hyper,
                    cfg,
                    device,
                    force_full_image=True,
                )
            all_rows.extend(rows)
            results.append(result)
            render_rois.append(render_roi)
            print(
                f"h{hand.index}{'R' if hand.is_right else 'L'}: "
                f"total {rows[0]['total']:.6f}->{rows[-1]['total']:.6f}  "
                f"ord {rows[0]['ord']:.6f}->{rows[-1]['ord']:.6f}  "
                f"selfpen {rows[0]['self_pen']:.6f}->"
                f"{rows[-1]['self_pen']:.6f}  "
                f"theta_init {rows[0]['theta_init']:.6f}->"
                f"{rows[-1]['theta_init']:.6f}  "
                f"beta_init {rows[0]['beta_init']:.6f}->"
                f"{rows[-1]['beta_init']:.6f}",
                flush=True,
            )
    return {
        "sample": sample,
        "rows": all_rows,
        "results": results,
        "render_rois": render_rois,
        "elapsed_s": time.perf_counter() - started,
    }


def _temp_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, value = tempfile.mkstemp(prefix=path.name + ".tmp.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    return Path(value)


def write_csv(path: Path, rows: list[dict]) -> None:
    tmp = _temp_path(path)
    try:
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    tmp = _temp_path(path)
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_plot(
    path: Path,
    rows: list[dict],
    *,
    title: str = "Stage 5 blocks",
    xlabel: str = "completed Stage 5 Adam updates",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = [
        ("total", "Weighted total loss"),
        ("ord", "Raw ordinal loss"),
        ("self_pen", "Raw self-penetration loss (m)"),
        ("theta_init", "Raw theta-initialisation prior"),
        ("beta_init", "Raw beta-initialisation prior"),
    ]
    fig, axes = plt.subplots(len(specs), 1, figsize=(10, 3.2 * len(specs)), sharex=True)
    for hand in sorted({int(row["hand"]) for row in rows}):
        subset = [row for row in rows if int(row["hand"]) == hand]
        side = subset[0]["side"]
        colour = "#E66100" if side == "R" else "#0072B2"
        for ax, (key, panel_title) in zip(axes, specs):
            ax.plot(
                [row["step"] for row in subset],
                [row[key] for row in subset],
                color=colour,
                linewidth=1.8,
                label=f"h{hand}{side}",
            )
            ax.set_title(panel_title)
            ax.set_ylabel("loss")
            ax.grid(True, linewidth=0.6, alpha=0.25)
    for ax in axes:
        ax.legend(frameon=False)
    axes[-1].set_xlabel(xlabel)
    fig.suptitle(title, fontsize=13, y=0.998)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.99))
    tmp = _temp_path(path)
    try:
        fig.savefig(tmp, dpi=160, bbox_inches="tight")
        os.replace(tmp, path)
    finally:
        plt.close(fig)
        tmp.unlink(missing_ok=True)


def write_npz(
    path: Path,
    sample: dict,
    stage4: dict,
    results: list[dict],
    *,
    rec=None,
    schema_version: int | None = None,
    input_fingerprint: str | None = None,
    report_rows: list[dict] | None = None,
    extra_payload: dict | None = None,
) -> None:
    payload = {
        "sample_key": sample["key"],
        "hand_index": np.asarray([r["hand_index"] for r in results], np.int32),
        "is_right": np.asarray([r["is_right"] for r in results], np.uint8),
        "verts_cam": np.stack([r["verts_cam"] for r in results]),
        "joints_cam": np.stack([r["joints_cam"] for r in results]),
        "theta_6d": np.stack([r["theta_6d"] for r in results]),
        "hand_pose": np.stack([r["hand_pose"] for r in results]),
        "betas": np.stack([r["betas"] for r in results]),
        "T_HI": np.stack([r["T_HI"] for r in results]),
        "hand_scale": np.asarray([r["hand_scale"] for r in results]),
        "faces": np.stack([r["faces"] for r in results]),
        "stage4_verts_cam": np.stack([stage4["verts_cam"][r["stage4_slot"]] for r in results]),
        "stage4_joints_cam": np.stack([stage4["joints_cam"][r["stage4_slot"]] for r in results]),
        "stage4_T_HI": np.stack([stage4["T_HI"][r["stage4_slot"]] for r in results]),
        "stage4_hand_scale": np.asarray([stage4["hand_scale"][r["stage4_slot"]] for r in results]),
    }
    if rec is not None:
        payload.update(
            {
                "global_orient": np.stack([r["global_orient"] for r in results]),
                "verts_world": np.stack([rec.camera.cam_to_world(r["verts_cam"]) for r in results]),
                "joints_world": np.stack([rec.camera.cam_to_world(r["joints_cam"]) for r in results]),
                "schema_version": np.int32(schema_version),
                "input_fingerprint": np.asarray(input_fingerprint),
                "report_rows_json": np.asarray(json.dumps(report_rows or [], ensure_ascii=False)),
            }
        )
    if extra_payload:
        payload.update(extra_payload)
    tmp = _temp_path(path)
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_scene(
    path: Path, object_verts: np.ndarray, object_faces: np.ndarray, stage4: dict, results: list[dict]
) -> None:
    """The object mesh, the Stage 4 hands in grey and the refined hands, as GLB.

    One named group per body so a viewer can toggle the grey starting pose
    against the refined one.
    """
    parts = [glb_view.mesh_part("object_mesh", object_verts, object_faces, COLOR_OBJECT)]
    for result in results:
        side = "R" if result["is_right"] else "L"
        parts.append(
            glb_view.mesh_part(
                f"stage4_{result['hand_index']}_{side}",
                stage4["verts_cam"][result["stage4_slot"]],
                result["faces"],
                COLOR_STAGE4,
            )
        )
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


def make_summary(
    sample: dict, rows: list[dict], results: list[dict], elapsed_s: float, config: dict
) -> dict:
    hands = []
    for result in results:
        hand = result["hand_index"]
        curve = [row for row in rows if int(row["hand"]) == hand]
        first, last = curve[0], curve[-1]
        hand_summary = {
            "hand": hand,
            "side": "R" if result["is_right"] else "L",
            "init_rebuild_max_mm": result["init_rebuild_max_mm"],
            "T_delta": result["T_delta"],
            "scale_delta": result["scale_delta"],
            "n_domain": result["n_domain"],
            "n_domain_y_pos": result["n_domain_y_pos"],
            "total_start": first["total"],
            "total_end": last["total"],
            "total_min": min(row["total"] for row in curve),
            "ord_start": first["ord"],
            "ord_end": last["ord"],
            "ord_min": min(row["ord"] for row in curve),
            "self_pen_start": first["self_pen"],
            "self_pen_end": last["self_pen"],
            "theta_init_start": first["theta_init"],
            "theta_init_end": last["theta_init"],
            "theta_init_min": min(row["theta_init"] for row in curve),
            "beta_init_start": first["beta_init"],
            "beta_init_end": last["beta_init"],
            "beta_init_min": min(row["beta_init"] for row in curve),
            "ord_viol_frac_start": first["ord_viol_frac"],
            "ord_viol_frac_end": last["ord_viol_frac"],
            "n_ord_start": first["n_ord"],
            "n_ord_end": last["n_ord"],
            "n_ord_y_pos_start": first["n_ord_y_pos"],
            "n_ord_y_neg_start": first["n_ord_y_neg"],
            "n_ord_y_pos_end": last["n_ord_y_pos"],
            "n_ord_y_neg_end": last["n_ord_y_neg"],
            "theta_max_deg": last["theta_max_deg"],
            "beta_l2": last["beta_l2"],
            "max_selfpen_mm": last["max_selfpen_mm"],
        }
        finger_summary = {
            "min_pixels": int(config["fingerwise_theta"]["min_pixels"]),
            "ord_active_start": first["n_ord_active_fingers"],
            "ord_active_end": last["n_ord_active_fingers"],
            "fingers": {},
        }
        for name in FINGER_NAMES:
            finger_summary["fingers"][name] = {
                "ord_start": first[f"ord_{name}"],
                "ord_end": last[f"ord_{name}"],
                "n_ord_start": first[f"n_ord_{name}"],
                "n_ord_end": last[f"n_ord_{name}"],
            }
        hand_summary["fingerwise_theta"] = finger_summary
        hands.append(hand_summary)
    return {
        "sample": sample["key"],
        "elapsed_s": float(elapsed_s),
        "config": config,
        "hands": hands,
    }
