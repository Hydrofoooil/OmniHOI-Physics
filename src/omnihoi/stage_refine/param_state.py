"""Optimizable state for one hand + the single-Adam/three-group schedule.

Parameters (all right-hand space; mirroring happens at the vertex level):
  - theta_6d (15,6): finger joint rotations. The MANO global orient is FROZEN
    (a buffer) — global rotation belongs exclusively to T_h.
  - betas (10,)
  - Th_rot6d (6,), Th_trans (3,): the camera-frame rigid transform, initialized
    from Stage 4's T_HI.
  - hand_scale: frozen uniform scale from Stage 4, applied about the current
    MANO wrist before T_h; it is never an optimizer parameter.

Unlock schedule: T_h at unlock_Th_at (0 by default, i.e. from the first step),
theta at unlock_theta_at, beta at unlock_beta_at; cosine decay on every group
over the tail. Parking an unlock past steps_total freezes that group for the
whole run, which is how a single-variable phase is expressed (Stage 5 parks
T_h, Stage 6 parks beta). ``refine.Th_rot_mode`` ``locked`` additionally keeps
the rigid rotation still while the translation moves.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from omnihoi.mano_layer import ManoLayer, rot6d_to_rotmat, rotmat_to_6d


class _GradGain(torch.autograd.Function):
    """Identity forward, gradient scaled on the way back.

    An autograd Function rather than the usual
    `g * x + (1 - g) * x.detach()` because that arithmetic reassociates in
    float32 and shifted vertices by ~0.1 um. Harmless in itself, but it would
    mean two routings of the same hand are not quite the same hand.

    Written in the ``setup_context`` style with ``generate_vmap_rule`` so a
    batched vector-Jacobian product (``is_grads_batched=True``) can pass
    through it: the finger-routed gradients pull several backward passes
    through this node at once.  Forward and backward values are unchanged.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x: torch.Tensor, gain: float) -> torch.Tensor:
        return x.view_as(x)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        ctx.gain = inputs[1]

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out * ctx.gain, None


def grad_gain(param: torch.Tensor, gain: float) -> torch.Tensor:
    """Same value, gradient multiplied by `gain`.

    Which loss is allowed to move which variable is the whole point of the
    weight matrix: depth residuals have no business bending finger joints even
    though the rendered depth depends on them. Detaching does that for gain 0;
    this generalises it to a partial gain and leaves the forward value alone,
    so the loss that gets reported is still the loss.
    """
    if gain == 1.0:
        return param
    if gain == 0.0:
        return param.detach()
    return _GradGain.apply(param, gain)


class HandState(torch.nn.Module):
    def __init__(
        self,
        hand,
        T_HI: np.ndarray,
        mano: ManoLayer,
        device="cuda",
        hand_scale: float = 1.0,
        theta_6d_init: np.ndarray | None = None,
        betas_init: np.ndarray | None = None,
        theta_6d_prior: np.ndarray | None = None,
        betas_prior: np.ndarray | None = None,
        T_HI_prior: np.ndarray | None = None,
    ):
        """Initial values and regularizer anchors can be supplied separately.

        ``theta_6d_init`` / ``betas_init`` choose the state being optimized.
        The optional ``*_prior`` values and ``T_HI_prior`` keep one fixed
        objective anchor across block-restarted alternating optimizers. When
        omitted, every prior remains anchored to its initial value exactly as
        in the formal Stage 5/6 runners.
        """
        super().__init__()
        self.mano = mano
        self.is_right = hand.is_right
        self.register_buffer(
            "global_orient", torch.as_tensor(hand.global_orient, dtype=torch.float32)[None]
        )
        theta = (
            rot6d_to_rotmat(torch.as_tensor(theta_6d_init, dtype=torch.float32))
            if theta_6d_init is not None
            else torch.as_tensor(hand.hand_pose, dtype=torch.float32)
        )
        self.theta_6d = torch.nn.Parameter(rotmat_to_6d(theta))
        self.betas = torch.nn.Parameter(
            torch.as_tensor(hand.betas if betas_init is None else betas_init, dtype=torch.float32)
        )
        self.Th_rot6d = torch.nn.Parameter(rotmat_to_6d(torch.as_tensor(T_HI[:3, :3], dtype=torch.float32)))
        self.Th_trans = torch.nn.Parameter(torch.as_tensor(T_HI[:3, 3], dtype=torch.float32))
        self.register_buffer("hand_scale", torch.tensor(float(hand_scale), dtype=torch.float32))
        # frozen copies for the priors; the alternating runner keeps these anchors
        # fixed while handing a newer parameter state into each block.
        theta_anchor = (
            self.theta_6d.detach().clone()
            if theta_6d_prior is None
            else torch.as_tensor(theta_6d_prior, dtype=torch.float32)
        )
        beta_anchor = (
            self.betas.detach().clone()
            if betas_prior is None
            else torch.as_tensor(betas_prior, dtype=torch.float32)
        )
        if T_HI_prior is None:
            rotation_anchor = self.Th_rot6d.detach().clone()
            translation_anchor = self.Th_trans.detach().clone()
        else:
            prior = np.asarray(T_HI_prior, dtype=np.float64)
            rotation_anchor = rotmat_to_6d(torch.as_tensor(prior[:3, :3], dtype=torch.float32))
            translation_anchor = torch.as_tensor(prior[:3, 3], dtype=torch.float32)
        self.register_buffer("theta_init", theta_anchor)
        self.register_buffer("betas_init", beta_anchor)
        self.register_buffer("Th_rot6d_init", rotation_anchor)
        self.register_buffer("Th_trans_init", translation_anchor)
        self.to(device)

    def posed(self, g_theta: float = 1.0, g_beta: float = 1.0):
        """MANO output in its own frame: side-corrected and scaled, pre-T_h.

        Everything here depends on theta and beta; nothing here depends on
        T_h. The two gains scale how much gradient reaches theta and beta
        without changing any value.
        """
        hand_pose = rot6d_to_rotmat(grad_gain(self.theta_6d, g_theta))[None]
        betas = grad_gain(self.betas, g_beta)[None]
        verts, joints = self.mano(self.global_orient, hand_pose, betas)
        verts = self.mano.apply_side(verts, self.is_right)[0]
        joints = self.mano.apply_side(joints, self.is_right)[0]
        wrist = joints[0]
        verts = wrist + self.hand_scale * (verts - wrist)
        joints = wrist + self.hand_scale * (joints - wrist)
        return verts, joints

    def rotation(self, g_Th: float = 1.0) -> torch.Tensor:
        """-> R (3,3): the camera-frame rigid rotation.

        One place builds it, so the priors, the reported diagnostics and the
        saved T_h all describe the same rotation the renderer used.
        """
        return rot6d_to_rotmat(grad_gain(self.Th_rot6d, g_Th))

    def rigid(self, g_Th: float = 1.0):
        """-> (R (3,3), t (3,)): the optimizable camera-frame placement."""
        return self.rotation(g_Th), grad_gain(self.Th_trans, g_Th)

    def routed(self, g_theta: float = 1.0, g_beta: float = 1.0, g_Th: float = 1.0):
        """Camera-frame verts/joints whose gradient is gated per variable.

        The values are identical for every choice of gains; only the backward
        pass differs, so two routings of the same hand can be compared term by
        term without re-checking that they describe the same geometry.
        """
        verts, joints = self.posed(g_theta, g_beta)
        R, t = self.rigid(g_Th)
        return verts @ R.T + t, joints @ R.T + t

    def forward(self):
        """-> verts (778,3), joints (21,3) in the camera frame, meters."""
        return self.routed()

    @property
    def faces(self) -> torch.Tensor:
        return self.mano.faces_for_side(self.is_right)

    def T_h(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.rotation().detach().cpu().numpy()
        T[:3, 3] = self.Th_trans.detach().cpu().numpy()
        return T


def build_optimizer(state: HandState, hyper: dict) -> torch.optim.Adam:
    r = hyper["refine"]
    groups = [
        {"params": [state.Th_rot6d, state.Th_trans], "lr": r["lr_Th"], "name": "Th"},
        {"params": [state.theta_6d], "lr": r["lr_theta"], "name": "theta"},
        {"params": [state.betas], "lr": r["lr_beta"], "name": "beta"},
    ]
    betas = tuple(r.get("adam_betas", (0.9, 0.999)))
    coordinates = r.get("rotation_coordinates", "6d")
    if coordinates == "6d":
        return torch.optim.Adam(groups, betas=betas)
    if coordinates in ("quaternion", "mano_quaternion", "mano_mrp"):
        from .rotation_adam import QuaternionAdam

        return QuaternionAdam(
            groups,
            betas=betas,
            include_wrist=coordinates == "quaternion",
            local_mrp=coordinates == "mano_mrp",
        )
    if coordinates == "anatomical":
        from .rotation_adam import QuaternionAdam
        from .digit_chart import chart_for

        factors = tuple(r["axis_gains"])
        if len(factors) != 5 or min(factors) <= 0.0:
            raise ValueError("Expected five positive anatomical axis factors")
        return QuaternionAdam(groups, betas=betas, local_mrp=True, axes=chart_for(state.mano, factors))
    if coordinates in ("centered", "centered_metric", "centered_mrp"):
        from .rotation_adam import QuaternionAdam, CenteredPlacement

        if r["Th_rot_mode"] != "free" or r["lr_Th"] <= 0.0:
            raise ValueError("centering requires an active free wrist")
        with torch.no_grad():
            c = state.posed()[0].mean(0)
        unit = state.hand_scale if coordinates == "centered_metric" else 1.0
        placement = CenteredPlacement(state.Th_rot6d, state.Th_trans, c, unit)
        return QuaternionAdam(
            groups, betas=betas, local_mrp=coordinates == "centered_mrp", centered=placement
        )
    raise ValueError(f"Invalid rotation coordinates {coordinates}")


def group_activity(step: int, hyper: dict) -> dict:
    """Which of the three parameter groups may move at `step`.

    T_h reads `unlock_Th_at` and defaults to 0, so every configuration written
    before the key existed keeps placing the hand from the first step. Setting
    it past `steps_total` is what a theta- or beta-only phase looks like: the
    group is frozen by the schedule rather than by a zero learning rate, so it
    is visible in the run's own `active` record instead of having to be
    inferred from the weights.
    """
    r = hyper["refine"]
    return {
        "Th": step >= int(r.get("unlock_Th_at", 0)),
        "theta": step >= r["unlock_theta_at"],
        "beta": step >= r["unlock_beta_at"],
    }


def apply_schedule(opt: torch.optim.Adam, state: HandState, step: int, hyper: dict) -> dict:
    """Freeze/unfreeze groups + cosine tail. Returns the active-group map."""
    active = group_activity(step, hyper)
    r = hyper["refine"]
    mode = str(r.get("Th_rot_mode", "free"))
    if mode not in ("free", "locked"):
        raise ValueError(f"refine.Th_rot_mode must be free or locked, got {mode!r}")
    state.Th_rot6d.requires_grad_(active["Th"] and mode == "free")
    state.Th_trans.requires_grad_(active["Th"])
    state.theta_6d.requires_grad_(active["theta"])
    state.betas.requires_grad_(active["beta"])

    if step >= r["cosine_tail_from"]:
        frac = (step - r["cosine_tail_from"]) / max(1, r["steps_total"] - r["cosine_tail_from"])
        scale = 0.5 * (1.0 + math.cos(math.pi * frac))
    else:
        scale = 1.0
    base = {"Th": r["lr_Th"], "theta": r["lr_theta"], "beta": r["lr_beta"]}
    for g in opt.param_groups:
        g["lr"] = base[g["name"]] * scale
    return active


class BlockMinimum:
    """Retain the best Adam iterate of this block, including the entering state.

    Ranking uses the stage's existing objective before the crossing guard.
    A pair of interacting hands must be snapshotted and restored together.
    No optimizer moments cross block boundaries in the alternating solver.
    """

    def __init__(self, hyper: dict, *optimizers) -> None:
        self.enabled = bool(hyper["refine"].get("keep_best", False))
        self.params = tuple(
            p
            for opt in optimizers
            for group in opt.param_groups
            for p in group["params"]
            if group["lr"] > 0
        )
        self.minimum = math.inf
        self.best = None

    @torch.no_grad()
    def observe(self, total: torch.Tensor) -> None:
        if self.enabled:
            value = float(total.detach())
            if value < self.minimum:
                self.minimum = value
                self.best = tuple(p.detach().clone() for p in self.params)

    @torch.no_grad()
    def rollback(self, total: torch.Tensor) -> bool:
        if not self.enabled or self.best is None or float(total) <= self.minimum:
            return False
        for p, best in zip(self.params, self.best):
            p.copy_(best)
        return True
