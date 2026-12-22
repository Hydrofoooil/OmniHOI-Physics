"""Explicit depth-ordering loss: who is in front where hand and object overlap.

The one relationship a grasp is judged on is whether a finger passes in front
of the object or behind it, and image terms are blind along the ray exactly
where hand and object overlap.  This term is written directly on that
relationship.  On every pixel where the hand and the object are both drawn:

    Delta = D_h - D_o          negative means the hand rendered nearer

and the segmentation says which sign it should have: the SAM 3.1 hand mask
claims the hand is the visible surface (y = +1, so Delta should be negative),
and inside the object's own silhouette a pixel the hand mask does not claim is
the object showing through (y = -1, so Delta should be positive).  Both cases
are "y * Delta should be negative"; each pixel pays ``sigmoid(y * Delta / s)``
(``s`` turns metres into a dimensionless margin, 5 mm), so the weighted mean is
the SHARE of the scored domain that is on the wrong side -- an area statement,
not a depth one: a badly wrong pixel saturates instead of dominating the term
(with an unbounded softplus the top 1% of pixels produced a median 29.5% of the
value).

Two things this deliberately does NOT do:

  - It never passes gradient into the weights.  The weight W is the soft hand
    silhouette over the overlap; a differentiable W would offer the optimiser a
    shortcut -- slide the hand sideways until nothing overlaps -- so W is
    detached and the term only ever pushes along depth.
  - It does not trust the segmentation near its own boundary.  The hand/object
    interface is where promptable segmentation is least reliable and where
    ordering pixels are densest, so a band of ``ord_erode_px`` pixels either
    side of the hand mask boundary is dropped, as is a band inside the object's
    silhouette where the rendered object depth grazes the surface.

The term is the W-weighted MEAN rather than the sum of the design note
(param1.md), so its lambda means the same on a hand covering 500 pixels and one
covering 50,000; the raw sum is reported in the stats.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

DEFAULT_SCALE_M = 0.005
DEFAULT_ERODE_PX = 4

ORD_STATS_OFF = {
    "n_ord": 0,
    "n_ord_y_pos": 0,
    "n_ord_y_neg": 0,
    "ord_viol_frac": 0.0,
    "ord_signed_mm": 0.0,
    "ord_sum": 0.0,
}


def _boundary_distance(mask: np.ndarray) -> np.ndarray:
    """Per-pixel distance to the nearest pixel on the other side of `mask`.

    One map for both sides, so a single threshold drops a symmetric band around
    the boundary instead of only eroding the inside of the region.
    """
    m = mask.astype(np.uint8)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    return np.where(mask, inside, outside)


def valid_pixels(shape: tuple[int, int], other_masks: list[np.ndarray]) -> np.ndarray:
    """Pixels this hand may be scored on: everywhere the OTHER hands are not.

    Their masks are dilated first, because a pixel just outside a hand still
    belongs to it as far as any ordering comparison goes -- the segmentation
    boundary is not that sharp.
    """
    other = np.zeros(shape, bool)
    for other_mask in other_masks:
        om = np.asarray(other_mask, dtype=bool)
        if om.any():
            kd = max(3, int(0.05 * np.sqrt(om.sum())) | 1)
            other |= cv2.dilate(om.astype(np.uint8), np.ones((kd, kd), np.uint8)).astype(bool)
    return ~other


class OrdinalPack:
    """Everything the ordering term needs that does not change between steps.

    The object pose and the segmentation are fixed, so the domain, the sign map
    and the object depth are all built once per hand.  Only the hand's depth and
    its soft silhouette are recomputed per step.
    """

    def __init__(
        self, M_h: np.ndarray, D_O: torch.Tensor, valid: np.ndarray, scale_m: float, erode_px: int
    ):
        obj = torch.isfinite(D_O).cpu().numpy()
        M_h = np.asarray(M_h, dtype=bool)
        valid = np.asarray(valid, dtype=bool)
        confident = _boundary_distance(M_h) > erode_px
        obj_core = obj & (_boundary_distance(obj) > erode_px)
        domain = obj_core & confident & valid

        device = D_O.device
        self.D_O = D_O
        self.domain = torch.as_tensor(domain, device=device)
        self.y = torch.as_tensor(np.where(M_h, 1.0, -1.0).astype(np.float32), device=device)
        self.scale_m = float(scale_m)
        # what the term COULD see if the hand covered the whole overlap; the
        # per-step n_ord is this intersected with the current rendered mask, so
        # comparing the two says whether the hand is even in the right place
        self.n_domain = int(domain.sum())
        self.n_domain_y_pos = int((domain & M_h).sum())

    @classmethod
    def from_masks(
        cls,
        mask: np.ndarray,
        other_masks: list[np.ndarray],
        object_depth: np.ndarray,
        hyper: dict,
        device: str,
    ) -> "OrdinalPack":
        """Build on the full image from this hand's mask, the other hands' masks
        (their dilated area leaves the domain) and the rendered object depth."""
        r = hyper["refine"]
        mask = np.asarray(mask, dtype=bool)
        return cls(
            M_h=mask,
            D_O=torch.as_tensor(np.asarray(object_depth, np.float32), device=device),
            valid=valid_pixels(mask.shape, other_masks),
            scale_m=float(r.get("ord_scale_m", DEFAULT_SCALE_M)),
            erode_px=int(r.get("ord_erode_px", DEFAULT_ERODE_PX)),
        )


def ord_weight(soft_h: torch.Tensor) -> torch.Tensor:
    """The soft hand silhouette as the ordering weight W, detached."""
    return soft_h.detach()


def ord_loss(depth_h: torch.Tensor, mask_h: torch.Tensor, soft_h: torch.Tensor, pack: OrdinalPack):
    """-> (loss, stats). `depth_h` carries the gradient; nothing else does.

    `mask_h` is the hard rendered mask, which is what makes `depth_h` finite on
    the pixels selected here; `soft_h` is the soft silhouette, used only as the
    weight and detached on the way in.
    """
    sel = pack.domain & mask_h.detach()
    n_ord = int(sel.sum())
    if n_ord == 0:
        return depth_h.new_zeros(()), dict(ORD_STATS_OFF)

    y = pack.y[sel]
    delta = depth_h[sel] - pack.D_O[sel]
    w = ord_weight(soft_h)[sel]
    signed = y * delta
    u = signed / pack.scale_m
    penalty = torch.sigmoid(u)
    w_sum = w.sum().clamp(min=1e-6)
    loss = (w * penalty).sum() / w_sum

    with torch.no_grad():
        stats = {
            "n_ord": n_ord,
            # the diagnostic the design note asks for: a frame where one sign
            # is absent constrains the depth from one side only
            "n_ord_y_pos": int((y > 0).sum()),
            "n_ord_y_neg": int((y < 0).sum()),
            "ord_viol_frac": float((w * (signed > 0).float()).sum() / w_sum),
            "ord_signed_mm": float((w * signed).sum() / w_sum) * 1000.0,
            "ord_sum": float((w * penalty).sum()),
        }
    return loss, stats


def fingerwise_ord_losses(
    depth_h: torch.Tensor,
    mask_h: torch.Tensor,
    soft_h: torch.Tensor,
    pack: OrdinalPack,
    pixel_finger_ids: torch.Tensor,
    min_pixels: int,
    n_fingers: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-finger pixel means, support counts, and active flags."""
    if min_pixels <= 0 or n_fingers <= 0:
        raise ValueError("min_pixels and n_fingers must be positive")
    if pixel_finger_ids.shape != depth_h.shape:
        raise ValueError(f"pixel_finger_ids shape {pixel_finger_ids.shape} != {depth_h.shape}")

    domain = pack.domain & mask_h.detach()
    losses = []
    counts = []
    active = []
    for finger in range(n_fingers):
        sel = domain & (pixel_finger_ids == finger)
        count = int(sel.sum())
        counts.append(count)
        active.append(count >= min_pixels)
        if count < min_pixels:
            losses.append(depth_h.new_zeros(()))
            continue
        y = pack.y[sel]
        signed = y * (depth_h[sel] - pack.D_O[sel])
        u = signed / pack.scale_m
        penalty = torch.sigmoid(u)
        weight = ord_weight(soft_h)[sel]
        losses.append((weight * penalty).sum() / weight.sum().clamp(min=1e-6))
    return (
        torch.stack(losses),
        torch.as_tensor(counts, dtype=torch.long, device=depth_h.device),
        torch.as_tensor(active, dtype=torch.bool, device=depth_h.device),
    )
