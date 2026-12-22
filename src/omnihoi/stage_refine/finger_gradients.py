"""Finger-routed theta gradients in one batched vector-Jacobian product.

Both refinement stages route each finger's loss to that finger's own rows of
``theta``: the routed gradient is ``sum_f mask_f * dL_f/dtheta``.  Computing
it literally costs one backward pass per finger, and every one of them walks
the whole MANO kinematic chain again.  The chain rule splits that walk:

    dL_f/dtheta = (dverts/dtheta)^T (dL_f/dverts)

The five ``dL_f/dverts`` are cheap (they stop at the vertices, so the loss
side -- SDF sampling, rasterizer, distance queries -- is traversed but MANO is
not) and the five MANO transposed-Jacobian products are then done as *one*
batched VJP over the stacked vertex gradients (``is_grads_batched=True``, i.e.
``vmap`` over the backward of the theta->verts subgraph).  The result equals
the per-finger sum up to floating-point reassociation.

Preconditions: ``finger_losses`` must depend on ``theta`` only through
``verts`` (true for both stages: the ordinal/grasp finger terms read the
routed vertices and nothing else), and ``verts`` must still hold its graph.
"""

from __future__ import annotations

import torch


def _batched(
    finger_losses: torch.Tensor,
    weights,
    verts: torch.Tensor,
    theta: torch.Tensor,
    masks: torch.Tensor,
    retain_graph: bool,
) -> torch.Tensor:
    active = [finger for finger, weight in enumerate(weights) if weight != 0.0]
    gradient = torch.zeros_like(theta)
    if not active:
        return gradient
    vertex_grads = []
    for finger in active:
        (grad_v,) = torch.autograd.grad(
            float(weights[finger]) * finger_losses[finger], verts, retain_graph=True, allow_unused=True
        )
        vertex_grads.append(torch.zeros_like(verts) if grad_v is None else grad_v)
    stacked = torch.stack(vertex_grads)
    (jacobian_products,) = torch.autograd.grad(
        verts,
        theta,
        grad_outputs=stacked,
        is_grads_batched=True,
        retain_graph=retain_graph,
        allow_unused=True,
    )
    if jacobian_products is None:
        return gradient
    for row, finger in enumerate(active):
        gradient.add_(jacobian_products[row] * masks[finger])
    return gradient


def routed_finger_gradient(
    finger_losses: torch.Tensor,
    weights,
    verts: torch.Tensor,
    theta: torch.Tensor,
    masks: torch.Tensor,
    retain_graph: bool = True,
) -> torch.Tensor:
    """``sum_f weights[f] * mask_f * dL_f/dtheta`` for the active fingers.

    ``weights`` are per-finger scalars (loss weight, per-finger gain, and
    ``1/n_active``-style normalisation folded together; zero disables a
    finger).  ``masks`` is ``(5, theta.shape[0], 1)``.
    """
    return _batched(finger_losses, weights, verts, theta, masks, retain_graph)
