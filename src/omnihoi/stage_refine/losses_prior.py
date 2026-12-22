"""Fixed-anchor priors shared by Stage 5 and Stage 6.

``theta_init`` is the squared Frobenius distance of every finger rotation to
its anchor, ``beta_reg`` the squared distance of the MANO shape to its anchor.
The anchors are the ``*_init`` buffers of ``HandState`` (fixed across the
alternating blocks).
"""

from __future__ import annotations

from omnihoi.mano_layer import rot6d_to_rotmat


def prior_losses(state, hyper: dict) -> dict:
    del hyper
    R_now = rot6d_to_rotmat(state.theta_6d)
    R_init = rot6d_to_rotmat(state.theta_init)
    theta_init_l = ((R_now - R_init) ** 2).sum(dim=(-1, -2)).sum()
    beta_l = ((state.betas - state.betas_init) ** 2).sum()
    return {"theta_init": theta_init_l, "beta_reg": beta_l}
