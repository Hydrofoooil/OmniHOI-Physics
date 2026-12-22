"""Adam in a quaternion or local rotation chart with the original MANO interface.

The two stages produce derivatives w.r.t. the first two rotation columns.
Apply the chain rule after finger routing, then take an ordinary Adam step
in rotation coordinates. No limits, geometric energies, or
anchors are changed. The visible parameter groups are also what a block
rollback snapshots. Like the 6D optimizer, this object lives for one block.
"""

from __future__ import annotations
import torch
from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix
from omnihoi.mano_layer import rotmat_to_6d, rot6d_to_rotmat


def rotation_columns(coordinates, initial_matrix=None, axes=None):
    if initial_matrix is None:
        return rotmat_to_6d(quaternion_to_matrix(coordinates))
    # Modified Rodrigues parameters at the entrance of a block. The
    # rational map is smooth at zero and covers all rotations needed by
    # a ten-step local update. Derivatives follow the same chart in both
    # phases, regardless of the initial MANO articulation.
    if axes is not None:
        coordinates = (axes @ coordinates.unsqueeze(-1)).squeeze(-1)
    squared = coordinates.square().sum(dim=-1, keepdim=True)
    q = torch.cat([1.0 - squared, 2.0 * coordinates], dim=-1) / (1.0 + squared)
    relative = quaternion_to_matrix(q)
    if axes is not None:
        # A template flexion axis lives in the parent frame.
        return rotmat_to_6d(relative @ initial_matrix)
    return rotmat_to_6d(initial_matrix @ relative)


class CenteredPlacement:
    """Local chart for the same free rigid transform, centered on the hand.

    At chart origin the transformed hand center is R0 c + t0. A rotation
    about it should not also translate the center by (R-R0)c. The reference
    point, pose and scale are fixed for one contact block.
    """

    def __init__(self, rotation, translation, center, unit):
        self.rotation = rotation
        self.translation = translation
        self.center = center.detach().clone()
        self.unit = unit
        self.R0 = rot6d_to_rotmat(rotation.detach())
        self.t0 = translation.detach().clone()
        self.r = torch.nn.Parameter(torch.zeros_like(self.t0))
        self.t = torch.nn.Parameter(torch.zeros_like(self.t0))

    def rigid(self):
        cols = rotation_columns(self.r, self.R0)
        now = rot6d_to_rotmat(cols)
        return cols, self.t0 + self.t * self.unit + (self.R0 - now) @ self.center

    def gradients(self):
        if self.rotation.grad is None and self.translation.grad is None:
            return
        derivatives = tuple(
            p.grad if p.grad is not None else torch.zeros_like(p) for p in (self.rotation, self.translation)
        )
        self.r.grad, self.t.grad = torch.autograd.grad(
            self.rigid(), (self.r, self.t), grad_outputs=derivatives
        )

    @torch.no_grad()
    def update(self):
        r, t = self.rigid()
        self.rotation.copy_(r)
        self.translation.copy_(t)


class QuaternionAdam:
    def __init__(
        self, groups, *, betas=(0.9, 0.999), include_wrist=False, local_mrp=False, centered=None, axes=None
    ):
        self.param_groups = groups
        self.maps = []
        self.axes = axes
        self.placement = centered
        latent_groups = []
        for group in groups:
            if centered is not None and group["name"] == "Th":
                if (
                    group["params"][0] is not centered.rotation
                    or group["params"][1] is not centered.translation
                ):
                    raise ValueError("mismatched placement parameters")
                latent_groups.append(dict(group, params=[centered.r, centered.t]))
                continue
            latent = []
            for j, param in enumerate(group["params"]):
                if group["name"] == "theta" or (include_wrist and group["name"] == "Th" and j == 0):
                    R = rot6d_to_rotmat(param.detach())
                    if local_mrp and group["name"] == "theta":
                        q = torch.nn.Parameter(torch.zeros_like(param[..., :3]))
                        origin = R
                    else:
                        q = torch.nn.Parameter(matrix_to_quaternion(R))
                        origin = None
                    self.maps.append((param, q, origin))
                    latent.append(q)
                else:
                    latent.append(param)
            latent_groups.append(dict(group, params=latent))
        self._adam = torch.optim.Adam(latent_groups, betas=betas)

    def zero_grad(self, set_to_none=True):
        self._adam.zero_grad(set_to_none=set_to_none)
        if self.placement is not None:
            self.placement.rotation.grad = self.placement.translation.grad = None
        for param, _, _ in self.maps:
            param.grad = None

    def step(self):
        for a, b in zip(self.param_groups, self._adam.param_groups):
            b["lr"] = a["lr"]
        with torch.enable_grad():
            if self.placement is not None:
                self.placement.gradients()
            for param, q, origin in self.maps:
                if param.grad is not None:
                    cols = rotation_columns(q, origin, self.axes)
                    (q.grad,) = torch.autograd.grad(cols, q, param.grad.detach())
        self._adam.step()
        if self.placement is not None:
            self.placement.update()
        with torch.no_grad():
            for param, q, origin in self.maps:
                if q.grad is not None:
                    if origin is None:
                        q.copy_(torch.nn.functional.normalize(q, dim=-1))
                    param.copy_(rotation_columns(q, origin, self.axes))
