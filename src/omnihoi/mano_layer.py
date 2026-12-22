"""Differentiable MANO forward matching WiLoR's wrapper exactly.

WiLoR's MANO (wilor/models/mano_wrapper.py) is smplx.MANOLayer plus:
  - 5 fingertip vertices appended (smplx.vertex_ids['mano'])
  - joints reordered to the 21-joint OpenPose convention
    (wrist, thumb..pinky, proximal->tip) — same order as YOLO-pose targets.

Inputs are rotation matrices (MANOLayer semantics), in the RIGHT-hand space —
exactly what C_wilor npz files store for both hands. Left hands are handled
at the vertex level: x-mirror (linear, differentiable) + face winding flip.
"""

from __future__ import annotations

import numpy as np
import torch

MANO_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


class ManoLayer(torch.nn.Module):
    def __init__(self, mano_data_dir: str):
        super().__init__()
        import smplx
        from smplx.vertex_ids import vertex_ids

        self.mano = smplx.MANOLayer(model_path=mano_data_dir, is_rhand=True, use_pca=False)
        self.register_buffer(
            "extra_joints_idxs", torch.tensor(list(vertex_ids["mano"].values()), dtype=torch.long)
        )
        self.register_buffer("joint_map", torch.tensor(MANO_TO_OPENPOSE, dtype=torch.long))
        self.faces_right = torch.tensor(np.asarray(self.mano.faces, dtype=np.int64))
        self.faces_left = self.faces_right[:, [0, 2, 1]]

    def forward(self, global_orient: torch.Tensor, hand_pose: torch.Tensor, betas: torch.Tensor):
        """Right-hand-space rotmat params -> (verts (B,778,3), joints (B,21,3)).

        global_orient (B,1,3,3), hand_pose (B,15,3,3), betas (B,10).
        Output is in the raw MANO frame (wrist not at origin); root-relative
        views are the caller's business.
        """
        out = self.mano(
            betas=betas.float(), global_orient=global_orient.float(), hand_pose=hand_pose.float()
        )
        verts = out.vertices
        tips = torch.index_select(verts, 1, self.extra_joints_idxs)
        joints = torch.cat([out.joints, tips], dim=1)[:, self.joint_map, :]
        return verts, joints

    @staticmethod
    def apply_side(pts: torch.Tensor, is_right: bool) -> torch.Tensor:
        """Mirror right-hand-space points into the true side. Differentiable."""
        if is_right:
            return pts
        return pts * pts.new_tensor([-1.0, 1.0, 1.0])

    def faces_for_side(self, is_right: bool) -> torch.Tensor:
        return self.faces_right if is_right else self.faces_left


def rotmat_to_6d(R: torch.Tensor) -> torch.Tensor:
    """(...,3,3) -> (...,6): first two columns, row-major (Zhou et al.)."""
    return R[..., :, :2].transpose(-1, -2).reshape(*R.shape[:-2], 6)


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """(...,6) -> (...,3,3) via Gram-Schmidt, matching WiLoR's convention."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)
