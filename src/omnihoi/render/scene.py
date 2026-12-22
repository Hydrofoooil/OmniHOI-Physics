"""Rasterization helpers shared by anchor (projective ICP) and refine.

Hard depth/mask/normal rendering (ledger, object mesh, projective ICP, the
occlusion mask V) plus the differentiable pieces used by refinement: a soft
silhouette renderer and interior-differentiable depth/normal maps. FOHO
lesson baked in: silhouette sigma 1e-6..1e-4, never 1e-8.
"""

from __future__ import annotations

import numpy as np
import torch

from omnihoi.render.cameras import make_cameras
from omnihoi.render.gradients import rasterize


def hard_depth_mask(
    verts: torch.Tensor,
    faces: torch.Tensor,
    K: np.ndarray,
    image_hw: tuple[int, int],
    device="cpu",
    with_faces: bool = False,
    cull_backfaces: bool = False,
):
    """Z-buffer depth (+inf on background) and binary mask for one mesh.

    verts (V,3) camera-frame meters, faces (F,3) long.
    Returns (depth (H,W) float32, mask (H,W) bool) as torch tensors on device.
    With with_faces, also returns the visible face index per pixel (-1 on
    background), which lets callers attribute a pixel to a mesh region.

    cull_backfaces drops triangles whose outward normal points away from the
    camera. MANO is not a closed mesh -- it has a boundary loop at the wrist --
    so without culling a ray can enter that opening and land on the inside of
    the far wall. Callers pairing this raster against a depth map want culling
    on, because a depth map can never observe a back face.
    """
    from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
    from pytorch3d.structures import Meshes

    cameras = make_cameras(K, image_hw, device=device)
    raster = MeshRasterizer(
        cameras=cameras,
        raster_settings=RasterizationSettings(
            image_size=image_hw,
            blur_radius=0.0,
            faces_per_pixel=1,
            max_faces_per_bin=max(20000, int(faces.shape[0])),
            cull_backfaces=cull_backfaces,
        ),
    )
    mesh = Meshes(verts=[verts.to(device).float()], faces=[faces.to(device)])
    frags = raster(mesh)
    zbuf = frags.zbuf[0, ..., 0]
    mask = zbuf > 0
    depth = torch.where(mask, zbuf, torch.full_like(zbuf, float("inf")))
    if with_faces:
        return depth, mask, frags.pix_to_face[0, ..., 0]
    return depth, mask


class HandRenderer:
    """Differentiable renderers for the hand in refinement, one per crop.

    - soft_sil(verts): soft silhouette in [0,1], gradients flow across edges
    - geometry(verts): (depth, mask, normal) — depth/normal differentiable on
      interior pixels (barycentric z / normal interpolation), mask detached.
    Faces are fixed at construction (winding already side-corrected).
    """

    def __init__(
        self, faces: torch.Tensor, K: np.ndarray, image_hw: tuple[int, int], sil_sigma: float, device="cuda"
    ):
        from pytorch3d.renderer import BlendParams, MeshRasterizer, RasterizationSettings

        self.device = device
        self.faces = faces.to(device)
        self.image_hw = image_hw
        self.cameras = make_cameras(K, image_hw, device=device)
        blur = float(np.log(1.0 / 1e-4 - 1.0) * sil_sigma)
        self.blend = BlendParams(sigma=sil_sigma)
        # The number of faces bounds the bin size.
        max_bin = int(self.faces.shape[0])
        self.raster_soft = MeshRasterizer(
            cameras=self.cameras,
            raster_settings=RasterizationSettings(
                image_size=image_hw, blur_radius=blur, faces_per_pixel=32, max_faces_per_bin=max_bin
            ),
        )
        self.raster_hard = MeshRasterizer(
            cameras=self.cameras,
            raster_settings=RasterizationSettings(
                image_size=image_hw, blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=max_bin
            ),
        )

    def _mesh(self, verts: torch.Tensor):
        from pytorch3d.structures import Meshes

        return Meshes(verts=[verts], faces=[self.faces])

    def soft_sil(self, verts: torch.Tensor) -> torch.Tensor:
        from pytorch3d.renderer.blending import sigmoid_alpha_blend

        frags = rasterize(self.raster_soft, self._mesh(verts))
        colors = torch.ones(*frags.pix_to_face.shape, 3, device=self.device)
        alpha = sigmoid_alpha_blend(colors, frags, self.blend)[0, ..., 3]
        return alpha

    def geometry(self, verts: torch.Tensor):
        from pytorch3d.ops import interpolate_face_attributes

        mesh = self._mesh(verts)
        frags = rasterize(self.raster_hard, mesh)
        zbuf = frags.zbuf[0, ..., 0]
        mask = (zbuf > 0).detach()
        depth = torch.where(mask, zbuf, torch.full_like(zbuf, float("inf")))
        vn = mesh.verts_normals_packed()
        face_norms = vn[self.faces]
        normal = interpolate_face_attributes(frags.pix_to_face, frags.bary_coords, face_norms)[0, ..., 0, :]
        normal = torch.nn.functional.normalize(normal, dim=-1, eps=1e-8)
        return depth, mask, normal

    def geometry_with_face_ids(self, verts: torch.Tensor):
        """Return geometry plus the detached visible MANO face per pixel."""
        from pytorch3d.ops import interpolate_face_attributes

        mesh = self._mesh(verts)
        frags = rasterize(self.raster_hard, mesh)
        zbuf = frags.zbuf[0, ..., 0]
        mask = (zbuf > 0).detach()
        depth = torch.where(mask, zbuf, torch.full_like(zbuf, float("inf")))
        vn = mesh.verts_normals_packed()
        face_norms = vn[self.faces]
        normal = interpolate_face_attributes(frags.pix_to_face, frags.bary_coords, face_norms)[0, ..., 0, :]
        normal = torch.nn.functional.normalize(normal, dim=-1, eps=1e-8)
        face_ids = frags.pix_to_face[0, ..., 0].detach()
        return depth, mask, normal, face_ids
