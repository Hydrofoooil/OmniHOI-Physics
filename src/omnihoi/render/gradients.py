import torch


class RasterGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vertices, faces, pixels, depth, barycentric, distances, perspective, clip):
        visible = pixels >= 0
        triangles = faces[pixels[visible]]
        ids = pixels.new_full(pixels.shape, -1)
        ids[visible] = torch.arange(len(triangles), device=pixels.device, dtype=pixels.dtype)
        indices = triangles.flatten()
        order = torch.argsort(indices, stable=True)
        counts = torch.bincount(indices, minlength=len(vertices))
        ctx.perspective = perspective
        ctx.clip = clip
        ctx.save_for_backward(vertices[triangles], ids, order, counts)
        return depth, barycentric, distances

    @staticmethod
    def backward(ctx, depth, barycentric, distances):
        from pytorch3d import _C

        triangles, ids, order, counts = ctx.saved_tensors
        if triangles.numel():
            gradients = _C.rasterize_meshes_backward(
                triangles,
                ids,
                depth.contiguous(),
                barycentric.contiguous(),
                distances.contiguous(),
                ctx.perspective,
                ctx.clip,
            )
            by_vertex = gradients.reshape(-1, 3)[order]
            result = torch.segment_reduce(by_vertex, reduce="sum", lengths=counts)
        else:
            result = depth.new_zeros((len(counts), 3))
        return result, None, None, None, None, None, None, None


def rasterize(rasterizer, mesh):
    if not mesh.verts_packed().is_cuda:
        return rasterizer(mesh)

    from pytorch3d import _C
    from pytorch3d.renderer.mesh.rasterizer import Fragments

    settings = rasterizer.raster_settings
    size = settings.image_size
    blur = settings.blur_radius
    clip = settings.clip_barycentric_coords
    perspective = settings.perspective_correct
    clip = blur > 0 if clip is None else clip
    perspective = rasterizer.cameras.is_perspective() if perspective is None else perspective
    vertices = rasterizer.transform(mesh).verts_packed()
    faces = mesh.faces_packed()
    tile = max(16, 1 << max(0, (max(size) - 1).bit_length() - 4))
    with torch.no_grad():
        triangles = vertices[faces]
        bins = _C._rasterize_meshes_coarse(
            triangles,
            mesh.mesh_to_faces_packed_first_idx(),
            mesh.num_faces_per_mesh(),
            size,
            blur,
            tile,
            len(faces),
        )
        bins = bins.masked_fill_(bins < 0, len(faces)).sort().values
        bins.masked_fill_(bins == len(faces), -1)
        pixels, depth, coords, distances = _C._rasterize_meshes_fine(
            triangles,
            bins,
            faces.new_full((len(faces),), -1),
            size,
            blur,
            tile,
            settings.faces_per_pixel,
            perspective,
            clip,
            settings.cull_backfaces,
        )
    if vertices.requires_grad and torch.is_grad_enabled():
        depth, coords, distances = RasterGradients.apply(
            vertices, faces, pixels, depth, coords, distances, perspective, clip
        )
    return Fragments(pix_to_face=pixels, zbuf=depth, bary_coords=coords, dists=distances)
