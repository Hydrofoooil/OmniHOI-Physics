import torch


class DistanceGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, triangles, distances, face_ids, regions):
        ctx.face_count = triangles.shape[1]
        ctx.save_for_backward(points[0], triangles[0, face_ids[0]], face_ids[0], regions[0])
        return distances

    @staticmethod
    def backward(ctx, gradient):
        from kaolin import _C

        points, triangles, ids, regions = ctx.saved_tensors
        samples = torch.arange(len(points), dtype=ids.dtype, device=points.device)
        point_grad = torch.zeros_like(points)
        face_grad = torch.zeros_like(triangles)
        _C.metrics.unbatched_triangle_distance_backward_cuda(
            gradient[0].contiguous(), points, triangles, samples, regions, point_grad, face_grad
        )
        order = torch.argsort(ids, stable=True)
        lengths = torch.bincount(ids, minlength=ctx.face_count)
        result = torch.segment_reduce(face_grad[order], reduce="sum", lengths=lengths)
        return point_grad[None], result[None], None, None, None


def point_to_mesh_distance(points, triangles):
    from kaolin.metrics.trianglemesh import point_to_mesh_distance as distance

    if not (triangles.is_cuda and triangles.requires_grad and torch.is_grad_enabled()) or len(points) != 1:
        return distance(points, triangles)
    with torch.no_grad():
        values, ids, regions = distance(points, triangles)
    values = DistanceGradients.apply(points.contiguous(), triangles, values, ids, regions)
    return values, ids, regions
