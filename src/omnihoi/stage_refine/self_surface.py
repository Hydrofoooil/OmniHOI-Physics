"""Mesh discretization of the existing MANO self-penetration regularizer.

Each digit is a disk on the MANO template. Temporary caps close its base
for *inside tests only*. A penetrating point is measured against the real
triangles of the other part, never the cap. Vertex ownership and connectivity
are computed once out of the optimization loop.
"""

from __future__ import annotations
import numpy as np
import torch
from torch import nn


def part_faces(faces, labels):
    # With three different labels there is no majority owner; leave the seam
    # on the palm. The remaining faces and all five digits form a partition.
    tags = labels[faces]
    vote = np.stack([(tags == i).sum(1) for i in range(5)], axis=1)
    who = np.where(vote.max(1) >= 2, vote.argmax(1), -1)
    return [faces[who == i] for i in range(5)], faces[who == -1]


def boundary(triangles):
    edges = np.vstack([triangles[:, [i, (i + 1) % 3]] for i in range(3)])
    _, idx, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    edge = edges[idx[count == 1]]
    ring, valence = np.unique(edge, return_counts=True)
    if not len(edge) or np.any(valence != 2):
        raise ValueError("Nonmanifold MANO finger boundary")
    return edge[:, ::-1].copy(), ring


class Part(nn.Module):
    def __init__(self, faces, own, caps, vertex_count, edges=None, margin=0.0):
        super().__init__()
        shared = np.isin(faces, np.unique(own)).any(axis=1)
        src_v = np.setdiff1d(np.arange(vertex_count), np.unique(own))
        src_tri = np.flatnonzero(~shared) + vertex_count
        self.margin = float(margin)
        probes = np.r_[src_v, src_tri]
        if edges is not None:
            edge_keep = ~np.isin(edges, np.unique(own)).any(axis=1)
            probes = np.r_[probes, vertex_count + len(faces) + np.flatnonzero(edge_keep)]
        self.register_buffer("sources", torch.LongTensor(probes))
        self.register_buffer("real", torch.LongTensor(own))
        self.register_buffer("closed", torch.LongTensor(np.vstack([own, *caps])))

    def depths(self, verts, samples):
        from kaolin.ops.mesh import check_sign
        from omnihoi.stage_refine.distance import point_to_mesh_distance

        points = samples[self.sources]
        if self.margin:
            # Candidates outside the expanded part bounding box cannot
            # contribute. Include edge midpoints to cover grazing contacts
            # undetected by just vertices and face centroids.
            with torch.no_grad():
                box = verts[self.real].flatten(0, 1)
                keep = ((points >= box.amin(0) - self.margin) & (points <= box.amax(0) + self.margin)).all(
                    1
                )
            points = points[keep]
            if not len(points):
                return points.new_empty(0)
        with torch.no_grad():
            mask = check_sign(
                verts[None].detach().contiguous(), self.closed, points[None].detach().contiguous()
            )[0]
        if self.margin:
            d2, _, _ = point_to_mesh_distance(
                points[None].contiguous(), verts[self.real][None].contiguous()
            )
            d = torch.sqrt(d2[0].clamp_min(1.0e-16))
            # For exterior points the closest point is repulsive only
            # within one submillimetre. Caps do not enter these distances.
            return torch.relu(self.margin + torch.where(mask, d, -d))
        # Even at a tightly clenched pose the majority of samples are outside.
        active = points[mask]
        if not len(active):
            return active.new_empty(0)
        d2, _, _ = point_to_mesh_distance(active[None].contiguous(), verts[self.real][None].contiguous())
        return torch.sqrt(d2[0].clamp_min(1.0e-16))


class SurfaceSelfPenetration(nn.Module):
    def __init__(self, faces, labels, tail_fraction=0.008, margin=0.0):
        from omnihoi.stage_refine.losses_physics import _WRIST_CLOSING_FACES

        super().__init__()
        f = faces.detach().cpu().numpy().astype(np.int64)
        n = len(labels)
        fingers, palm = part_faces(f, labels)
        self.register_buffer("faces", torch.LongTensor(f))
        edges = None
        if margin:
            edge_pairs = np.vstack([f[:, [i, (i + 1) % 3]] for i in range(3)])
            edges = np.unique(np.sort(edge_pairs, axis=1), axis=0)
        self.register_buffer("edges", None if edges is None else torch.LongTensor(edges))
        self.k = max(1, round((len(f) + n + (len(edges) if edges is not None else 0)) * tail_fraction))
        self.parts = nn.ModuleList()
        palm_caps = [_WRIST_CLOSING_FACES]
        for i, digit in enumerate(fingers):
            edges, ring = boundary(digit)
            self.register_buffer(f"ring{i}", torch.LongTensor(ring))
            cap = np.column_stack([edges, np.full(len(edges), n + i)])
            self.parts.append(Part(f, digit, [cap], n, edges, margin))
            palm_caps.append(cap[:, [1, 0, 2]])
        self.parts.append(Part(f, palm, palm_caps, n, edges, margin))

    def forward(self, vertices):
        centroids = vertices[self.faces].mean(1)
        samples = torch.cat([vertices, centroids])
        if self.edges is not None:
            samples = torch.cat([samples, vertices[self.edges].mean(1)])
        centers = torch.stack([vertices[getattr(self, f"ring{i}")].mean(0) for i in range(5)])
        closed = torch.cat([vertices, centers])
        depth = torch.cat([p.depths(closed, samples) for p in self.parts])
        zero = vertices.sum() * 0.0
        # A fixed number of worst probes avoids the discontinuity of dividing
        # by the (discrete) current count when individual intersections clear.
        padded = torch.cat([depth, vertices.new_zeros(self.k)])
        top = padded.topk(self.k, sorted=False).values
        return top.mean() + zero, (depth.detach() > 0).sum(), top.max() * 1000.0
