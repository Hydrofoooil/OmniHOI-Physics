"""Apply the existing collision tests to all nearby reconstructed meshes.

For a given hand the attraction band, ordinal masks and object surface-area
weight belong to its selected object. Its penetration field is the pointwise
minimum over scene objects. This implements the nonpenetration constraint
against each surface, with no reward for touching a distractor.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from omnihoi.camera import quat_wxyz_to_R
from omnihoi.stage_mano_repair.geometry import ObjectProbe
from omnihoi.stage_mano_repair.repair import SurfaceDistance
from .bvh import MeshSDF


class QuerySurface(SurfaceDistance):
    def __init__(self, probe, pose, device):
        # Retain the CPU sampling tree as a fallback for a degenerate normal.
        super().__init__(None, probe, pose)
        vertices = np.asarray(probe.mesh.vertices) @ pose[:3, :3].T + pose[:3, 3]
        self.surface = MeshSDF(vertices, probe.mesh.faces, device, winding=True)
        self.low = vertices.min(axis=0)
        self.high = vertices.max(axis=0)

    @torch.no_grad()
    def signed(self, points_cam):
        p = np.ascontiguousarray(points_cam, np.float64).reshape(-1, 3)
        x = torch.as_tensor(p, device=self.surface.origin.device, dtype=torch.float32)
        return self.surface(x).cpu().numpy().astype(np.float64)

    def outward(self, point_cam):
        step = np.eye(3) * 0.0004
        d = self.signed(np.concatenate([point_cam + step, point_cam - step]))
        gradient = d[:3] - d[3:]
        norm = np.linalg.norm(gradient)
        return gradient / norm if norm > 1.0e-9 else super().outward(point_cam)


def add_nearby_surfaces(record, source, guard, sdf_pack, hand_vertices, device):
    scene = json.loads(Path(source).read_text())
    near = []
    for item in scene.get("scene_objects", []):
        label = item["number"]
        if label == scene["simulation_object_id"]:
            continue
        pose = np.eye(4)
        world = item["object_pose"]
        pose[:3, :3] = quat_wxyz_to_R(world["quaternion_wxyz"])
        pose[:3, 3] = world["position"]
        pose = record.camera.T_camera_from_world @ pose
        probe = ObjectProbe(label, item["obj_mesh"])
        verts = np.asarray(probe.mesh.vertices) @ pose[:3, :3].T + pose[:3, 3]
        # Broad phase only. The hand-object gate has already been applied.
        # Do not materialize a new distance field for a distant distractor.
        hands = np.asarray(hand_vertices, np.float64).reshape(-1, 3)
        lower = np.maximum(0.0, np.maximum(verts.min(0) - hands, hands - verts.max(0)))
        if np.min(np.linalg.norm(lower, axis=1)) > 0.080:
            continue
        surface = QuerySurface(probe, pose, device)
        nearest = surface.signed(hands)
        if np.nanmin(nearest) > 0.065:
            continue
        guard.objects.append((probe, pose, surface))
        near.append(surface.surface)
    if near:
        sdf_pack["_nearby_surfaces"] = tuple(near)
    return [o[0].object_id for o in guard.objects[1:]]
