"""Object mesh loading shared by the Stage 0 registration steps."""

from __future__ import annotations

import os

import numpy as np
import trimesh


def resolve_mesh(mesh_path: str) -> tuple[str, str | None, np.ndarray]:
    """Resolve a mesh, its texture and metric extents."""
    mesh_path = os.path.realpath(mesh_path)
    if not os.path.isfile(mesh_path):
        raise FileNotFoundError(f"object mesh missing: {mesh_path}")
    texture = os.path.join(os.path.dirname(mesh_path), "texture.png")
    texture_path = os.path.realpath(texture) if os.path.isfile(texture) else None
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if len(mesh.faces) == 0:
        raise RuntimeError(f"object mesh has no faces: {mesh_path}")
    # Meshes are metric.  Refuse common cm/mm mistakes.
    extent = np.asarray(mesh.extents, np.float64)
    if not np.isfinite(extent).all() or extent.min() <= 0 or extent.max() > 10.0:
        raise ValueError(f"implausible metric mesh extents {extent.tolist()}")
    return mesh_path, texture_path, extent


def load_mesh(mesh_path: str, texture_path: str | None):
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals):
        material = getattr(mesh.visual, "material", None)
        image = getattr(material, "image", None)
        if image is None and texture_path and os.path.isfile(texture_path):
            from PIL import Image

            material.image = Image.open(texture_path).convert("RGB")
            image = material.image
        if image is None:
            colors = np.tile(np.array([180, 180, 180, 255], np.uint8), (len(mesh.vertices), 1))
            mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=colors)
        else:
            # Vertex colors keep exported meshes self-contained.
            try:
                mesh.visual = mesh.visual.to_color()
            except Exception:  # noqa: BLE001 - fall back to a neutral colour
                colors = np.tile(np.array([180, 180, 180, 255], np.uint8), (len(mesh.vertices), 1))
                mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=colors)
    return mesh


MAX_FACES = 40000


def decimate(mesh, max_faces: int):
    """Quadric-decimate a trimesh to at most ``max_faces`` (no-op if smaller)."""
    import trimesh

    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        import fast_simplification  # noqa: F401

        reduced = mesh.simplify_quadric_decimation(face_count=max_faces)
    except Exception:  # noqa: BLE001 - fall back to open3d
        import open3d as o3d

        o3d_mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices, np.float64)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces, np.int32)),
        )
        o3d_mesh = o3d_mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
        o3d_mesh.remove_degenerate_triangles()
        o3d_mesh.remove_unreferenced_vertices()
        reduced = trimesh.Trimesh(
            np.asarray(o3d_mesh.vertices), np.asarray(o3d_mesh.triangles), process=False
        )
    if len(reduced.faces) == 0:
        raise RuntimeError("mesh decimation produced no faces")
    return reduced
