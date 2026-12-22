"""Binary counterpart of ``obj_view``: the inspection scenes, written as GLB.

WHY. The inspection files are opened by a human in a 3D viewer and by nothing
else -- every number a later stage consumes lives in the NPZs. Written as OBJ
they are ASCII, and the Stage 3/4 scenes carry the whole anchored MoGe cloud,
so a single sample was ~8 MB of text that a viewer has to parse a float at a
time. The same scene as glTF binary is roughly a third of the size and is read
as raw little-endian buffers, so it opens quickly. Nothing else changes: same
groups, same names, same colours, same frame.

FRAME. Identical to the OBJ convention, and for the same reason: geometry is
handed in the true OpenCV camera frame and re-expressed here in the +Y-up
viewer frame by a 180 degree rotation about X (see ``obj_view`` for why that
must be a rotation and not a mirror). Distances, contact and chirality are
unchanged; the NPZ numbers stay authoritative.

PRECISION. glTF stores positions as float32, i.e. ~1e-7 m relative at these
magnitudes. The OBJ files rounded to ``%.5f`` = 1e-5 m, so the binary form is
strictly the more faithful of the two.

CONTENTS. A scene is a list of named parts, each either a triangle mesh or a
point cloud, each with one colour or one colour per vertex. Viewers show the
names, so groups stay individually toggleable exactly as the OBJ groups were.
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np

from omnihoi.io.obj_view import view_faces, view_points

GLB_SUFFIX = ".glb"


def _rgba(colour, n: int) -> np.ndarray:
    """One colour or one per vertex -> (n, 4) uint8 RGBA.

    Floats are read as 0..1 (what the OBJ vertex colours were), integers as
    0..255. Alpha defaults to opaque.
    """
    colour = np.asarray(colour)
    if colour.ndim == 1:
        colour = np.tile(colour[None, :], (n, 1))
    if colour.shape[0] != n:
        raise ValueError(f"colour has {colour.shape[0]} rows for {n} vertices")
    if colour.dtype.kind == "f":
        colour = np.clip(colour, 0.0, 1.0) * 255.0
    colour = np.rint(colour).astype(np.uint8)
    if colour.shape[1] == 3:
        colour = np.column_stack([colour, np.full(n, 255, np.uint8)])
    return colour


def mesh_part(name: str, verts, faces, colour) -> dict:
    """A triangle mesh group, camera-frame vertices in, viewer frame out."""
    return {
        "name": name,
        "verts": np.asarray(verts, np.float64),
        "faces": np.asarray(faces),
        "colour": colour,
    }


def cloud_part(name: str, points, colour) -> dict:
    """A point group with no faces, camera-frame points in."""
    return {"name": name, "verts": np.asarray(points, np.float64), "faces": None, "colour": colour}


def build_scene(parts: Iterable[dict]):
    """The parts as one ``trimesh.Scene`` in the viewer frame.

    Empty parts are dropped rather than exported as zero-length buffers, which
    some viewers refuse to load.
    """
    import trimesh

    scene = trimesh.Scene()
    for part in parts:
        verts = part["verts"]
        if len(verts) == 0:
            continue
        colour = _rgba(part["colour"], len(verts))
        if part["faces"] is None:
            geometry = trimesh.PointCloud(view_points(verts), colors=colour)
        else:
            geometry = trimesh.Trimesh(view_points(verts), view_faces(part["faces"]), process=False)
            geometry.visual = trimesh.visual.ColorVisuals(geometry, vertex_colors=colour)
        scene.add_geometry(geometry, geom_name=part["name"], node_name=part["name"])
    return scene


def write_scene(path, parts: Iterable[dict]) -> None:
    """Write the parts to ``path`` as GLB, atomically."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    blob = build_scene(parts).export(file_type="glb")
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(blob)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def append_scene(base_path, out_path, parts: Iterable[dict]) -> None:
    """``base_path``'s groups plus ``parts``, written to ``out_path``.

    Stage 4 shows Stage 3's scene with the registered hands added; reading the
    base back is the binary equivalent of the OBJ era's copy-then-append, and
    keeps the two files showing literally the same cloud.
    """
    import trimesh

    base = trimesh.load(os.fspath(base_path), file_type="glb", process=False)
    if not isinstance(base, trimesh.Scene):
        base = trimesh.Scene(base)
    added = build_scene(parts)
    for name, geometry in added.geometry.items():
        base.add_geometry(geometry, geom_name=name, node_name=name)

    out_path = os.fspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    blob = base.export(file_type="glb")
    tmp = out_path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(blob)
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
