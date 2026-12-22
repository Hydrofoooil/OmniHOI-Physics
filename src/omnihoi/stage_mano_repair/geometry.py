"""Ray casting and finger-polyline crossing classification (numpy only).

The classifier walks each MANO finger polyline (wrist -> MCP -> PIP -> DIP ->
tip in the MediaPipe 21-joint order) and counts surface crossings of every
bone segment against an object mesh kept in its own local frame:

* ``clear``: no crossing;
* ``tip_inside``: odd crossing count, the finger ends inside the object;
* ``pass_through``: even count >= 2 with the tip outside (the finger pierced
  the object; each entry->exit chord is the local thickness it passed);
* ``wrist_inside``: the wrist joint itself is inside the object.

The ray caster is a chunked Moeller-Trumbore with an AABB prefilter so it
needs neither embree nor rtree and gives the same hits in every environment.
"""

from __future__ import annotations

import numpy as np
import trimesh

FINGER_CHAINS = {
    "thumb": (0, 1, 2, 3, 4),
    "index": (0, 5, 6, 7, 8),
    "middle": (0, 9, 10, 11, 12),
    "ring": (0, 13, 14, 15, 16),
    "pinky": (0, 17, 18, 19, 20),
}
SEGMENT_NAMES = ("palm", "proximal", "middle", "distal")
HIT_DEDUPE_M = 1.0e-7
THIN_CHORD_M = 0.010
_PARITY_DIRECTION = np.asarray([0.7071, 0.3536, 0.6124], np.float64)


class RayCaster:
    """Segment/ray intersection against one triangle soup."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        vertices = np.asarray(vertices, np.float64)
        faces = np.asarray(faces, np.int64)
        self.v0 = vertices[faces[:, 0]]
        self.e1 = vertices[faces[:, 1]] - self.v0
        self.e2 = vertices[faces[:, 2]] - self.v0
        corners = vertices[faces]
        self.tri_lo = corners.min(axis=1)
        self.tri_hi = corners.max(axis=1)
        # Broadphase: an R-tree over the triangle boxes when rtree is
        # importable (trimesh ships it); the numpy scan below is the fallback
        # and gives the same candidate set. Scanning 50k boxes per segment
        # was ~7 ms, i.e. seconds per hand in the crossing repair.
        self._tree = None
        try:
            from rtree import index as rtree_index

            properties = rtree_index.Property()
            properties.dimension = 3
            boxes = np.concatenate([self.tri_lo, self.tri_hi], axis=1)
            self._tree = rtree_index.Index(
                ((int(i), tuple(box), None) for i, box in enumerate(boxes)), properties=properties
            )
        except Exception:  # noqa: BLE001 - optional acceleration only
            self._tree = None

    def _candidates(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        if self._tree is not None:
            lo = np.asarray(lo, np.float64) - 1.0e-9
            hi = np.asarray(hi, np.float64) + 1.0e-9
            hits = np.fromiter(
                self._tree.intersection((lo[0], lo[1], lo[2], hi[0], hi[1], hi[2])), dtype=np.int64
            )
            return np.sort(hits)
        return np.flatnonzero(
            np.all(self.tri_hi >= lo - 1.0e-9, axis=1) & np.all(self.tri_lo <= hi + 1.0e-9, axis=1)
        )

    def ray_hits(
        self, origin: np.ndarray, direction: np.ndarray, max_distance: float | None, candidates: np.ndarray
    ):
        """Sorted, de-duplicated (distance, triangle) hits along ``direction``."""
        empty = (np.zeros(0, np.float64), np.zeros(0, np.int64))
        if len(candidates) == 0:
            return empty
        v0, e1, e2 = self.v0[candidates], self.e1[candidates], self.e2[candidates]
        pvec = np.cross(direction[None], e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        valid = np.abs(det) > 1.0e-14
        inv = np.zeros_like(det)
        inv[valid] = 1.0 / det[valid]
        tvec = origin[None] - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv
        qvec = np.cross(tvec, e1)
        v = np.einsum("j,ij->i", direction, qvec) * inv
        t = np.einsum("ij,ij->i", e2, qvec) * inv
        hit = valid & (u >= -1.0e-9) & (v >= -1.0e-9) & (u + v <= 1.0 + 1.0e-9) & (t > 1.0e-9)
        if max_distance is not None:
            hit &= t <= max_distance + 1.0e-9
        if not hit.any():
            return empty
        order = np.argsort(t[hit])
        values = t[hit][order]
        faces = candidates[hit][order]
        keep = np.concatenate([[True], np.diff(values) > HIT_DEDUPE_M])
        return values[keep], faces[keep]

    def segment_hits(self, starts: np.ndarray, ends: np.ndarray) -> list[tuple]:
        """Per segment: (sorted hit distances in (0, |AB|], triangle ids)."""
        starts = np.asarray(starts, np.float64)
        ends = np.asarray(ends, np.float64)
        result = []
        for start, end in zip(starts, ends):
            vector = end - start
            length = float(np.linalg.norm(vector))
            if length < 1.0e-12:
                result.append((np.zeros(0, np.float64), np.zeros(0, np.int64)))
                continue
            direction = vector / length
            lo = np.minimum(start, end)
            hi = np.maximum(start, end)
            result.append(self.ray_hits(start, direction, length, self._candidates(lo, hi)))
        return result

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Parity inside test along a fixed oblique direction."""
        points = np.asarray(points, np.float64).reshape(-1, 3)
        direction = _PARITY_DIRECTION / np.linalg.norm(_PARITY_DIRECTION)
        far = float(np.linalg.norm(self.tri_hi.max(axis=0) - self.tri_lo.min(axis=0))) * 2.0 + 1.0
        inside = np.zeros(len(points), bool)
        for index, point in enumerate(points):
            end = point + direction * far
            candidates = self._candidates(np.minimum(point, end), np.maximum(point, end))
            hits, _ = self.ray_hits(point, direction, None, candidates)
            inside[index] = len(hits) % 2 == 1
        return inside


class ObjectProbe:
    """One object mesh in its local frame plus its caster and metadata."""

    def __init__(
        self, object_id: str, mesh_path: str, scale: float = 1.0, mesh: trimesh.Trimesh | None = None
    ):
        if mesh is None:
            mesh = trimesh.load(mesh_path, force="mesh", process=False)
            if float(scale) != 1.0:
                mesh.apply_scale(float(scale))
        self.object_id = object_id
        self.mesh_path = str(mesh_path)
        self.mesh = mesh
        self.watertight = bool(mesh.is_watertight)
        self.extents_mm = (np.asarray(mesh.extents, np.float64) * 1000.0).tolist()
        self.caster = RayCaster(mesh.vertices, mesh.faces)

    def segment_hits(self, starts: np.ndarray, ends: np.ndarray) -> list[tuple]:
        return self.caster.segment_hits(starts, ends)

    def outward_normal(self, face: int, travel: np.ndarray) -> np.ndarray:
        """Face normal oriented against the travel direction of an entering ray."""
        normal = np.asarray(self.mesh.face_normals[int(face)], np.float64)
        if float(np.dot(normal, travel)) > 0.0:
            normal = -normal
        return normal

    def point_inside(self, point: np.ndarray) -> bool:
        return bool(self.caster.contains(np.asarray(point, np.float64)[None])[0])


def to_local(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Camera-frame points -> the object's local frame given its 4x4 pose."""
    inverse = np.linalg.inv(np.asarray(pose, np.float64))
    return np.asarray(points, np.float64) @ inverse[:3, :3].T + inverse[:3, 3]


def polyline_crossings(probe: ObjectProbe, joints_local: np.ndarray, chain: tuple[int, ...]) -> dict:
    """Walk one finger polyline and classify its crossings with the object."""
    points = np.asarray(joints_local, np.float64)[list(chain)]
    starts, ends = points[:-1], points[1:]
    lengths = np.linalg.norm(ends - starts, axis=1)
    per_segment = probe.segment_hits(starts, ends)
    offsets = np.concatenate([[0.0], np.cumsum(lengths)])
    crossings = []
    for segment, (values, faces) in enumerate(per_segment):
        for value, face in zip(values, faces):
            crossings.append((float(offsets[segment] + value), segment, int(face)))
    crossings.sort()
    wrist_inside = probe.point_inside(points[0])
    inside = wrist_inside
    entry_at = 0.0 if wrist_inside else None
    chords: list[float] = []
    inside_length = 0.0
    entries, exits = [], []
    for position, segment, face in crossings:
        if inside:
            chords.append(position - float(entry_at))
            inside_length += position - float(entry_at)
            exits.append((position, segment, face))
            inside = False
            entry_at = None
        else:
            entries.append((position, segment, face))
            inside = True
            entry_at = position
    total = float(offsets[-1])
    open_tail = 0.0
    if inside and entry_at is not None:
        open_tail = total - float(entry_at)
        inside_length += open_tail
    count = len(crossings)
    if wrist_inside:
        label = "wrist_inside"
    elif count == 0:
        label = "clear"
    elif count % 2 == 1:
        label = "tip_inside"
    else:
        label = "pass_through"
    segments = sorted({SEGMENT_NAMES[segment] for _, segment, _ in crossings})
    # Polyline length from the first entry to the tip: the retraction needed
    # to pull the finger back out the way it came. Unlike depth or the inside
    # chord it keeps decreasing under both chain retraction and a translation
    # along the crossed face, so it serves as the repair residual.
    first_entry = None
    if wrist_inside:
        entry_to_tip = total
        direction = (ends[0] - starts[0]) / max(lengths[0], 1.0e-12)
        first_entry = {
            "segment": 0,
            "alpha": 0.0,
            "position": 0.0,
            "normal_local": None,
            "direction_local": direction,
        }
    elif entries:
        position, segment, face = entries[0]
        entry_to_tip = total - position
        direction = (ends[segment] - starts[segment]) / max(lengths[segment], 1.0e-12)
        first_entry = {
            "segment": int(segment),
            "alpha": float((position - offsets[segment]) / max(lengths[segment], 1.0e-12)),
            "position": float(position),
            "normal_local": probe.outward_normal(face, direction),
            "direction_local": direction,
        }
    else:
        entry_to_tip = 0.0

    def locate(position: float) -> np.ndarray:
        segment = int(np.searchsorted(offsets[1:], position, side="left"))
        segment = min(segment, len(lengths) - 1)
        alpha = (position - offsets[segment]) / max(lengths[segment], 1.0e-12)
        return starts[segment] + alpha * (ends[segment] - starts[segment])

    return {
        "label": label,
        "crossings": count,
        "wrist_inside": wrist_inside,
        "inside_length_m": inside_length,
        "entry_to_tip_m": float(entry_to_tip),
        "first_entry": first_entry,
        "open_tail_m": open_tail,
        "chords_m": chords,
        "min_chord_m": min(chords) if chords else None,
        "segments": segments,
        "entry_points": np.asarray([locate(p) for p, _, _ in entries]).reshape(-1, 3),
        "exit_points": np.asarray([locate(p) for p, _, _ in exits]).reshape(-1, 3),
        "polyline": points,
    }
