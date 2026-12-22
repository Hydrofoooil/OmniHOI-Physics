"""Build per-finger MANO-to-object contact regions for Shadow guidance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree


CONTACT_GUIDANCE_SCHEMA_VERSION = 1
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
# The palm is guided too (band, depth, swallowed object; no keypoint chain).
# It is kept out of the five-finger arrays so their (5, ...) contracts hold;
# its region lives in the palm_* fields and its part id is PALM_ID.
PALM_ID = len(FINGER_NAMES)
PART_NAMES = FINGER_NAMES + ("palm",)
MANO_VERTEX_LABEL_PATH = Path(__file__).with_name("mano_vertex_finger_labels.json")


def validate_guidance_config(config: dict) -> None:
    required_positive = (
        "guidance_distance_m",
        "mano_fill_rings",
        "object_surface_points",
        "object_fill_neighbors",
        "object_fill_rings",
        "object_fill_max_distance_m",
        "object_min_component_points",
        "object_min_component_fraction",
        "min_mano_seed_vertices",
        "min_object_seed_points",
        "anchors_per_finger",
        "anchor_candidate_band_m",
    )
    for name in required_positive:
        value = float(config.get(name, 0.0))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"contact_refine.{name} must be finite and positive")
    component_fraction = float(config["object_min_component_fraction"])
    if component_fraction > 1.0:
        raise ValueError("contact_refine.object_min_component_fraction must not exceed 1")
    normal_cos = float(config.get("object_fill_normal_cos", np.nan))
    if not np.isfinite(normal_cos) or not -1.0 <= normal_cos <= 1.0:
        raise ValueError("contact_refine.object_fill_normal_cos must lie in [-1,1]")


def load_mano_vertex_finger_labels() -> np.ndarray:
    payload = json.loads(MANO_VERTEX_LABEL_PATH.read_text())
    labels = np.asarray(payload.get("labels"), np.int8)
    if (
        payload.get("schema_version") != 1
        or tuple(payload.get("finger_order") or ()) != FINGER_NAMES
        or labels.shape != (778,)
        or not set(labels.tolist()).issubset({-1, 0, 1, 2, 3, 4})
    ):
        raise ValueError(f"invalid MANO finger labels: {MANO_VERTEX_LABEL_PATH}")
    return labels


def _majority_face_labels(vertex_labels: np.ndarray, faces: np.ndarray) -> np.ndarray:
    values = vertex_labels[faces]
    counts = np.stack([(values == finger).sum(axis=1) for finger in range(len(FINGER_NAMES))], axis=1)
    winners = counts.argmax(axis=1).astype(np.int8)
    winners[counts.max(axis=1) < 2] = -1
    return winners


def _adjacency(vertex_count: int, faces: np.ndarray):
    """Symmetric vertex adjacency of a triangle mesh as a CSR matrix."""
    faces = np.asarray(faces, np.int64)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    matrix = sparse.coo_matrix(
        (np.ones(len(rows), np.int8), (rows, cols)), shape=(vertex_count, vertex_count)
    ).tocsr()
    matrix.data[:] = 1
    return matrix


def _graph_close(seed: np.ndarray, allowed: np.ndarray, adjacency, rings: int) -> np.ndarray:
    """Binary graph closing that never removes measured contact seeds.

    Dilation adds an allowed vertex when any neighbour is inside; erosion
    removes a vertex when any *allowed* neighbour is outside (neighbours
    outside the allowed set never count).  Sparse matrix-vector products
    replace the former per-vertex Python loops (identical result).
    """
    seed = np.asarray(seed, bool)
    allowed = np.asarray(allowed, bool)
    dilated = seed.copy()
    for _ in range(int(rings)):
        candidates = np.flatnonzero(allowed & ~dilated)
        if not len(candidates):
            break
        grow = np.asarray(adjacency[candidates] @ dilated.astype(np.int32)).ravel() > 0
        dilated[candidates[grow]] = True
    eroded = dilated.copy()
    for _ in range(int(rings)):
        members = np.flatnonzero(eroded)
        if not len(members):
            break
        outside_allowed = (allowed & ~eroded).astype(np.int32)
        shrink = np.asarray(adjacency[members] @ outside_allowed).ravel() > 0
        eroded[members[shrink]] = False
    return seed | eroded


def _components(mask: np.ndarray, adjacency) -> list[np.ndarray]:
    active = np.flatnonzero(np.asarray(mask, bool))
    if not len(active):
        return []
    sub = adjacency[active][:, active]
    count, labels = csgraph.connected_components(sub, directed=False)
    return [np.sort(active[labels == label]) for label in range(count)]


def _component_count(mask: np.ndarray, adjacency) -> int:
    return len(_components(mask, adjacency))


def _prune_small_components(
    mask: np.ndarray, adjacency, minimum_points: int, minimum_fraction: float
) -> np.ndarray:
    components = _components(mask, adjacency)
    if not components:
        return np.asarray(mask, bool).copy()
    largest = max(len(component) for component in components)
    threshold = max(int(minimum_points), int(np.ceil(float(minimum_fraction) * largest)))
    result = np.zeros_like(mask, dtype=bool)
    for component in components:
        if len(component) >= threshold:
            result[component] = True
    if not result.any():
        result[max(components, key=len)] = True
    return result


def _object_sample_graph(
    points: np.ndarray, normals: np.ndarray, neighbours: int, max_distance: float, normal_cos: float
):
    """kNN graph of the object samples (distance and normal gates) as CSR."""
    count = len(points)
    k = min(count, int(neighbours) + 1)
    distances, indices = cKDTree(points).query(points, k=k)
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    rows = np.repeat(np.arange(count), k - 1)
    cols = indices[:, 1:].ravel()
    dist = distances[:, 1:].ravel()
    cos = np.einsum("ij,ij->i", normals[rows], normals[cols])
    keep = (dist <= max_distance) & (cos >= normal_cos)
    rows, cols = rows[keep], cols[keep]
    matrix = sparse.coo_matrix(
        (np.ones(2 * len(rows), np.int8), (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
        shape=(count, count),
    ).tocsr()
    matrix.data[:] = 1
    return matrix


_OBJECT_SDF_CACHE: dict = {}


def object_unsigned_distance(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Exact unsigned surface distance via pysdf's BVH (cached per mesh)."""
    from pysdf import SDF

    key = (id(mesh), int(len(mesh.vertices)), int(len(mesh.faces)))
    field = _OBJECT_SDF_CACHE.get(key)
    if field is None or field[0] is not mesh:
        field = (mesh, SDF(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)))
        _OBJECT_SDF_CACHE.clear()
        _OBJECT_SDF_CACHE[key] = field
    return np.abs(np.asarray(field[1](np.asarray(points, np.float32)), np.float64))


def nearest_on_mesh(mesh: trimesh.Trimesh, points: np.ndarray, candidates: int = 16):
    """Closest surface point, distance and triangle id per query point.

    Candidate triangles are the ``candidates`` nearest face centroids; the
    exact point-triangle distance is evaluated on those only.  This replaces
    ``trimesh.proximity.closest_point`` (rtree candidates + Python loops),
    which dominated Stage 7 at ~6 s per call.
    """
    points = np.asarray(points, np.float64).reshape(-1, 3)
    triangles = np.asarray(mesh.triangles, np.float64)
    k = min(int(candidates), len(triangles))
    _, face_ids = cKDTree(triangles.mean(axis=1)).query(points, k=k)
    face_ids = np.asarray(face_ids).reshape(len(points), k)
    flat_faces = face_ids.ravel()
    flat_points = np.repeat(points, k, axis=0)
    closest = trimesh.triangles.closest_point(triangles[flat_faces], flat_points)
    distance = np.linalg.norm(closest - flat_points, axis=1).reshape(len(points), k)
    best = distance.argmin(axis=1)
    rows = np.arange(len(points))
    return (closest.reshape(len(points), k, 3)[rows, best], distance[rows, best], face_ids[rows, best])


def _orient_normals_toward_mano(
    points: np.ndarray, normals: np.ndarray, closest_mano: np.ndarray
) -> np.ndarray:
    result = np.asarray(normals, np.float64).copy()
    toward = np.asarray(closest_mano, np.float64) - points
    flip = np.einsum("ij,ij->i", result, toward) < 0.0
    result[flip] *= -1.0
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    return np.divide(result, norms, out=np.zeros_like(result), where=norms > 1e-12)


def _resolve_overlaps(masks: np.ndarray, points: np.ndarray, seed_masks: np.ndarray) -> np.ndarray:
    result = np.asarray(masks, bool).copy()
    overlap = np.flatnonzero(result.sum(axis=0) > 1)
    if not len(overlap):
        return result
    distance = np.full((len(FINGER_NAMES), len(overlap)), np.inf, np.float64)
    for finger in range(len(FINGER_NAMES)):
        seed_points = points[seed_masks[finger]]
        if len(seed_points):
            distance[finger] = cKDTree(seed_points).query(points[overlap], k=1)[0]
    winner = distance.argmin(axis=0)
    result[:, overlap] = False
    result[winner, overlap] = True
    return result


def empty_contact_guidance(mano_vertices: np.ndarray, mano_faces: np.ndarray, reason: str) -> dict:
    return {
        "schema_version": CONTACT_GUIDANCE_SCHEMA_VERSION,
        "active_fingers": np.zeros(len(FINGER_NAMES), bool),
        "mano_seed_masks": np.zeros((len(FINGER_NAMES), len(mano_vertices)), bool),
        "mano_filled_masks": np.zeros((len(FINGER_NAMES), len(mano_vertices)), bool),
        "mano_all_seed_mask": np.zeros(len(mano_vertices), bool),
        "mano_all_filled_mask": np.zeros(len(mano_vertices), bool),
        "palm_active": False,
        "palm_mano_seed_mask": np.zeros(len(mano_vertices), bool),
        "palm_mano_filled_mask": np.zeros(len(mano_vertices), bool),
        "palm_object_seed_mask": np.zeros(0, bool),
        "palm_object_filled_mask": np.zeros(0, bool),
        "palm_target_points": np.empty((0, 3), np.float64),
        "palm_target_normals": np.empty((0, 3), np.float64),
        "object_points": np.empty((0, 3), np.float64),
        "object_normals": np.empty((0, 3), np.float64),
        "object_seed_masks": np.zeros((len(FINGER_NAMES), 0), bool),
        "object_filled_masks": np.zeros((len(FINGER_NAMES), 0), bool),
        "object_all_seed_mask": np.zeros(0, bool),
        "object_all_filled_mask": np.zeros(0, bool),
        "target_points_by_finger": tuple(np.empty((0, 3), np.float64) for _ in FINGER_NAMES),
        "target_normals_by_finger": tuple(np.empty((0, 3), np.float64) for _ in FINGER_NAMES),
        "mano_vertices": np.asarray(mano_vertices, np.float64),
        "mano_faces": np.asarray(mano_faces, np.int64),
        "audit": {
            "status": "bypassed",
            "reason": reason,
            "active_fingers": [],
        },
    }


def build_contact_guidance(
    mano_vertices: np.ndarray, mano_faces: np.ndarray, object_mesh: trimesh.Trimesh, config: dict
) -> dict:
    """Infer filled per-finger MANO/object contact regions within 5 mm."""
    validate_guidance_config(config)
    vertices = np.asarray(mano_vertices, np.float64)
    faces = np.asarray(mano_faces, np.int64)
    if vertices.shape != (778, 3) or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"contact guidance requires MANO (778,3) mesh, got {vertices.shape}")
    if (
        not np.isfinite(vertices).all()
        or not isinstance(object_mesh, trimesh.Trimesh)
        or object_mesh.is_empty
    ):
        raise ValueError("contact guidance requires finite MANO and object meshes")

    threshold = float(config["guidance_distance_m"])
    labels = load_mano_vertex_finger_labels()
    face_labels = _majority_face_labels(labels, faces)
    mano_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mano_to_object = object_unsigned_distance(object_mesh, vertices)
    mano_graph = _adjacency(len(vertices), faces)
    mano_seed = np.stack(
        [(labels == finger) & (mano_to_object <= threshold) for finger in range(len(FINGER_NAMES))]
    )
    mano_filled = np.stack(
        [
            _graph_close(mano_seed[finger], labels == finger, mano_graph, int(config["mano_fill_rings"]))
            for finger in range(len(FINGER_NAMES))
        ]
    )
    mano_all_seed = mano_to_object <= threshold
    mano_all_filled = _graph_close(
        mano_all_seed, np.ones(len(vertices), bool), mano_graph, int(config["mano_fill_rings"])
    )

    sample_count = int(config["object_surface_points"])
    object_points, object_face_ids = trimesh.sample.sample_surface(
        object_mesh, sample_count, seed=int(config.get("object_surface_seed", 0))
    )
    object_points = np.asarray(object_points, np.float64)
    object_normals = np.asarray(object_mesh.face_normals[object_face_ids], np.float64)
    closest_mano, object_to_mano, mano_triangle_ids = nearest_on_mesh(
        mano_mesh, object_points, candidates=16
    )
    object_normals = _orient_normals_toward_mano(object_points, object_normals, closest_mano)
    nearest_face_labels = face_labels[mano_triangle_ids]
    nearest_faces = faces[mano_triangle_ids]
    object_seed = np.stack(
        [
            (object_to_mano <= threshold)
            & (nearest_face_labels == finger)
            & np.any(mano_filled[finger][nearest_faces], axis=1)
            for finger in range(len(FINGER_NAMES))
        ]
    )
    object_all_seed = (object_to_mano <= threshold) & np.any(mano_all_filled[nearest_faces], axis=1)

    object_graph = _object_sample_graph(
        object_points,
        object_normals,
        int(config["object_fill_neighbors"]),
        float(config["object_fill_max_distance_m"]),
        float(config["object_fill_normal_cos"]),
    )
    object_filled = np.stack(
        [
            _graph_close(
                object_seed[finger],
                np.ones(sample_count, bool),
                object_graph,
                int(config["object_fill_rings"]),
            )
            for finger in range(len(FINGER_NAMES))
        ]
    )
    object_filled = _resolve_overlaps(object_filled, object_points, object_seed)
    object_filled = np.stack(
        [
            _prune_small_components(
                object_filled[finger],
                object_graph,
                int(config["object_min_component_points"]),
                float(config["object_min_component_fraction"]),
            )
            for finger in range(len(FINGER_NAMES))
        ]
    )
    object_all_filled = _prune_small_components(
        _graph_close(
            object_all_seed, np.ones(sample_count, bool), object_graph, int(config["object_fill_rings"])
        ),
        object_graph,
        int(config["object_min_component_points"]),
        float(config["object_min_component_fraction"]),
    )

    minimum_mano = int(config["min_mano_seed_vertices"])
    minimum_object = int(config["min_object_seed_points"])
    active = np.asarray(
        [
            int(mano_seed[finger].sum()) >= minimum_mano
            and int(object_seed[finger].sum()) >= minimum_object
            and bool(object_filled[finger].any())
            for finger in range(len(FINGER_NAMES))
        ]
    )
    object_filled[~active] = False
    mano_filled[~active] = False

    # Palm region: MANO vertices without a finger label (palm and back of the
    # hand) within the threshold, closed on the palm vertices; object samples
    # whose nearest MANO face is a palm face, closed and pruned like a finger,
    # minus anything a finger already claims.
    palm_label = labels < 0
    palm_mano_seed = palm_label & (mano_to_object <= threshold)
    palm_mano_filled = _graph_close(palm_mano_seed, palm_label, mano_graph, int(config["mano_fill_rings"]))
    palm_object_seed = (
        (object_to_mano <= threshold)
        & (nearest_face_labels < 0)
        & np.any(palm_mano_filled[nearest_faces], axis=1)
    )
    palm_object_filled = _graph_close(
        palm_object_seed, np.ones(sample_count, bool), object_graph, int(config["object_fill_rings"])
    )
    palm_object_filled &= ~np.any(object_filled, axis=0)
    if palm_object_filled.any():
        palm_object_filled = _prune_small_components(
            palm_object_filled,
            object_graph,
            int(config["object_min_component_points"]),
            float(config["object_min_component_fraction"]),
        )
    palm_active = bool(
        int(palm_mano_seed.sum()) >= minimum_mano
        and int(palm_object_seed.sum()) >= minimum_object
        and palm_object_filled.any()
    )
    if not palm_active:
        palm_object_filled = np.zeros(sample_count, bool)
        palm_mano_filled = np.zeros(len(vertices), bool)

    per_finger = []
    for finger, name in enumerate(FINGER_NAMES):
        per_finger.append(
            {
                "finger_id": finger,
                "finger": name,
                "active": bool(active[finger]),
                "mano_seed_vertices": int(mano_seed[finger].sum()),
                "mano_filled_vertices": int(mano_filled[finger].sum()),
                "mano_components_before": _component_count(mano_seed[finger], mano_graph),
                "mano_components_after": _component_count(mano_filled[finger], mano_graph),
                "object_seed_points": int(object_seed[finger].sum()),
                "object_filled_points": int(object_filled[finger].sum()),
                "object_components_before": _component_count(object_seed[finger], object_graph),
                "object_components_after": _component_count(object_filled[finger], object_graph),
            }
        )

    return {
        "schema_version": CONTACT_GUIDANCE_SCHEMA_VERSION,
        "active_fingers": active,
        "mano_seed_masks": mano_seed,
        "mano_filled_masks": mano_filled,
        "mano_all_seed_mask": mano_all_seed,
        "mano_all_filled_mask": mano_all_filled,
        "object_points": object_points,
        "object_normals": object_normals,
        "object_seed_masks": object_seed,
        "object_filled_masks": object_filled,
        "object_all_seed_mask": object_all_seed,
        "object_all_filled_mask": object_all_filled,
        "target_points_by_finger": tuple(
            object_points[object_filled[finger]] for finger in range(len(FINGER_NAMES))
        ),
        "target_normals_by_finger": tuple(
            object_normals[object_filled[finger]] for finger in range(len(FINGER_NAMES))
        ),
        "palm_active": palm_active,
        "palm_mano_seed_mask": palm_mano_seed,
        "palm_mano_filled_mask": palm_mano_filled,
        "palm_object_seed_mask": palm_object_seed,
        "palm_object_filled_mask": palm_object_filled,
        "palm_target_points": object_points[palm_object_filled],
        "palm_target_normals": object_normals[palm_object_filled],
        "mano_vertices": vertices,
        "mano_faces": faces,
        "audit": {
            "status": "active" if (active.any() or palm_active) else "no_contact_region",
            "palm": {
                "active": palm_active,
                "mano_seed_vertices": int(palm_mano_seed.sum()),
                "mano_filled_vertices": int(palm_mano_filled.sum()),
                "object_seed_points": int(palm_object_seed.sum()),
                "object_filled_points": int(palm_object_filled.sum()),
            },
            "distance_threshold_mm": threshold * 1000.0,
            "mano_fill_rings": int(config["mano_fill_rings"]),
            "object_surface_samples": sample_count,
            "object_fill_neighbors": int(config["object_fill_neighbors"]),
            "object_fill_rings": int(config["object_fill_rings"]),
            "object_fill_max_distance_mm": float(config["object_fill_max_distance_m"]) * 1000.0,
            "object_min_component_points": int(config["object_min_component_points"]),
            "object_min_component_fraction": float(config["object_min_component_fraction"]),
            "active_fingers": [FINGER_NAMES[index] for index in np.flatnonzero(active)],
            "all_surface": {
                "mano_seed_vertices": int(mano_all_seed.sum()),
                "mano_filled_vertices": int(mano_all_filled.sum()),
                "mano_components_before": _component_count(mano_all_seed, mano_graph),
                "mano_components_after": _component_count(mano_all_filled, mano_graph),
                "object_seed_points": int(object_all_seed.sum()),
                "object_filled_points": int(object_all_filled.sum()),
                "object_components_before": _component_count(object_all_seed, object_graph),
                "object_components_after": _component_count(object_all_filled, object_graph),
            },
            "per_finger": per_finger,
        },
    }
