"""Stage 4→5 hand-object interaction gate and provenance."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from omnihoi import layout
from omnihoi.stage_alternating_refine.provenance import (
    GRASP_HYPER,
    SCHEDULE_HYPER,
)
from omnihoi.stage_pose_refine.provenance import file_token, sha256_file

GATE_SCHEMA_VERSION = 1
GATE_METHOD = "bidirectional_sampled_surface_v1"
SOURCE = Path(__file__)


def gate_path(out_root: str | Path, category: str, sample_id: str) -> Path:
    return (
        Path(layout.sample_dir(str(out_root), layout.STAGE_INTERACTION_GATE, category, sample_id))
        / "result.json"
    )


def authoritative_hands_path(out_root: str | Path, category: str, sample_id: str) -> Path:
    return gate_path(out_root, category, sample_id).with_name("authoritative_hands.npz")


def gate_fingerprint(sample: dict, stage4_path: str | Path, record, threshold_m: float) -> str:
    values = [
        f"schema={GATE_SCHEMA_VERSION}",
        f"method={GATE_METHOD}",
        f"threshold_m={float(threshold_m):.12g}",
        f"source_sha256={sha256_file(SOURCE)}",
        f"schedule_sha256={sha256_file(SCHEDULE_HYPER)}",
        f"grasp_sha256={sha256_file(GRASP_HYPER)}",
    ]
    for path in (stage4_path, sample["record_json"], record.obj_mesh_path):
        values.append(file_token(path))
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def read_current_gate(cfg, category: str, sample_id: str, threshold_m: float) -> dict | None:
    """The stored gate decision, whenever the result file exists.

    The fingerprint and threshold recorded in the result are kept for the
    logs but not compared; ``--force`` re-evaluates the gate.
    """
    del threshold_m  # recorded in the result, not a reuse criterion
    result_path = gate_path(cfg.out_root, category, sample_id)
    if not result_path.is_file() or result_path.stat().st_size == 0:
        return None
    try:
        result = json.loads(result_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(result.get("contact"), bool)
        or not isinstance(result.get("optimized_hand_indices"), list)
        or not isinstance(result.get("bypassed_hand_indices"), list)
        or not isinstance(result.get("per_hand"), list)
    ):
        return None
    return result


def _hand_surface_points(verts, faces):
    import torch

    triangles = verts[faces]
    centroids = triangles.mean(1)
    edge01 = 0.5 * (triangles[:, 0] + triangles[:, 1])
    edge12 = 0.5 * (triangles[:, 1] + triangles[:, 2])
    edge20 = 0.5 * (triangles[:, 2] + triangles[:, 0])
    return torch.cat([verts, centroids, edge01, edge12, edge20], dim=0)


def evaluate_gate(
    stage4: dict, object_surface_sampler, sdf_pack: dict, threshold_m: float, device: str
) -> dict:
    """Measure per-hand sampled bidirectional surface distance."""
    import torch
    from kaolin.metrics.trianglemesh import point_to_mesh_distance
    from kaolin.ops.mesh import check_sign, index_vertices_by_faces

    from omnihoi.stage_refine.losses_physics import closed_hand_faces
    from omnihoi.stage_refine.sdf_grid import sample_sdf

    if threshold_m <= 0:
        raise ValueError("interaction gate threshold must be positive")
    verts_all = np.asarray(stage4["verts_cam"], np.float64)
    faces_all = np.asarray(stage4["faces"], np.int64)
    hand_indices = np.asarray(stage4["hand_index"], np.int64)
    if faces_all.ndim == 2:
        faces_all = np.repeat(faces_all[None], len(verts_all), axis=0)
    if (
        verts_all.ndim != 3
        or verts_all.shape[-1] != 3
        or faces_all.ndim != 3
        or faces_all.shape[-1] != 3
        or len(hand_indices) != len(verts_all)
    ):
        raise ValueError("Stage4 hand geometry has invalid shapes")

    stencil = sdf_pack.get("stencil")
    if stencil is None:
        sdf_t = torch.as_tensor(sdf_pack["sdf"], dtype=torch.float32, device=device)
    object_points = object_surface_sampler.points
    per_hand = []
    for slot, (hand_index, verts_np, faces_np) in enumerate(zip(hand_indices, verts_all, faces_all)):
        verts = torch.as_tensor(verts_np, dtype=torch.float32, device=device)
        faces = torch.as_tensor(faces_np, dtype=torch.long, device=device)
        hand_points = _hand_surface_points(verts, faces)
        phi = (
            stencil(hand_points)
            if stencil is not None
            else sample_sdf(sdf_t, sdf_pack["lo"], sdf_pack["hi"], hand_points)
        )
        hand_inside_count = int((phi < 0).sum())
        hand_to_object_m = float(phi.abs().min())

        face_verts = index_vertices_by_faces(verts[None], faces)
        squared_distance, _, _ = point_to_mesh_distance(object_points[None].contiguous(), face_verts)
        object_to_hand_m = float(torch.sqrt(squared_distance[0].clamp(min=0)).min())
        closed_faces = closed_hand_faces(faces, device)
        object_inside = check_sign(verts.detach()[None], closed_faces, object_points[None].contiguous())[0]
        object_inside_count = int(object_inside.sum())
        intersects = hand_inside_count > 0 or object_inside_count > 0
        minimum_m = 0.0 if intersects else min(hand_to_object_m, object_to_hand_m)
        per_hand.append(
            {
                "slot": slot,
                "hand_index": int(hand_index),
                "contact": minimum_m <= threshold_m,
                "retarget_source_stage": 6 if minimum_m <= threshold_m else 4,
                "min_surface_distance_m": minimum_m,
                "min_surface_distance_mm": minimum_m * 1000.0,
                "hand_to_object_m": hand_to_object_m,
                "object_to_hand_m": object_to_hand_m,
                "hand_surface_sample_count": int(len(hand_points)),
                "object_surface_sample_count": int(len(object_points)),
                "hand_samples_inside_object": hand_inside_count,
                "object_samples_inside_hand": object_inside_count,
                "surface_intersection_detected": intersects,
            }
        )
    if not per_hand:
        raise ValueError("interaction gate requires at least one Stage4 hand")
    sample_minimum_m = min(row["min_surface_distance_m"] for row in per_hand)
    contact = sample_minimum_m <= threshold_m
    optimized = [row["hand_index"] for row in per_hand if row["contact"]]
    bypassed = [row["hand_index"] for row in per_hand if not row["contact"]]
    return {
        "contact": contact,
        "skip_stage5_stage6": not contact,
        "optimized_hand_indices": optimized,
        "bypassed_hand_indices": bypassed,
        "retarget_source_mode": (
            "all_stage6" if not bypassed else ("all_stage4" if not optimized else "per_hand")
        ),
        "min_surface_distance_m": sample_minimum_m,
        "min_surface_distance_mm": sample_minimum_m * 1000.0,
        "multi_hand_policy": "any_hand_within_threshold",
        "per_hand": per_hand,
    }


def write_authoritative_hands(path: Path, stage4: dict, gate: dict, stage6: dict | None = None) -> None:
    """Merge optimized and Stage4-bypassed hands into one retarget source."""
    source4_indices = np.asarray(stage4["hand_index"], np.int64)
    source6_slots = {}
    if stage6 is not None:
        source6_slots = {
            int(hand_index): slot
            for slot, hand_index in enumerate(np.asarray(stage6["hand_index"], np.int64))
        }
    source_stage_by_hand = {
        int(row["hand_index"]): int(row["retarget_source_stage"]) for row in gate["per_hand"]
    }
    if set(source_stage_by_hand) != set(map(int, source4_indices)):
        raise RuntimeError("interaction gate and Stage4 hand indices disagree")

    fields = (
        "verts_cam",
        "joints_cam",
        "faces",
        "is_right",
        "hand_scale",
        "global_orient",
        "hand_pose",
        "betas",
        "T_HI",
    )
    values = {field: [] for field in fields}
    stages = []
    distances = []
    per_hand_gate = {int(row["hand_index"]): row for row in gate["per_hand"]}
    for stage4_slot, hand_index_value in enumerate(source4_indices):
        hand_index = int(hand_index_value)
        source_stage = source_stage_by_hand[hand_index]
        if source_stage == 6:
            if hand_index not in source6_slots:
                raise RuntimeError(f"optimized hand {hand_index} missing from Stage6 result")
            source = stage6
            slot = source6_slots[hand_index]
        else:
            source = stage4
            slot = stage4_slot
        for field in fields:
            if field not in source:
                raise RuntimeError(f"hand source Stage{source_stage} missing {field}")
            values[field].append(np.asarray(source[field])[slot])
        stages.append(source_stage)
        distances.append(per_hand_gate[hand_index]["min_surface_distance_mm"])

    payload = {
        "schema_version": np.int32(1),
        "sample_key": np.asarray(gate["sample_key"]),
        "input_fingerprint": np.asarray(gate["input_fingerprint"]),
        "retarget_source_mode": np.asarray(gate["retarget_source_mode"]),
        "hand_index": source4_indices.astype(np.int32),
        "hand_source_stage": np.asarray(stages, np.int32),
        "interaction_min_distance_mm": np.asarray(distances, np.float64),
    }
    for field, field_values in values.items():
        payload[field] = np.stack(field_values)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def authoritative_hands_current(path: str | Path, gate: dict) -> bool:
    """The merged retarget source is reused whenever the file exists."""
    del gate  # its fingerprint is recorded in the file, not compared
    path = Path(path)
    return path.is_file() and path.stat().st_size > 0


def persist_manifest_gate(
    manifest_path: str | Path, category: str, sample_id: str, contact_requested: bool, result: dict
) -> None:
    """Atomically merge one effective contact decision into samples.json."""
    manifest_path = Path(manifest_path)
    lock_path = manifest_path.with_suffix(manifest_path.suffix + ".lock")
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = json.loads(manifest_path.read_text())
        matches = 0
        for row in rows:
            if str(row.get("category")) != category or str(row.get("sample_id")) != sample_id:
                continue
            flags = dict(row.get("flags") or {})
            flags.update(
                {
                    "contact_requested": bool(contact_requested),
                    "contact": bool(result["contact"]),
                    "interaction_gate_status": ("contact" if result["contact"] else "no_contact"),
                    "interaction_gate_result": str(gate_path(manifest_path.parent, category, sample_id)),
                    "interaction_min_distance_mm": float(result["min_surface_distance_mm"]),
                    "interaction_gate_threshold_mm": float(result["threshold_mm"]),
                    "retarget_source_mode": result["retarget_source_mode"],
                    "retarget_source_result": str(
                        authoritative_hands_path(manifest_path.parent, category, sample_id)
                    ),
                    "retarget_hand_source_stage": {
                        str(row["hand_index"]): int(row["retarget_source_stage"])
                        for row in result["per_hand"]
                    },
                    "retarget_source_stage": 6 if result["contact"] else 4,
                }
            )
            row["flags"] = flags
            matches += 1
        if matches != 1:
            raise RuntimeError(f"manifest gate update expected one {category}/{sample_id}, got {matches}")
        temporary = manifest_path.with_name(manifest_path.name + f".tmp.{os.getpid()}")
        try:
            temporary.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
            os.replace(temporary, manifest_path)
        finally:
            temporary.unlink(missing_ok=True)
        fcntl.flock(lock, fcntl.LOCK_UN)


def write_gate_result(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
