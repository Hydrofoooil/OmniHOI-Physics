"""Formal coupled Stage 5↔Stage 6 refinement (the only writer of Stage 5/6 outputs).

Per sample: the Stage 4 -> 5 interaction gate decides which hands enter (a hand
within 10 mm of the object; farther hands keep their Stage 4 pose), the gate-in
hands get the finger-crossing entry repair, and then every cycle of the
schedule (``configs/hyper_alternating_refine.yaml``) runs one Stage 5 block and
one Stage 6 block, each followed by the crossing guard.  Parameters carry over
between blocks, the prior anchors stay fixed, and every block starts a fresh
Adam.  Both stages' deliverables are committed together; the gate writes
``authoritative_hands.npz`` (Stage 6 near hands + Stage 4 far hands) for the
downstream stages.

    PYTHONPATH=src python -m omnihoi.stage_alternating_refine.run --config <env>
        [--sample KEY|@file] [--force] [--contact-only]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np

from omnihoi import layout
from omnihoi.config import load_config, load_hyper
from omnihoi.io.record import load_record
from omnihoi.io.wilor_npz import load_sample_hands
from omnihoi.manifest import load_manifest
from omnihoi.stage_alternating_refine.crossing_guard import CrossingGuard
from omnihoi.stage_alternating_refine.interaction_gate import (
    GATE_METHOD,
    GATE_SCHEMA_VERSION,
    authoritative_hands_current,
    authoritative_hands_path,
    evaluate_gate,
    gate_fingerprint,
    gate_path,
    persist_manifest_gate,
    read_current_gate,
    write_authoritative_hands,
    write_gate_result,
)
from omnihoi.stage_alternating_refine.provenance import (
    ALTERNATING_SCHEMA_VERSION,
    GRASP_HYPER,
    OPTIMIZER_ID,
    POSE_HYPER,
    SCHEDULE_HYPER,
    STAGE5_SCHEMA_VERSION,
    STAGE6_SCHEMA_VERSION,
    result_current,
    sample_fingerprints,
)
from omnihoi.stage_alternating_refine.reports import (
    STAGE5_REPORT_FIELDS,
    STAGE6_REPORT_FIELDS,
    merge_control_report,
    merge_report,
    stage5_report_rows,
    stage6_report_rows,
    write_yaml,
)
from omnihoi.stage_grasp_refine import core as grasp_core
from omnihoi.stage_pose_refine import core as pose_core
from omnihoi.utils.sys_paths import setup_foho_third_party

PROJECT_ROOT = Path(__file__).absolute().parents[3]


def sample_dir(root: Path, stage: str, sample: dict) -> Path:
    return Path(layout.sample_dir(str(root), stage, sample["category"], sample["sample_id"]))


def stage_dir(root: Path, stage: str) -> Path:
    """Batch-level files of a stage (report.csv, config_resolved.yaml)."""
    return Path(layout.stage_root(str(root), stage))


def stack_results(base: dict, results: list[dict]) -> dict:
    state = dict(base)
    state.update(
        {
            "n_hands": np.int32(len(results)),
            "hand_index": np.asarray([r["hand_index"] for r in results], np.int32),
            "is_right": np.asarray([r["is_right"] for r in results], np.uint8),
            "verts_cam": np.stack([r["verts_cam"] for r in results]),
            "joints_cam": np.stack([r["joints_cam"] for r in results]),
            "theta_6d": np.stack([r["theta_6d"] for r in results]),
            "hand_pose": np.stack([r["hand_pose"] for r in results]),
            "betas": np.stack([r["betas"] for r in results]),
            "global_orient": np.stack([r["global_orient"] for r in results]),
            "T_HI": np.stack([r["T_HI"] for r in results]),
            "hand_scale": np.asarray([r["hand_scale"] for r in results], np.float64),
            "faces": np.stack([r["faces"] for r in results]),
        }
    )
    return state


def block_hyper(hyper: dict, steps: int, stage: int) -> dict:
    """A fresh Adam block, with the other stage's variables kept frozen."""
    result = copy.deepcopy(hyper)
    refine = result["refine"]
    refine["steps_total"] = int(steps)
    refine["cosine_tail_from"] = int(refine.get("block_cosine_from", steps))
    refine["unlock_Th_at" if stage == 5 else "unlock_beta_at"] = int(steps) + 1
    return result


def cycle_hyper(block: dict, cycle: int) -> dict:
    """Set the initial learning rates and optionally damp subsequent Adam restarts."""
    result = copy.deepcopy(block)
    refine = result["refine"]
    for group in ("theta", "beta", "Th"):
        factor = float(refine.get("cycle_decay_" + group, 1.0))
        if not 0 < factor <= 1.0:
            raise ValueError(f"Invalid cycle_decay_{group}: {factor}")
        refine["lr_" + group] *= factor**cycle
    return result


def append_cycle_rows(target: list[dict], rows: list[dict], cycle: int, block_steps: int) -> None:
    for row in rows:
        item = dict(row)
        local_step = int(item["step"])
        item["cycle"] = cycle + 1
        item["local_step"] = local_step
        item["step"] = cycle * block_steps + local_step
        target.append(item)


def marker_payload(schedule: dict) -> dict:
    alternating = schedule["alternating"]
    return {
        "alternating_schema_version": np.int32(ALTERNATING_SCHEMA_VERSION),
        "optimizer": np.asarray(OPTIMIZER_ID),
        "alternating_cycles": np.int32(alternating["cycles"]),
        "stage5_steps_per_cycle": np.int32(alternating["stage5_steps_per_cycle"]),
        "stage6_steps_per_cycle": np.int32(alternating["stage6_steps_per_cycle"]),
    }


def validate_schedule(schedule: dict) -> dict:
    if int(schedule.get("schema_version", -1)) != ALTERNATING_SCHEMA_VERSION:
        raise ValueError("alternating schedule schema mismatch")
    alternating = schedule.get("alternating")
    if not isinstance(alternating, dict):
        raise ValueError("alternating schedule is required")
    for key in ("cycles", "stage5_steps_per_cycle", "stage6_steps_per_cycle"):
        if int(alternating.get(key, 0)) <= 0:
            raise ValueError(f"alternating.{key} must be positive")
    gate = schedule.get("interaction_gate")
    if not isinstance(gate, dict):
        raise ValueError("interaction_gate config is required")
    if float(gate.get("threshold_m", 0.0)) <= 0.0:
        raise ValueError("interaction_gate.threshold_m must be positive")
    from omnihoi.stage_alternating_refine.crossing_guard import validate_config

    validate_config(schedule.get("crossing_repair"))
    return alternating


def complete_deliverables(root: Path, sample: dict, expected5: str, expected6: str) -> bool:
    stage5 = sample_dir(root, layout.STAGE_POSE_REFINE, sample)
    stage6 = sample_dir(root, layout.STAGE_GRASP_REFINE, sample)
    required = [
        stage5 / "result.npz",
        stage5 / "summary.json",
        stage5 / "config.json",
        stage5 / "loss_curve.csv",
        stage5 / "loss_curves.png",
        stage5 / f"{sample['sample_id']}_with_stage4.glb",
        stage6 / "result.npz",
        stage6 / "summary.json",
        stage6 / "config.json",
        stage6 / "loss_curve.csv",
        stage6 / "loss_curves.png",
        stage6 / f"{sample['sample_id']}_with_stage5.glb",
    ]
    return (
        result_current(required[0], expected5, STAGE5_SCHEMA_VERSION)
        and result_current(required[6], expected6, STAGE6_SCHEMA_VERSION)
        and all(path.is_file() and path.stat().st_size > 0 for path in required)
    )


def load_summary_rows(root: Path, sample: dict):
    stage5 = sample_dir(root, layout.STAGE_POSE_REFINE, sample)
    stage6 = sample_dir(root, layout.STAGE_GRASP_REFINE, sample)
    summary5 = json.loads((stage5 / "summary.json").read_text())
    summary6 = json.loads((stage6 / "summary.json").read_text())
    return (
        stage5 / "result.npz",
        stage6 / "result.npz",
        summary5,
        summary6,
        stage5_report_rows(sample, summary5),
        stage6_report_rows(sample, summary6),
    )


def run_interaction_gate(
    cfg,
    sample: dict,
    record,
    stage4_path: Path,
    grasp_hyper: dict,
    schedule: dict,
    device: str,
    force: bool,
) -> dict:
    """Load or evaluate the Stage4 hand-object surface-distance gate."""
    threshold_m = float(schedule["interaction_gate"]["threshold_m"])
    if not force:
        current = read_current_gate(cfg, sample["category"], sample["sample_id"], threshold_m)
        if current is not None:
            return current

    from omnihoi.stage_targets.object_render import load_object_cam

    with np.load(stage4_path, allow_pickle=False) as data:
        stage4 = {name: np.asarray(data[name]) for name in data.files}
    object_verts, object_faces = load_object_cam(record)
    hand_count = int(np.asarray(stage4["hand_index"]).size)
    run_hyper = grasp_core.hyper_for_hand_count(grasp_hyper, hand_count)
    sampler = grasp_core.ObjectSurfaceSampler(
        object_verts,
        object_faces,
        n_points=int(run_hyper["refine"]["object_surface_points"]),
        seed=int(run_hyper["refine"]["object_surface_seed"]),
        device=device,
    )
    cache_path = (
        Path(
            layout.sample_dir(
                cfg.out_root, layout.CACHE_OBJECT_SDF, sample["category"], sample["sample_id"]
            )
        )
        / "sdf_grid.npz"
    )

    def dense():
        return grasp_core.load_or_build_sdf(
            cache_path,
            sample,
            record,
            object_verts,
            object_faces,
            voxel_m=float(run_hyper["refine"]["sdf_voxel_m"]),
            margin_m=float(run_hyper["refine"]["sdf_margin_m"]),
            device=device,
        )

    sparse = schedule["interaction_gate"].get("sparse_sdf", False)
    if sparse:
        from omnihoi.stage_refine.sdf_grid import StencilSDF

        stencil = StencilSDF(
            object_verts,
            object_faces,
            run_hyper["refine"]["sdf_voxel_m"],
            run_hyper["refine"]["sdf_margin_m"],
            device,
        )
        result = evaluate_gate(stage4, sampler, {"stencil": stencil}, threshold_m, device)
        cache_hit = False
        sdf_fingerprint = grasp_core._sdf_fingerprint(
            sample, record, run_hyper["refine"]["sdf_voxel_m"], run_hyper["refine"]["sdf_margin_m"]
        )
        # Recheck the narrow floating-point boundary with the original full grid.
        if min(abs(r["min_surface_distance_m"] - threshold_m) for r in result["per_hand"]) < 0.00001:
            sparse = False
    if not sparse:
        sdf_pack, cache_hit, sdf_fingerprint = dense()
        result = evaluate_gate(stage4, sampler, sdf_pack, threshold_m, device)
    result["stencil_gate"] = bool(sparse)
    result.update(
        {
            "schema_version": GATE_SCHEMA_VERSION,
            "method": GATE_METHOD,
            "sample_key": sample["key"],
            "threshold_m": threshold_m,
            "threshold_mm": threshold_m * 1000.0,
            "input_fingerprint": gate_fingerprint(sample, stage4_path, record, threshold_m),
            "stage4_result": str(stage4_path),
            "object_mesh": str(record.obj_mesh_path),
            "sdf_cache_path": str(cache_path),
            "sdf_cache_hit": bool(cache_hit),
            "sdf_fingerprint": str(sdf_fingerprint),
        }
    )
    write_gate_result(gate_path(cfg.out_root, sample["category"], sample["sample_id"]), result)
    return result


def subset_stage4_hands(stage4: dict, slots: list[int]) -> dict:
    """Select hand-axis arrays while preserving scalar provenance fields."""
    hand_count = int(np.asarray(stage4["hand_index"]).size)
    result = {}
    for name, value in stage4.items():
        array = np.asarray(value)
        result[name] = array[slots] if array.ndim > 0 and array.shape[0] == hand_count else array
    if "n_hands" in result:
        result["n_hands"] = np.int32(len(slots))
    return result


def run_sample(
    root: Path,
    sample: dict,
    record,
    stage1_path: Path,
    stage4_path: Path,
    optimized_hand_indices: list[int],
    pose_hyper: dict,
    grasp_hyper: dict,
    schedule: dict,
    mano,
    cfg,
    device: str,
    expected5: str,
    expected6: str,
):
    import torch
    from omnihoi.mano_layer import rotmat_to_6d
    from omnihoi.stage_targets.object_render import load_object_cam, render_object

    started = time.perf_counter()
    with np.load(stage4_path, allow_pickle=False) as data:
        stage4_all = {name: np.asarray(data[name]) for name in data.files}
    stage4_indices = [int(value) for value in stage4_all["hand_index"]]
    selected_set = set(map(int, optimized_hand_indices))
    slots = [slot for slot, hand_index in enumerate(stage4_indices) if hand_index in selected_set]
    if len(slots) != len(selected_set) or not slots:
        raise RuntimeError(
            f"{sample['key']}: invalid optimized hand indices "
            f"{optimized_hand_indices} for Stage4 {stage4_indices}"
        )
    stage4 = subset_stage4_hands(stage4_all, slots)
    state = dict(stage4)
    all_hands = load_sample_hands(stage1_path)
    hand_by_index = {int(hand.index): hand for hand in all_hands}
    hands = [hand_by_index[stage4_indices[slot]] for slot in slots if stage4_indices[slot] in hand_by_index]
    if len(hands) != len(slots):
        raise RuntimeError("Stage1 and interaction gate hand indices disagree")
    if "stage5_theta_prior_6d" not in state:
        state["stage5_theta_prior_6d"] = np.stack(
            [
                rotmat_to_6d(torch.as_tensor(hand.hand_pose, dtype=torch.float32)).cpu().numpy()
                for hand in hands
            ]
        )
    if "stage5_betas_prior" not in state:
        state["stage5_betas_prior"] = np.stack([np.asarray(hand.betas, np.float64) for hand in hands])

    image_hw = (record.camera.height, record.camera.width)
    if state["sam_masks"].shape[1:] != image_hw:
        raise RuntimeError(
            f"{sample['key']}: Stage4 masks {state['sam_masks'].shape[1:]} != camera {image_hw}"
        )
    with torch.no_grad():
        visual_record = record
        if sample.get("visual_mesh_path"):
            from dataclasses import replace

            visual_record = replace(record, obj_mesh_path=sample["visual_mesh_path"])
        object_depth, _ = render_object(visual_record, record.camera.K, image_hw, device)
    object_verts, object_faces = load_object_cam(record)

    alternating = schedule["alternating"]
    cycles = int(alternating["cycles"])
    stage5_steps = int(alternating["stage5_steps_per_cycle"])
    stage6_steps = int(alternating["stage6_steps_per_cycle"])
    pose_block = block_hyper(pose_hyper, stage5_steps, 5)
    grasp_block = block_hyper(grasp_hyper, stage6_steps, 6)
    pose_core.validate_hyper(pose_block)
    grasp_core.validate_hyper(grasp_block)
    run_grasp_block = grasp_core.hyper_for_hand_count(grasp_block, len(hands))
    run_grasp_full = grasp_core.hyper_for_hand_count(grasp_hyper, len(hands))

    sampler = grasp_core.ObjectSurfaceSampler(
        object_verts,
        object_faces,
        n_points=int(run_grasp_block["refine"]["object_surface_points"]),
        seed=int(run_grasp_block["refine"]["object_surface_seed"]),
        device=device,
    )
    cache_path = (
        Path(
            layout.sample_dir(
                cfg.out_root, layout.CACHE_OBJECT_SDF, sample["category"], sample["sample_id"]
            )
        )
        / "sdf_grid.npz"
    )
    sdf_pack, cache_hit, sdf_fingerprint = grasp_core.load_or_build_sdf(
        cache_path,
        sample,
        record,
        object_verts,
        object_faces,
        voxel_m=float(run_grasp_block["refine"]["sdf_voxel_m"]),
        margin_m=float(run_grasp_block["refine"]["sdf_margin_m"]),
        device=device,
    )

    guard = CrossingGuard(
        cfg.mano_data_dir, record, cache_path, schedule["crossing_repair"], sdf_pack=sdf_pack
    )
    # Retain one device copy of this immutable sample grid across hands and
    # alternating blocks. The archive payload remains unchanged.
    sdf_pack["_device_sdf"] = torch.as_tensor(sdf_pack["sdf"], dtype=torch.float32, device=device)
    distance_mode = run_grasp_block["refine"].get("surface_sdf", False)
    if run_grasp_block["refine"].get("scene_clearance", False):
        from omnihoi.stage_refine.scene_surfaces import add_nearby_surfaces

        nearby = add_nearby_surfaces(
            record, sample["record_json"], guard, sdf_pack, state["verts_cam"], device
        )
        print(f"[scene] checking {nearby} in addition to the selected object")
    if distance_mode in ("winding", "parity"):
        from omnihoi.stage_refine.bvh import MeshSDF

        sdf_pack["_surface"] = MeshSDF(
            object_verts, object_faces, device, winding=distance_mode == "winding"
        )
    elif distance_mode:
        from omnihoi.stage_refine.quadrature import ExactSDF

        sdf_pack["_surface"] = ExactSDF(object_verts, object_faces, device)
    guard_reports: list[dict] = []
    repair_started = time.perf_counter()

    def metacarpal_overlap(data):
        # Test the wrist-driven area before a block, in the same SDF and
        # units as its grasp objective. The support stays fixed for all ten
        # Adam steps and remains extended once overlap has been observed.
        ignored = np.asarray(guard.poser.vertex_labels) < 0
        points = np.asarray(data["verts_cam"])[:, ignored, :].reshape(-1, 3)
        return any(np.any(surface.signed(points) < 0.0) for _, _, surface in guard.objects)

    adaptive_support = run_grasp_block["refine"].get("surface_quadrature") == "adaptive"
    needs_chain = adaptive_support and metacarpal_overlap(state)
    repair_reports = guard.entry_repair(state, hands)
    for entry in repair_reports:
        print(
            f"[crossing_repair] {sample['key']} h{entry['hand_index']}"
            f"{entry['side']}: flagged={entry['flagged_fingers']} "
            f"{entry['status']} it={entry['iterations']} "
            f"cost {entry['cost_px']:.1f}px/{entry['cost_mm']:.1f}mm "
            f"inside {entry['verts_inside'][0]}->{entry['verts_inside'][1]}",
            flush=True,
        )
    print(
        f"[crossing_repair] {sample['key']} entry repair {time.perf_counter() - repair_started:.1f}s",
        flush=True,
    )

    def sync_results(results: list[dict], merged: dict) -> None:
        """Copy guard-reverted hand values back into the block results."""
        # A projected or reverted block can change joint rotations after
        # the last evaluation. The downstream hand file stores rotations,
        # but drops theta_6d. Both must describe the returned geometry.
        import torch
        from omnihoi.mano_layer import rot6d_to_rotmat

        merged["hand_pose"] = (
            rot6d_to_rotmat(torch.as_tensor(merged["theta_6d"], dtype=torch.float32))
            .numpy()
            .astype(np.float64)
        )
        for slot, result in enumerate(results):
            for key in (
                "theta_6d",
                "hand_pose",
                "betas",
                "T_HI",
                "verts_cam",
                "joints_cam",
                "global_orient",
                "faces",
            ):
                if key in result and key in merged:
                    result[key] = np.asarray(merged[key][slot]).copy()

    stage5_rows, stage6_rows, trajectory = [], [], []
    elapsed5 = elapsed6 = 0.0
    final_run5 = final_run6 = None
    final_state5 = None
    for cycle in range(cycles):
        run5_hyper = cycle_hyper(pose_block, cycle)
        run5_hyper["camera_K"] = np.asarray(record.camera.K)
        run5 = pose_core.optimise_sample(sample, hands, state, mano, object_depth, run5_hyper, cfg, device)
        elapsed5 += float(run5["elapsed_s"])
        append_cycle_rows(stage5_rows, run5["rows"], cycle, stage5_steps)
        state5 = stack_results(state, run5["results"])
        reverted = guard.block_guard(state, state5, hands, "stage5", cycle + 1)
        if reverted:
            guard_reports += reverted
            sync_results(run5["results"], state5)
            print(
                f"[crossing_guard] {sample['key']} cycle {cycle + 1} stage5: "
                + "; ".join(
                    f"h{r['hand_index']}{r['side']} {r['action']} {r['fingers']}" for r in reverted
                ),
                flush=True,
            )
        state5["input_fingerprint"] = np.asarray(expected5)
        if "stage6_theta_prior_6d" not in state5:
            state5["stage6_theta_prior_6d"] = np.asarray(state5["theta_6d"], np.float64).copy()
            state5["stage6_T_HI_prior"] = np.asarray(state5["T_HI"], np.float64).copy()
        trajectory.append(
            {
                "cycle": cycle + 1,
                "phase": "stage5",
                "verts_cam": np.asarray(state5["verts_cam"]),
                "joints_cam": np.asarray(state5["joints_cam"]),
                "theta_6d": np.asarray(state5["theta_6d"]),
                "betas": np.asarray(state5["betas"]),
                "T_HI": np.asarray(state5["T_HI"]),
            }
        )

        current_grasp = cycle_hyper(run_grasp_block, cycle)
        if adaptive_support:
            needs_chain = needs_chain or metacarpal_overlap(state5)
            current_grasp["refine"]["surface_quadrature"] = "chain" if needs_chain else False
            print(f"[quadrature] cycle {cycle + 1} includes metacarpals={needs_chain}")
        run6 = grasp_core.optimise_sample(
            sample, hands, state5, mano, sdf_pack, sampler, current_grasp, cfg, device
        )
        elapsed6 += float(run6["elapsed_s"])
        append_cycle_rows(stage6_rows, run6["rows"], cycle, stage6_steps)
        state = stack_results(state5, run6["results"])
        reverted = guard.block_guard(state5, state, hands, "stage6", cycle + 1)
        reverted.extend(guard.retry_crossings(state, hands, cycle + 1))
        if reverted:
            guard_reports += reverted
            sync_results(run6["results"], state)
            print(
                f"[crossing_guard] {sample['key']} cycle {cycle + 1} stage6: "
                + "; ".join(
                    f"h{r['hand_index']}{r['side']} {r['action']} {r['fingers']}" for r in reverted
                ),
                flush=True,
            )
        trajectory.append(
            {
                "cycle": cycle + 1,
                "phase": "stage6",
                "verts_cam": np.asarray(state["verts_cam"]),
                "joints_cam": np.asarray(state["joints_cam"]),
                "theta_6d": np.asarray(state["theta_6d"]),
                "betas": np.asarray(state["betas"]),
                "T_HI": np.asarray(state["T_HI"]),
            }
        )
        final_run5, final_run6, final_state5 = run5, run6, state5
        print(
            f"[alternating] {sample['key']} cycle {cycle + 1}/{cycles} "
            f"S5={run5['rows'][0]['total']:.3f}->"
            f"{run5['rows'][-1]['total']:.3f} "
            f"S6={run6['rows'][0]['total']:.3f}->"
            f"{run6['rows'][-1]['total']:.3f}",
            flush=True,
        )
        torch.cuda.empty_cache()

    stage5_out = sample_dir(root, layout.STAGE_POSE_REFINE, sample)
    stage6_out = sample_dir(root, layout.STAGE_GRASP_REFINE, sample)
    stage5_path = stage5_out / "result.npz"
    stage6_path = stage6_out / "result.npz"
    marker = marker_payload(schedule)

    config5 = pose_core.resolved_config(pose_hyper, source_stage4=str(stage4_path))
    config5.update(
        {
            "schema_version": STAGE5_SCHEMA_VERSION,
            "input_fingerprint": expected5,
            "optimizer": OPTIMIZER_ID,
            "formal_hyper": str(POSE_HYPER),
            "alternating_schedule": schedule,
            "block_steps": stage5_steps,
            "total_updates": cycles * stage5_steps,
        }
    )
    summary5 = pose_core.make_summary(sample, stage5_rows, final_run5["results"], elapsed5, config5)
    summary5.update(
        {
            "schema_version": STAGE5_SCHEMA_VERSION,
            "input_fingerprint": expected5,
            "optimizer": OPTIMIZER_ID,
            "alternating_schedule": schedule,
            "trajectory_frames": len(trajectory),
            "crossing_repair": repair_reports,
            "crossing_guard": guard_reports,
            "render_rois": final_run5["render_rois"],
        }
    )
    report5 = stage5_report_rows(sample, summary5)

    config6 = grasp_core.resolved_config(run_grasp_full, stage5_path, expected5)
    config6.update(
        {
            "schema_version": STAGE6_SCHEMA_VERSION,
            "input_fingerprint": expected6,
            "optimizer": OPTIMIZER_ID,
            "formal_hyper": str(GRASP_HYPER),
            "alternating_schedule": schedule,
            "block_steps": stage6_steps,
            "total_updates": cycles * stage6_steps,
        }
    )
    joint_run6 = {
        **final_run6,
        "rows": stage6_rows,
        "elapsed_s": elapsed6,
    }
    summary6 = grasp_core.make_summary(sample, joint_run6, config6, sdf_pack, cache_path, cache_hit)
    summary6.update(
        {
            "schema_version": STAGE6_SCHEMA_VERSION,
            "input_fingerprint": expected6,
            "optimizer": OPTIMIZER_ID,
            "alternating_schedule": schedule,
            "trajectory_frames": len(trajectory),
            "crossing_repair": repair_reports,
            "crossing_guard": guard_reports,
        }
    )
    report6 = stage6_report_rows(sample, summary6)

    stage5_out.mkdir(parents=True, exist_ok=True)
    pose_core.write_csv(stage5_out / "loss_curve.csv", stage5_rows)
    pose_core.write_plot(
        stage5_out / "loss_curves.png",
        stage5_rows,
        title="Formal alternating Stage 5 blocks",
        xlabel="completed Stage 5 Adam updates",
    )
    pose_core.write_scene(
        stage5_out / f"{sample['sample_id']}_with_stage4.glb",
        object_verts,
        object_faces,
        stage4,
        final_run5["results"],
    )
    pose_core.write_json(stage5_out / "config.json", config5)
    pose_core.write_json(stage5_out / "summary.json", summary5)
    stage5_extra = dict(marker)
    stage5_extra.update(
        {
            "report_rows_json": np.asarray(json.dumps(report5)),
            "crossing_repair_json": np.asarray(json.dumps(repair_reports)),
            "crossing_guard_json": np.asarray(json.dumps(guard_reports)),
        }
    )
    pose_core.write_npz(
        stage5_path,
        sample,
        stage4,
        final_run5["results"],
        rec=record,
        schema_version=STAGE5_SCHEMA_VERSION,
        input_fingerprint=expected5,
        report_rows=report5,
        extra_payload=stage5_extra,
    )

    stage6_out.mkdir(parents=True, exist_ok=True)
    pose_core.write_csv(stage6_out / "loss_curve.csv", stage6_rows)
    grasp_core.write_plot(
        stage6_out / "loss_curves.png",
        stage6_rows,
        title="Formal alternating Stage 6 blocks",
        xlabel="completed Stage 6 Adam updates",
    )
    grasp_core.write_scene(
        stage6_out / f"{sample['sample_id']}_with_stage5.glb",
        object_verts,
        object_faces,
        final_run6["results"],
    )
    pose_core.write_json(stage6_out / "config.json", config6)
    pose_core.write_json(stage6_out / "summary.json", summary6)
    payload6 = grasp_core.result_payload(
        sample, record, final_state5, final_run6["results"], expected5, sdf_fingerprint, config6
    )
    payload6.update(marker)
    payload6.update(
        {
            "schema_version": np.int32(STAGE6_SCHEMA_VERSION),
            "input_fingerprint": np.asarray(expected6),
            "report_rows_json": np.asarray(json.dumps(report6)),
            "crossing_repair_json": np.asarray(json.dumps(repair_reports)),
            "crossing_guard_json": np.asarray(json.dumps(guard_reports)),
            "alternating_trajectory_cycle": np.asarray([entry["cycle"] for entry in trajectory], np.int32),
            "alternating_trajectory_phase": np.asarray([entry["phase"] for entry in trajectory]),
            "alternating_trajectory_verts_cam": np.stack([entry["verts_cam"] for entry in trajectory]),
            "alternating_trajectory_joints_cam": np.stack([entry["joints_cam"] for entry in trajectory]),
            "alternating_trajectory_theta_6d": np.stack([entry["theta_6d"] for entry in trajectory]),
            "alternating_trajectory_betas": np.stack([entry["betas"] for entry in trajectory]),
            "alternating_trajectory_T_HI": np.stack([entry["T_HI"] for entry in trajectory]),
        }
    )
    grasp_core.write_npz_atomic(stage6_path, payload6)

    elapsed = time.perf_counter() - started
    return stage5_path, stage6_path, summary5, summary6, report5, report6, elapsed


def main() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sample", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--contact-only", action="store_true")
    parser.add_argument("--stages", default="s5,s6")
    args = parser.parse_args()
    stages = [value for value in args.stages.split(",") if value]
    if stages != ["s5", "s6"]:
        raise ValueError("formal alternating refinement requires --stages s5,s6")

    cfg = load_config(args.config)
    root = Path(cfg.out_root)
    pose_hyper = load_hyper(str(POSE_HYPER))
    grasp_hyper = load_hyper(str(GRASP_HYPER))
    schedule = load_hyper(str(SCHEDULE_HYPER))
    validate_schedule(schedule)
    pose_core.validate_hyper(pose_hyper)
    grasp_core.validate_hyper(grasp_hyper)
    samples = load_manifest(cfg.manifest_path, sample_key=args.sample)
    if args.contact_only:
        samples = [
            sample
            for sample in samples
            if (sample.get("flags") or {}).get(
                "contact_requested", (sample.get("flags") or {}).get("contact")
            )
            is True
        ]

    if not samples:
        merge_report(
            stage_dir(root, layout.STAGE_POSE_REFINE) / "report.csv", [], STAGE5_REPORT_FIELDS, None
        )
        merge_report(
            stage_dir(root, layout.STAGE_GRASP_REFINE) / "report.csv", [], STAGE6_REPORT_FIELDS, None
        )
        merge_control_report(
            root / "alternating_report.json",
            {
                "optimizer": OPTIMIZER_ID,
                "alternating_schema_version": ALTERNATING_SCHEMA_VERSION,
                "stage5_schema_version": STAGE5_SCHEMA_VERSION,
                "stage6_schema_version": STAGE6_SCHEMA_VERSION,
                "schedule": schedule,
                "samples": [],
            },
            None,
        )
        print("0 contact frames selected; alternating Stage 5-6 skipped", flush=True)
        return

    setup_foho_third_party(cfg.foho_root)
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    mano = None

    records = []
    report5_rows = []
    report6_rows = []
    for sample in samples:
        record = load_record(sample["record_json"])
        stage1_path = Path(layout.wilor_npz(cfg.out_root, sample["category"], sample["sample_id"]))
        stage4_path = Path(layout.stage4_npz(cfg.out_root, sample["category"], sample["sample_id"]))
        if not stage1_path.is_file() or not stage4_path.is_file():
            raise FileNotFoundError(f"{sample['key']}: current Stage1 and Stage4 inputs are required")
        expected5, expected6 = sample_fingerprints(sample, stage1_path, stage4_path, record)
        gate = run_interaction_gate(
            cfg, sample, record, stage4_path, grasp_hyper, schedule, args.device, args.force
        )
        if not gate["contact"]:
            with np.load(stage4_path, allow_pickle=False) as data:
                stage4_all = {name: np.asarray(data[name]) for name in data.files}
            authoritative_path = authoritative_hands_path(
                cfg.out_root, sample["category"], sample["sample_id"]
            )
            if not authoritative_hands_current(authoritative_path, gate):
                write_authoritative_hands(authoritative_path, stage4_all, gate, stage6=None)
            persist_manifest_gate(cfg.manifest_path, sample["category"], sample["sample_id"], True, gate)
            records.append(
                {
                    "key": sample["key"],
                    "interaction_gate_contact": False,
                    "interaction_min_distance_mm": gate["min_surface_distance_mm"],
                    "interaction_gate_result": str(
                        gate_path(cfg.out_root, sample["category"], sample["sample_id"])
                    ),
                    "authoritative_hands_result": str(authoritative_path),
                    "retarget_source_mode": gate["retarget_source_mode"],
                    "retarget_hand_source_stage": {
                        str(row["hand_index"]): row["retarget_source_stage"] for row in gate["per_hand"]
                    },
                    "stage5_result": None,
                    "stage6_result": None,
                    "stage5_elapsed_s": None,
                    "stage6_elapsed_s": None,
                    "joint_elapsed_s": 0.0,
                    "retarget_source_stage": 4,
                }
            )
            print(
                f"skip {sample['key']}: Stage4 hand-object distance "
                f"{gate['min_surface_distance_mm']:.3f} mm > "
                f"{gate['threshold_mm']:.3f} mm; retarget Stage4",
                flush=True,
            )
            torch.cuda.empty_cache()
            continue
        ran_optimization = False
        if not args.force and complete_deliverables(root, sample, expected5, expected6):
            (stage5_path, stage6_path, summary5, summary6, rows5, rows6) = load_summary_rows(root, sample)
            elapsed = 0.0
            print(f"skip (current alternating): {sample['key']}", flush=True)
        else:
            ran_optimization = True
            if mano is None:
                from omnihoi.mano_layer import ManoLayer

                mano = ManoLayer(cfg.mano_data_dir).to(args.device)
            (stage5_path, stage6_path, summary5, summary6, rows5, rows6, elapsed) = run_sample(
                root,
                sample,
                record,
                stage1_path,
                stage4_path,
                gate["optimized_hand_indices"],
                pose_hyper,
                grasp_hyper,
                schedule,
                mano,
                cfg,
                args.device,
                expected5,
                expected6,
            )
            print(f"ok {sample['key']}: alternating Stage5↔6 {elapsed:.1f}s -> {stage6_path}", flush=True)
        with np.load(stage4_path, allow_pickle=False) as data:
            stage4_all = {name: np.asarray(data[name]) for name in data.files}
        with np.load(stage6_path, allow_pickle=False) as data:
            stage6_selected = {name: np.asarray(data[name]) for name in data.files}
        authoritative_path = authoritative_hands_path(cfg.out_root, sample["category"], sample["sample_id"])
        if ran_optimization or not authoritative_hands_current(authoritative_path, gate):
            write_authoritative_hands(authoritative_path, stage4_all, gate, stage6_selected)
        persist_manifest_gate(cfg.manifest_path, sample["category"], sample["sample_id"], True, gate)
        report5_rows.extend(rows5)
        report6_rows.extend(rows6)
        records.append(
            {
                "key": sample["key"],
                "interaction_gate_contact": True,
                "interaction_min_distance_mm": gate["min_surface_distance_mm"],
                "interaction_gate_result": str(
                    gate_path(cfg.out_root, sample["category"], sample["sample_id"])
                ),
                "authoritative_hands_result": str(authoritative_path),
                "retarget_source_mode": gate["retarget_source_mode"],
                "retarget_hand_source_stage": {
                    str(row["hand_index"]): row["retarget_source_stage"] for row in gate["per_hand"]
                },
                "stage5_result": str(stage5_path),
                "stage6_result": str(stage6_path),
                "stage5_elapsed_s": summary5["elapsed_s"],
                "stage6_elapsed_s": summary6["elapsed_s"],
                "joint_elapsed_s": elapsed,
                "retarget_source_stage": 6,
            }
        )
        torch.cuda.empty_cache()

    resolved_pose = copy.deepcopy(pose_hyper)
    resolved_pose["execution"] = {
        "optimizer": OPTIMIZER_ID,
        "hyper": str(POSE_HYPER),
        "schedule": str(SCHEDULE_HYPER),
        "alternating_schema_version": ALTERNATING_SCHEMA_VERSION,
    }
    write_yaml(stage_dir(root, layout.STAGE_POSE_REFINE) / "config_resolved.yaml", resolved_pose)
    write_yaml(
        stage_dir(root, layout.STAGE_GRASP_REFINE) / "config_resolved.yaml",
        {
            "formal": grasp_hyper,
            "execution": {
                "optimizer": OPTIMIZER_ID,
                "hyper": str(GRASP_HYPER),
                "schedule": str(SCHEDULE_HYPER),
                "alternating_schema_version": ALTERNATING_SCHEMA_VERSION,
            },
        },
    )
    merge_report(
        stage_dir(root, layout.STAGE_POSE_REFINE) / "report.csv",
        report5_rows,
        STAGE5_REPORT_FIELDS,
        args.sample,
    )
    merge_report(
        stage_dir(root, layout.STAGE_GRASP_REFINE) / "report.csv",
        report6_rows,
        STAGE6_REPORT_FIELDS,
        args.sample,
    )
    report_path = root / "alternating_report.json"
    merge_control_report(
        report_path,
        {
            "optimizer": OPTIMIZER_ID,
            "alternating_schema_version": ALTERNATING_SCHEMA_VERSION,
            "stage5_schema_version": STAGE5_SCHEMA_VERSION,
            "stage6_schema_version": STAGE6_SCHEMA_VERSION,
            "pose_hyper": str(POSE_HYPER),
            "grasp_hyper": str(GRASP_HYPER),
            "schedule_hyper": str(SCHEDULE_HYPER),
            "schedule": schedule,
            "samples": records,
        },
        args.sample,
    )
    print(f"{len(records)} samples -> {report_path}")


if __name__ == "__main__":
    main()
