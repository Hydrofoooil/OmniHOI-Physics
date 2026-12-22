"""Compare simulated motion with the reconstructed object trajectories."""

from __future__ import annotations

import glob, json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


# Success: one criterion, means over the evaluated segment.  0.5 rad = 28.65 deg of
# object orientation error and 10 cm of object position error, both averaged from the
# first reference contact frame of that object (before that the object is static and
# would dilute the mean).  Applied to every dynamic object a hand holds.
# The task succeeds only if all of them stay inside both limits.
ROTATION_LIMIT_RAD = 0.5
ROTATION_LIMIT_DEG = math.degrees(ROTATION_LIMIT_RAD)
TRANSLATION_LIMIT_CM = 10.0
# A lever arm gives orientation a consistent weight in the rigid alignment.
ATE_LEVER_M = 0.05
# Track displacement as well as aligned error to detect missed lifts and drops.
CREDIBLE_MIN_REFERENCE_DISP_CM = 3.0
CREDIBLE_MIN_MOVED_RATIO = 0.5
CREDIBLE_MAX_MOVED_RATIO = 2.0
CREDIBLE_MAX_BELOW_REFERENCE_CM = 3.0


def credibility(scored: list[dict], ate_success: bool) -> dict:
    """Aggregate the per-object motion checks of ``score_replay`` (see the constants above)."""
    moving = [e for e in scored if e["target_disp_cm"] >= CREDIBLE_MIN_REFERENCE_DISP_CM] or scored
    moved = min(e["moved_ratio"] for e in moving)
    flags = []
    if all(e["target_disp_cm"] < CREDIBLE_MIN_REFERENCE_DISP_CM for e in scored):
        flags.append("target_disp<3cm")
    if any(e["sim_below_target_cm"] > CREDIBLE_MAX_BELOW_REFERENCE_CM for e in scored):
        flags.append("fell_below_target")
    if any(e["moved_ratio"] > CREDIBLE_MAX_MOVED_RATIO for e in moving):
        flags.append("overshoot>2x")
    success_moved = bool(ate_success) and moved >= CREDIBLE_MIN_MOVED_RATIO
    return {
        "moved_ratio": float(moved),
        "target_disp_cm": float(max(e["target_disp_cm"] for e in scored)),
        "ate_success_moved": success_moved,
        "credibility_flags": flags,
        "credible_success": success_moved and not flags,
    }


def ate_align(
    p_est: np.ndarray,
    q_est_wxyz: np.ndarray,
    p_ref: np.ndarray,
    q_ref_wxyz: np.ndarray,
    lever_m: float = ATE_LEVER_M,
):
    """Align estimated poses to the reference trajectory. Return per-frame position
    errors (m), orientation errors (rad) and the alignment (R, t, its rotation angle)."""
    R_e = R.from_quat(np.asarray(q_est_wxyz)[:, [1, 2, 3, 0]]).as_matrix()
    R_ref = R.from_quat(np.asarray(q_ref_wxyz)[:, [1, 2, 3, 0]]).as_matrix()
    c_e, c_ref = p_est.mean(0), p_ref.mean(0)
    # positions: minimise sum ||R a_k - b_k||^2  <=>  maximise tr(R A), A = sum a_k b_k^T (Kabsch);
    # orientations: maximise sum tr((R R_e,k)^T R_ref,k) = tr(R M^T), M^T = sum R_e,k R_ref,k^T; both are
    # linear in R, so one SVD of A + w M^T solves the joint problem.
    A = (p_est - c_e).T @ (p_ref - c_ref)
    MT = np.einsum("kji,kli->jl", R_e, R_ref)  # sum_k R_e,k R_ref,k^T
    U, _, Vt = np.linalg.svd(A + lever_m**2 * MT)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    Ra = Vt.T @ D @ U.T
    t = c_ref - Ra @ c_e
    trans = np.linalg.norm(p_est @ Ra.T + t - p_ref, axis=1)
    rot = np.array([R.from_matrix((Ra @ R_e[k]).T @ R_ref[k]).magnitude() for k in range(len(p_est))])
    return trans, rot, Ra, t, float(R.from_matrix(Ra).magnitude())


def _motion_checks(sim: np.ndarray, ref: np.ndarray) -> dict:
    """Whole-sequence displacement checks of one object (positions [T, 3], world z up)."""
    ref_disp = float(np.linalg.norm(ref - ref[0], axis=1).max())
    return {
        "target_disp_cm": ref_disp * 100.0,
        "moved_ratio": float(np.linalg.norm(sim - sim[0], axis=1).max() / max(ref_disp, 1e-6)),
        "sim_below_target_cm": float(ref[:, 2].min() - sim[:, 2].min()) * 100.0,
    }


def score_replay(task: Path, replay_dir: Path, input_path: Path) -> dict:
    """Score a replay against its input object trajectories."""
    replay = replay_dir / "replay.npz"
    inp = Path(input_path)
    row = {"task": task.name, "status": "missing", "replay_dir": str(replay_dir)}
    if not replay.is_file() or not inp.is_file() or not (replay_dir / "metrics.json").is_file():
        return row
    d = np.load(inp, allow_pickle=True)
    r = np.load(replay, allow_pickle=True)
    m = json.load(open(replay_dir / "metrics.json"))
    assign = np.asarray(d["hand_object_assignment"])
    dynamic = np.asarray(d["object_dynamic"])
    sides = [str(x) for x in d["hand_sides"]]
    tobj = d["object_position"]
    tq = d["object_quaternion"]
    obj = r["object_position"]
    oq = r["object_quaternion"]
    contact = np.asarray(d["contact_object_index"])

    def object_errors(o: int) -> tuple[np.ndarray, np.ndarray]:
        held = (contact == o).any(axis=(1, 2))
        start = int(np.argmax(held)) if held.any() else 0
        trans = np.linalg.norm(obj[start:, o] - tobj[start:, o], axis=1) * 100
        rot = np.array(
            [
                np.degrees(
                    (
                        R.from_quat(oq[f, o][[1, 2, 3, 0]]).inv() * R.from_quat(tq[f, o][[1, 2, 3, 0]])
                    ).magnitude()
                )
                for f in range(start, len(obj))
            ]
        )
        return trans, rot

    # every distinct dynamic object a hand is assigned to; a hand assigned a static object
    # contributes no evidence (it cannot move) and is skipped rather than passed for free
    scored: list[dict] = []
    for hand, o in enumerate(int(x) for x in assign):
        if any(entry["object_index"] == o for entry in scored) or not bool(dynamic[o]):
            continue
        trans_o, rot_o = object_errors(o)
        held = (contact == o).any(axis=(1, 2))
        start = int(np.argmax(held)) if held.any() else 0
        a_trans, a_rot, _Ra, a_t, a_ang = ate_align(
            obj[start:, o], oq[start:, o], tobj[start:, o], tq[start:, o]
        )
        ate_trans_rmse = float(np.sqrt(np.mean(a_trans**2)) * 100)
        ate_rot_rmse = float(np.sqrt(np.mean(a_rot**2)))
        scored.append(
            {
                "hand": hand,
                "side": sides[hand] if hand < len(sides) else "?",
                "object_index": o,
                "object": str(d["object_names"][o]),
                "trans_mean_cm": float(trans_o.mean()),
                "trans_max_cm": float(trans_o.max()),
                "rot_mean_deg": float(rot_o.mean()),
                "rot_max_deg": float(rot_o.max()),
                "success": bool(
                    rot_o.mean() <= ROTATION_LIMIT_DEG and trans_o.mean() <= TRANSLATION_LIMIT_CM
                ),
                "ate_trans_rmse_cm": ate_trans_rmse,
                "ate_trans_mean_cm": float(a_trans.mean() * 100),
                "ate_rot_rmse_deg": float(np.degrees(ate_rot_rmse)),
                "ate_rot_mean_deg": float(np.degrees(a_rot.mean())),
                "ate_align_trans_cm": float(np.linalg.norm(a_t) * 100),
                "ate_align_rot_deg": float(np.degrees(a_ang)),
                "ate_success": bool(
                    ate_rot_rmse <= ROTATION_LIMIT_RAD and ate_trans_rmse <= TRANSLATION_LIMIT_CM
                ),
                "ate_success_mean": bool(
                    a_rot.mean() <= ROTATION_LIMIT_RAD and a_trans.mean() * 100 <= TRANSLATION_LIMIT_CM
                ),
                **_motion_checks(obj[:, o], tobj[:, o]),
            }
        )
    if not scored:
        row["status"] = "no dynamic hand-held object"
        return row
    # the aggregate columns report the worst hand, so "success" stays equivalent to
    # "every scored object is inside both limits"
    trans = np.array([e["trans_mean_cm"] for e in scored])
    rot = np.array([e["rot_mean_deg"] for e in scored])
    o = scored[0]["object_index"]
    lift = (obj[:, o, 2] - obj[0, o, 2]).max() * 100
    reference_lift = (tobj[:, o, 2] - tobj[0, o, 2]).max() * 100
    stage7 = {}
    for fn in glob.glob(str(task / "7_dex_retarget" / "*" / "*" / "result.json")):
        meta = json.load(open(fn))
        for k, v in meta.get("metrics", {}).items():
            if k.startswith("hand_"):
                st = (
                    (v.get("contact_refine") or {})
                    .get("chain_repair", {})
                    .get("status", (v.get("contact_refine") or {}).get("reason", "n/a"))
                )
                stage7[st] = stage7.get(st, 0) + 1
    row.update(
        {
            "status": "ok",
            "frames": int(obj.shape[0]),
            "objects": [str(n) for n in d["object_names"]],
            "dynamic": [bool(x) for x in d["object_dynamic"]],
            "scored_objects": scored,
            "primary_object": " + ".join(e["object"] for e in scored),
            "trans_mean_cm": float(trans.max()),
            "trans_max_cm": float(max(e["trans_max_cm"] for e in scored)),
            "rot_mean_deg": float(rot.max()),
            "rot_max_deg": float(max(e["rot_max_deg"] for e in scored)),
            "contact_recall": float(m["actual_contact_recall"]),
            "lift_cm": float(lift),
            "reference_lift_cm": float(reference_lift),
            "stage7": stage7,
            # 'success' = the unaligned mean-error criterion before 2026-09-21, kept for older tables;
            "success": bool(all(e["success"] for e in scored)),
            "ate_trans_rmse_cm": float(max(e["ate_trans_rmse_cm"] for e in scored)),
            "ate_rot_rmse_deg": float(max(e["ate_rot_rmse_deg"] for e in scored)),
            "ate_trans_mean_cm": float(max(e["ate_trans_mean_cm"] for e in scored)),
            "ate_rot_mean_deg": float(max(e["ate_rot_mean_deg"] for e in scored)),
            "ate_success": bool(all(e["ate_success"] for e in scored)),
            "ate_success_mean": bool(all(e["ate_success_mean"] for e in scored)),
        }
    )
    row.update(credibility(scored, row["ate_success"]))
    return row
