"""Initial contacts against static scene objects in a reconstructed video.

The upstream table fit snaps every object independently to the table. An
object resting on a plate can end up *inside* the plate even though both
objects individually have the expected table height. This diagnostic uses
the exact same compiled collision shapes as the replay. It only suggests a
small translation along the table normal at the initial instant. It never
edits simulator properties, object motions used as references, or goals.
"""

from __future__ import annotations
import numpy as np
import mujoco as mj


def support_separation(sim, traj, max_shift_m=0.03, slack_m=0.00005):
    if max_shift_m <= 0 or not np.isfinite(max_shift_m):
        raise ValueError("positive bound required")
    m = sim.model
    n = -np.asarray(m.opt.gravity, dtype=np.float64)
    n = n / np.linalg.norm(n)
    d = mj.MjData(m)
    for h in range(sim.hand_count):
        sim._set_hand_qpos(d, h, traj.initial_hand_qpos[h])
    # Keep the live data intact while placing objects in the scratch state.
    for i, idx in enumerate(sim._object_free_qpos):
        if idx < 0:
            continue
        d.qpos[idx : idx + 3] = traj.object_position[0, i]
        d.qpos[idx + 3 : idx + 7] = traj.object_quaternion[0, i]
    owner = sim._object_geom_owner
    report = []
    shifts = np.zeros_like(traj.object_position[0])
    if not np.any(~np.asarray(traj.object_dynamic, dtype=bool)):
        return shifts, report
    for i, idx in enumerate(sim._object_free_qpos):
        if idx < 0:
            continue
        origin = d.qpos[idx : idx + 3].copy()

        def depths(distance):
            d.qpos[idx : idx + 3] = origin + distance * n
            mj.mj_fwdPosition(m, d)
            pair = owner[d.contact.geom]
            other = np.where(pair[:, 0] == i, pair[:, 1], np.where(pair[:, 1] == i, pair[:, 0], -1))
            dyn = np.asarray(traj.object_dynamic, dtype=bool)
            mask = (other >= 0) & (~dyn[other])
            depth = -d.contact.dist
            return (
                float(depth[mask].max(initial=0.0)),
                float(depth[(other >= 0) & dyn[other]].max(initial=0.0)),
                np.unique(other[mask]).tolist(),
            )

        initial, dynamic, blockers = depths(0.0)
        if initial <= slack_m:
            continue
        # Bracket the first exit with coarse steps, then bisect. Do not
        # squeeze through an intervening static object or allow a new
        # dynamic-object collision. Keep the original pose if unresolved.
        lo = 0.0
        hi = None
        worst = initial
        for test in np.linspace(0.0, max_shift_m, 31)[1:]:
            dep, foreign, ids = depths(test)
            if foreign > max(dynamic, slack_m) + slack_m or set(ids) - set(blockers):
                break
            worst = max(worst, dep)
            if dep < 1.0e-6:
                hi = test
                break
            lo = test
        result = dict(
            index=int(i),
            supports=blockers,
            before_mm=1.0e3 * initial,
            peak_search_mm=1.0e3 * worst,
            resolved=hi is not None,
        )
        if hi is not None:
            for _ in range(11):
                mid = 0.5 * (lo + hi)
                if depths(mid)[0] < 1.0e-6:
                    hi = mid
                else:
                    lo = mid
            post, cross, _ = depths(hi)
            if post > slack_m or cross > max(dynamic, slack_m) + slack_m:
                result["resolved"] = False
            else:
                shifts[i] = hi * n
                result.update(shift_mm=hi * 1.0e3, after_mm=post * 1.0e3)
        if not result["resolved"]:
            d.qpos[idx : idx + 3] = origin
        report.append(result)
    return shifts, report
