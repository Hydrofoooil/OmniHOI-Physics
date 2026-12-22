from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.stats import qmc

from .plane_clearance import PlaneDepth
from .search_rollout import SearchRollout


@lru_cache(maxsize=1)
def load_execution():
    path = Path(__file__).resolve().parents[3] / "artifacts/lib/_execution.so"
    if not path.is_file():
        raise ImportError("Run bash scripts/setup_physics.sh to build the rollout modules")
    spec = importlib.util.spec_from_file_location("_execution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Execution:
    def __init__(self, ctx):
        from .optimize_keyframes import contact_digits, get_profile

        self.sim = sim = ctx["sim"]
        self.search = ctx.get("search") or SearchRollout(sim, ctx["traj"], ctx["base"])
        self.traj = ctx["initial"]
        self.hz = 1.0 / sim.model.opt.timestep
        self.bridge = load_execution()
        if not np.array_equal(sim._mocap_ids, np.arange(sim.hand_count)):
            raise ValueError("The model's mocap order must match its hand order")
        self.plane = PlaneDepth(sim, 0.0)
        digits = contact_digits(sim, get_profile(self.traj.robot_hand))
        self.layout = tuple(
            np.ascontiguousarray(x, dtype=np.int32)
            for x in (
                sim._actuator_ids,
                sim._object_body_ids,
                sim._hand_geom_owner,
                sim._object_geom_owner,
                digits,
            )
        )

    def run(self, initial, commands, primary, record=False, checkpoint=None):
        sim = self.sim
        if checkpoint is None:
            mj.mj_resetData(sim.model, sim.data)
            for hand in range(sim.hand_count):
                sim._set_hand_qpos(sim.data, hand, initial.initial_hand_qpos[hand])
            sim._set_initial_hand_velocities(initial, 0)
            sim._set_initial_objects(initial, 0)
        else:
            mj.mj_copyData(sim.data, sim.model, checkpoint)
        return self.bridge.check(
            sim.model,
            sim.data,
            commands,
            *self.layout,
            *self.plane.native,
            primary,
            sim._hand_root_ids,
            record,
        )


def strengths(count, active, extended):
    for factor in (1.0, 0.82, 0.66, 0.51, 0.38, 0.27, 0.19, 0.13, 0.08):
        yield np.full(count, factor)
    if len(active) == 2:
        primary, secondary = active
        for a, b in (
            (0.84, 0.29),
            (0.34, 0.77),
            (0.57, 0.17),
            (0.19, 0.51),
            (0.43, 0.1),
            (0.12, 0.28),
            (0.1, 0.6),
        ):
            pair = np.ones(count)
            pair[primary] = a
            pair[secondary] = b
            yield pair
    if extended:
        for factor in (0.955, 0.735, 0.59, 0.445, 0.31, 0.23, 0.165, 0.105, 0.066, 0.052, 0.039, 0.025):
            yield np.full(count, factor)
        if len(active) == 2:
            points = qmc.Sobol(2, scramble=True, seed=4144).random_base2(4)
            for lower in (0.031, 0.105):
                for point in points:
                    pair = np.ones(count)
                    pair[active[0]], pair[active[1]] = lower + (1.0 - lower) * np.square(point)
                    yield pair


def _smooth(samples, seconds, hz):
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(np.asarray(samples, float), max(1, round(seconds * hz)), axis=0, mode="nearest")


def _intervals(mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(changes > 0), np.flatnonzero(changes < 0))


def _descent(height, velocity, grip, hz):
    released = (grip < 0.2) & np.maximum.accumulate(grip > 0.6)
    worst = 0.0
    for start, end in _intervals(released):
        if end - start < hz * 0.05 or velocity[start:end].min() > -0.18:
            continue
        z = height[max(0, start - 2) : end + 2]
        for span in (0.06, 0.12, 0.22, 0.4):
            k = min(len(z) - 1, round(span * hz))
            if k:
                worst = max(worst, float(np.max(z[:-k] - z[k:])))
    return worst


def measures(traj, primary, hz, result):
    positions, centers, velocities, loads, scene, opposition, floor, hands, grip_force, interaction, _ = (
        result
    )
    up = traj.support_plane_normal
    hz = float(hz)
    normal = np.maximum(loads.max(1), hands.max(1))
    loaded = _smooth(normal > 1900, 0.09, hz) > 0.55
    pressure = np.clip((_smooth(normal, 0.10, hz) - 320.0) / 580.0, 0.0, 1.0)
    jam = max(((j - i) / hz for i, j in _intervals(loaded)), default=0.0)
    held = []
    below = []
    falls = []
    errors = []
    travel = []
    samples = np.rint(np.linspace(0, len(positions) - 1, traj.frame_count)).astype(int)
    assigned = np.asarray(traj.hand_object_assignment)
    moving = sorted({int(i) for i in assigned if i >= 0 and traj.object_dynamic[i]} | {primary})
    for i in moving:
        body = positions[:, i]
        weight = 9.81 * traj.object_mass[i]
        center = centers[:, i]
        grip = _smooth(loads[:, i] > max(0.02, weight * 0.04), 0.05, hz)
        height = center @ up
        velocity = velocities[:, i] @ up
        falls.append(_descent(height, velocity, grip, hz))
        supported = _smooth(scene[:, i] > 0.015, 0.05, hz)
        lift = np.clip((height - height[0]) / 0.025, 0, 1)
        opposed = _smooth(opposition[:, i] > max(0.05, weight * 0.06), 0.08, hz)
        load = np.maximum(opposed, 1.0 - supported) * grip
        carry = load * (0.4 + 0.6 * lift)
        held.append(carry)
        target = traj.object_position[:, i]
        error = np.linalg.norm(body[samples] - target, axis=1)
        errors.append(np.mean(np.minimum(error, 0.2)))
        below.append(max(0.0, float((target @ up).min() - (body @ up).min())))
        travel.append(np.max(np.linalg.norm(center - center[0], axis=1) * grip))
    primary_grip = grip_force > 0.05
    together = primary_grip.sum(1) >= 2
    shared = (assigned == primary).sum() > 1
    loaded_tool = _smooth(primary_grip.any(1), 0.06, hz)
    pair_load = interaction[:, 0]
    pair_slip = interaction[:, 1] / np.maximum(1e-9, pair_load)
    touch = loaded_tool * (pair_load > 0.03)
    return dict(
        drop=float(max(falls)),
        jam=float(jam),
        support=float(np.mean(held)),
        simultaneous=float(np.mean(np.min(held, axis=0))),
        shared=float(np.mean(together)) if shared else None,
        travel=float(np.mean(travel)),
        tracking=float(np.mean(errors)),
        below=float(max(below)),
        touch=float(np.sum(touch) / hz),
        slide=float(np.sum(touch * np.minimum(0.5, pair_slip)) / hz),
        floor=float(np.mean(np.maximum(floor - 0.005, 0))),
        force=float(np.mean(np.log1p(normal))),
        compression_s=float(pressure.sum() / hz),
    )


def quality(m, factor, mode):
    safety = (
        40 * max(0.0, m["drop"] - 0.005)
        + 180 * max(0.0, m["drop"] - 0.02)
        + 16 * max(0.0, m["jam"] - 0.04)
        + 100 * max(0.0, m["below"] - 0.015)
        + 100 * m["floor"]
        + 3.2 * np.clip(m["compression_s"] - 0.12, 0.0, 1.5)
    )
    hold = 2 * m["support"] + 2 * m["simultaneous"]
    if m["shared"] is not None:
        hold += 3 * min(m["shared"], 0.5)
    interaction = 0.0
    if mode == "surface":
        interaction = 2 * min(1.0, m["touch"] / 0.35) + min(1.0, m["slide"] / 0.02)
    return float(hold + interaction - safety - 8 * m["tracking"] + 0.3 * np.mean(factor))


def adaptive_strengths(count, active, tested, intent):
    for value in (1.0, 0.0, 0.46, 0.78, 0.21, 0.085):
        yield np.full(count, value)
    if len(active) == 2:
        for a, b in ((0.85, 0.24), (0.24, 0.85), (0.5, 0.12), (0.12, 0.5)):
            pair = np.ones(count)
            pair[active[0]], pair[active[1]] = a, b
            yield pair

    scored = [entry for entry in tested if "score" in entry]
    if not scored or max(entry["reach"] for entry in scored) < 0.23:
        return
    best = max(scored, key=lambda entry: entry["score"])
    if reliable(best, intent):
        return
    tried = {tuple(entry["scale"]) for entry in tested}
    for factor in strengths(count, active, True):
        if tuple(factor) not in tried:
            tried.add(tuple(factor))
            yield factor


def reliable(m, intent):
    return (
        m["carry"] > 0.29
        and m["coverage"] > 0.56
        and m["landing"] > 0.62
        and (m["entry"] is None or m["entry"] > 0.64)
        and m["finish"] > 0.90
        and m.get("obstruction", 0.0) < 0.12
        and m.get("receiver_speed", 0.0) < 0.115
        and m["reach"] > 0.72
        and m["drop"] < 0.031
        and m["jam"] < 0.07
        and (m["shared"] is None or m["shared"] > 0.1)
        and (intent != "pour" or m["above"] > 0.18)
        and (intent == "carry" or m["engagement"] > 0.88)
    )


def completion(traj, primary, target, intent, hz, result):
    _, centers, velocities, loads, scene, opposition, _, _, _, pair, _ = result
    n = traj.support_plane_normal
    p = centers[:, primary]
    normal = loads[:, primary]
    weight = traj.object_mass[primary] * 9.81
    grip = (normal > weight * 0.05) & (
        (opposition[:, primary] > weight * 0.04) | (scene[:, primary] < 0.018)
    )
    tail = slice(-max(1, round(hz * 0.24)), None)
    settled = float(np.mean(np.linalg.norm(velocities[tail, primary], axis=1) < 0.13))
    free = normal[tail] < 0.05
    supported = scene[tail, primary] > 0.015
    finish = np.mean(free & supported)
    travel = np.linalg.norm(p - p[0], axis=1)
    desired = np.linalg.norm(traj.object_position[:, primary] - traj.object_position[0, primary], axis=1)
    reach = np.max(travel * grip) / max(0.04, np.percentile(desired, 85))
    engagement = 0.0
    if intent == "hold":
        finish = np.mean(grip[tail] | supported)
    if target is not None:
        delta = p - centers[:, target]
        distance = np.linalg.norm(np.cross(delta, n), axis=1)
        if intent in ("hold", "place"):
            engagement = np.mean(np.clip((0.14 - distance[tail]) / 0.095, 0.0, 1.0))
            if intent == "place":
                engagement *= np.mean(pair[tail, 0] > 0.025)
        elif intent == "pour":
            over = (distance < 0.125) & (delta @ n > 0.0) & grip
            engagement = min(1.0, over.sum() / (0.32 * hz))
        elif intent == "stroke":
            hit = (pair[:, 0] > 0.025) & grip
            path = np.sum(np.minimum(0.5, pair[hit, 1] / pair[hit, 0])) / hz
            engagement = min(1.0, path / 0.012) * min(1.0, hit.sum() / (0.18 * hz))
    return dict(finish=float(finish * settled), reach=float(min(1.0, reach)), engagement=float(engagement))


def choose_scale(ctx, args, offsets, make_control, make_initial):
    tr = ctx["initial"]
    if args.primary_object:
        matches = [
            i
            for i, name in enumerate(tr.object_names)
            if name in (args.primary_object, f"object_{args.primary_object}")
        ]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous primary object {args.primary_object!r}")
        primary = matches[0]
    else:
        distance = np.linalg.norm(tr.object_position - tr.object_position[0], axis=-1)
        primary = int(np.argmax(np.max(distance, axis=0) * tr.object_dynamic))
    report = dict(
        method=args.execution_scale,
        primary_object=tr.object_names[primary],
        surface_contact=args.surface_contact,
        tested=[],
    )
    if not tr.object_dynamic[primary] or not np.any(offsets):
        report["selected"] = np.ones(tr.hand_count).tolist()
        return offsets, report
    executor = Execution(ctx)
    hands = ctx["opt_hands"]
    mode = "surface" if args.surface_contact else "transport"
    candidates = strengths(tr.hand_count, hands, args.execution_scale == "extended")
    adaptive = args.execution_scale == "adaptive"
    if adaptive:
        from omnihoi.stage_dex_retarget.grasp.handling import Handling
        from omnihoi.stage_dex_retarget.grasp.intent import infer

        intent, target = infer(tr, primary)
        handling = Handling(tr, primary, target, intent)
        mode = "surface" if intent == "stroke" else "transport"
        report.update(intent=intent, target=target, surface_contact=mode == "surface")
        candidates = adaptive_strengths(tr.hand_count, hands, report["tested"], intent)

    def updates():
        for factor in candidates:
            yield factor, None
        if not adaptive:
            return
        valid = [row for row in report["tested"] if "score" in row]
        if not valid or any(max(valid, key=lambda row: row["score"])["scale"]):
            return
        a, b = handling.window
        for start in (b, b - 0.32, b + 0.24, a - 0.27, a + 0.2, 0.5 * (a + b)):
            if start < 0 or start >= ctx["key_frames"][-1] / tr.fps:
                continue
            for strength in (1.0, 0.46, 0.21, 0.085):
                yield np.full(tr.hand_count, strength), float(start)

    best = None
    for factor, start in updates():
        row = {"scale": factor.tolist()}
        weights = factor[None, :]
        if start is not None:
            t = np.clip((ctx["key_frames"] / tr.fps - start) / 0.38, 0, 1)
            weights = (t**2 * (3 - 2 * t))[:, None] * weights
            row.update(ramp_start_s=start, ramp_duration_s=0.38)
        scaled = offsets * weights[:, :, None]
        if start is not None and not np.any(scaled):
            continue
        control = make_control(ctx, scaled)
        initial = make_initial(ctx, scaled[0])
        commands = executor.search.commands(control, 0, tr.frame_count - 1)
        report["tested"].append(row)
        try:
            result = executor.run(initial, commands, primary)
        except (mj.FatalError, FloatingPointError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and not any(
                k in str(exc) for k in ("clock diverged", "MuJoCo warning")
            ):
                raise
            row["failed"] = str(exc)
            continue
        metrics = measures(tr, primary, executor.hz, result)
        if adaptive and metrics["shared"] is not None:
            _, metrics["shared"] = handling.shared_grasp(result[8], result[4][:, primary], executor.hz)
        score = quality(metrics, weights, mode)
        if adaptive:
            metrics.update(completion(tr, primary, target, intent, executor.hz, result))
            value, lift, pouring = handling.measure(
                result[0], result[-1], result[1], result[3], result[4], result[5], executor.hz
            )
            metrics["carry"] = float(min(lift.values()))
            if intent == "pour":
                metrics["engagement"] = min(1.0, pouring / 0.42)
            stride = max(1, round(executor.hz / tr.fps))
            consistency, coverage, landing, entry = handling.consistency(
                result[0][::stride],
                result[-1][::stride],
                result[1][::stride],
                result[3][::stride],
                executor.hz / stride,
            )
            metrics.update(coverage=coverage, landing=landing, entry=entry)
            if intent in ("pour", "stroke"):
                metrics["obstruction"] = handling.obstruction(
                    result[0], result[-1], result[9][:, 0], executor.hz
                )
                score -= 9.0 * metrics["obstruction"]
            if target in handling.moving and target != primary:
                tail = max(1, round(0.24 * executor.hz))
                speed = np.linalg.norm(result[2][-tail:, target], axis=-1)
                metrics["receiver_speed"] = float(np.median(speed))
                score -= 8.0 * np.clip((metrics["receiver_speed"] - 0.07) / 0.12, 0.0, 1.0)
            if intent == "pour":
                above = handling.over_opening(
                    result[0][::stride],
                    result[-1][::stride],
                    result[1][::stride],
                    result[3][::stride],
                    executor.hz / stride,
                )
                metrics["above"] = above
                score += 9.0 * min(1.0, above / 0.42)
            score += 0.48 * consistency + 3.5 * reliable(metrics, intent)
            if intent == "stroke":
                stroke = handling.stroke(result[3], result[9], executor.hz)
                metrics["stroke"] = stroke
                score += 10.0 * stroke + 2.0 * metrics["engagement"]
            score -= 6.0 * np.clip((0.25 - metrics["carry"]) / 0.18, 0.0, 1.0)
            if metrics["shared"] is not None:
                score += 4.0 * min(1.0, metrics["shared"] / 0.16) + 2.0 * metrics["shared"]
            score += (
                0.65 * value
                + 5.4 * metrics["finish"]
                + 2.0 * metrics["reach"]
                + 4.0 * metrics["engagement"]
            )
            score -= 8.0 * np.clip((metrics["jam"] - 0.055) / 0.14, 0.0, 1.0)
            score -= 6.0 * np.clip((metrics["drop"] - 0.019) / 0.026, 0.0, 1.0)
        if not np.isfinite(score):
            row["failed"] = "Non-finite execution score"
            continue
        row.update(metrics, score=score)
        if best is None or score > best[0]:
            best = (score, row, scaled)
        if (
            adaptive
            and start is None
            and len(report["tested"]) >= 3
            and best[0] == score
            and reliable(metrics, intent)
        ):
            break
    if best is None:
        raise RuntimeError("No valid continuous rollout for this control update")
    report["selected"] = best[1]["scale"]
    if "ramp_start_s" in best[1]:
        report["ramp_start_s"] = best[1]["ramp_start_s"]
        report["ramp_duration_s"] = best[1]["ramp_duration_s"]
    return best[2], report
