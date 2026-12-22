from __future__ import annotations

import json
from copy import copy
from dataclasses import replace
from itertools import batched

import numpy as np
import trimesh
from omnihoi_physics.shadow_splines import DenseShadowControl

from omnihoi.stage_pd_replay.execution import Execution

from .contact_path import contact_path, pour_path
from .cooperative import assist, coordinated, shared_span
from .finish import clear_path, settle, surface_motion
from .interaction import Interaction
from .lift import rollout, rollouts
from .motion import load_cost, promote, ramp
from .orientation import align_openings
from .release import lower, release, relieve, return_path, stability, stress
from .search import GraspSearch
from .sweep import sweep, sweep_score
from .separation import HandClearance
from .support import Clearance, align, resample, shared


class Scene:
    def __init__(self, ctx, primary):
        self.executor = Execution(ctx)
        self.traj = tr = ctx["traj"]
        sim = ctx["sim"]
        self.model = m = sim.model
        self.data = sim.data
        self.geometry = copy(m)
        self.margins = m.geom_margin.copy()
        self.layout = {
            "hand_address": np.asarray(sim._hand_free_qpos),
            "joint_address": np.asarray(sim._joint_qpos),
            "object_address": np.asarray(sim._object_free_qpos),
            "object_ids": np.asarray(sim._object_body_ids),
            "hands": np.asarray(sim._hand_geom_owner),
            "objects": np.asarray(sim._object_geom_owner),
            "table": sim._table_geom_id,
        }
        self._table_geom_id = sim._table_geom_id
        self.n = tr.support_plane_normal
        self.hand_count = tr.hand_count
        self.total = tr.frame_count
        self.tool = list(tr.object_names).index(primary)
        self.dt = m.opt.timestep
        self.grid = np.arange(4 * (self.total - 1) + 1, dtype=float) / 4
        self.ranges = np.array([sim._joint_lower, sim._joint_upper])
        self.limits = m.actuator_ctrlrange[np.asarray(sim._actuator_ids)].transpose(2, 0, 1)
        self.meshes = {}
        if not np.array_equal(
            m.jnt_qposadr[m.actuator_trnid[np.asarray(sim._actuator_ids), 0]], sim._joint_qpos
        ):
            raise ValueError("Expected direct joint actuators")
        if tr.robot_hand != "xhand" or not np.isclose(tr.fps, 60.0) or not np.isclose(self.dt, 1 / 240):
            raise ValueError("Grasp initialization requires a 60 Hz XHand trajectory and 240 Hz simulation")

    def mesh(self, name):
        if name not in self.meshes:
            i = list(self.traj.object_names).index(name)
            mesh = trimesh.load(self.traj.object_mesh_paths[i], process=False, force="mesh")
            self.meshes[name] = np.asarray(mesh.triangles) * self.traj.object_mesh_scale[i]
        return self.meshes[name]

    def prepare(self, obs, kf):
        obs["hand_object_assignment"], _ = shared(obs)
        self.cooperative = shared_span(self, obs)
        if self.cooperative:
            obs["hand_object_assignment"][:] = self.tool
        align_openings(self, obs)
        obs, kf = align(obs, kf, Clearance(self, obs), bound=0.105)
        self.times = kf["times_s"]
        self.knots = kf["stage7_qpos"]
        self.keys = kf["state_indices"]
        self.traj = replace(
            self.traj,
            **{
                key: obs[key]
                for key in (
                    "hand_object_assignment",
                    "hand_qpos",
                    "hand_keypoints",
                    "initial_hand_qpos",
                    "object_position",
                    "object_quaternion",
                )
            },
        )
        return obs, kf

    def hand_trajectory(self, q):
        x = resample(q, self.times, np.arange(self.total) / self.traj.fps)
        return replace(self.traj, hand_qpos=x, initial_hand_qpos=x[0].copy())

    def commands(self, tr):
        q = tr.hand_qpos
        ctrl = np.clip(np.clip(q[:, :, 7:], *self.ranges), *self.limits)
        base = DenseShadowControl(q[:, :, :3], q[:, :, 3:7], ctrl)
        commands = base.commands(self.grid)
        np.clip(commands[:, :, 7:], *self.limits, out=commands[:, :, 7:])
        return commands

    def run(self, tr, commands=None, checkpoint=None):
        return self.executor.run(
            tr,
            self.commands(tr) if commands is None else commands,
            self.tool,
            record=True,
            checkpoint=checkpoint,
        )

    def passive(self, duration=2.0):
        q = self.traj.hand_qpos.copy()
        for h in range(self.hand_count):
            q[:, h] = q[0, h].copy()
            q[:, h, :3] = [3.0 + h, 3.0, 3.0]
        tr = replace(self.traj, hand_qpos=q, initial_hand_qpos=q[0].copy())
        return self.run(tr, self.commands(tr)[: round(duration / self.dt) + 1])[0]


def apply_grasp(search, obs, kf, q, marks):
    from omnihoi.robot_hand import get_profile

    robot = get_profile("xhand")
    tr = search.sim.hand_trajectory(q)
    obs["hand_qpos"] = tr.hand_qpos
    obs["initial_hand_qpos"] = tr.initial_hand_qpos
    kf["stage7_qpos"] = q
    times = np.arange(tr.frame_count) / tr.fps
    for h, mark in marks.items():
        o = int(mark.get("object", obs["hand_object_assignment"][h]))
        links = [f"gal_h{h}_{name}" for name in robot.contact_bodies(str(tr.hand_sides[h]))]
        anchors = []
        for j in mark["anchors"]:
            body = search.sim.model.body(int(j)).name
            if body in links:
                anchors.append(links.index(body))
            elif "bend_link" in body:
                anchors.append(1 if "thumb" in body else 4)
        if not anchors:
            continue
        start, end = search.paths[o]["span"]
        visible = mark.get("active", (times >= start - 0.001) & (times <= end + 0.001))
        contact = obs["contact_object_index"][:, h]
        contact[contact == o] = -1
        contact[visible] = -1
        for link in anchors:
            contact[visible, link] = o


def initialize(ctx, source, destination, primary, count=12, extra=8):
    with np.load(source) as data:
        obs = dict(data)
    with np.load(source.with_suffix(".keyframes.npz")) as data:
        kf = dict(data)
    names = list(ctx["traj"].object_names)
    primary = primary if primary in names else f"object_{primary}"
    scene = Scene(ctx, primary)
    obs["object_mesh_paths"] = np.asarray(scene.traj.object_mesh_paths)
    obs, kf = scene.prepare(obs, kf)
    search = GraspSearch(scene, obs, kf)
    clearance = HandClearance(scene) if scene.hand_count == 2 else None
    best = None
    report = []
    goal = Interaction(search)
    phase = "grasp"
    pool = {}
    pairs_best = None
    sweep_value = None
    wrists = None
    reference = None
    pouring = None
    gain = 0.0

    def contact_score(stroke, coverage):
        return stroke * ramp(coverage, 0.1, 0.74)

    def trials(controls, marks):
        for batch in batched(controls, 24):
            for candidate, result in zip(batch, rollouts(scene, batch)):
                yield candidate, marks, result

    def pour_grasp():
        nonlocal phase, reference, pouring
        from .pouring import Pour

        _, controls, anchors, index, trace = best
        pouring = Pour(goal)
        phase = "lift"
        reference = report[index]
        reference["pouring"] = pouring.completion(trace, wrists, pairs_best)
        yield from pouring.plan(controls, trace, anchors)

    def proposals():
        nonlocal phase, reference, gain
        yield from search.proposals(count, extra)
        if best is None:
            return
        _, controls, anchors, index, trace = best
        search.retained = {}
        for h, o in search.owners:
            if h in anchors and report[index]["held"][str(o)]:
                search.retained[h] = [(0.0, controls[:, h], anchors[h])]
        if len(search.retained) < len(search.owners):
            phase = "retry"
            search.attempt = 1
            yield from search.proposals(max(6, count // 2), max(4, extra // 2))
        _, controls, anchors, index, _ = best
        if not report[index]["held"].get(str(scene.tool), True):
            from .recovery import recover

            phase = "recovery"
            yield from recover(search, pool, controls, anchors, report[index]["held"])
        _, controls, anchors, index, trace = best
        stats = report[index]
        partial = (
            goal.mode == "stroke"
            and stats["entry"] is not None
            and not stats["engaged"]
            and stats["coverage_active"] < 0.74
        )
        if not stats["held"].get(str(scene.tool), True) or stats["overload"] > 0.16 or partial:
            from .pickup import pickup

            phase = "pickup"
            for h, o in search.owners:
                if o != scene.tool:
                    continue
                for candidate, mark in pickup(search, h, o):
                    q = controls.copy()
                    q[:, h] = candidate
                    yield q, {**anchors, h: mark}
            _, controls, anchors, index, trace = best
        for h, o in search.owners:
            if o not in goal.handling.moving or scene.cooperative:
                continue
            if report[index]["held"].get(str(o), False):
                continue
            from .pickup import pickup

            phase = "handle"
            for candidate, mark in pickup(search, h, o, narrow=True):
                q = controls.copy()
                q[:, h] = candidate
                yield q, {**anchors, h: mark}
            _, controls, anchors, index, trace = best
        if goal.mode in ("stroke", "pour") and (
            not report[index]["engaged"] or report[index]["overload"] > 0.09
        ):
            from .transport import Transfer

            phase = "transfer"
            yield from Transfer(goal, trace).variants(pool, controls, anchors)
        if scene.cooperative:
            phase = "cooperative"
            yield from coordinated(search, pool)
            if report[best[3]]["shared_hold"] < 0.35:
                phase = "edges"
                yield from coordinated(search, pool, edges=True)
        for adjust in (goal.adjustments, goal.unload):
            _, controls, anchors, index, trace = best
            if not report[index]["held"].get(str(scene.tool), False):
                break
            phase = adjust.__name__
            if adjust == goal.adjustments and report[index]["engaged"]:
                continue
            if adjust == goal.unload and not report[index]["engaged"]:
                phase = "surface"
                for candidate in surface_motion(goal, controls, trace):
                    yield candidate, anchors
                _, controls, anchors, index, trace = best
                phase = "unload"
            for candidate in adjust(controls, trace):
                yield candidate, anchors

        _, controls, anchors, index, trace = best
        if report[index]["held"].get(str(scene.tool), False):
            phase = "settle"
            for candidate in settle(goal, controls, anchors, trace):
                yield candidate, anchors
        _, controls, anchors, _, _ = best
        phase = "clearance"
        for candidate in clear_path(search, controls, anchors, wrists):
            yield candidate, anchors

        _, controls, anchors, index, trace = best
        stats = report[index]
        weak = not stats["held"].get(str(scene.tool), False) or stats["stress"] > 0.12
        if (
            scene.cooperative and (weak or stats["coverage_active"] < 0.74 or stats["shared_hold"] < 0.35)
        ) or (goal.mode == "stroke" and (weak or stats["coverage_active"] < 0.36)):
            from .side_grasp import side_grasp

            phase = "side"
            yield from side_grasp(goal, controls, trace, anchors)
            _, controls, anchors, index, trace = best
            stats = report[index]
        if (
            goal.mode == "place"
            and goal.hands
            and (stats["coverage_active"] < 0.5 or (stats["entry"] is not None and stats["entry"] < 0.5))
        ):
            from .insertion import insert

            phase = "insert"
            for candidate in insert(goal, controls, trace):
                yield candidate, anchors
            _, controls, anchors, index, trace = best
            stats = report[index]
        if (
            goal.mode == "pour"
            and goal.hands
            and (
                stats["coverage_active"] < 0.45
                or stats["stress"] > 0.12
                or not stats["held"].get(str(scene.tool), False)
            )
        ):
            yield from pour_grasp()
            _, controls, anchors, index, trace = best
            stats = report[index]
        if goal.mode is None and not scene.cooperative:
            pressure = trace[-round(0.24 / scene.dt) :, scene.tool, 10]
            released = np.mean(pressure > max(0.04, 0.08 * goal.handling.weight[scene.tool])) < 0.1
            from .side_grasp import opposed_carry, pass_over

            reference = stats
            phase = "carry"
            if not weak and stats["coverage_active"] >= 0.45 and stats["landing"] >= 0.9 and released:
                for candidate, marks, gain in opposed_carry(goal, controls, trace, anchors):
                    yield candidate, marks
            else:
                for candidate, marks, gain in pass_over(goal, trace, wrists):
                    yield candidate, marks
            return
        if stats["coverage_active"] < 0.15:
            return
        if not stats["engaged"] or stats["landing"] < 0.6 or stats["coverage_active"] < 0.55:
            reference = stats
            goal.contact_score = contact_score(stats["stroke"], stats["coverage_active"])
            phase = "contact"
            yield from trials(contact_path(goal, controls, trace), anchors)

        if goal.mode == "hold" and len(goal.hands) == 1:
            from .hover import steady_hold

            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "hold"
            for candidate, gain in steady_hold(goal, controls, trace, wrists):
                yield candidate, anchors

        if goal.mode not in ("stroke", "pour", "place"):
            return
        _, controls, anchors, index, trace = best
        if goal.mode == "pour" and report[index]["above"] < 0.17:
            phase = "pour"
            reference = report[index]
            yield from trials(pour_path(goal, controls, trace), anchors)
            _, controls, anchors, index, trace = best
        if report[index]["stress"] > 0.1:
            phase = "relieve"
            reference = report[index]
            relaxed = []
            for candidate, marks, result in trials(relieve(goal, controls, wrists), anchors):
                previous_count = len(report)
                yield candidate, marks, result
                if len(report) > previous_count and report[-1]["stress"] < 0.06:
                    relaxed.append((report[-1]["score"], candidate))
            winner = report[best[3]]
            if goal.mode == "stroke" and (winner["stroke"] < 0.65 or winner["stress"] > 0.09):
                for _, safe in sorted(relaxed, key=lambda item: -item[0])[:5]:
                    for fraction in np.linspace(0.12, 0.94, 12):
                        candidate = safe.copy()
                        candidate[:, :, :3] += fraction * (controls[:, :, :3] - safe[:, :, :3])
                        yield candidate, anchors

        _, controls, anchors, index, trace = best
        reference = report[index]
        finish = reference["release"]
        if finish and (reference["fall"] > 0.021 or reference["landing"] < 0.58):
            phase = "release"
            yield from trials(lower(goal, controls, trace, finish), anchors)
            if goal.handling.home[goal.o] and report[best[3]]["fall"] > 0.021:
                yield from trials(return_path(goal, controls, trace, finish), anchors)

        _, controls, anchors, index, trace = best
        reference = report[index]
        if (
            goal.mode == "stroke"
            and reference["coverage_active"] > 0.55
            and (reference["stroke"] < 0.48 or not reference["engaged"] and reference["landing"] < 0.88)
        ):
            phase = "sweep"
            initial = sweep_score(goal, trace, wrists, pairs_best)
            reference["sweep"] = initial
            sampler = sweep(goal, controls, trace)
            scores = None
            while True:
                try:
                    batch = sampler.send(scores)
                except StopIteration:
                    break
                scores = []
                for trial in trials(batch, anchors):
                    count_before = len(report)
                    yield trial
                    scores.append(report[-1]["sweep"] if len(report) > count_before else -np.inf)

        if goal.mode == "stroke" and len(goal.hands) == 1:
            from .side_grasp import steady_receiver

            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "retract"
            for candidate, marks, gain in steady_receiver(
                goal, controls, trace, wrists, pairs_best, anchors
            ):
                yield candidate, marks
            _, controls, anchors, index, trace = best
            reference = report[index]
            if goal.path["held"]:
                from .release import withdraw

                for candidate, gain in withdraw(goal, controls, trace, wrists, pairs_best):
                    yield candidate, anchors
            elif (
                reference["stress"] > 0.11
                or reference["landing"] < 0.56
                or (
                    goal.handling.receiver is not None
                    and goal.handling.receiver.crossing
                    and goal.j not in goal.handling.moving
                )
            ):
                from .sweep import return_stroke

                for candidate, gain in return_stroke(goal, controls, trace, wrists, pairs_best):
                    yield candidate, anchors

        if (
            goal.mode == "pour"
            and goal.hands
            and pouring is None
            and goal.j in goal.handling.moving
            and (not report[best[3]]["held"].get(str(goal.j), False) or report[best[3]]["above"] < 0.17)
        ):
            yield from pour_grasp()

        if pouring is not None and pouring.partner is not None:
            _, controls, anchors, index, trace = best
            reference = report[index]
            if reference["landing"] < 0.75 and reference["held"].get(str(goal.o), False):
                phase = "lift"
                reference["pouring"] = pouring.completion(trace, wrists, pairs_best)
                for candidate in pouring.retrace(controls, trace):
                    yield candidate, anchors

        if pouring is not None:
            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "coordinate"
            adjust = pouring.lower_rim if pouring.partner is not None else pouring.ease_grip
            for candidate, gain in adjust(controls, trace, wrists, pairs_best):
                yield candidate, anchors

        if goal.mode == "stroke" and not scene.cooperative:
            from .coordination import coordinate, release_partner

            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "coordinate"
            for candidate, marks, gain in coordinate(
                goal, controls, anchors, trace, wrists, pairs_best, pool
            ):
                yield candidate, marks
            _, controls, anchors, index, trace = best
            reference = report[index]
            for candidate, gain in release_partner(goal, controls, trace, wrists, pairs_best):
                yield candidate, anchors

        if goal.mode in ("pour", "stroke") and len(goal.hands) == 1 and not scene.cooperative:
            from .release import clear_receiver

            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "retract"
            for candidate, gain in clear_receiver(goal, controls, trace, wrists, pairs_best):
                yield candidate, anchors

        if goal.mode == "stroke" and len(goal.hands) == 1 and not scene.cooperative:
            from .tool_grasp import grasp_handle, grasp_receiver

            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "tool"
            for candidate, marks, gain in grasp_handle(goal, controls, anchors, trace, wrists, pairs_best):
                yield candidate, marks
            _, controls, anchors, index, trace = best
            reference = report[index]
            for candidate, marks, gain in grasp_receiver(
                goal, controls, anchors, trace, wrists, pairs_best
            ):
                yield candidate, marks

        if goal.mode == "pour":
            from .pouring import balance_grip

            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "hold"
            for candidate, gain in balance_grip(goal, controls, trace, wrists, pairs_best):
                yield candidate, anchors

        if goal.mode == "place" and goal.hands:
            from .insertion import recover_start, soften_grasp

            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "approach"
            for candidate, path, first in recover_start(goal, controls, trace):
                yield candidate, anchors
                if best[1] is candidate:
                    o = goal.o
                    obs["object_position"][: len(path), o] = path[:, :3]
                    obs["object_quaternion"][: len(path), o] = path[:, 3:7]
                    search.paths[o]["span"] = (first, goal.end)
                    break

            _, controls, anchors, index, trace = best
            reference = report[index]
            phase = "hold"
            for candidate, gain in soften_grasp(goal, controls, trace, pairs_best):
                yield candidate, anchors

    def candidates():
        nonlocal phase, reference, gain
        yield from proposals()
        if best is None or clearance is None:
            return
        _, controls, anchors, index, trace = best
        phase = "separation"
        reference = report[index]
        for candidate, out, gain in clearance.turn(goal, controls, trace, wrists, pairs_best):
            yield candidate, anchors, out
        _, controls, anchors, index, trace = best
        reference = report[index]
        for candidate, out, gain in clearance.clear(goal, controls, trace, wrists, pairs_best):
            yield candidate, anchors, out
        _, controls, anchors, index, trace = best
        phase = "assist"
        reference = report[index]
        for candidate, marks, out, gain in assist(goal, controls, anchors, trace, wrists, clearance):
            yield candidate, marks, out

    for q, marks, *results in candidates():
        result = results[0] if results else rollout(scene, q)
        if result is None:
            continue
        r, u, pairs = result
        stats = promote(search.quality, r, u, targets=obs)
        penalty = load_cost(r, u)
        held, engaged, handling = goal.evidence(r, pairs)
        score = stats["rank_score"] - penalty + goal.score(r, u, pairs) + handling
        consistency, coverage, landing, entry = goal.handling.consistency(
            r[::4, :, :3], r[::4, :, 3:7], r[::4, :, 7:10], r[::4, :, 10], 60
        )
        score += 3.0 * sum(held.values()) + 1.5 * engaged
        stroke = goal.handling.stroke(r[:, :, 10], pairs, 240) if goal.mode == "stroke" else 0.0
        base_score = score
        if phase == "contact":
            score += consistency - reference["consistency"]
            before = contact_score(reference["stroke"], reference["coverage_active"])
            score += 16.0 * (contact_score(stroke, coverage) - before)
        finish, fall = release(goal, r)
        duration = stress(r, u)
        value = stability(consistency, stroke, fall, duration)
        above = goal.handling.over_opening(
            r[::4, :, :3], r[::4, :, 3:7], r[::4, :, 7:10], r[::4, :, 10], 60
        )
        value += 14.0 * min(1.0, above / 0.48)
        if phase in ("relieve", "release", "pour"):
            score += reference["score"] - reference["base_score"] + value - reference["stability"]
        if phase == "lift":
            score = reference["score"] + pouring.completion(r, u, pairs) - reference["pouring"]
        if phase in ("coordinate", "hold", "retract", "carry", "tool"):
            score = reference["score"] + gain
        if phase == "approach":
            if entry is None or entry < 0.85 or coverage < 0.78 or duration > 0.08 or fall > 0.02:
                continue
            score = reference["score"] + 1.0 + consistency - reference["consistency"]
        if phase == "sweep":
            sweep_value = sweep_score(goal, r, u, pairs)
            score = reference["score"] + sweep_value - reference["sweep"]
        shared_hold = 0.0
        if scene.cooperative:
            shared_hold, overlap = goal.handling.shared_grasp(u[:, :, 10], r[:, scene.tool, 11], 240)
            score += 9.0 * min(1.0, shared_hold / 0.62) + 4.0 * overlap
            if clearance is not None and shared_hold > 0.0:
                score -= clearance.penalty(q, u)
        if phase in ("separation", "assist"):
            if (
                any(ok and not held[o] for o, ok in reference["held"].items())
                or (reference["engaged"] and not engaged)
                or coverage < reference["coverage_active"] - 0.08
                or stroke < reference["stroke"] - 0.15
                or shared_hold < reference["shared_hold"] - 0.14
                or landing < reference["landing"] - 0.11
                or fall > reference["fall"] + 0.012
                or duration > reference["stress"] + 0.032
            ):
                continue
            score = reference["score"] + gain
        search.last = {
            o: profile.object(r, 240)["score"]
            - 0.63 * (stats["table_cost"] + stats["depth_cost"] + stats["speed_cost"])
            - penalty
            for o, profile in search.profile.items()
        }
        if phase in ("pickup", "handle"):
            for h, mark in marks.items():
                if int(obs["hand_object_assignment"][h]) == scene.tool:
                    pool.setdefault(h, []).append((search.last[scene.tool] + mark["score"], q[:, h], mark))
        if phase in ("grasp", "retry") and len(marks) == 1:
            h = next(iter(marks))
            o = int(obs["hand_object_assignment"][h])
            if o in search.last:
                pool.setdefault(h, []).append(
                    (search.last[o] + 0.55 * marks[h]["score"], q[:, h], marks[h])
                )
        if not np.isfinite(score):
            continue
        report.append(
            dict(
                phase=phase,
                **({"sweep": sweep_value} if phase == "sweep" else {}),
                above=above,
                release=finish,
                fall=fall,
                stress=duration,
                stability=float(value),
                overload=float(np.sum(np.maximum(r[:, :, 10].max(1), u[:, :, 8].max(1)) > 1600) * scene.dt),
                held=held,
                engaged=engaged,
                base_score=float(base_score),
                score=float(score),
                stroke=stroke,
                shared_hold=shared_hold,
                consistency=consistency,
                coverage_active=coverage,
                landing=landing,
                entry=entry,
                coverage=float(stats["coverage"]),
                hold=float(stats["hold"]),
                contacts=list(marks),
            )
        )
        if best is None or score > best[0]:
            best = score, q, marks, len(report) - 1, r
            pairs_best = pairs
            wrists = u
            goal.contact_score = contact_score(stroke, coverage)
    if best is None:
        raise RuntimeError("No stable grasp initialization")
    score, q, marks, index, _ = best
    apply_grasp(search, obs, kf, q, marks)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination.with_suffix(".keyframes.npz"), **kf)
    np.savez_compressed(destination, **obs)
    (destination.with_suffix(".json")).write_text(
        json.dumps(
            dict(selected=index, mode=goal.mode or "carry", target=goal.j, candidates=report), indent=2
        )
    )
    print(f"Selected grasp {index + 1}/{len(report)} with score {score:.3f}", flush=True)
