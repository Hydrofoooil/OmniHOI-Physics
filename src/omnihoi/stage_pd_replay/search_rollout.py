"""Fast simulation of CMA-ES proposals with exact, replayable PCHIP prefixes.

The compiled loop omits diagnostics unused by the objective. It does not
replace the acceptance rollout. Commands are evaluated on every physics
tick, at the same times and with the same actuator clipping as in the
original control. Always validate against the original recorder on a new
version of MuJoCo, scipy, or the physics backend.
"""

from __future__ import annotations
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation


def load_bridge():
    try:
        import _candidate_steps

        return _candidate_steps
    except ImportError:
        lib = Path(__file__).resolve().parents[3] / "artifacts/lib/_candidate_steps.so"
        if not lib.exists():
            raise ImportError("Run tools/build_steps.sh in the physics environment first.")
        spec = importlib.util.spec_from_file_location("_candidate_steps", lib)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


@dataclass
class Prefix:
    frame: int
    state: np.ndarray


class SearchRollout:
    def __init__(self, sim, traj, base):
        self.bridge = load_bridge()
        self.sim = sim
        self.nsub = int(round(traj.timestep / sim.model.opt.timestep))
        if self.nsub <= 0 or not np.isclose(self.nsub, traj.timestep / sim.model.opt.timestep):
            raise ValueError("The observation step must contain an integer number of MuJoCo steps.")
        self.times = np.array(
            [f + s / self.nsub for f in range(traj.frame_count - 1) for s in range(self.nsub)]
            + [float(traj.frame_count - 1)]
        )
        self.base = base.commands(self.times)
        self.expected = np.ascontiguousarray(traj.contact_object_index, np.int32)
        self.hand_owner = np.ascontiguousarray(sim._hand_geom_owner, np.int32)
        self.obj_owner = np.ascontiguousarray(sim._object_geom_owner, np.int32)
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def commands(self, control, begin, end):
        sl = slice(begin * self.nsub, end * self.nsub + 1)
        t = self.times[sl]
        if control.cubic is not None:
            r = control.cubic(t)
            r[0] = control.residual_at(t[0])
            r[-1] = control.residual_at(t[-1])
        else:
            k = control.key_frames
            j = np.clip(np.searchsorted(k, t, side="right") - 1, 0, len(k) - 2)
            w = ((t - k[j]) / (k[j + 1] - k[j]))[:, None, None]
            r = (1 - w) * control.residual[j] + w * control.residual[j + 1]
        cmd = self.base[sl].copy()
        n = control.jmap.n_joints
        cmd[:, :, :3] += r[:, :, n : n + 3] * control.trans_bound
        v = r[:, :, n + 3 : n + 6] * control.rot_bound
        moving = np.any(v != 0.0, axis=-1)
        q = cmd[:, :, 3:7]
        if moving.any():
            delta = Rotation.from_rotvec(v[moving])
            orig = Rotation.from_quat(q[moving][:, [1, 2, 3, 0]])
            q[moving] = (delta * orig).as_quat()[:, [3, 0, 1, 2]]
        a = cmd[:, :, 7:]
        for h, idx in enumerate(control.jmap.actuator_index):
            a[:, h, idx] += r[:, h, :n] * control.joint_bound
            if control.bounds is not None:
                b = control.bounds[h]
                np.clip(a[:, h], b[:, 0], b[:, 1], out=a[:, h])
        return cmd

    def rollout(self, traj, control, start, end, checkpoint, *, record=True):
        sim = self.sim
        begin = int(start)
        if isinstance(checkpoint, Prefix) and checkpoint.frame != begin:
            raise ValueError("Expected the state at the start of the rollout")
        cmd = self.commands(control, begin, end)
        if checkpoint is None:
            if begin:
                raise ValueError("nonzero frame requires a prefix")
            mujoco.mj_resetData(sim.model, sim.data)
            for h in range(sim.hand_count):
                sim._set_hand_qpos(sim.data, h, traj.initial_hand_qpos[h])
            sim._set_initial_hand_velocities(traj, 0)
            sim._set_initial_objects(traj, 0)
        elif isinstance(checkpoint, Prefix):
            mujoco.mj_resetData(sim.model, sim.data)
            mujoco.mj_setState(sim.model, sim.data, checkpoint.state, self.spec)
            if record:
                mujoco.mj_forward(sim.model, sim.data)
                mujoco.mj_setState(sim.model, sim.data, checkpoint.state, self.spec)
        else:
            # Exact compatibility with the old linear optimizer.
            sim.restore_state(checkpoint)
        if not isinstance(checkpoint, Prefix):
            sim._set_control(control.evaluate(float(begin)))
            mujoco.mj_forward(sim.model, sim.data)
        expected_time = sim.data.time + (end - begin) * self.nsub * sim.model.opt.timestep
        options = (True,) if getattr(sim, "substep_depth", False) else ()
        if getattr(sim, "opposition_digits", None) is not None:
            options = (bool(getattr(sim, "substep_depth", False)), sim.opposition_digits)
        if getattr(sim, "load_penetration", False) or getattr(sim, "share_opposition", False):
            options = (*options, bool(sim.share_opposition), bool(sim.load_penetration))
            if getattr(sim, "interval_load", False):
                options = (*options, bool(sim.load_compliance), True, bool(sim.pen_all_objects))
                if sim.plane_depth is not None:
                    options = (*options, sim.plane_depth.native)
            elif getattr(sim, "load_compliance", False):
                options = (*options, True)
        p, q, d, opp, pen, *loads = self.bridge.simulate(
            sim.model,
            sim.data,
            cmd,
            sim._mocap_ids,
            sim._actuator_ids,
            sim._object_body_ids,
            self.hand_owner,
            self.obj_owner,
            self.expected[begin : end + 1],
            traj.hand_object_assignment,
            sim._contact_body_geoms,
            sim._object_geom_ids,
            self.nsub,
            start - begin,
            record,
            *options,
        )
        if getattr(self, "validate_clock", False):
            if (
                not np.isfinite(sim.data.time)
                or abs(sim.data.time - expected_time) > 1.0e-7
                or not np.isfinite(sim.data.qpos).all()
                or not np.isfinite(sim.data.qvel).all()
            ):
                raise FloatingPointError("Candidate reset during MuJoCo rollout")
        if not record:
            out = np.empty(mujoco.mj_stateSize(sim.model, self.spec), np.float64)
            mujoco.mj_getState(sim.model, sim.data, out, self.spec)
            return Prefix(end, out)
        return SimpleNamespace(
            frame_indices=np.arange(start, end + 1, dtype=np.int64),
            object_position=p,
            object_quaternion=q,
            contact_distance=d,
            force_opposition=opp,
            hand_object_depth=pen,
            penetration_load=loads[0] if loads else None,
        )
