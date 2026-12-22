"""Warm starts in the object's coordinate system for rolling CMA-ES.

Within a continuous predicted contact, the same *relative grasp* can
correspond to very different offsets at successive knots of the noisy
retargeting. Transport the inherited hand pose with the reconstructed
object when forming proposals. Use the same rule to predict uncommitted
offsets in lookahead. This prediction is discarded after every search.
Only the current offset is optimized. Object states are never prescribed.
"""

from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation as R


def rotations(q):
    return R.from_quat(np.roll(q, -1, axis=-1))


def segments(times, active, limit_s=0.16):
    """Bridge only brief annotation gaps between contacts on the same object."""
    ids = np.flatnonzero(active)
    phase = np.full(len(times), -1, int)
    prev = -2
    group = -1
    for i in ids:
        if prev < 0 or (i > prev + 1 and times[i] - times[prev] > limit_s):
            group += 1
        else:
            phase[prev + 1 : i] = group
        phase[i] = group
        prev = i
    return phase


class Transport:
    def __init__(self, ctx, alpha, proposals=0):
        if not 0 < alpha <= 1 or proposals < 0:
            raise ValueError("invalid grasp transport")
        tr = ctx["traj"]
        self.alpha = alpha
        self.proposals = proposals
        self.keys = ctx["key_frames"].astype(int)
        self.t = ctx["trans_bound"]
        self.r = ctx["rot_bound"]
        self.j = ctx["joint_bound"]
        if min(self.t, self.r, self.j) <= 0:
            raise ValueError("positive bounds required")
        times = self.keys / tr.fps
        self.frames = {}
        for slot, h in enumerate(ctx["opt_hands"]):
            o = int(tr.hand_object_assignment[h])
            if o < 0 or not tr.object_dynamic[o]:
                continue
            hit = tr.contact_object_index[self.keys, h] == o
            phase = segments(times, hit.any(axis=-1))
            hand = tr.hand_qpos[self.keys, h]
            obj = tr.object_position[self.keys, o]
            rot = rotations(tr.object_quaternion[self.keys, o])
            rh = rotations(hand[:, 3:7])
            jnts = hand[:, ctx["jmap"].qpos_index[h]]
            self.frames[slot] = (hand[:, :3] - obj, rot, rh, jnts, phase)

    def move(self, slot, a, indices, x):
        """Offsets at destination knots for a grasp represented by x at knot a."""
        v, rot, rh, q, phase = self.frames[slot]
        rel = rot[indices] * rot[a].inv()
        tr = (rel.apply(v[a] + self.t * x[-6:-3]) - v[indices]) / self.t
        rv = (rel * R.from_rotvec(x[-3:] * self.r) * rh[a] * rh[indices].inv()).as_rotvec() / self.r
        qd = x[:-6] + (q[a] - q[indices]) / self.j
        return np.concatenate([qd, tr, rv], axis=-1)

    def predict(self, k, candidate):
        """Return hypothetical offsets from k onwards. Never edit prior knots."""
        result = np.broadcast_to(candidate, (len(self.keys) - k, *candidate.shape)).copy()
        for slot, (_, _, _, _, phase) in self.frames.items():
            if phase[k] < 0:
                continue
            ids = np.flatnonzero(phase[k + 1 :] == phase[k]) + k + 1
            if not len(ids):
                continue
            x = candidate[slot]
            transported = self.move(slot, k, ids, x)
            result[ids - k, slot] = np.clip(x + self.alpha * (transported - x), -1.0, 1.0)
            # Following the last contact let the original hand open/retract
            # naturally. Keep this last offset through the rest of lookahead.
            result[ids[-1] + 1 - k :, slot] = result[ids[-1] - k, slot]
        return result

    def starts(self, k, warm):
        """The old residual is always scored first by the main search."""
        inherited = warm.copy()
        entering = {}
        for slot, (_, _, _, _, phase) in self.frames.items():
            if phase[k] < 0:
                continue
            if k > 0 and phase[k - 1] == phase[k]:
                value = self.move(slot, k - 1, k, warm[slot])
                inherited[slot] += self.alpha * (value - warm[slot])
            elif self.proposals:
                ids = np.flatnonzero(phase == phase[k])
                if len(ids) > 1:
                    entering[slot] = ids[1:]
        inherited = np.clip(inherited, -1.0, 1.0)
        starts = []
        if np.max(np.abs(inherited - warm)) > 1.0e-8:
            starts.extend([inherited, 0.5 * (inherited + warm)])
        if entering:
            count = min(self.proposals, max(len(ids) for ids in entering.values()))
            # Seed a few zero-offset, demonstrated postures at contact onset
            # using only the retargeted keyframes and reference transforms.
            for f in np.linspace(0.0, 1.0, count):
                trial = inherited.copy()
                for slot, ids in entering.items():
                    i = ids[int(round(f * (len(ids) - 1)))]
                    trial[slot] = self.move(slot, int(i), k, np.zeros_like(trial[slot]))
                trial = np.clip(trial, -1.0, 1.0)
                if np.max(abs(trial - warm)) > 1.0e-6 and all(
                    np.max(abs(trial - x)) > 1.0e-6 for x in starts
                ):
                    starts.append(trial)
        return starts


class OffsetForecast:
    """Use a full kinematic offset proposal only as a rollout warm start.

    Do not splice states. The accepted k is still selected by the same
    forward simulation, and the tentative suffix will be discarded. Use
    only the shape of the proposal to extrapolate a candidate from k to
    the end of the lookahead. Hands outside the CMA search can optionally
    use the kinematic contact refinement throughout.
    """

    def __init__(self, ctx, input_path, name, inherit=0.97):
        import hashlib
        from pathlib import Path

        if Path(name).name != name or not 0 <= inherit <= 1:
            raise ValueError("bad offset guide")
        fp = Path(input_path)
        src = fp.parent / (name + ".npz")
        keys = ctx["key_frames"].astype(int)
        tr = ctx["traj"]
        if min(ctx["rot_bound"], ctx["trans_bound"], ctx["joint_bound"]) <= 0.0:
            raise ValueError("positive offset budget required")
        with np.load(src) as z:
            if hashlib.sha256(fp.read_bytes()).hexdigest() != str(z["input_sha256"]):
                raise ValueError("proposal for different input")
            np.testing.assert_array_equal(z["keys"], keys)
            proposal = z["stage7_qpos"]
        self.sha256 = hashlib.sha256(src.read_bytes()).hexdigest()
        original = tr.hand_qpos[keys]
        if original.shape != proposal.shape or not np.isfinite(proposal).all():
            raise ValueError("invalid proposal poses")
        out = np.zeros((len(keys), tr.hand_count, ctx["pdim"]))
        for h, cols in enumerate(ctx["jmap"].qpos_index):
            diff = proposal[:, h] - original[:, h]
            out[:, h, :-6] = diff[:, cols] / ctx["joint_bound"]
            out[:, h, -6:-3] = diff[:, :3] / ctx["trans_bound"]
            change = rotations(proposal[:, h, 3:7]) * rotations(original[:, h, 3:7]).inv()
            out[:, h, -3:] = change.as_rotvec() / ctx["rot_bound"]
        self.clipped = int((abs(out) > 1.0).any(axis=-1).sum())
        self.offsets = np.clip(out, -1.0, 1.0)
        self.ref = self.offsets[:, ctx["opt_hands"]]
        self.inherit = inherit

    def predict(self, k, candidate):
        values = self.ref[k:] + self.inherit * (candidate - self.ref[k])
        values[0] = candidate
        return np.clip(values, -1.0, 1.0)

    def starts(self, k, warm):
        goal = self.ref[k]
        candidates = [goal]
        if k:
            inherited = self.predict(k - 1, warm)[1]
            candidates.extend([inherited, 0.5 * (inherited + warm)])
        else:
            candidates.extend([0.75 * goal + 0.25 * warm, 0.5 * (goal + warm)])
        keep = []
        for q in candidates:
            if np.max(abs(q - warm)) > 1.0e-6 and all(np.max(abs(q - c)) > 1.0e-6 for c in keep):
                keep.append(q)
        return keep
