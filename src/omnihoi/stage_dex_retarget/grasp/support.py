import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline

from omnihoi.stage_pd_replay.plane_clearance import hulls

from .geometry import ContactFit, quat, wxyz


def resample(q, keys, time):
    proposed = PchipInterpolator(keys, q, axis=0)(time)
    for h in range(q.shape[1]):
        spline = RotationSpline(keys, quat(q[:, h, 3:7]))
        proposed[:, h, 3:7] = wxyz(spline(time))
    return proposed


def smooth(q, t, width):
    if width <= 0:
        return q.copy()
    w = np.exp(-0.5 * ((t[:, None] - t) / width) ** 2)
    dt = np.gradient(t)
    w *= np.minimum(dt, 0.22)[None, :]
    w /= w.sum(1, keepdims=True)
    y = w @ q
    r = quat(q[:, 3:7])
    for i in range(len(t)):
        dx = (r * r[i].inv()).as_rotvec()
        y[i, 3:7] = wxyz(Rotation.from_rotvec(w[i] @ dx) * r[i])
    return y


def clearance(s, q):
    m = s.m
    d = s.d
    n = s.obs["support_plane_normal"]
    origin = m.geom_pos[int(s.layout["table"])]
    links = list(hulls(m, s.hands))
    ids = np.array([b for h, b, v in links])
    r = np.empty((len(q), len(links), 3))
    z = np.empty((len(q), len(links)))
    for i, poses in enumerate(q):
        for h, v in enumerate(poses):
            a = s.layout["hand_address"][h]
            d.qpos[a : a + 7] = v[:7]
            d.qpos[s.layout["joint_address"][h]] = v[7:]
        mj.mj_kinematics(m, d)
        r[i] = n @ d.xmat[ids].reshape(-1, 3, 3)
        z[i] = (d.xpos[ids] - origin) @ n
    out = np.full(q.shape[:2], np.inf)
    for j, (h, b, v) in enumerate(links):
        out[:, h] = np.minimum(out[:, h], z[:, j] + (r[:, j] @ v.T).min(1))
    return out


def pad_plane(s, poses, keys, pad):
    t = keys / float(s.obs["fps"])
    times = np.linspace(t[0], t[-1], 4 * int(keys[-1] - keys[0]) + 1)
    result = poses.copy()
    for it in range(4):
        heights = clearance(s, resample(result, t, times))
        if heights.min() >= pad - 1e-05:
            break
        shift = floor_adjustment(times, t, heights, pad, s.obs["support_plane_normal"])
        result[:, :, :3] += shift
    return result


def floor_adjustment(times, knots, clearance, pad, up):
    gap = np.maximum(0.0, pad - clearance)
    delta = np.zeros((len(knots), clearance.shape[1]))
    for k in range(len(knots)):
        a = knots[max(k - 1, 0)]
        b = knots[min(k + 1, len(knots) - 1)]
        decay = np.maximum(0.0, np.maximum(a - times, times - b))
        delta[k] = np.max(gap * np.exp(-0.5 * (decay[:, None] / 0.125) ** 2), axis=0)
    return delta[..., None] * up


def shared(data):
    dyn = data["object_dynamic"].astype(bool)
    labels = data["contact_object_index"]
    current = np.asarray(data["hand_object_assignment"], int).copy()
    count = labels.shape[0]
    hits = np.stack([(labels == o).any(2).sum(0) for o in range(len(dyn))], axis=1)
    support = np.stack([(labels == o).sum((0, 2)) for o in range(len(dyn))], axis=1)
    p = data["object_position"]
    speed = np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=-1) * float(data["fps"])
    moving = np.stack(
        [((labels == o).any(2) & (speed[:, o : o + 1] > 0.02)).sum(0) for o in range(len(dyn))], axis=1
    )
    minimum = max(3, min(round(0.05 * count), round(0.3 * float(data["fps"]))))
    for h, orig in enumerate(current):
        if orig >= 0 and dyn[orig]:
            continue
        choices = np.flatnonzero(dyn & (hits[h] >= minimum))
        if not len(choices):
            continue
        best = max(choices, key=lambda o: (moving[h, o], hits[h, o], support[h, o], -o))
        if (
            orig < 0
            or hits[h, orig] < minimum
            or (
                moving[h, best] >= minimum
                and (support[h, best] >= support[h, orig] * 0.5 or hits[h, best] >= hits[h, orig] * 0.5)
            )
        ):
            current[h] = best
    return (
        current,
        dict(
            source=data["hand_object_assignment"].tolist(),
            bound=current.tolist(),
            marked_frames=hits.tolist(),
            link_frames=support.tolist(),
            moving_frames=moving.tolist(),
            minimum=minimum,
        ),
    )


class Clearance:
    def __init__(self, scene, obs):
        self.layout = L = scene.layout
        m = self.m = scene.model
        d = self.d = mj.MjData(m)
        for i, addr in enumerate(np.r_[L["hand_address"], L["object_address"]]):
            if addr >= 0:
                d.qpos[addr : addr + 3] = [4.0 + i, 0.0, 3.0]
        mj.mj_fwdPosition(m, d)
        ids = L["object_ids"][L["object_address"] < 0]
        if len(ids):
            np.testing.assert_allclose(
                d.xpos[ids], obs["object_position"][:, L["object_address"] < 0].mean(0), atol=1e-06
            )
            assert np.ptp(obs["object_position"][:, L["object_address"] < 0], axis=0).max() < 1e-06
        n = -m.opt.gravity / np.linalg.norm(m.opt.gravity)
        np.testing.assert_allclose(n, obs["support_plane_normal"], atol=1e-08)
        self.n = n
        self.tag = L["objects"].copy()
        self.tag[int(L["table"])] = -2

    def minimum(self, o, pos, quat, bound, skin=4e-05):
        m, d = (self.m, self.d)
        a = self.layout["object_address"][o]
        assert a >= 0 and bound > 0.0
        d.qpos[a + 3 : a + 7] = quat

        def query(offset):
            d.qpos[a : a + 3] = pos + offset * self.n
            mj.mj_fwdPosition(m, d)
            c = d.contact
            if len(c) == 0:
                return (0.0, frozenset(), 0.0)
            group = self.tag[c.geom]
            other = np.where(group[:, 0] == o, group[:, 1], np.where(group[:, 1] == o, group[:, 0], -1))
            mask = (other != -1) & (c.dist + skin < c.includemargin)
            return (
                float(np.max((c.includemargin - c.dist)[mask], initial=0.0)),
                frozenset(other[mask]),
                float(np.max(-c.dist[mask], initial=0.0)),
            )

        init, blockers, dep = query(0.0)
        if init <= skin:
            return (0.0, 0.0, True)
        lo = 0.0
        for hi in np.linspace(0.0, bound, 1 + int(np.ceil(bound / 0.003)))[1:]:
            val, ids, _ = query(hi)
            if ids - blockers:
                break
            if val <= skin:
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    if query(mid)[0] > skin:
                        lo = mid
                    else:
                        hi = mid
                return (hi, dep, True)
            lo = hi
        return (0.0, dep, False)

    def track(self, obs, bound):
        pos = obs["object_position"]
        quat = obs["object_quaternion"]
        lo = np.zeros(pos.shape[:2])
        raw = lo.copy()
        ok = np.ones(lo.shape, dtype=bool)
        for o, a in enumerate(self.layout["object_address"]):
            if a < 0:
                continue
            save = self.d.qpos[a : a + 7].copy()
            cache = {}
            for i in range(len(pos)):
                key = (pos[i, o].tobytes(), quat[i, o].tobytes())
                if key not in cache:
                    cache[key] = self.minimum(o, pos[i, o], quat[i, o], bound)
                lo[i, o], raw[i, o], ok[i, o] = cache[key]
            self.d.qpos[a : a + 7] = save
        return (lo, raw, ok)


def envelope(minimum, z, fps, band_seconds):
    if band_seconds <= 0.0 or not minimum.any():
        return minimum.copy()
    out = minimum.copy()
    for lag in range(1, min(len(z), int(round(3.0 * band_seconds * fps)) + 1)):
        w = np.exp(-0.5 * (lag / (band_seconds * fps)) ** 2)
        for ids, other in [(slice(lag, None), slice(None, -lag)), (slice(None, -lag), slice(lag, None))]:
            out[ids] = np.maximum(out[ids], w * (minimum[other] - np.abs(z[ids] - z[other]) * 0.45))
    out[0] = minimum[0]
    return out


def align(obs, kf, geom, bound=0.065, band=0.1):
    n = geom.n
    lo, raw, ok = geom.track(obs, bound)
    original = obs["object_position"]
    shift = np.stack(
        [envelope(lo[:, i], original[:, i] @ n, float(obs["fps"]), band) for i in range(lo.shape[1])],
        axis=1,
    )
    if np.any(shift > bound + 1e-08) or np.any(shift < lo - 1e-08):
        raise ValueError("invalid alignment")
    aligned = {k: v.copy() for k, v in obs.items()}
    keys = {k: v.copy() for k, v in kf.items()}
    aligned["object_position"] += shift[..., None] * n
    knots = kf["state_indices"]
    t = np.arange(len(lo)) / float(obs["fps"])
    np.testing.assert_allclose(t[knots], kf["times_s"], atol=1e-08, rtol=0)
    np.testing.assert_allclose(obs["hand_qpos"][knots, :, :3], kf["stage7_qpos"][:, :, :3], atol=1e-08)
    np.testing.assert_allclose(obs["initial_hand_qpos"], obs["hand_qpos"][0], atol=1e-08)
    for h, o in enumerate(obs["hand_object_assignment"]):
        if o < 0 or not shift[:, o].any():
            continue
        delta = shift[:, o, None] * n
        keys["stage7_qpos"][:, h, :3] += delta[knots]
        aligned["hand_qpos"][:, h, :3] = PchipInterpolator(t[knots], keys["stage7_qpos"][:, h, :3])(t)
        aligned["hand_keypoints"][:, h] += delta[:, None, :]
        aligned["initial_hand_qpos"][h, :3] += delta[0]
        np.testing.assert_allclose(
            aligned["hand_qpos"][knots, h, :3] - aligned["object_position"][knots, o],
            obs["hand_qpos"][knots, h, :3] - original[knots, o],
            atol=1e-09,
        )
    return (aligned, keys)


def body_forces(m, d, s, h, o):
    c = d.contact
    a, b = c.geom.T
    hands = s.hands
    objects = s.layout["objects"]
    mask = (c.efc_address >= 0) & (a >= 0) & (b >= 0)
    x = objects[a] == o
    y = objects[b] == o
    mask &= x | y
    raw = np.zeros(6)
    grip = np.zeros((6, 3))
    load = 0.0
    support = 0.0
    vertical = 0.0
    for k in np.flatnonzero(mask):
        g = int(a[k] if y[k] else b[k])
        mj.mj_contactForce(m, d, k, raw)
        if hands[g] != h:
            support += raw[0]
            continue
        sign = 1.0 if y[k] else -1.0
        load += raw[0]
        grip[s.labels[g]] += sign * raw[0] * c.frame[k, :3]
        vertical += sign * (c.frame[k].reshape(3, 3).T @ raw[:3]) @ s.obs["support_plane_normal"]
    cap = np.linalg.norm(grip, axis=-1)
    strength = -grip @ grip.T / np.maximum(np.maximum.outer(cap, cap), 1e-09)
    return (float(load), float(support), float(strength.max(initial=0.0)), float(vertical))


class GravityTest:
    def __init__(self, scene, solver, ticks):
        self.s = solver
        self.m = m = scene.model
        self.d = mj.MjData(m)
        self.n = ticks
        self.addr = solver.layout
        self.order = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        for h in range(len(self.addr["hand_address"])):
            assert m.body(int(np.where(m.body_mocapid == h)[0][0])).name == "gal_h" + str(h) + "_target"
        np.testing.assert_array_equal(sorted(self.order), sorted(self.addr["joint_address"].ravel()))
        assert np.array_equal(solver.original_margin, m.geom_margin)
        assert np.isclose(m.opt.timestep, 1.0 / 240.0)

    def test(self, h, o, i, q):
        s = self.s
        obs = s.obs
        m = self.m
        d = self.d
        L = self.addr
        mj.mj_resetData(m, d)
        for j, a in enumerate(L["object_address"]):
            if a < 0:
                continue
            d.qpos[a : a + 3] = obs["object_position"][i, j]
            d.qpos[a + 3 : a + 7] = obs["object_quaternion"][i, j]
        for j, a in enumerate(L["hand_address"]):
            if h == j:
                v = q.copy()
                v[7:] = np.clip(v[7:], *s.ranges[j].T)
            else:
                v = obs["hand_qpos"][i, j].copy()
                v[:3] = [3.0 + j, 3.0, 3.0]
            d.qpos[a : a + 7] = v[:7]
            d.qpos[L["joint_address"][j]] = v[7:]
            d.mocap_pos[j] = v[:3]
            d.mocap_quat[j] = v[3:7]
        d.ctrl[:] = d.qpos[self.order]
        mj.mj_forward(m, d)
        b = int(L["object_ids"][o])
        start = d.xipos[b].copy()
        ori = d.xquat[b].copy()
        profile = []
        slip = []
        turn = []
        for step in range(self.n):
            mj.mj_step(m, d)
            if not (step % 3 == 0 or step == self.n - 1):
                continue
            profile.append(body_forces(m, d, s, h, o))
            slip.append(np.linalg.norm(d.xipos[b] - start))
            turn.append(2.0 * np.arccos(min(abs(d.xquat[b] @ ori), 1.0)))
            if slip[-1] > 0.065:
                break
        if any((w.number for w in d.warning)):
            raise FloatingPointError("unstable gravity test")
        f, support, opp, up = np.array(profile).T
        count = (self.n - 1) // 3 + 1 + int((self.n - 1) % 3 > 0)
        free = (f > 0.1) & (support < 0.01)
        mg = obs["object_mass"][o] * 9.81
        good = (opp >= 0.5) & free
        return dict(
            drift_mm=float(1000.0 * max(slip)),
            turn_rad=float(max(turn)),
            credible=float(good.sum() / count),
            free=float(free.sum() / count),
            opposition=float(np.minimum(opp / 1.35, 1.0).sum() / count),
            load95=float(np.quantile(f, 0.95)),
            peak=float(f.max()),
            weight=float(up.mean() / mg),
            last_n=float(f[-1]),
            support=float((support > 0.01).mean()),
        )


def fit(scene, obs, kf):
    s = ContactFit(scene, obs, reach=0.012, preload=0.00035)
    keys = kf["state_indices"]
    qfit = kf["stage7_qpos"].copy()
    for k, i in enumerate(keys):
        for h, o in enumerate(obs["hand_object_assignment"]):
            s.place(i, h)
            previous = None
            if k > 0 and o >= 0:
                j = keys[k - 1]
                flags = obs["contact_object_index"][[i, j], h]
                if (flags == o).any(axis=1).all():
                    change = (
                        quat(obs["object_quaternion"][i, o]) * quat(obs["object_quaternion"][j, o]).inv()
                    )
                    previous = qfit[k - 1, h].copy()
                    previous[:3] = (
                        change.apply(previous[:3] - obs["object_position"][j, o])
                        + obs["object_position"][i, o]
                    )
                    previous[3:7] = wxyz(change * quat(previous[3:7]))
            qfit[k, h], info = s.fit(qfit[k, h], transported=previous)
    return qfit
