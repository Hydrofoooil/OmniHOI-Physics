import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation as Rot


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def rotation(q):
    return Rot.from_quat(np.roll(q, -1, axis=-1))


def relative(q):
    r = rotation(q)
    return r * r[0].inv()


def ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def at_height(pos, n):
    return (pos - pos[0]) @ n


def movement(pos, q, t, n):
    dt = np.median(np.diff(t))
    length = t[-1]
    p = gaussian_filter1d(pos, 0.072 / dt, axis=0, mode="nearest")
    r = rotation(q)

    def deviation(i):
        trans = norm(p - p[i])
        angle = gaussian_filter1d((r * r[i].inv()).magnitude(), 0.072 / dt, mode="nearest")
        return np.hypot(trans, 0.045 * angle)

    x = deviation(0)
    y = deviation(-1)
    excursion = np.minimum(x, y)
    scale = np.quantile(excursion, 0.94)
    cutoff = np.clip(0.22 * scale, 0.011, 0.046)
    hot = excursion > cutoff
    clusters = []
    for a, b in runs(hot):
        if (b - a) * dt < 0.13:
            continue
        if clusters and (a - clusters[-1][1]) * dt < 0.72:
            clusters[-1][1] = b
        else:
            clusters.append([a, b])
    if clusters:
        a, b = max(clusters, key=lambda ab: np.sum(np.minimum(excursion[slice(*ab)], 0.2)))
    else:
        a = max(0, int(len(p) * 0.24))
        b = min(len(p), int(len(p) * 0.73))
    first = np.flatnonzero(x[: a + 1] < cutoff * 0.5)
    last = np.flatnonzero(y[max(0, b - 1) :] < cutoff * 0.5)
    i = int(first[-1]) if len(first) else a
    j = int(b - 1 + last[0]) if len(last) else b - 1
    i = max(i, a - int(0.48 / dt))
    j = min(j, b - 1 + int(0.48 / dt))
    begin = t[i]
    finish = t[min(j, len(p) - 1)]
    if finish - begin < 0.27:
        begin = max(0.0, begin - 0.25)
        finish = min(length, finish + 0.25)
    return (float(begin), float(finish))


def average(x, w):
    return float(np.sum(w * x) / max(1e-09, np.sum(w)))


class Motion:
    def __init__(self, obs, o):
        self.o = o
        self.mass = obs["object_mass"][o]
        self.n = obs["support_plane_normal"]
        p = obs["object_position"][:, o]
        q = obs["object_quaternion"][:, o]
        fps = float(obs["fps"])
        self.t = t = np.arange(len(p)) / fps
        self.p = p.copy()
        self.q = q
        self.r = relative(q)
        self.angle = self.r.magnitude()
        self.begin, self.end = movement(p, q, t, self.n)
        self.mask = ramp(t - self.begin, -0.1, 0.16) * ramp(self.end - t, -0.08, 0.16)
        self.dp = p - p[0]
        self.d = norm(self.dp)
        self.scale = float(np.quantile(self.d, 0.92))
        self.dz = at_height(p, self.n)
        self.h = float(np.quantile(self.dz, 0.9))
        self.theta = float(np.quantile(self.angle, 0.92))
        self.dynamic = bool(obs["object_dynamic"][o])
        marked = (obs["contact_object_index"] == o).any(axis=(1, 2))
        self.end_marked = float(marked[t > t[-1] - 0.3].mean())
        self.mask *= 0.67 + 0.33 * gaussian_filter1d(marked.astype(float), 0.13 * fps, mode="nearest")
        self.mask *= 0.48 + 0.52 * ramp(norm(self.dp), 0.0, max(0.03, self.scale * 0.92))
        self.mask += 0.014

    def object(self, r, freq):
        x = r[:, self.o]
        step = round(freq * np.median(np.diff(self.t)))
        tt = x[::step]
        k = len(tt)
        if k > len(self.t):
            raise ValueError("source clock mismatch")
        n = self.n
        mg = self.mass * 9.81
        w = self.mask[:k]
        pos = tt[:, :3]
        rel = pos - pos[0]
        pred = relative(tt[:, 3:7])
        pos_err = norm(pos - self.p[:k])
        yaw_err = (pred * self.r[:k].inv()).magnitude()
        xy = norm(np.cross(pos - self.p[:k], n))
        vert = np.abs((pos - self.p[:k]) @ n)
        sim_height = at_height(tt[:, 7:10], n)
        scale = np.clip(self.scale * 0.32, 0.035, 0.085)
        height = np.clip(abs(self.h) * 0.4, 0.018, 0.065)
        match = np.exp(-0.72 * np.hypot(xy / scale, vert / height))
        angle = np.exp(-yaw_err / 0.79)
        true = self.dp[:k]
        mag = np.maximum(0.025, self.d[:k])
        fraction = np.sum(rel * true, axis=1) / np.square(mag)
        travel = ramp(fraction, 0.08, 0.85) * np.exp(-0.85 * np.maximum(0.0, fraction - 1.3))
        lifted = ramp(sim_height, 0.009, max(0.02, min(0.14, self.h * 0.75)))
        angle_ratio = ramp(pred.magnitude(), 0.07, max(0.16, self.theta * 0.84))
        motion = (travel + 0.45 * lifted + 0.28 * angle_ratio * angle) / 1.73
        load = x[:, 10] > max(0.02, 0.08 * mg)
        free = load & (x[:, 11] < 0.01)
        opposed = x[:, 13] > max(0.06, 0.07 * mg)
        supported = load & ((x[:, 12] > 0.17 * mg) | free | opposed)
        grip = 0.31 * load + 0.28 * supported + 0.23 * free + 0.18 * opposed

        def reduce(v):
            return uniform_filter1d(np.float64(v), max(1, round(0.11 * freq)), mode="nearest")[::step]

        c = reduce(grip)
        hand = reduce(supported)
        body = average(match, w)
        turn = average(angle, w)
        work = average(c * (0.16 + 0.84 * motion) * (0.6 + 0.4 * match), w)
        move = average(motion * hand, w)
        contact = average(c, w)
        coverage = average((hand > 0.45) * ramp(motion, 0.0, 0.31), w)
        score = 2.5 * body + 1.25 * turn + 3.6 * work + 1.25 * move + 1.55 * coverage + 0.48 * contact
        end = 0.0
        freed = 0.0
        settle = 0.0
        if k == len(self.t):
            suffix = slice(-max(1, round(0.23 * freq)), None)
            stability = np.exp(-np.median(norm(x[suffix, 14:17])) / 0.175)
            ground = np.mean(x[suffix, 11] > 0.02)
            freed = 1.0 - float(np.mean(load[suffix]))
            settle = float(stability * ground)
            finish = float(np.median(match[-10:]) * 0.76 + np.median(angle[-10:]) * 0.24)
            rest = float(ramp(self.t[-1] - self.end, 0.2, 0.6))
            if self.h > 0.035 and self.dz[-1] > 0.7 * self.h and (self.end_marked > 0.6):
                rest *= 0.38
            end = 0.79 * finish + 0.32 * stability + rest * (0.64 * settle + 0.65 * freed * settle)
            score += end
        return dict(
            score=float(score),
            body=body,
            turn=turn,
            work=work,
            coverage=coverage,
            move=move,
            contact=contact,
            end=float(end),
            release=float(freed),
            settle=settle,
            tracked_cm=round(100 * average(pos_err, w), 3),
            tracked_deg=round(np.degrees(average(yaw_err, w)), 2),
            span_s=[self.begin, self.end],
            hold=float(np.sum(free) / freq),
        )


class Quality:
    def __init__(self, obs, tool):
        self.tool = tool
        self.path = Motion(obs, tool)
        self.others = []
        for o in np.unique(obs["hand_object_assignment"]):
            if o < 0 or o == tool or (not obs["object_dynamic"][o]):
                continue
            p = Motion(obs, int(o))
            if p.scale > 0.046 or p.theta > 0.63:
                self.others.append(p)

    def measure(self, r, u, hz=240):
        if not np.isfinite(r).all() or not np.isfinite(u).all():
            raise FloatingPointError("nonfinite rollout")
        m = self.path.object(r, hz)
        partner = [other.object(r, hz) for other in self.others]
        aux = 0.0 if not partner else 0.31 * np.mean([row["score"] for row in partner])
        d = u[:, :, 9].max(axis=1)
        prop = r[:, :, 17].max(axis=1)
        table = u[:, :, 7].max(axis=1)
        v = norm(r[:, :, 14:17]).max(axis=1)
        wrist = norm(np.diff(u[:, :, :3], axis=0)) * hz

        def severe(x, start, stop):
            return np.sqrt(np.mean(ramp(x, start, stop) ** 2))

        floor = 2.4 * severe(table, 0.005, 0.028)
        depth = 1.8 * severe(d, 0.005, 0.012) + 1.5 * severe(prop, 0.006, 0.017)
        safety = 3.0 * severe(v, 2.0, 4.5) + 1.6 * severe(wrist, 2.2, 4.5)
        if (v > 6.0).mean() > 0.002 or np.max(v) > 14:
            safety += 5.0
        final = m["score"] + aux - floor - depth - safety
        return dict(
            value=float(final),
            partner=float(aux),
            table_cost=float(floor),
            depth_cost=float(depth),
            speed_cost=float(safety),
            **m,
        )


def relations(p, r, targets, hz):
    pos = targets["object_position"]
    if pos.shape[1] < 2:
        return 0.0
    step = round(hz * np.median(np.diff(p.t)))
    n = p.n
    expected = pos[:, p.o, None, :] - pos
    distance = np.quantile(norm(expected), 0.2, axis=0)
    distance[p.o] = np.inf
    other = int(np.argmin(distance))
    obs = expected[:, other]
    sim = r[::step, p.o, :3] - r[::step, other, :3]

    def planar(x):
        return norm(np.cross(x, n))

    error = sim - obs
    scale = np.clip(np.median(norm(obs)) * 0.27, 0.052, 0.115)
    weight = np.exp(-distance[other] / 0.56)
    path = average(np.exp(-norm(error) / scale), p.mask)
    support_level = abs(error @ n)
    sep = abs(planar(sim) - planar(obs))
    suffix = slice(-max(1, round(0.25 * hz / step)), None)
    goal = np.exp(-np.median(np.hypot(sep / 0.046, support_level / 0.034)[suffix]))
    center = np.exp(-np.median(norm(error)[suffix]) / scale)
    rest = ramp(p.t[-1] - p.end, 0.09, 0.46)
    return float(weight * (0.8 * path + (0.32 + 0.68 * rest) * (1.8 * goal + 0.62 * center)))


def promote(ref, r, u, hz=240, targets=None):
    stats = ref.measure(r, u, hz)

    def evidence(p):
        x = r[:, p.o]
        n = p.n
        step = round(hz * np.median(np.diff(p.t)))
        assert len(x) == step * (len(p.t) - 1) + 1
        force = x[:, 10]
        mg = p.mass * 9.81
        load = force > max(0.015, 0.065 * mg)
        support = x[:, 11] > 0.015
        pinch = x[:, 13] > max(0.05, 0.06 * mg)
        grip = load & ((x[:, 12] > 0.19 * mg) | pinch | ~support)

        def window(v):
            return uniform_filter1d(v.astype(float), max(1, int(0.14 * hz)), mode="nearest")

        engagement = ramp(window(grip), 0.2, 0.92)[::step]
        y = x[::step, :3]
        delta = y - y[0]
        direction = np.sum(delta * p.dp, axis=1) / np.maximum(0.0009, p.d**2)
        along = ramp(direction, 0.06, 0.79) * np.exp(-0.92 * np.maximum(0.0, direction - 1.48))
        travel = np.exp(-norm(y - p.p) / np.clip(p.scale * 0.57, 0.055, 0.16))
        h = (x[::step, 7:10] - x[0, 7:10]) @ n
        high = ramp(h, 0.004, max(0.018, p.h * 0.74))
        free = window(load & ~support)[::step]
        meaningful = (0.24 * free + 0.24 * high + 0.31 * along + 0.21 * travel) * engagement
        carry = average(meaningful, p.mask)
        tail = min(len(x), int(0.32 * hz))
        d = norm(x[-tail:, :3] - p.p[-1])
        finish = np.exp(-np.median(d) / np.clip(p.scale * 0.49, 0.057, 0.12))
        steady = np.exp(-np.median(norm(x[-tail:, 14:17])) / 0.12)
        release = 1.0 - load[-tail:].mean()
        ground = support[-tail:].mean()
        rest = float(ramp(p.t[-1] - p.end, 0.12, 0.52))
        if p.h > 0.03 and p.dz[-1] > 0.74 * p.h and (p.end_marked > 0.55):
            rest *= 0.22
        base = steady * (0.25 + 0.75 * ground) * (0.23 + 0.77 * release)
        end = float(rest * (0.52 * base + 0.83 * base * finish + 0.41 * finish) + 0.17 * steady)
        return (float(carry), end)

    carry, end = evidence(ref.path)
    both = 0.0
    if ref.others:
        partner = np.mean([evidence(p)[0] for p in ref.others])
        both = 0.72 * partner + 1.52 * min(carry, partner)
    relation = relations(ref.path, r, targets, hz) if targets is not None else 0.0
    score = stats["value"] + 3.1 * carry + end + both + relation
    return dict(
        rank_score=float(score),
        carried=carry,
        finish_score=end,
        joint_score=float(both),
        relation=relation,
        **stats,
    )


def load_cost(r, u):
    loads = np.max(u[:, :, 8], axis=1)
    overload = ramp(np.log1p(loads), np.log(120.0), np.log(2400.0))
    jam = np.maximum(ramp(u[:, :, 9].max(1), 0.006, 0.014), ramp(u[:, :, 7].max(1), 0.009, 0.024))
    return float(1.44 * np.mean(overload**2) + 3.0 * np.mean(jam**2) ** 0.65)
