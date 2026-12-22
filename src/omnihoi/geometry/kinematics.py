"""Floating-base forward kinematics and spatial Jacobians for a dexterous hand."""

from __future__ import annotations

import mujoco
import numpy as np
import trimesh

from .hands import HandSpec


def _geom_surface_mesh(model: mujoco.MjModel, gid: int) -> trimesh.Trimesh | None:
    """Body-frame surface mesh of one collision geom."""
    gtype = int(model.geom_type[gid])
    size = model.geom_size[gid]
    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        g = trimesh.creation.icosphere(subdivisions=2, radius=float(size[0]))
    elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        # MuJoCo capsule: size = (radius, half-length), axis +z, centred.
        g = trimesh.creation.capsule(height=2.0 * float(size[1]), radius=float(size[0]), count=[12, 12])
        g.apply_translation([0.0, 0.0, -float(size[1])])
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        g = trimesh.creation.cylinder(radius=float(size[0]), height=2.0 * float(size[1]), sections=16)
    elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
        g = trimesh.creation.box(extents=2.0 * np.asarray(size[:3], dtype=float))
    elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[gid])
        if mid < 0:
            return None
        va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
        V = np.asarray(model.mesh_vert[va : va + vn]).reshape(-1, 3).astype(np.float64)
        F = np.asarray(model.mesh_face[fa : fa + fn]).reshape(-1, 3).astype(np.int64)
        g = trimesh.Trimesh(vertices=V, faces=F, process=False)
    else:
        return None

    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.geom_quat[gid])
    T = np.eye(4)
    T[:3, :3] = R.reshape(3, 3)
    T[:3, 3] = model.geom_pos[gid]
    g.apply_transform(T)
    return g


class RobotHand:
    def __init__(self, spec: HandSpec, n_surface_points: int = 1200, surface_seed: int = 0):
        self.spec = spec
        source = mujoco.MjSpec.from_file(spec.xml_path)
        root = source.body(spec.root_body)
        if root is None:
            raise KeyError(spec.root_body)
        root.add_freejoint(name="world_to_hand")
        points = [(spec.palm_body, None)]
        for finger, links in spec.fingers:
            if len(links) != 4:
                raise ValueError(f"Expected four keypoints for {finger}")
            points.extend(links)
        if len(points) != 21:
            raise ValueError(f"Expected 21 hand keypoints, got {len(points)}")
        offsets = {}
        if any(offset == "tip" for _, offset in points):
            offsets = self._measure_tips(source.compile(), points)
        self.local = np.zeros((len(points), 3))
        self.site_names = []
        for i, (link, offset) in enumerate(points):
            body = source.body(link)
            if body is None:
                raise KeyError(link)
            if offset is not None:
                self.local[i] = offsets[link] if offset == "tip" else offset
            name = f"kp{i:02d}"
            body.add_site(name=name, pos=self.local[i], size=[0.002, 0, 0])
            self.site_names.append(name)
        self.model = source.compile()
        self.data = mujoco.MjData(self.model)
        self.nv = self.model.nv
        self.n_keypoints = len(points)
        self.kp_ids = np.arange(len(points))
        self.mcp_ids = self.kp_ids[1::4]
        self.body = np.array([self.model.body(link).id for link, _ in points], dtype=np.int32)
        limits = self.model.jnt_range[1:]
        limited = self.model.jnt_limited[1:].astype(bool)
        self.joint_lower = np.where(limited, limits[:, 0], -np.inf)
        self.joint_upper = np.where(limited, limits[:, 1], np.inf)
        self.joint_mid = np.where(limited, limits.mean(axis=1), self.model.qpos0[7:])
        self.surface_body = self.surface_local = None
        if n_surface_points:
            self._build_surface(n_surface_points, surface_seed)
        self.set_qpos(self.model.qpos0)

    @staticmethod
    def _measure_tips(model, entries):
        """Place tips one estimated radius back from the distal end of each link."""
        want = {b for b, off in entries if off == "tip"}
        out = {}
        for b in want:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
            verts = []
            for gid in range(model.ngeom):
                if model.geom_bodyid[gid] != bid:
                    continue
                if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                    continue
                g = _geom_surface_mesh(model, gid)
                if g is not None:
                    verts.append(np.asarray(g.vertices))
            if not verts:
                out[b] = np.zeros(3)
                continue
            V = np.concatenate(verts, axis=0)
            axis = V[np.argmax(np.linalg.norm(V, axis=1))]
            axis = axis / max(np.linalg.norm(axis), 1e-12)
            t = V @ axis
            perp = V - np.outer(t, axis)
            center = perp.mean(axis=0)
            radius = float(np.median(np.linalg.norm(perp - center, axis=1)))
            out[b] = center + axis * (float(t.max()) - radius)
        return out

    def _build_surface(self, n_points: int, seed: int):
        """Area-weighted samples of the hand collision surface, in body frames."""
        exclude = set(self.spec.surface_exclude)
        parts = []
        for gid in range(self.model.ngeom):
            if not (self.model.geom_contype[gid] or self.model.geom_conaffinity[gid]):
                continue
            bid = int(self.model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if bname in exclude:
                continue
            g = _geom_surface_mesh(self.model, gid)
            if g is None or g.area <= 0:
                continue
            parts.append((bid, g))

        areas = np.array([g.area for _, g in parts])
        counts = np.maximum(1, np.round(n_points * areas / areas.sum()).astype(int))
        rng = np.random.default_rng(seed)
        pts, bids = [], []
        for (bid, g), c in zip(parts, counts):
            p, _ = trimesh.sample.sample_surface(g, int(c), seed=int(rng.integers(1 << 31)))
            pts.append(np.asarray(p, dtype=np.float64))
            bids.append(np.full(len(p), bid, dtype=int))
        self.surface_local = np.concatenate(pts, axis=0)
        self.surface_body = np.concatenate(bids, axis=0)

    def neutral_qpos(self):
        q = self.model.qpos0.copy()
        q[7:] = self.joint_mid
        return q

    def set_base_pose(self, qpos, position, quaternion):
        q = np.array(qpos, dtype=np.float64, copy=True)
        q[:3] = position
        q[3:7] = quaternion
        return q

    def set_qpos(self, qpos):
        if qpos.shape != (self.model.nq,) or not np.isfinite(qpos).all():
            raise ValueError("Invalid hand configuration")
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def integrate(self, qpos, velocity):
        new = np.array(qpos, dtype=np.float64, copy=True)
        mujoco.mj_integratePos(self.model, new, np.ascontiguousarray(velocity, np.float64), 1.0)
        return new

    def _place(self, local, body):
        rotation = self.data.xmat[body].reshape(-1, 3, 3)
        return np.einsum("nij,nj->ni", rotation, local) + self.data.xpos[body]

    def keypoints_full(self):
        return self._place(self.local, self.body)

    def surface_points(self):
        if self.surface_local is None:
            raise RuntimeError("Hand surface points are not initialized")
        return self._place(self.surface_local, self.surface_body)

    def _jacobians(self, local, body):
        points = self._place(local, body)
        jac = np.empty((len(points), 3, self.nv), dtype=np.float64)
        for i, (p, b) in enumerate(zip(points, body, strict=True)):
            mujoco.mj_jac(self.model, self.data, jac[i], None, p, int(b))
        return jac

    def keypoint_jacobians(self):
        return self._jacobians(self.local, self.body)

    def surface_jacobians(self, indices):
        return self._jacobians(self.surface_local[indices], self.surface_body[indices])

    def keypoints(self):
        return self.keypoints_full()

    def select(self, points):
        return np.asarray(points)[self.kp_ids]

    def compact_index(self, index):
        return index if 0 <= index < self.n_keypoints else -1


def _palm_frame(points, bases):
    origin = points[0]
    x = points[bases].mean(axis=0) - origin
    x /= np.linalg.norm(x)
    z = np.cross(x, points[bases[-1]] - points[bases[1]])
    z /= np.linalg.norm(z)
    return origin, np.column_stack([x, np.cross(z, x), z])


def align_base_to_source(hand: RobotHand, qpos: np.ndarray, source_kp: np.ndarray) -> np.ndarray:
    """Align the wrist and finger bases without changing finger joints."""
    hand.set_qpos(qpos)
    r_origin, r_R = _palm_frame(hand.keypoints_full(), hand.mcp_ids)
    s_origin, s_R = _palm_frame(source_kp, hand.mcp_ids)

    R_delta = s_R @ r_R.T
    base_pos = np.asarray(qpos[0:3])
    base_quat = np.asarray(qpos[3:7])
    R_base = np.zeros(9)
    mujoco.mju_quat2Mat(R_base, base_quat)
    R_base = R_base.reshape(3, 3)

    new_R = R_delta @ R_base
    new_pos = s_origin + R_delta @ (base_pos - r_origin)

    q_new = np.zeros(4)
    mujoco.mju_mat2Quat(q_new, new_R.reshape(9))
    return hand.set_base_pose(qpos, new_pos, q_new)
