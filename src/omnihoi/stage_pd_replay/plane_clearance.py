"""Signed distances of replay hand hulls to the support plane.

This purely geometric component of E_pen does not enable hand/table
contacts or change the contact solver. A hand cannot obtain any support
force from a table disabled in the original scene. The extreme vertex
of a collection of mesh fragments is on their joint convex hull.
"""

from __future__ import annotations
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def hulls(m, hands):
    mask = (hands >= 0) & ((m.geom_contype & 1) > 0)
    for b in np.unique(m.geom_bodyid[mask]):
        vs = []
        for g in np.flatnonzero(mask & (m.geom_bodyid == b)):
            k = m.geom_dataid[g]
            if k < 0 or m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
                raise ValueError("support query requires mesh collision geometry")
            i = m.mesh_vertadr[k]
            xyz = m.mesh_vert[i : i + m.mesh_vertnum[k]].astype(float)
            r = Rotation.from_quat(np.roll(m.geom_quat[g], -1))
            vs.append(r.apply(xyz) + m.geom_pos[g])
        vertices = np.concatenate(vs)
        if len(vertices) > 20:
            try:
                vertices = vertices[ConvexHull(vertices).vertices]
            except QhullError:
                pass
        yield int(hands[g]), int(b), np.ascontiguousarray(vertices)


class PlaneDepth:
    def __init__(self, sim, pad):
        m = sim.model
        table = sim._table_geom_id
        if table < 0 or m.geom_type[table] != mj.mjtGeom.mjGEOM_PLANE:
            raise ValueError("expected a table plane")
        test = mj.MjData(m)
        mj.mj_kinematics(m, test)
        self.n = test.geom_xmat[table].reshape(3, 3)[:, 2].copy()
        self.limit = float(np.dot(self.n, test.geom_xpos[table]) + pad)
        self.links = list(hulls(m, np.asarray(sim._hand_geom_owner)))
        assert sorted(set(x[0] for x in self.links)) == list(range(sim.hand_count))
        # The compiled and Python paths use exactly the same coordinates.
        meta = []
        offset = 0
        for h, b, xyz in self.links:
            r = float(np.max(np.linalg.norm(xyz, axis=1)))
            meta.append([h, b, offset, offset + len(xyz), r + 1.0e-10])
            offset += len(xyz)
        self.native = (
            np.ascontiguousarray(np.r_[self.n, self.limit]),
            np.array(meta, dtype=float),
            np.vstack([v for h, b, v in self.links]),
        )

    def measure(self, d, result):
        for h, b, xyz in self.links:
            height = float(self.n @ d.xpos[b])
            local = self.n @ d.xmat[b].reshape(3, 3)
            low = height + float(np.min(xyz @ local))
            result[h] = max(result[h], self.limit - low)
