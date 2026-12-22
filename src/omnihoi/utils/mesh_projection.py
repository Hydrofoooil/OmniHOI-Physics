"""Triangle projection queries shared by MANO and robot solvers."""

import warp as wp


@wp.kernel
def _project(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    result: wp.array(dtype=wp.vec3),
    sign: wp.array(dtype=float),
    winding: int,
):
    i = wp.tid()
    p = points[i]
    if winding != 0:
        q = wp.mesh_query_point_sign_winding_number(mesh, p, 10000.0, 2.5, 0.5)
        result[i] = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        sign[i] = q.sign
        if not q.result:
            sign[i] = float(wp.nan)
    else:
        r = wp.mesh_query_point_sign_parity(mesh, p, 10000.0, 3, 0.1)
        result[i] = wp.mesh_eval_position(mesh, r.face, r.u, r.v)
        sign[i] = r.sign
        if not r.result:
            sign[i] = float(wp.nan)
