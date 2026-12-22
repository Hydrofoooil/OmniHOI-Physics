"""Numerical helpers for the crossing projection in the OmniHOI appendix.

These routines change only the linearization and its conditioning. The MANO
variables, pixel metric, exact ray tests, anatomical and displacement limits
and nonlinear line search remain in repair_hand.
"""

from __future__ import annotations
import numpy as np
import torch
from scipy.optimize import lsq_linear


@torch.no_grad()
def pose_batch(poser, states):
    """Batch the perturbed MANO poses used for the finite difference Jacobian."""
    from omnihoi.mano_layer import rot6d_to_rotmat

    def stack(field):
        return torch.as_tensor(np.stack([getattr(x, field) for x in states]), dtype=torch.float32)

    orient = stack("global_orient")
    theta = rot6d_to_rotmat(stack("theta_6d"))
    v, j = poser.mano(orient, theta, stack("betas"))
    x = states[0]
    v = poser.mano.apply_side(v, x.is_right)
    j = poser.mano.apply_side(j, x.is_right)
    wrist = j[:, :1]
    T = stack("T_HI")

    def place(a):
        a = wrist + float(x.hand_scale) * (a - wrist)
        return (a @ T[:, :3, :3].transpose(1, 2) + T[:, None, :3, 3]).double().numpy()

    return place(v), place(j)


def pose_jacobian(poser, delta, x, steps):
    """Centred differences, sharing a batch to avoid subtracting different kernels."""
    shifts = np.diag(steps)
    all_x = np.concatenate((x + shifts, x - shifts), axis=0)
    v, j = pose_batch(poser, [delta(u) for u in all_x])

    def jac(a):
        pos, neg = np.split(a, 2)
        return (pos - neg).transpose(1, 2, 0) / (2.0 * steps[None, None, :])

    return jac(v), jac(j)


def angle_bounds(poser, initial_rotations, flagged, limits):
    """Box bounds on local increments, never requiring a worse initial violation."""
    lower = []
    upper = []
    for finger in flagged:
        angles = poser.joint_angles_deg(initial_rotations, finger)
        for _, _, name in poser.dof_spec[finger]:
            if name in angles:
                lo, hi = limits[name]
                angle = angles[name]
                lower.append(np.radians(min(0.0, lo - angle)))
                upper.append(np.radians(max(0.0, hi - angle)))
            else:
                lower.append(-np.inf)
                upper.append(np.inf)
    return np.r_[lower, [-np.inf] * 6], np.r_[upper, [np.inf] * 6]


def signed_guards(objects, vertices, jac, allowed):
    """Linearized lower bounds on SDF for the *other* fingers.

    At a point with signed distance phi >= -allowed, the next trial should
    satisfy grad(phi) J delta >= -allowed-phi. Including near-active rows
    keeps the Newton step from constantly invalidating another fingertip.
    Exact, nonlinear tests on the resulting hand are still mandatory.
    """
    rows = []
    rhs = []
    for _, _, surface in objects:
        phi = surface.signed(vertices)
        if phi is None:
            continue
        ids = np.flatnonzero(np.isfinite(allowed) & (phi < 0.006))
        if not ids.size:
            continue
        v = vertices[ids]
        d = np.eye(3) * 0.00075
        a = surface.signed((v[:, None, :] + d).reshape(-1, 3))
        b = surface.signed((v[:, None, :] - d).reshape(-1, 3))
        grad = (a - b).reshape(-1, 3) / 0.0015
        rows.append(np.einsum("ij,ijk->ik", grad, jac[ids]))
        rhs.append(-allowed[ids] - phi[ids])
    if not rows:
        return np.empty((0, len(jac[0, 0]))), np.empty(0)
    return np.concatenate(rows), np.concatenate(rhs)


def projected_goals(x, metric, J, r, guards, bounds):
    """Small bounded, damped projections with the original image-space metric.

    Solve the regularized least-squares form rather than invert the Gram
    matrix. Retry more damped local steps only after backtracking stalls.
    """
    C, g = guards
    d = len(x)
    # Normalizing by the diagonal handles metres and radians in one solve.
    scale = np.sqrt(np.maximum(np.diag(metric), 1.0e-14))
    B = J / scale
    base = metric / scale[:, None] / scale[None, :]
    damp = max(np.sum(B * B) / len(J), 1.0e-16)
    for mu, prior, anchor in ((0.001, 0.002, 0.0), (0.01, 0.025, 1.0), (0.15, 0.25, 1.0)):
        L = np.linalg.cholesky(base + prior * np.eye(d)).T * np.sqrt(damp * mu)
        A = np.vstack([B, L])
        b = np.r_[J @ x - r, L @ (anchor * scale * x)]
        low, high = bounds[0] * scale, bounds[1] * scale
        # Add violated clearance bounds to the active set. Keep only the
        # strongest new one per iteration to avoid bias from mesh density.
        used = set()
        for _ in range(6):
            z = np.linalg.lstsq(A, b, rcond=1.0e-11)[0]
            if np.any(z < low) or np.any(z > high):
                z = lsq_linear(A, b, bounds=(low, high), method="bvls", tol=1.0e-9, max_iter=50).x
            proposal = z / scale
            if not len(g):
                break
            violation = g - C @ (proposal - x)
            i = int(np.argmax(violation))
            if violation[i] <= 0.0001 or i in used:
                break
            used.add(i)
            A = np.vstack([A, 2.0 * C[i] / scale])
            b = np.r_[b, 2.0 * (C[i] @ x + g[i])]
        yield proposal


def nearby_self_guards(vertices, jac, faces):
    """Linearize relative motion along opposing surface normals.

    These unilateral rows only constrain *additional* closing, so a pre-existing
    collision never requires a new pose change on a non-crossing finger.
    Adjacent faces share vertices and cannot form collision constraints.
    """
    from scipy.spatial import cKDTree

    t = vertices[faces]
    centres = t.mean(axis=1)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if np.sum(n * (centres - centres.mean(0))) < 0:
        n *= -1
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-12)
    a, b = cKDTree(centres).query_pairs(0.008, output_type="ndarray").T
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)
    opposed = dot(n[a], n[b]) < -0.15
    a, b = a[opposed], b[opposed]
    separate = ~(faces[a, :, None] == faces[b, None, :]).any(axis=(1, 2))
    a, b = a[separate], b[separate]
    normal = n[b] - n[a]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-12)
    diff = centres[a] - centres[b]
    gap = dot(diff, normal)
    tangential = dot(diff, diff) - gap**2
    nearby = (gap >= -0.003) & (tangential < 0.0035**2)
    a, b, normal, gap = a[nearby], b[nearby], normal[nearby], gap[nearby]
    # Include one near-active orientation per source face. Only excess
    # closing is penalized, independently of the tessellation of the palm.
    order = np.argsort(np.abs(gap) + np.sqrt(np.maximum(tangential[nearby], 0.0)))
    use = order[np.sort(np.unique(a[order], return_index=True)[1])[:100]]
    fd = jac[faces[a[use]]].mean(1) - jac[faces[b[use]]].mean(1)
    return np.einsum("ij,ijk->ik", normal[use], fd), np.minimum(0.0003 - gap[use], 0.0)


def trust_goals(x, metric, J, r, guards, bounds, jac, delta_v, cap_mm, self_guards=None):
    """Solve for a damped nearest pose with the displacement bound in the solve.

    A plain unconstrained step followed by scaling can waste the allowed motion
    on the wrist. A convex local model of the actual mean per-vertex displacement
    lets articulation compensate instead. Exact nonlinear tests still decide
    every step and final acceptance. SDF and self-collision guards have zero
    cost on inactive constraints.
    """
    from scipy.optimize import minimize

    count = len(jac)
    scale = np.sqrt(np.maximum(np.diag(metric) / count, 1.0e-14))
    B = J * 1.0e3 / scale
    target = 1.0e3 * (J @ x - r)
    z0 = scale * x
    d = jac.reshape(-1, len(x)) * 1.0e3 / scale
    offset = delta_v.reshape(-1) * 1.0e3 - d @ z0
    M = metric / count / scale[:, None] / scale[None, :]
    low, high = bounds[0] * scale, bounds[1] * scale
    C, g = guards
    if self_guards is not None:
        C = np.vstack([C, self_guards[0]])
        g = np.r_[g, self_guards[1]]
    C = C * 1.0e3 / scale
    g = g * 1.0e3 + C @ z0
    penalty = max(np.sum(B * B) / len(B), 1.0e-6)
    # The second, more local linearization is only used after a failed
    # backtracking search at the original damping.
    for mu, step, weight in ((0.001, 0.003, 5.0), (0.02, 0.03, 12.0)):
        Q = B.T @ B + penalty * (mu * M + step * np.eye(len(x)))
        b = B.T @ target + (penalty * step) * z0

        def objective(z):
            qz = Q @ z
            value = float(z @ (0.5 * qz - b))
            grad = qz - b
            violations = np.maximum(0.0, g - C @ z)
            if violations.size:
                value += 0.5 * weight * float(violations @ violations)
                grad -= weight * (violations @ C)
            steps = (offset + d @ z).reshape(-1, 3)
            lengths = np.sqrt(np.einsum("ij,ij->i", steps, steps) + 1.0e-10)
            over = lengths.mean() - cap_mm * 0.985
            if over > 0.0:
                value += 100.0 * over**2
                grad += (200.0 * over / count) * ((steps / lengths[:, None]).ravel() @ d)
            return value, grad

        sol = minimize(
            objective,
            z0,
            method="L-BFGS-B",
            jac=True,
            bounds=list(zip(low, high)),
            options={"maxiter": 60, "ftol": 1.0e-11, "gtol": 1.0e-6},
        )
        if np.isfinite(sol.x).all():
            yield sol.x / scale
    yield from projected_goals(x, metric, J, r, guards, bounds)
