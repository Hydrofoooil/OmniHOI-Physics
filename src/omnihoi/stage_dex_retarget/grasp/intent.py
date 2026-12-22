import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def infer(traj, tool):
    p = traj.object_position
    n = traj.support_plane_normal
    if p.shape[1] < 2:
        return "carry", None
    x = p[:, tool]
    delta = x[:, None] - p
    relative = np.linalg.norm(delta, axis=2)
    proximity = np.quantile(relative, 0.18, axis=0)
    approach = np.minimum(0.14, np.maximum(0.0, relative[0] - proximity))
    distances = proximity - 0.4 * approach
    distances[tool] = np.inf
    j = int(np.argmin(distances))
    xy = np.linalg.norm(np.cross(delta[:, j], n), axis=1)
    finish = max(1, round(0.24 * traj.fps))
    gain = (x - x[0]) @ n
    rotation = Rotation.from_quat(traj.object_quaternion[:, tool], scalar_first=True)
    tilt = (rotation * rotation[0].inv()).apply(n) @ n
    shift = np.linalg.norm(x[-finish:].mean(0) - x[0])
    if shift > 0.09 and np.median(xy[-finish:]) < xy[0] - 0.042:
        if np.mean(gain[-finish:]) > 0.085 and np.mean(gain[-finish:]) > 0.7 * gain.max():
            return "hold", j
        return "place", j
    mesh = trimesh.load(traj.object_mesh_paths[tool], process=False, force="mesh")
    v = np.asarray(mesh.vertices) * traj.object_mesh_scale[tool]
    axes = np.linalg.eigh(np.cov(v.T))[1]
    thin, width, length = np.sort(np.ptp(v @ axes, axis=0))
    if length > 0.27 and length > 4.8 * width and thin < 0.035 and gain.max() < 0.13:
        return "carry", j
    if 1.5 * width < length and width < 0.095 and np.quantile(tilt, 0.08) > 0.39:
        return "stroke", j
    if gain[-1] < -0.09 and length > 1.6 * width:
        return "stroke", j
    if thin < 0.017 and (length > 6 * width or (gain.max() < 0.1 and np.ptp(gain) < 0.12)):
        return "carry", j
    if (
        length < 1.68 * width
        and length > 0.085
        and (thin > 0.055 or width > 0.135)
        and np.quantile(tilt, 0.1) < 0.93
    ):
        return "pour", j
    if width > 0.12 and thin > 0.075 and gain.max() > 0.13:
        return "pour", j
    if length > 1.38 * width or length < 0.085 or xy.min() < width * 0.3:
        return "stroke", j
    return "carry", j
