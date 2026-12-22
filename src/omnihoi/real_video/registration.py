from __future__ import annotations

import json

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def mask_points(root, frame, number):
    from PIL import Image

    folder = root / "0_real_capture" / "real" / frame["frame_id"]
    mask = folder / f"object_mask_{number}.png"
    depth = folder / "moge3.npz"
    record = folder / "objects_fp.json"
    if not all(p.is_file() for p in (mask, depth, record)):
        return None
    with Image.open(mask) as im:
        visible = np.asarray(im.convert("L")) > 0
    with np.load(depth) as data:
        valid = data["valid"].astype(bool)
        if visible.shape != valid.shape:
            return None
        y, x = np.nonzero(valid & visible)
        if len(x) < 80:
            return None
        at = np.linspace(0, len(x) - 1, min(768, len(x)), dtype=int)
        points = data["points"][y[at], x[at]]
    points = points[np.isfinite(points).all(1)]
    if len(points) < 40:
        return None
    scale = json.loads(record.read_text()).get("unit_metric_scale", 1.0)
    transform = frame["sim3_cam_to_world"]
    return (scale * transform["scale"]) * points @ np.asarray(transform["R"]).T + transform["t"]


def registrations(root, number, observations, mesh, min_iou, primary):
    iou = np.array([float(row["objects"][number].get("iou", 0.0)) for _, row in observations])
    poses = np.stack([row["objects"][number]["pose_world"] for _, row in observations])
    pos = poses[:, :3, 3]
    center = np.median(pos, axis=0)
    dist = np.linalg.norm(pos - center, axis=1)
    usable = np.isfinite(poses).all((1, 2)) & np.isfinite(iou)
    strong = usable & (iou >= min_iou)
    poor = strong.sum() < max(2, len(iou) * 0.3)
    if not usable.any():
        raise ValueError(f"No finite registration for {number}")
    if not poor:
        return [v for v, keep in zip(observations, strong) if keep], False
    ratio = np.median([r["objects"][number]["mesh_size_ratio"] for _, r in observations])
    cloud = trimesh.sample.sample_surface(mesh, 3000, seed=0)[0] * ratio
    tree = cKDTree(cloud)
    confidence = np.zeros(len(iou))
    for i in np.flatnonzero(usable):
        points = mask_points(root, observations[i][1], number)
        if points is None:
            continue
        local = (points - pos[i]) @ poses[i, :3, :3]
        residual = np.median(tree.query(local)[0])
        confidence[i] = np.exp(-residual / 0.028)
    score = 0.62 * iou + 0.38 * confidence
    keep = usable & (score >= max(0.16, 0.52 * np.quantile(score[usable], 0.90)))
    if keep.sum() < 2:
        keep = usable & (score >= np.quantile(score[usable], 0.65))
    stationary = not primary and np.quantile(dist[usable], 0.8) < 0.06 and np.ptp(pos[usable, 2]) < 0.025
    return [v for v, ok in zip(observations, keep) if ok], bool(stationary)
