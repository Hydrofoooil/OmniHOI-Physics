"""Sequence-level SAM 3.1 object masks with stable identities [foho env].

Runs once per sampled video, after the per-frame hand masks and before the object registration. Every
object of the task's scene record is grounded on the first sampled frame -- by its own ``prompt_text``
(``record_text_object_prompts``) or, for an object no wording finds, by the ``prompt_points_xy`` clicks
the record carries -- and SAM 3.1 then propagates all objects through the sampled frames as ONE
multi-object video.  Identity therefore comes from the tracker's memory, not from a per-frame text
re-selection: a cup that is lifted, carried and put down keeps its number.  An object SAM loses under
occlusion and never re-finds is re-anchored: the object texts are detected on that frame and the
instance at the object's last good location that no other object claims becomes a new prompt.

Per frame:  0_real_capture/real/<frame>/object_mask_<number>.png (0/255)
            0_real_capture/real/<frame>/object_masks.json
Sequence:   <OUT_ROOT>/object_mask_tracking.json

  PYTHONPATH=src python -m omnihoi.stage_real_capture.mask_video_track \\
      --config <env> [--sample frame_000010]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import cv2
import numpy as np

from omnihoi import layout
from omnihoi.config import default_hyper_path, load_config, load_hyper

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCHEMA_VERSION = 1


def file_stat(path: str) -> list[int]:
    stat = os.stat(path)
    return [stat.st_mtime_ns, stat.st_size]


def interior_points(mask: np.ndarray, count: int) -> np.ndarray:
    """(count,2) xy points well inside `mask`: the deepest interior point and
    points along the principal axis that stay inside."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    deepest = np.unravel_index(int(np.argmax(dist)), dist.shape)
    points = [(float(deepest[1]), float(deepest[0]))]
    if count > 1 and len(xs) > 8:
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        centre = pts.mean(axis=0)
        cov = np.cov((pts - centre).T)
        axis = np.linalg.eigh(cov)[1][:, -1]
        proj = (pts - centre) @ axis
        lo, hi = float(np.quantile(proj, 0.05)), float(np.quantile(proj, 0.95))
        for frac in np.linspace(0.35, -0.35, count - 1):
            target = centre + axis * (lo + (hi - lo) * (0.5 + frac))
            # snap to the nearest mask pixel with a comfortable interior depth
            d = np.linalg.norm(pts - target, axis=1)
            depth_here = dist[ys, xs]
            ok = depth_here >= max(2.0, 0.4 * float(dist.max()))
            if ok.any():
                idx = int(np.argmin(np.where(ok, d, np.inf)))
            else:
                idx = int(np.argmin(d))
            points.append((float(xs[idx]), float(ys[idx])))
    return np.asarray(points, np.float32)


def extension_point(mask: np.ndarray, points: list) -> list[float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 8 or not points:
        return None
    pixels = np.column_stack((xs, ys)).astype(np.float64)
    axis = np.linalg.eigh(np.cov(pixels.T))[1][:, -1]
    projection = pixels @ axis
    seeds = np.asarray(points) @ axis
    lo, hi = np.quantile(projection, (0.05, 0.95))
    if np.ptp(seeds) >= 0.5 * (hi - lo):
        return None
    gap = np.maximum(seeds.min() - projection, projection - seeds.max())
    depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    index = int(np.argmax(gap * depth[ys, xs]))
    if gap[index] < 0.2 * (hi - lo):
        return None
    return pixels[index].tolist()


def reachable_instances(instances, folder, min_area):
    pairs = [(m.astype(bool), float(score)) for m, score in instances if m.sum() >= min_area]
    if folder is None or len(pairs) < 2:
        return pairs
    path = os.path.join(folder, "moge3_raw.npz")
    if not os.path.isfile(path):
        return pairs
    with np.load(path) as data:
        depth = data["z"]
        valid = data["valid"].astype(bool) & np.isfinite(depth) & (depth > 0)

    def median(mask):
        if mask.shape != depth.shape:
            return None
        z = depth[mask & valid]
        return float(np.median(z)) if len(z) >= 64 else None

    hands = []
    for name in sorted(os.listdir(folder)):
        if name.startswith("hand_mask_") and name.endswith(".png"):
            mask = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
            if mask is not None and (distance := median(mask > 0)) is not None:
                hands.append(distance)
    if not hands:
        return pairs
    lower, upper = min(hands) * 0.55, max(hands) * 1.65
    near = [pair for pair in pairs if (d := median(pair[0])) is not None and lower <= d <= upper]
    return near or pairs


def ground_region(sam, image, points, text, min_area):
    import torch

    from omnihoi.stage_real_capture.mask_text import _object_detection_gates
    from omnihoi.stage_targets.hand_mask import sam3_encode

    size = np.array(image.shape[:2][::-1], dtype=np.float32)
    seeds = points / size
    if np.any((seeds < 0) | (seeds >= 1)):
        raise ValueError(f"Point outside frame for object {text}")
    sam3_encode(sam, image)
    with torch.inference_mode(), sam.autocast():
        _, result = sam.model.add_prompt(
            inference_state=sam.state,
            frame_idx=0,
            points=torch.as_tensor(seeds, dtype=torch.float32),
            point_labels=torch.ones(len(points), dtype=torch.int32),
            obj_id=0,
            rel_coordinates=True,
        )
    if not len(result["out_boxes_xywh"]):
        return None
    proposal = np.asarray(result["out_binary_masks"][0], bool)
    box = np.asarray(result["out_boxes_xywh"][0]) * np.tile(size, 2)
    start, extent = box[:2], box[2:]
    pad = max(24.0, 1.4 * max(extent))
    for margin in (None, pad):
        low, high = np.zeros(2, int), size.astype(int)
        if margin is not None:
            low = np.maximum(low, np.floor(start - margin).astype(int))
            high = np.minimum(high, np.ceil(start + extent + margin).astype(int))
        region = np.s_[low[1] : high[1], low[0] : high[0]]
        prompt = np.r_[start - low, extent] / np.tile(high - low, 2)
        sam3_encode(sam, image[region])
        with torch.inference_mode(), sam.autocast(), _object_detection_gates(sam, 0.1):
            _, result = sam.model.add_prompt(
                inference_state=sam.state,
                frame_idx=0,
                text_str=text,
                boxes_xywh=[np.clip(prompt, 0.0, 1.0).tolist()],
                box_labels=[1],
                output_prob_thresh=0.1,
            )
        matches = []
        for mask, score in zip(result["out_binary_masks"], result["out_probs"]):
            area = int(mask.sum())
            if area < min_area:
                continue
            overlap = mask_iou(proposal[region], np.asarray(mask, bool))
            if overlap < 0.3:
                continue
            distance = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
            x, y = (points.round().astype(int) - low).T
            valid = (x >= 0) & (y >= 0) & (x < distance.shape[1]) & (y < distance.shape[0])
            valid[valid] = distance[y[valid], x[valid]] <= max(2.0, 0.008 * min(size))
            if valid.mean() > 0.5:
                matches.append((overlap * float(score), points[valid], area, float(score)))
        if matches:
            return max(matches, key=lambda row: row[0])[1:]
    return None


def record_text_object_prompts(
    sam, image_bgr, scene: dict, points_per_object: int, min_area_px: int, folder=None
) -> tuple[list[dict], dict[str, np.ndarray]]:
    from omnihoi.stage_real_capture.mask_text import (
        OBJECT_DETECTION_THRESH,
        _object_detection_gates,
        run_text,
    )
    from omnihoi.stage_targets.hand_mask import sam3_encode

    sam3_encode(sam, image_bgr)
    prompts = []
    claimed: list[np.ndarray] = []
    placed = list(scene.get("placed_objects") or [])
    with _object_detection_gates(sam, OBJECT_DETECTION_THRESH):
        for index, item in enumerate(placed):
            if item.get("prompt_points_xy"):
                continue
            number = str(item.get("number") or index)
            text = str(item["prompt_text"])
            masks, _, scores = run_text(sam, text, thresh=OBJECT_DETECTION_THRESH)
            pick = str(item.get("prompt_pick") or "largest")
            if pick not in ("largest", "smallest", "score"):
                raise RuntimeError(
                    f"object {number}: prompt_pick must be largest|smallest|score, got {pick!r}"
                )
            best = None
            available = [
                (mask, score)
                for mask, score in zip(masks, scores)
                if not any(mask_iou(mask.astype(bool), other) > 0.5 for other in claimed)
            ]
            depth_folder = None if item.get("prompt_pick") else folder
            for mask, score in reachable_instances(available, depth_folder, min_area_px):
                if best is None:
                    best = (mask, float(score))
                elif pick == "largest":
                    if int(mask.sum()) > int(best[0].sum()):
                        best = (mask, float(score))
                elif pick == "smallest":
                    if int(mask.sum()) < int(best[0].sum()):
                        best = (mask, float(score))
                elif float(score) > best[1]:
                    best = (mask, float(score))
            if best is None:
                raise RuntimeError(
                    f"object {number}: text prompt {text!r} found no instance on the first sampled frame"
                )
            mask, score = best
            claimed.append(mask)
            pts = interior_points(mask, points_per_object)
            if len(pts) == 0:
                raise RuntimeError(f"object {number}: empty text mask")
            prompts.append(
                {
                    "obj_id": index,
                    "number": number,
                    "geometry_name": str(item.get("geometry_name", "")),
                    "mesh_path": os.path.realpath(str(item["mesh"])),
                    "prompt_source": f"record_text:{text}",
                    "prompt_pick": pick,
                    "points_xy": pts.tolist(),
                    "silhouette_area_px": int(mask.sum()),
                    "silhouette": mask,
                    "text_score": score,
                }
            )
    groups = {}
    for prompt in prompts:
        item = placed[prompt["obj_id"]]
        if not item.get("prompt_pick"):
            key = (item.get("role"), item["prompt_text"])
            groups.setdefault(key, []).append(prompt)
    for group in groups.values():
        if len(group) < 2:
            continue
        fields = ("points_xy", "silhouette_area_px", "text_score", "silhouette")
        detections = [{key: prompt[key] for key in fields} for prompt in group]
        detections.sort(key=lambda det: tuple(np.mean(det["points_xy"], axis=0)[::-1]))
        for prompt, detection in zip(group, detections):
            prompt.update(detection)
    for index, item in enumerate(placed):
        if not item.get("prompt_points_xy"):
            continue
        text = str(item.get("prompt_text") or "")
        points = np.asarray(item["prompt_points_xy"], np.float32).reshape(-1, 2)
        area, confidence = 0, None
        source = "record_click"
        if text:
            with _object_detection_gates(sam, OBJECT_DETECTION_THRESH):
                masks, _, scores = run_text(sam, text, thresh=OBJECT_DETECTION_THRESH)
            x, y = points.round().astype(int).T
            for mask, score in sorted(zip(masks, scores), key=lambda pair: -float(pair[1])):
                if not ((0 <= x) & (x < mask.shape[1]) & (0 <= y) & (y < mask.shape[0])).all():
                    raise ValueError(f"Point outside frame for object {text}")
                hit = mask[y, x]
                if hit.mean() > 0.5 and mask.sum() >= min_area_px:
                    points = points[hit]
                    area, confidence = int(mask.sum()), float(score)
                    source = "record_text_click"
                    break
            if not area:
                match = ground_region(sam, image_bgr, points, text, min_area_px)
                sam3_encode(sam, image_bgr)
                if match is not None:
                    points, area, confidence = match
                    source = "record_text_box"
        prompts.append(
            {
                "obj_id": index,
                "number": str(item.get("number") or index),
                "geometry_name": str(item.get("geometry_name", "")),
                "mesh_path": os.path.realpath(str(item["mesh"])),
                "prompt_source": f"{source}:{text}",
                "prompt_pick": "click",
                "points_xy": points.tolist(),
                "silhouette_area_px": area,
                "text_score": confidence,
            }
        )
    if not prompts:
        raise RuntimeError("simulation record has no placed_objects")
    prompts.sort(key=lambda prompt: int(prompt["obj_id"]))
    silhouettes = {p["number"]: p.pop("silhouette") for p in prompts if "silhouette" in p}
    return prompts, silhouettes


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    return inter / max(int((a | b).sum()), 1)


def find_reanchor(
    sam,
    image_bgr,
    candidates: list[str],
    lost: dict,
    others: list[np.ndarray],
    min_overlap: float,
    max_other_iou: float,
    min_area_px: int,
):
    """Text-detect the object class on one frame and return the instance that
    re-finds a lost object at its last good location, or None.

    `lost` maps obj_id -> last good mask. The static assumption (an object
    lost under occlusion is where it was last seen) is checked against the
    detector, not assumed: the instance must overlap the last good mask by
    `min_overlap` and must not already belong to another tracked object.
    """
    from omnihoi.stage_real_capture.mask_text import run_text
    from omnihoi.stage_targets.hand_mask import sam3_encode

    sam3_encode(sam, image_bgr)
    # every candidate class is detected (a scene may hold a tool AND a target
    # of different classes); near-duplicate instances across prompts are merged
    instances = []
    for prompt in candidates:
        masks, _, scores = run_text(sam, prompt)
        for mask, score in zip(masks, scores):
            mask = mask.astype(bool)
            if int(mask.sum()) < min_area_px:
                continue
            if any(mask_iou(mask, m) > 0.5 for m, _, _ in instances):
                continue
            instances.append((mask, float(score), prompt))
    found = {}
    for obj_id, last_mask in lost.items():
        best = None
        for mask, score, prompt in instances:
            overlap = int((mask & last_mask).sum()) / max(int(last_mask.sum()), 1)
            if overlap < min_overlap:
                continue
            if any(mask_iou(mask, o) > max_other_iou for o in others):
                continue
            if best is None or score > best[1]:
                best = (mask, score, prompt, overlap)
        if best is not None:
            found[obj_id] = best
    return found


def track_single(sam, images, prompt, start, hw, fraction):
    import torch

    state = sam.model.init_state(resource_path=images, async_loading_frames=False)
    points = np.asarray(prompt["points_xy"], np.float32)
    sam.model.add_prompt(
        inference_state=state,
        frame_idx=start,
        points=torch.as_tensor(points / np.asarray(hw[::-1], np.float32)),
        point_labels=torch.ones(len(points), dtype=torch.int32),
        obj_id=0,
        rel_coordinates=True,
    )
    tracks = {}
    for idx, out in sam.model.propagate_in_video(
        state, start_frame_idx=start, max_frame_num_to_track=None, reverse=False
    ):
        if out is None or not len(out.get("out_obj_ids", [])):
            continue
        mask = np.asarray(out["out_binary_masks"], bool).reshape(-1, *hw)[0]
        score = float(np.asarray(out.get("out_probs", [1.0])).reshape(-1)[0])
        tracks[int(idx)] = mask, score
    if start not in tracks:
        return {}
    first = tracks[start][0]
    x, y = np.rint(points).astype(int).T
    area = int(prompt["silhouette_area_px"])
    if not fraction * area <= first.sum() <= area / fraction or first[y, x].mean() <= 0.5:
        return {}
    return tracks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", default=None, help="single sampled frame_id: prompt only, no propagation")
    ap.add_argument("--hyper", default=default_hyper_path())
    args = ap.parse_args()

    cfg = load_config(args.config)
    track_cfg = load_hyper(args.hyper).get("object_track") or {}
    points_per_object = int(track_cfg.get("prompt_points_per_object", 3))
    min_area_px = int(track_cfg.get("text_min_area_px", 200))
    lost_frac = float(track_cfg.get("reanchor_lost_area_frac", 0.3))
    reanchor_overlap = float(track_cfg.get("reanchor_min_overlap", 0.5))
    reanchor_other_iou = float(track_cfg.get("reanchor_max_other_iou", 0.3))
    max_reanchor_passes = int(track_cfg.get("reanchor_max_passes", 8))

    resolved = json.load(open(os.path.join(cfg.out_root, "scene_input_resolved.json")))
    frames = list(resolved.get("frames", [])) + [
        {"frame_id": fid}
        for fid in resolved.get("object_only_frames", [])
        if not any(str(f["frame_id"]) == str(fid) for f in resolved.get("frames", []))
    ]
    frames.sort(key=lambda f: int(str(f["frame_id"]).split("_")[-1]))
    if args.sample:
        frames = [f for f in frames if str(f["frame_id"]) == args.sample]
        if not frames:
            raise ValueError(f"sample not in resolved input: {args.sample}")
    if not frames:
        raise RuntimeError("no sampled frames")
    frame_ids = [str(f["frame_id"]) for f in frames]

    first_prompt = json.load(open(os.path.join(cfg.realimage_root, frame_ids[0], "prompt.json")))
    candidates = list(first_prompt["object_candidates"])
    scene_path = first_prompt["simulation_record_json"]
    scene = json.load(open(scene_path))
    placed = list(scene.get("placed_objects") or [])
    if not placed or not all(item.get("prompt_text") or item.get("prompt_points_xy") for item in placed):
        raise ValueError(f"{scene_path}: every placed object needs prompt_text or prompt_points_xy")

    from PIL import Image
    import torch
    from omnihoi.stage_targets.hand_mask import build_sam3

    images = []
    image_paths = []
    for fid in frame_ids:
        path = os.path.join(cfg.realimage_root, fid, "gen.png")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        image_paths.append(path)
        images.append(Image.open(path).convert("RGB"))
    hw = (images[0].height, images[0].width)

    sam = build_sam3(cfg.sam3_root, "cuda", cfg.sam3_checkpoint)
    prompt_index = 0
    prompts, silhouettes = record_text_object_prompts(
        sam,
        cv2.imread(image_paths[0]),
        scene,
        points_per_object,
        min_area_px,
        layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", frame_ids[0]),
    )

    reanchors: list[dict] = []
    number_by_id = {int(p["obj_id"]): p["number"] for p in prompts}
    id_by_number = {p["number"]: int(p["obj_id"]) for p in prompts}
    next_id = max(number_by_id) + 1
    with torch.inference_mode(), sam.autocast():
        state = sam.model.init_state(resource_path=images, async_loading_frames=False)
        outputs0 = None
        # SAM 3.1's multi-frame state interprets absolute pixel prompts in
        # its own resolution; relative [0, 1] coordinates are exact.
        rel = np.array([hw[1], hw[0]], np.float32)
        for p in prompts:
            pts = np.asarray(p["points_xy"], np.float32) / rel
            _, outputs0 = sam.model.add_prompt(
                inference_state=state,
                frame_idx=prompt_index,
                points=torch.as_tensor(pts, dtype=torch.float32),
                point_labels=torch.ones(len(pts), dtype=torch.int32),
                obj_id=int(p["obj_id"]),
                rel_coordinates=True,
            )
        per_frame: dict[int, dict] = {}

        def store(frame_idx: int, out) -> None:
            ids = np.asarray(out["out_obj_ids"]).reshape(-1)
            masks = np.asarray(out["out_binary_masks"]).astype(bool)
            if masks.ndim == 2:
                masks = masks[None]
            probs = np.asarray(out.get("out_probs", np.ones(len(ids)))).reshape(-1)
            row = per_frame.setdefault(int(frame_idx), {})
            row.clear()
            for k, i in enumerate(ids):
                number = number_by_id.get(int(i))
                if number is None:
                    continue
                row[number] = (masks[k], float(probs[k]) if k < len(probs) else 1.0)

        store(prompt_index, outputs0)

        def propagate(start: int, reverse: bool = False) -> None:
            for frame_idx, out in sam.model.propagate_in_video(
                state, start_frame_idx=start, max_frame_num_to_track=None, reverse=reverse
            ):
                if out is None or "out_obj_ids" not in out:
                    continue
                store(frame_idx, out)

        if len(frames) > 1:
            propagate(prompt_index)
            if prompt_index > 0:
                propagate(prompt_index, reverse=True)
            # Re-anchor objects that SAM lost under occlusion and never re-found:
            # the object-class text detector must re-find an instance at the last
            # good location that no other tracked object claims. The prompt is
            # added at that frame and propagation resumes from there.
            for _ in range(max_reanchor_passes):
                missing = [i for i in range(len(frame_ids)) if i not in per_frame]
                if missing:
                    raise RuntimeError(f"SAM 3.1 propagation returned no output for {missing}")
                reference = {p["number"]: None for p in prompts}
                nominal = {}
                for number in reference:
                    areas = [
                        int(per_frame[i].get(number, (np.zeros(hw, bool), 0.0))[0].sum())
                        for i in range(len(frame_ids))
                    ]
                    nominal[number] = float(np.median([a for a in areas if a > 0] or [0]))
                # a number re-anchored at frame r may only be re-anchored again
                # after it has been seen at nominal size at some frame > r
                last_reanchor = {}
                for r in reanchors:
                    last_reanchor[r["number"]] = max(
                        last_reanchor.get(r["number"], -1), frame_ids.index(r["frame_id"])
                    )
                event = None
                for i in range(1, len(frame_ids)):
                    lost = {}
                    others = []
                    for number in reference:
                        mask = per_frame[i].get(number, (np.zeros(hw, bool), 0.0))[0]
                        area = int(mask.sum())
                        if area >= lost_frac * nominal[number] and nominal[number] > 0:
                            reference[number] = mask
                            others.append(mask)
                            if last_reanchor.get(number, -1) < i:
                                last_reanchor.pop(number, None)
                        elif reference[number] is not None and number not in last_reanchor:
                            lost[number] = reference[number]
                    if not lost:
                        continue
                    found = find_reanchor(
                        sam,
                        cv2.imread(image_paths[i]),
                        candidates,
                        lost,
                        others,
                        reanchor_overlap,
                        reanchor_other_iou,
                        min_area_px,
                    )
                    if found:
                        event = (i, found)
                        break
                if event is None:
                    break
                i, found = event
                for number, (mask, score, prompt, overlap) in found.items():
                    # The multiplex model cannot refine an existing object at a
                    # later frame, so the lost object is retired and re-created
                    # under a fresh obj_id that keeps the same number.
                    old_id = id_by_number[number]
                    try:
                        sam.model.remove_object(state, old_id, frame_idx=i)
                    except Exception as exc:  # already gone: keep going
                        print(f"[mask_video_track] remove_object({old_id}) -> {exc}", flush=True)
                    new_id = next_id
                    next_id += 1
                    number_by_id[new_id] = number
                    id_by_number[number] = new_id
                    pts = interior_points(mask, points_per_object) / rel
                    sam.model.add_prompt(
                        inference_state=state,
                        frame_idx=i,
                        points=torch.as_tensor(pts, dtype=torch.float32),
                        point_labels=torch.ones(len(pts), dtype=torch.int32),
                        obj_id=new_id,
                        rel_coordinates=True,
                    )
                    reanchors.append(
                        {
                            "frame_id": frame_ids[i],
                            "obj_id": new_id,
                            "retired_obj_id": old_id,
                            "number": number,
                            "text_score": score,
                            "prompt": prompt,
                            "overlap": round(overlap, 3),
                        }
                    )
                    print(
                        f"[mask_video_track] re-anchor {number} at {frame_ids[i]} "
                        f"(text {prompt!r} score {score:.2f}, overlap {overlap:.2f})",
                        flush=True,
                    )
                propagate(i)

            for prompt in prompts:
                number = prompt["number"]
                area = int(prompt["silhouette_area_px"])
                if area < min_area_px:
                    continue
                peak = max(
                    (int(row[number][0].sum()) for row in per_frame.values() if number in row), default=0
                )
                if peak < min(min_area_px, lost_frac * area):
                    recovered = track_single(sam, images, prompt, prompt_index, hw, lost_frac)
                else:
                    reference = silhouettes.get(number)
                    initial = per_frame[prompt_index].get(number)
                    if reference is None or initial is None or initial[0].sum() >= 0.8 * area:
                        continue
                    point = extension_point(reference, prompt["points_xy"])
                    if point is None:
                        continue
                    trial = dict(prompt, points_xy=[*prompt["points_xy"], point])
                    recovered = track_single(sam, images, trial, prompt_index, hw, lost_frac)
                    if prompt_index not in recovered:
                        continue
                    overlap = mask_iou(recovered[prompt_index][0], reference)
                    if overlap <= max(0.8, mask_iou(initial[0], reference)):
                        continue
                    prompt["points_xy"] = trial["points_xy"]
                for idx, (mask, score) in recovered.items():
                    row = per_frame[idx]
                    size = mask.sum()
                    for other, (prior, confidence) in row.items():
                        if other == number or not np.any(mask & prior):
                            continue
                        if prior.sum() < size:
                            mask = mask & ~prior
                        else:
                            row[other] = prior & ~mask, confidence
                    row[number] = mask, score

    missing = [frame_ids[i] for i in range(len(frame_ids)) if i not in per_frame]
    if missing:
        raise RuntimeError(f"SAM 3.1 propagation returned no output for {missing}")

    provenance = dict(sam.provenance)
    rows = []
    for i, fid in enumerate(frame_ids):
        out_dir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", fid)
        os.makedirs(out_dir, exist_ok=True)
        for name in os.listdir(out_dir):
            if name.startswith("object_mask_") and name.endswith(".png"):
                os.remove(os.path.join(out_dir, name))
        objects = []
        for p in prompts:
            mask, score = per_frame[i].get(p["number"], (np.zeros(hw, bool), 0.0))
            mask = np.asarray(mask, bool)
            if mask.shape != tuple(hw):
                raise RuntimeError(f"{fid}: mask shape {mask.shape} != {hw}")
            path = os.path.join(out_dir, f"object_mask_{p['number']}.png")
            cv2.imwrite(path, mask.astype(np.uint8) * 255)
            ys, xs = np.nonzero(mask)
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
            objects.append(
                {
                    "obj_id": int(p["obj_id"]),
                    "number": p["number"],
                    "geometry_name": p["geometry_name"],
                    "mesh_path": p["mesh_path"],
                    "mask_png": path,
                    "area_px": int(mask.sum()),
                    "bbox_xyxy": box,
                    "score": float(score),
                    "centroid_xy": ([float(xs.mean()), float(ys.mean())] if len(xs) else None),
                }
            )
        report = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": fid,
            "sequence_index": i,
            "prompt_frame_id": frame_ids[prompt_index],
            "objects": objects,
            "provenance": {
                **provenance,
                "image": file_stat(image_paths[i]),
                "image_sha256": hashlib.sha256(open(image_paths[i], "rb").read()).hexdigest(),
            },
        }
        path = os.path.join(out_dir, "object_masks.json")
        with open(path + ".tmp", "w") as f:
            json.dump(report, f, indent=2)
        os.replace(path + ".tmp", path)
        rows.append(
            {
                "frame_id": fid,
                "areas": {o["number"]: o["area_px"] for o in objects},
                "scores": {o["number"]: round(o["score"], 3) for o in objects},
            }
        )
        print(
            f"[mask_video_track] {fid}: " + " ".join(f"{o['number']}={o['area_px']}" for o in objects),
            flush=True,
        )

    if not args.sample:
        marker = {
            "schema_version": SCHEMA_VERSION,
            "sequence_id": resolved.get("sequence_id"),
            "prompt_frame_id": frame_ids[prompt_index],
            "objects": [{k: v for k, v in p.items()} for p in prompts],
            "reanchors": reanchors,
            "frames": rows,
            "provenance": {
                **provenance,
                "simulation_record_json": scene_path,
                "simulation_record": file_stat(scene_path),
            },
        }
        path = os.path.join(cfg.out_root, "object_mask_tracking.json")
        with open(path + ".tmp", "w") as f:
            json.dump(marker, f, indent=2)
        os.replace(path + ".tmp", path)
    print(f"[mask_video_track] {len(frame_ids)} frames x {len(prompts)} objects", flush=True)


if __name__ == "__main__":
    main()
