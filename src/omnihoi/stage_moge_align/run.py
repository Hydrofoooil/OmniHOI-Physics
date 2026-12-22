"""Stage 3 [foho env]: anchored MoGe cloud + object mesh in ONE camera-frame
.glb per sample, so the depth the hand will be registered to can be judged by
eye against the object it is supposed to surround.

Stage 0 provides the depth map and object pose in the same camera frame.

Back-projection uses MoGe's Z along the record camera's K rays, never MoGe's
own xyz point map: MoGe's intrinsics are its own estimate and mixing them in
would silently re-introduce its geometry.

The .glb holds two named groups, both in the OpenCV camera frame, metres:
  moge_points   per-pixel cloud, vertex-coloured from gen.png
  object_mesh   the record's object mesh, vertex-coloured bright green

  python -m omnihoi.stage_moge_align.run --config configs/mine.env

Output: <OUT_ROOT>/3_MoGe_obj_align/<category>/<sample_id>.glb + align_report.csv
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import os

import cv2
import numpy as np

from omnihoi import layout
from omnihoi.camera import backproject_depth
from omnihoi.config import default_hyper_path, load_config, load_hyper
from omnihoi.io import glb_view
from omnihoi.io.cropspec import make_crop
from omnihoi.io.record import load_record
from omnihoi.manifest import load_manifest

OBJ_COLOR = (0.15, 0.95, 0.25)  # object mesh: bright green, unmistakable vs photo colours
STRIDE_IN = 1  # inside the hand+object window: every pixel
STRIDE_OUT = 3  # outside: thinned, it is only spatial context
MAX_DEPTH_FACTOR = 4.0  # drop points beyond 4x the object's depth

REPORT_FIELDS = ["key", "ok", "reason", "depth_source", "n_points"]


def moge_path(cfg, s) -> str:
    """The canonical upstream-anchored depth for one sample."""
    return os.path.join(
        layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, s["category"], s["sample_id"]),
        "moge3.npz",
    )


def _load_moge_npz(path: str) -> dict:
    """Read a Stage 0 depth map. ``z`` is accepted for ``depth`` and a missing
    ``backend`` stamp reads as ``legacy_moge``, so maps written by older
    Stage 0 versions stay readable."""
    data = dict(np.load(path))
    depth = data.get("depth", data.get("z"))
    if depth is None or "normal" not in data or "valid" not in data:
        raise RuntimeError(f"{path}: depth source must contain depth/z, normal, valid")
    backend = str(np.asarray(data.get("backend", np.asarray("legacy_moge"))).item())
    return {
        "depth": np.asarray(depth, np.float32),
        "normal": np.asarray(data["normal"], np.float32),
        "valid": np.asarray(data["valid"], np.uint8),
        "backend": backend,
    }


def load_moge(cfg, s) -> dict:
    """Read the upstream-anchored depth; there is no inference fallback."""
    path = moge_path(cfg, s)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{s['key']}: upstream anchored depth missing: {path}; run Stage 0 "
            "for this frame first with omnihoi.real_video.run"
        )
    return _load_moge_npz(path)


def sample_grid(hw: tuple[int, int], window: np.ndarray) -> np.ndarray:
    """Dense inside the hand+object window, thinned outside."""
    H, W = hw
    keep = np.zeros((H, W), bool)
    keep[::STRIDE_OUT, ::STRIDE_OUT] = True
    keep[::STRIDE_IN, ::STRIDE_IN] |= window
    return keep


def write_glb(path: str, pts: np.ndarray, rgb: np.ndarray, obj_v: np.ndarray, obj_f: np.ndarray) -> None:
    """The cloud and the object as two named groups in the viewer frame.

    Points carry the photo colour they were sampled from; the mesh carries one
    flat green. Negate Y and Z to return to the OpenCV camera frame; the pair
    is a rotation, so chirality is intact.
    """
    glb_view.write_scene(
        path,
        [
            glb_view.cloud_part("moge_points", pts, rgb),
            glb_view.mesh_part("object_mesh", obj_v, obj_f, OBJ_COLOR),
        ],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--hyper", default=default_hyper_path())
    ap.add_argument("--sample", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--force",
        action="store_true",
        help="accepted for orchestrator compatibility; Stage 3 "
        "always rebuilds its GLB from the upstream depth",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    hyper = load_hyper(args.hyper)
    samples = load_manifest(cfg.manifest_path, sample_key=args.sample)
    root = layout.stage_root(cfg.out_root, layout.STAGE_MOGE_ALIGN)
    os.makedirs(root, exist_ok=True)

    from omnihoi.utils.sys_paths import setup_foho_third_party

    setup_foho_third_party(cfg.foho_root)
    from omnihoi.stage_targets.object_render import load_object_cam, project_object_bbox, render_object

    report_path = os.path.join(root, "align_report.csv")
    rows = []
    for s in samples:
        key = s["key"]
        depth_path = moge_path(cfg, s)
        if not os.path.exists(depth_path):
            print(f"SKIP {key}: upstream anchored depth missing ({depth_path})", flush=True)
            rows.append(
                {
                    "key": key,
                    "ok": False,
                    "reason": "missing_upstream_depth",
                    "depth_source": "",
                    "n_points": 0,
                }
            )
            continue
        moge = _load_moge_npz(depth_path)
        rec = load_record(s["record_json"])
        H, W = rec.camera.height, rec.camera.width
        w = dict(np.load(layout.wilor_npz(cfg.out_root, s["category"], s["sample_id"]), allow_pickle=True))
        D_O, M_o = render_object(rec, rec.camera.K, (H, W), args.device)
        M_o = M_o.astype(bool)

        # dense sampling window: object bbox + every detected hand box
        boxes = [project_object_bbox(rec)] + [
            w["det_bbox"][i].astype(np.float64) for i in range(int(w["n_hands"]))
        ]
        spec = make_crop(np.stack(boxes), W, H, hyper["crop"]["margin_frac"], hyper["crop"]["target_size"])
        window = np.zeros((H, W), bool)
        window[spec.y0 : spec.y0 + spec.h, spec.x0 : spec.x0 + spec.w] = True

        z = moge["depth"].astype(np.float64)  # s = 1, t = 0
        obj_z = float(np.median(D_O[M_o & np.isfinite(D_O)])) if M_o.any() else 1.0
        keep = (
            sample_grid((H, W), window)
            & (moge["valid"] > 0)
            & np.isfinite(z)
            & (z > 0)
            & (z < MAX_DEPTH_FACTOR * obj_z)
        )

        vs, us = np.nonzero(keep)
        pts = backproject_depth(rec.camera.K, np.stack([us, vs], axis=1).astype(np.float64), z[keep])
        img = cv2.imread(s["gen_png"])
        rgb = img[vs, us][:, ::-1].astype(np.float64) / 255.0
        obj_v, obj_f = load_object_cam(rec)

        out_path = layout.sample_file(
            cfg.out_root, layout.STAGE_MOGE_ALIGN, s["category"], s["sample_id"], glb_view.GLB_SUFFIX
        )
        write_glb(out_path, pts, rgb, obj_v, obj_f)
        rows.append(
            {
                "key": key,
                "ok": True,
                "reason": "upstream_depth",
                "depth_source": moge["backend"],
                "n_points": int(len(pts)),
            }
        )
        print(f"ok {key}: {len(pts)} pts + {len(obj_v)} obj verts  depth={moge['backend']}", flush=True)

    refreshed = {row["key"] for row in rows}
    lock_path = report_path + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.sample and os.path.exists(report_path):
            with open(report_path, newline="") as f:
                current_rows = list(csv.DictReader(f))
            rows = [row for row in current_rows if row.get("key") not in refreshed] + rows
        rows.sort(key=lambda row: row.get("key", ""))
        temporary = report_path + f".tmp.{os.getpid()}"
        try:
            with open(temporary, "w", newline="") as f:
                wtr = csv.DictWriter(f, fieldnames=REPORT_FIELDS, extrasaction="ignore")
                wtr.writeheader()
                wtr.writerows(rows)
            os.replace(temporary, report_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        fcntl.flock(lock, fcntl.LOCK_UN)
    n_ok = sum(1 for row in rows if row.get("ok") in (True, "True"))
    print(f"\n{n_ok}/{len(rows)} samples exported -> {root}")


if __name__ == "__main__":
    main()
