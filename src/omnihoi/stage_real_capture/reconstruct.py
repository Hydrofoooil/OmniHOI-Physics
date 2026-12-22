"""Single-image branch (sam3d env): SAM 3D Objects reconstructs the object.

Use the image and object mask to reconstruct a mesh for pose estimation.

Input:  <REALIMAGE_ROOT>/<sample_id>/gen.png
        <OUT_ROOT>/0_real_capture/real/<sample_id>/{mask.png, moge3.npz}
Output: pose.json (translation/rotation/scale l2c in both PyTorch3D and OpenCV
        conventions, true-K intrinsics, image size, geometry_backend)
        mesh.{glb,obj} or splat.ply, depth_moge.npz for FoundationPose,
        reconstruct_provenance.json (repo commit, tag, seed, checkpoints)

The canonical anchored depth is handed in as an explicit pointmap so SAM3D,
FoundationPose and Stage 3/4 share one metric camera frame.  SAM3D predicts in
the PyTorch3D camera convention (+x left, +y up, +z forward); pose.json also
stores the OpenCV convention the numbered stages use.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch

BACKEND = "sam3d_objects"


def load_inference(config_path):
    from inference import Inference

    cache = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main", "hubconf.py")
    if not os.path.isfile(cache):
        return Inference(config_path, compile=False)

    load = torch.hub.load

    def cached_load(repo_or_dir, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2" and kwargs.get("source", "github") == "github":
            repo_or_dir += ":main"
        return load(repo_or_dir, *args, **kwargs)

    torch.hub.load = cached_load
    try:
        return Inference(config_path, compile=False)
    finally:
        torch.hub.load = load


def run_one(
    cfg,
    sample_id: str,
    shared: dict | None = None,
    object_number: str | None = None,
    depth_npz: str | None = None,
) -> None:
    """One sample; ``shared`` holds the SAM3D Inference loaded once.

    For multiple objects, each mask and output directory is keyed by the object number.
    The depth map supplies the point cloud in the sequence coordinate frame."""
    from omnihoi import layout
    from omnihoi.stage_real_capture.sparse import ordered_convolutions

    seed = int(cfg.sam3d_seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    repo = os.path.realpath(cfg.sam3d_repo)
    if not os.path.isdir(repo):
        raise FileNotFoundError(f"SAM3D_REPO missing: {repo}")

    os.environ.setdefault("LIDRA_SKIP_INIT", "true")
    os.environ["CONDA_PREFIX"] = sys.prefix
    os.environ.setdefault("CUDA_HOME", sys.prefix)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    sample_dir_in = os.path.join(cfg.realimage_root, sample_id)
    gen = os.path.join(sample_dir_in, "gen.png")
    prompt_json = os.path.join(sample_dir_in, "prompt.json")
    frame_dir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id)
    if object_number is None:
        out_dir = frame_dir
        mask_png = os.path.join(out_dir, "mask.png")
    else:
        out_dir = os.path.join(frame_dir, f"sam3d_{object_number}")
        mask_png = os.path.join(frame_dir, f"object_mask_{object_number}.png")
        os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(gen):
        raise FileNotFoundError(f"missing {gen}")
    if not os.path.exists(mask_png):
        raise FileNotFoundError(f"missing {mask_png}; run mask step first")

    # path the SAM 3D repo (package + notebook inference API)
    for p in (repo, os.path.join(repo, "notebook")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import sam3d_objects  # noqa: F401
    from inference import load_image

    t0 = time.time()
    image = load_image(gen)
    if image.ndim == 3 and image.shape[2] == 4:  # RGBA renders from the sim
        image = image[..., :3]
    mask = cv2.imread(mask_png, cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.sum() == 0:
        raise RuntimeError(f"{sample_id}: empty mask {mask_png}")
    mask01 = (mask > 127).astype(np.uint8)

    # The ONE shared canonical depth output.  SAM3D's pointmap prior,
    # FoundationPose's depth, and Stage 3/4 all consume this same metric source.
    depth_npz = depth_npz or os.path.join(frame_dir, "moge3.npz")
    if not os.path.exists(depth_npz):
        raise FileNotFoundError(f"missing {depth_npz}; prepare the video depth maps first")
    depth_data = np.load(depth_npz)
    points_moge = depth_data["points"].astype(np.float32)  # (H, W, 3)
    K_cv = np.asarray(depth_data["K_cv"], np.float64)
    h_img, w_img = points_moge.shape[:2]
    fov_x = fov_y = None

    # SAM3D expects a PyTorch3D pointmap (x left, y up, z forward), while the
    # anchored float output is OpenCV-style (x right, y down, z forward).
    # Convert once with diag(-1,-1,1), exactly as the original v1 adapter did.
    F_cv_to_p3d = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    points_p3d = points_moge @ F_cv_to_p3d.T

    # FoundationPose consumes the same z map (mesh scale and depth share one
    # unit by construction).
    np.savez_compressed(os.path.join(out_dir, "depth_moge.npz"), z=points_moge[..., 2].astype(np.float32))

    config_path = os.path.join(repo, "checkpoints", cfg.sam3d_tag, "pipeline.yaml")
    if shared is not None and "inference" in shared:
        inference = shared["inference"]
    else:
        inference = load_inference(config_path)
        ordered_convolutions(inference)
        if shared is not None:
            shared["inference"] = inference
    t_load = time.time() - t0

    t1 = time.time()
    # the SAM3D pipeline expects a torch tensor pointmap (calls .to(device))
    points_p3d_t = torch.from_numpy(np.ascontiguousarray(points_p3d)).float()
    output = inference(image, mask01, seed=seed, pointmap=points_p3d_t)
    t_infer = time.time() - t1

    translation = np.asarray(output["translation"].detach().cpu()).reshape(-1)
    rotation = np.asarray(output["rotation"].detach().cpu()).reshape(-1)
    scale = np.asarray(output["scale"].detach().cpu()).reshape(-1)
    if rotation.shape[0] != 4:
        raise RuntimeError(f"{sample_id}: unexpected rotation shape {rotation.shape}")

    # PyTorch3D camera -> OpenCV camera, and SAM3D internal local mesh ->
    # exported GLB local mesh. q is (w,x,y,z) (pytorch3d convention).
    #
    # SAM3D to_glb() explicitly rotates vertices from internal z-up to GLB
    # y-up with row-vector M below. Therefore, for a GLB vertex p_glb:
    #   p_internal = M @ p_glb       (column-vector notation)
    #   p_cv = F @ R_p3d @ M @ p_glb + F @ t
    # Omitting M produces the exact 90-degree error seen in pose_compare.glb.
    def p3d_pose_to_cv(
        t: np.ndarray, q: np.ndarray, glb_local_frame: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        import trimesh

        R_p3d = trimesh.transformations.quaternion_matrix(q)[:3, :3]
        F = np.diag([-1.0, -1.0, 1.0])
        if glb_local_frame:
            M_glb_to_internal = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0],
                ]
            )
        else:
            M_glb_to_internal = np.eye(3)
        R_cv = F @ R_p3d @ M_glb_to_internal
        q_cv = trimesh.transformations.quaternion_from_matrix(
            np.vstack([np.hstack([R_cv, np.zeros((3, 1))]), [0, 0, 0, 1]])
        )
        t_cv = F @ t
        return t_cv, q_cv  # q_cv is (w, x, y, z) in trimesh order

    t_cv, q_cv = p3d_pose_to_cv(translation, rotation, glb_local_frame=output.get("glb") is not None)

    os.makedirs(out_dir, exist_ok=True)
    pose = {
        "image_hw": [int(h_img), int(w_img)],
        "K_cv": K_cv.tolist(),
        "fov_x": fov_x,
        "fov_y": fov_y,
        "pose_l2c_p3d": {
            "translation": translation.tolist(),
            "rotation_wxyz": rotation.tolist(),
            "scale": scale.tolist(),
        },
        "pose_l2c_cv": {
            "translation": t_cv.tolist(),
            "rotation_wxyz": q_cv.tolist(),
            "scale": scale.tolist(),
        },
    }

    def _as_array(x):
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        return np.asarray(x)

    mesh_path = None
    saved_mesh = None
    glb = output.get("glb")
    if glb is not None:
        if hasattr(glb, "export"):
            saved_mesh = os.path.join(out_dir, "mesh.glb")
            glb.export(saved_mesh)
        elif isinstance(glb, (bytes, bytearray)):
            saved_mesh = os.path.join(out_dir, "mesh.glb")
            with open(saved_mesh, "wb") as f:
                f.write(bytes(glb))
        mesh_path = saved_mesh
    if mesh_path is None:
        m = output.get("mesh")
        if m is not None:
            import trimesh

            m0 = m[0] if isinstance(m, (list, tuple)) else m
            verts = _as_array(m0.vertices)
            faces = _as_array(m0.faces)
            saved_mesh = os.path.join(out_dir, "mesh_raw.obj")
            trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(saved_mesh)
            mesh_path = saved_mesh
    gs = output.get("gs")
    if mesh_path is None and gs is not None:
        saved_mesh = os.path.join(out_dir, "splat.ply")
        gs.save_ply(saved_mesh)
        mesh_path = saved_mesh
    pose["mesh_path"] = mesh_path
    pose["depth_npz"] = os.path.realpath(depth_npz)
    pose["geometry_backend"] = BACKEND
    # single reconstructed object: one identity for pose_fp / record / masks
    object_id = object_number or (
        str(json.load(open(prompt_json)).get("object_id") if os.path.exists(prompt_json) else "")
        or "reconstructed_object"
    )
    pose["object_id"] = object_id
    pose["simulation_object_id"] = object_id
    pose["object_track_id"] = object_id
    pose["output_keys"] = sorted(str(k) for k in output.keys())
    pose["t_load_s"] = round(t_load, 1)
    pose["t_infer_s"] = round(t_infer, 1)

    pose_json = os.path.join(out_dir, "pose.json")
    tmp = pose_json + ".tmp"
    with open(tmp, "w") as f:
        json.dump(pose, f, indent=2, ensure_ascii=False)
    os.replace(tmp, pose_json)

    # provenance: repo commit + checkpoint files behind the tag
    import subprocess

    commit = "unknown"
    try:
        commit = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    ckpt_files = {}
    tag_dir = os.path.join(repo, "checkpoints", cfg.sam3d_tag)
    for f in sorted(os.listdir(tag_dir)):
        p = os.path.join(tag_dir, f)
        if os.path.isfile(p):
            ckpt_files[f] = {"size": os.path.getsize(p), "mtime_ns": os.stat(p).st_mtime_ns}
    prov = {
        "sam3d_repo": repo,
        "sam3d_repo_commit": commit,
        "sam3d_tag": cfg.sam3d_tag,
        "sam3d_seed": int(cfg.sam3d_seed),
        "moge_backend": str(depth_data["backend"]),
        "moge_fov_source": str(depth_data["fov_source"]),
        "checkpoint_files": ckpt_files,
    }
    prov_json = os.path.join(out_dir, "reconstruct_provenance.json")
    with open(prov_json + ".tmp", "w") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
    os.replace(prov_json + ".tmp", prov_json)

    print(
        f"[reconstruct] {sample_id}: pose {pose['pose_l2c_cv']['translation']} "
        f"load={t_load:.1f}s infer={t_infer:.1f}s mesh={mesh_path}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--sample", required=True, nargs="+", help="one or more sample_ids; the model loads once"
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--object",
        default=None,
        help="object number of a multi-object frame: mask object_mask_<n>.png, outputs in sam3d_<n>/",
    )
    ap.add_argument(
        "--depth-npz",
        default=None,
        help="pointmap npz to feed instead of the frame's moge3.npz (keys points/K_cv/backend/fov_source)",
    )
    args = ap.parse_args()

    from omnihoi.config import load_config

    cfg = load_config(args.config)
    shared: dict = {}
    failures = []
    for sample_id in args.sample:
        try:
            run_one(cfg, sample_id, shared, object_number=args.object, depth_npz=args.depth_npz)
        except Exception as error:  # noqa: BLE001 - report every sample
            if len(args.sample) == 1:
                raise
            import traceback

            traceback.print_exc()
            failures.append(f"{sample_id}: {type(error).__name__}: {error}")
            print(f"[reconstruct] FAILED {sample_id}: {error}", flush=True)
    if failures:
        raise SystemExit(
            f"[reconstruct] {len(failures)}/{len(args.sample)} samples failed:\n" + "\n".join(failures)
        )


if __name__ == "__main__":
    main()
