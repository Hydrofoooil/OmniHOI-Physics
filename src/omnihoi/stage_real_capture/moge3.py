"""Stage 0 depth (moge3 env): the ONE shared depth source.

Runs MoGe-3 (moge-3-vitg, metric + normals) once per sample, conditioned on the
camera intrinsics from prompt.json when provided (fov_x derived from it).  It writes
the raw depth and normals to `moge3_raw.npz`.

MoGe-3 is MoGe-2 plus a self-guided sparse volumetric refinement (SSR) stage:
the encoder/neck/heads still predict an initial point map, mask, normals and a
metric scale, and a sparse 3D U-Net then iteratively predicts log-depth
residuals.  The refinement is why the inference call carries `refine_steps`
(MoGe-2 had no such knob) and why the model is 3.4x the parameters of the
`moge-2-vitl-normal` it replaces.

MoGe-3 replaced MoGe-2 on 2026-09-16 and is the only depth source (Depth Anything V2 and measured
RGB-D were removed 2026-09-30).

Env: the dedicated MoGe-3 host environment with `moge.model.v3` and FlexGEMM on
Triton available.  Weights come from `MOGE3_CHECKPOINT` when set, otherwise from
the public `Ruicheng/moge-3-vitg` HuggingFace repo through the shared HF cache.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import torch

from omnihoi import layout
from omnihoi.config import load_config


MODEL_ID = "Ruicheng/moge-3-vitg"
BACKEND = "moge-3-vitg"
BACKEND_SCHEMA = 1
ENCODER = "vitg"
# Sparse refinement steps.  Three is the official default and the number the
# released checkpoint is meant to be used with.
REFINE_STEPS = 3
# MoGe-3 returns fp16 autocast *off* by default, but MoGe-2 (which this
# replaces) ran with it on, and this step is a small part of a Stage 1-6 run.
USE_FP16 = True


def package_provenance() -> dict:
    """The MoGe checkout this env was installed from, as pip recorded it.

    MoGe is installed from git rather than a release, so the commit is the only
    thing that says which code produced a point map.
    """
    import glob
    import importlib.util

    spec = importlib.util.find_spec("moge")
    if spec is None or not spec.origin:
        return {}
    site = os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))
    url_file = glob.glob(os.path.join(site, "moge-*.dist-info", "direct_url.json"))
    if not url_file:
        return {}
    try:
        with open(url_file[0]) as handle:
            direct = json.load(handle)
    except (OSError, ValueError):
        return {}
    vcs = direct.get("vcs_info") or {}
    return {
        "repo": direct.get("url", "unknown"),
        "repo_commit": vcs.get("commit_id", "unknown"),
    }


def resolve_checkpoint(cfg) -> str:
    """Local checkpoint path, downloading from the HF hub only when unpinned."""
    pinned = (cfg.moge3_checkpoint or "").strip()
    if pinned:
        return os.path.realpath(pinned)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=MODEL_ID, repo_type="model", filename="model.pt")


def load_model(checkpoint: str, device) -> torch.nn.Module:
    from moge.model.v3 import MoGeModel

    return MoGeModel.from_pretrained(checkpoint).to(device).eval()


def run_one(cfg, sample_id: str, shared: dict | None = None) -> None:
    """One sample; ``shared`` carries models loaded once per process."""
    out_dir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id)
    gen = os.path.join(cfg.realimage_root, sample_id, "gen.png")
    if not os.path.exists(gen):
        raise FileNotFoundError(f"missing {gen}")

    image = cv2.imread(gen, -1)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[..., :3]
    # OpenCV decodes BGR; MoGe-3 (like the official MoGe inference script)
    # expects RGB in [0, 1].
    image = np.ascontiguousarray(image[..., ::-1])
    h_img, w_img = image.shape[:2]

    prompt_json = os.path.join(cfg.realimage_root, sample_id, "prompt.json")
    user_K = None
    if os.path.exists(prompt_json):
        user_K = json.load(open(prompt_json)).get("K_3x3")
    fov_x = None
    if user_K is not None:
        K_in = np.asarray(user_K, np.float64)
        fov_x = float(np.degrees(2.0 * np.arctan(0.5 * w_img / K_in[0, 0])))
        K_cv = K_in.copy()
    else:
        K_cv = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if shared is not None and "model" in shared:
        model, checkpoint = shared["model"], shared["checkpoint"]
    else:
        checkpoint = resolve_checkpoint(cfg)
        model = load_model(checkpoint, device)
    # MoGe-3 expects float input in [0,1] (the FoundationPose FOVEstimator
    # divides by 255 for the same model family); raw [0,255] shifts the metric
    # scale.
    img_t = torch.from_numpy(image.astype(np.float32) / 255.0)
    img_t = img_t.permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model.infer(img_t, fov_x=fov_x, refine_steps=REFINE_STEPS, use_fp16=USE_FP16)
    points = out["points"].squeeze(0).detach().cpu().numpy()
    if points.ndim == 3 and points.shape[0] == 3:
        points = points.transpose(1, 2, 0)
    normal_t = out.get("normal")
    mask_t = out.get("mask")
    if normal_t is None or mask_t is None:
        raise RuntimeError("moge-3-vitg did not return normal and mask outputs")
    normal = normal_t.squeeze(0).detach().cpu().numpy()
    if normal.ndim == 3 and normal.shape[0] == 3:
        normal = normal.transpose(1, 2, 0)
    mask = mask_t.squeeze(0).detach().cpu().numpy()
    # Masked pixels carry +inf (apply_mask), so the finiteness test is what
    # makes `valid` agree with the mask rather than trusting either alone.
    valid = ((mask > 0.5) & np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)).astype(np.uint8)
    if K_cv is None:
        intr = out["intrinsics"]
        if intr.ndim == 3:
            intr = intr.squeeze(0)
        intr = intr.detach().cpu().numpy()
        K_cv = np.eye(3)
        K_cv[0, 0] = intr[0, 0] * w_img
        K_cv[1, 1] = intr[1, 1] * h_img
        K_cv[0, 2] = intr[0, 2] * w_img
        K_cv[1, 2] = intr[1, 2] * h_img

    stat = os.stat(checkpoint)
    np.savez_compressed(
        os.path.join(out_dir, "moge3_raw.npz"),
        points=points.astype(np.float32),
        z=points[..., 2].astype(np.float32),
        depth=points[..., 2].astype(np.float32),
        depth_representation=np.asarray("metric_depth"),
        normal=normal.astype(np.float32),
        valid=valid,
        K_cv=K_cv,
        fov_x=np.asarray(fov_x if fov_x is not None else -1.0),
        backend=np.asarray(BACKEND),
        backend_schema=np.asarray(BACKEND_SCHEMA, np.int64),
        encoder=np.asarray(ENCODER),
        model_id=np.asarray(MODEL_ID),
        refine_steps=np.asarray(REFINE_STEPS, np.int64),
        use_fp16=np.asarray(USE_FP16),
        fov_source=np.asarray("prompt_K_3x3" if user_K is not None else "estimated"),
        point_principal_source=np.asarray("image_center"),
        checkpoint=np.asarray(checkpoint),
        checkpoint_size=np.asarray(stat.st_size, np.int64),
        checkpoint_mtime_ns=np.asarray(stat.st_mtime_ns, np.int64),
        **package_provenance(),
    )
    values = points[..., 2][valid > 0]
    print(
        f"[moge3] {sample_id}: fov={fov_x if fov_x is not None else 'est'} "
        f"K[0,0]={K_cv[0, 0]:.1f} "
        f"z_median={np.median(values):.3f}m valid={int(valid.sum())} "
        f"refine={REFINE_STEPS} fp16={USE_FP16}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", required=True, nargs="+", help="one or more sample_ids; models load once")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_checkpoint(cfg)
    shared = {"model": load_model(checkpoint, device), "checkpoint": checkpoint}
    failures = []
    for sample_id in args.sample:
        try:
            run_one(cfg, sample_id, shared)
        except Exception as error:  # noqa: BLE001 - report every sample
            if len(args.sample) == 1:
                raise
            import traceback

            traceback.print_exc()
            failures.append(f"{sample_id}: {type(error).__name__}: {error}")
            print(f"[moge3] FAILED {sample_id}: {error}", flush=True)
    if failures:
        raise SystemExit(
            f"[moge3] {len(failures)}/{len(args.sample)} samples failed:\n" + "\n".join(failures)
        )


if __name__ == "__main__":
    main()
