"""SAM 3.1 adapter and hand-mask cleanup helpers.

`build_sam3` / `sam3_encode` load the official SAM 3.1 multiplex video
predictor and encode one image for the Stage 0 segmenters
(stage_real_capture.mask_text, mask_video_track, table_mask);
`sam3_model_provenance` records the checkout/checkpoint identity that Stage 4
stores next to the masks it consumes. `clip_to_box`, `drop_small_components`,
`fill_small_holes` and `wrist_cut` clean a text-prompt hand instance once it
has been matched to a WiLoR detection (Stage 4).
"""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np


SAM3_PROVENANCE_KEYS = (
    "mask_backend",
    "mask_backend_version",
    "sam3_model_version",
    "sam3_root",
    "sam3_repo_commit",
    "sam3_source_sha256",
    "sam3_checkpoint",
    "sam3_checkpoint_mtime_ns",
    "sam3_checkpoint_size",
)


class Sam3Segmenter:
    """SAM 3.1 single-frame detector/tracker and its current image state."""

    def __init__(self, model, device, provenance: dict):
        self.model = model
        self.device = device
        self.provenance = provenance
        self.state = None

    def autocast(self):
        stack = ExitStack()
        if self.device.type == "cuda":
            import torch

            stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
            # foho uses torch 2.5/CUDA 12.4. Its cuDNN SDP backend cannot plan
            # SAM 3.1 geometry attention, while the math kernel is correct.
            stack.enter_context(
                torch.backends.cuda.sdp_kernel(
                    enable_flash=False, enable_math=True, enable_mem_efficient=False, enable_cudnn=False
                )
            )
        return stack


def _repo_commit(root: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _source_fingerprint(root: str) -> str:
    digest = hashlib.sha256()
    source_root = os.path.join(root, "sam3")
    paths = []
    for directory, dirnames, filenames in os.walk(source_root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        paths.extend(os.path.join(directory, name) for name in sorted(filenames) if name.endswith(".py"))
    for path in sorted(paths):
        rel = os.path.relpath(path, root).encode()
        digest.update(len(rel).to_bytes(4, "big"))
        digest.update(rel)
        with open(path, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()


def _configure_triton_libcuda() -> None:
    """Give Triton's optional SAM3 postprocessor an unversioned libcuda."""
    if os.environ.get("TRITON_LIBCUDA_PATH"):
        return
    candidates = [
        "/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    ]
    for versioned in candidates:
        if not os.path.isfile(versioned):
            continue
        directory = os.path.dirname(versioned)
        if os.path.isfile(os.path.join(directory, "libcuda.so")):
            os.environ["TRITON_LIBCUDA_PATH"] = directory
            return
        shim_dir = os.path.join(tempfile.gettempdir(), f"omnihoi-libcuda-{os.getuid()}")
        os.makedirs(shim_dir, exist_ok=True)
        shim = os.path.join(shim_dir, "libcuda.so")
        if os.path.lexists(shim):
            if os.path.realpath(shim) != os.path.realpath(versioned):
                raise RuntimeError(f"unexpected existing libcuda shim: {shim}")
        else:
            try:
                os.symlink(versioned, shim)
            except FileExistsError:
                if os.path.realpath(shim) != os.path.realpath(versioned):
                    raise RuntimeError(f"unexpected existing libcuda shim: {shim}")
        os.environ["TRITON_LIBCUDA_PATH"] = shim_dir
        return


def sam3_model_provenance(sam3_root: str, checkpoint_path: str) -> dict:
    """Describe the exact SAM 3.1 code and checkpoint behind a mask."""
    root = os.path.realpath(os.path.expanduser(sam3_root))
    checkpoint = os.path.realpath(os.path.expanduser(checkpoint_path))
    if not os.path.isdir(os.path.join(root, "sam3")):
        raise FileNotFoundError(f"SAM3_ROOT is not a SAM3 checkout: {root}")
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"SAM3_CHECKPOINT does not exist: {checkpoint}")
    if root not in sys.path:
        sys.path.insert(0, root)
    import sam3

    stat = os.stat(checkpoint)
    return {
        "mask_backend": "sam3.1",
        "mask_backend_version": getattr(sam3, "__version__", "unknown"),
        "sam3_model_version": "3.1",
        "sam3_root": root,
        "sam3_repo_commit": _repo_commit(root),
        "sam3_source_sha256": _source_fingerprint(root),
        "sam3_checkpoint": checkpoint,
        "sam3_checkpoint_mtime_ns": stat.st_mtime_ns,
        "sam3_checkpoint_size": stat.st_size,
    }


def resolve_sam3_checkpoint(checkpoint_path: str | None, download_fn=None) -> str:
    """Absolute path of the SAM 3.1 multiplex checkpoint, without loading it.

    An explicit SAM3_CHECKPOINT must exist; otherwise the local Hugging Face
    cache is consulted, and `download_fn` (sam3's download_ckpt_from_hf) is
    the last resort when given.
    """
    if checkpoint_path:
        checkpoint = os.path.realpath(os.path.expanduser(checkpoint_path))
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"SAM3_CHECKPOINT does not exist: {checkpoint}")
        return checkpoint
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id="facebook/sam3.1",
            filename="sam3.1_multiplex.pt",
            local_files_only=True,
        )
    except Exception:
        if download_fn is None:
            raise RuntimeError(
                "Cannot locate the gated facebook/sam3.1 checkpoint in the "
                "local Hugging Face cache; set SAM3_CHECKPOINT to a local "
                "sam3.1_multiplex.pt file."
            )
        try:
            return download_fn(version="sam3.1")
        except Exception as exc:
            raise RuntimeError(
                "Cannot obtain the gated facebook/sam3.1 checkpoint. "
                "Request Hugging Face access and authenticate, or set "
                "SAM3_CHECKPOINT to a local sam3.1_multiplex.pt file."
            ) from exc


def build_sam3(sam3_root: str, device="cuda", checkpoint_path: str | None = None) -> Sam3Segmenter:
    """Load the official SAM 3.1 multiplex model for single-frame masks."""
    root = os.path.realpath(os.path.expanduser(sam3_root))
    if not os.path.isdir(os.path.join(root, "sam3")):
        raise FileNotFoundError(f"SAM3_ROOT is not a SAM3 checkout: {root}")
    if root not in sys.path:
        sys.path.insert(0, root)
    _configure_triton_libcuda()

    try:
        import torch
        from sam3.model_builder import build_sam3_multiplex_video_predictor, download_ckpt_from_hf
    except ImportError as exc:
        raise RuntimeError(
            "SAM 3.1 dependencies are unavailable in the foho environment; "
            "install the configured local SAM3 checkout dependencies first"
        ) from exc

    checkpoint = resolve_sam3_checkpoint(checkpoint_path, download_ckpt_from_hf)

    target_device = torch.device(device)
    if target_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("SAM 3.1 multiplex inference requires a CUDA device")
    if target_device.index is not None:
        torch.cuda.set_device(target_device)
    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=checkpoint,
        max_num_objects=16,
        multiplex_count=16,
        use_fa3=False,
        use_rope_real=False,
        compile=False,
        warm_up=False,
        async_loading_frames=False,
    )
    provenance = sam3_model_provenance(root, checkpoint)
    return Sam3Segmenter(predictor.model, target_device, provenance)


def sam3_encode(sam: Sam3Segmenter, image_bgr: np.ndarray) -> None:
    """Load one image as SAM 3.1's single-frame inference state."""
    from PIL import Image
    import torch

    image_rgb = Image.fromarray(image_bgr[..., ::-1].copy())
    with torch.inference_mode(), sam.autocast():
        sam.state = sam.model.init_state(resource_path=[image_rgb], async_loading_frames=False)


WRIST = 0  # OpenPose 21-joint order: wrist, thumb..pinky
MCP_JOINTS = [5, 9, 13, 17]  # index..pinky knuckles; thumb's root excluded


def drop_small_components(mask: np.ndarray, min_frac: float, min_px: int = 50) -> np.ndarray:
    """Keep components at least `min_frac` of the largest one.

    Not "largest only": a hand can legitimately split into two pieces when the
    object crosses it. This removes the speckle instead -- one sample reaches
    169 components with the largest holding only 53% of the mask.
    """
    m = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 2:
        return m
    areas = st[1:, cv2.CC_STAT_AREA]
    thr = max(min_px, min_frac * areas.max())
    keep = np.isin(lab, 1 + np.nonzero(areas >= thr)[0])
    return keep.astype(np.uint8)


def fill_small_holes(mask: np.ndarray, max_frac: float, min_px: int = 30) -> np.ndarray:
    """Fill enclosed background blobs smaller than `max_frac` of the mask.

    The mirror of drop_small_components: that one removes speckle outside the
    hand, this one removes pinholes inside it. Only blobs that do NOT touch the
    image border are filled, so the background is never flooded. The fraction
    is deliberately small -- the gap between two fingers is a real hole and
    must survive.
    """
    m = mask.astype(np.uint8)
    if m.sum() == 0:
        return m
    H, W = m.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, 4)
    thr = max(min_px, max_frac * float(m.sum()))
    out = m.copy()
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if x == 0 or y == 0 or x + w == W or y + h == H:
            continue  # reaches the border: background
        if area <= thr:
            out[lab == i] = 1
    return out


def wrist_axis(kps: np.ndarray, min_conf: float = 0.5):
    """(wrist xy, unit vector from the wrist towards the knuckles), or None.

    The direction is taken to the mean of the four finger MCPs rather than to
    a single joint, so one mis-detected knuckle cannot swing the cut. The
    thumb's root is left out on purpose: it sits off to the side of the palm
    and pulls the axis away from the forearm it is meant to be opposite to.
    """
    if kps is None or len(kps) < 21 or float(kps[WRIST, 2]) < min_conf:
        return None
    mcp = np.array([kps[j, :2] for j in MCP_JOINTS if float(kps[j, 2]) >= min_conf], dtype=np.float64)
    if not len(mcp):  # every knuckle occluded: any joint
        mcp = np.array([kps[j, :2] for j in range(1, 21) if float(kps[j, 2]) >= min_conf], dtype=np.float64)
    if not len(mcp):
        return None
    wrist = kps[WRIST, :2].astype(np.float64)
    d = mcp.mean(axis=0) - wrist
    n = float(np.linalg.norm(d))
    if n < 1e-6:  # hand pointing at the camera
        return None
    return wrist, d / n


def wrist_cut(
    mask: np.ndarray, kps: np.ndarray, margin_px: float = 0.0, min_conf: float = 0.5
) -> np.ndarray:
    """Keep only the knuckle side of the line through the wrist: no forearm.

    The segmenter is asked to identify "the hand" and may include the forearm running out of frame, because that is what the picture shows. MANO
    has no forearm, so every one of those pixels is a target no hand can ever
    reach: they pull the ICP backwards (the forearm is genuinely further from
    the camera than the fingers) and they sit in the silhouette target as
    permanently unexplained area.

    The cut is a half-plane, not a box: `clip_to_box` is axis-aligned and
    leaves the whole diagonal stretch of arm inside the corner of the box.
    Here the boundary is the line through the wrist keypoint perpendicular to
    the wrist->knuckles axis, and only the knuckle side survives, so it follows
    however the hand is rotated in the image.

    `margin_px` moves the line back along the forearm, positive keeping more.
    0 puts it exactly at the wrist joint, which is also where MANO's mesh
    begins. Anything that cannot be measured -- no confident wrist, no
    confident joint to aim at, a hand pointing straight at the camera -- leaves
    the mask untouched rather than guessing where to cut.
    """
    m = mask.astype(np.uint8)
    ax = wrist_axis(kps, min_conf)
    if ax is None:
        return m
    wrist, d = ax
    ys, xs = np.nonzero(m)
    if not len(xs):
        return m
    s = (xs - wrist[0]) * d[0] + (ys - wrist[1]) * d[1]
    keep = s >= -float(margin_px)
    out = np.zeros_like(m)
    out[ys[keep], xs[keep]] = 1
    return out


def clip_to_box(mask: np.ndarray, box: np.ndarray, dilate_frac: float) -> np.ndarray:
    """M_h ∩ dilate(YOLO hand box): cheap forearm cut."""
    x1, y1, x2, y2 = box
    diag = float(np.hypot(x2 - x1, y2 - y1))
    m = dilate_frac * diag
    H, W = mask.shape
    keep = np.zeros_like(mask)
    xa, ya = max(0, int(x1 - m)), max(0, int(y1 - m))
    xb, yb = min(W, int(x2 + m)), min(H, int(y2 + m))
    keep[ya:yb, xa:xb] = 1
    return (mask & keep).astype(np.uint8)
