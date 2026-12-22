"""Numerical precision controls shared by the formal refinement stages."""

from __future__ import annotations

import contextlib


@contextlib.contextmanager
def full_precision_matmul():
    """Temporarily disable TF32 so MANO reconstruction stays in full fp32."""
    import torch.backends.cuda as cuda_backend
    import torch.backends.cudnn as cudnn_backend

    previous = (cuda_backend.matmul.allow_tf32, cudnn_backend.allow_tf32)
    cuda_backend.matmul.allow_tf32 = False
    cudnn_backend.allow_tf32 = False
    try:
        yield
    finally:
        (cuda_backend.matmul.allow_tf32, cudnn_backend.allow_tf32) = previous
