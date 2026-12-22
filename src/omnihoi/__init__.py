"""OmniHOI hand estimator package."""

import os as _os

# Same workaround as FOHO's foho/__init__.py (see its WORKLOG): torch 2.5's
# cuDNN SDPA backend rejects GroundingDINO's BERT attention graph under
# cudnn 9.1.0.70 with "cuDNN Frontend error: No execution plans support the
# graph." Every stage launches as `python -m omnihoi.*`, so disabling the one
# backend here covers all of them; SDPA falls back to flash/mem-efficient/math.
if _os.environ.get("OMNIHOI_CUDNN_SDP", "0") != "1":
    try:
        import torch as _torch

        _torch.backends.cuda.enable_cudnn_sdp(False)
    except Exception:
        pass
