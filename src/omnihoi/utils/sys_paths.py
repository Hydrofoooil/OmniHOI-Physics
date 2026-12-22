"""sys.path injection for FOHO's vendored MoGe repository.

MoGe is imported as `moge`, so its repository root must be on sys.path before
loading the model.
"""

from __future__ import annotations

import os
import sys


def setup_foho_third_party(foho_root: str) -> None:
    p = os.path.join(foho_root, "third_party", "MoGe")
    if p not in sys.path:
        sys.path.insert(0, p)
