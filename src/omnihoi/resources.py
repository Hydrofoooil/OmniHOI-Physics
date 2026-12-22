"""Local data configuration shared by optional source-checkout utilities."""

from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("OMNIHOI_DATA", REPO_ROOT / "data")).expanduser().absolute()
PHYSICS_ROOT = (
    Path(os.environ.get("OMNIHOI_PHYSICS_ROOT", REPO_ROOT / "backends/physics")).expanduser().absolute()
)
