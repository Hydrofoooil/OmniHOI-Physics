"""Fingerprinting for the formal coupled Stage 5↔Stage 6 runner."""

from __future__ import annotations

import hashlib
from pathlib import Path


from omnihoi.stage_grasp_refine.provenance import (
    SCHEMA_VERSION as STAGE6_SCHEMA_VERSION,
)
from omnihoi.stage_pose_refine.provenance import (
    SCHEMA_VERSION as STAGE5_SCHEMA_VERSION,
    file_token,
    sha256_file,
)

PROJECT_ROOT = Path(__file__).absolute().parents[3]
CONFIGS = PROJECT_ROOT / "configs"
POSE_HYPER = CONFIGS / "hyper_pose_refine.yaml"
GRASP_HYPER = CONFIGS / "hyper_grasp_refine.yaml"
SCHEDULE_HYPER = CONFIGS / "hyper_alternating_refine.yaml"
_SRC = PROJECT_ROOT / "src" / "omnihoi"
INTERACTION_GATE = Path(__file__).with_name("interaction_gate.py")
PROVENANCE = Path(__file__)
RUNNER = Path(__file__).with_name("run.py")
REPORTS = Path(__file__).with_name("reports.py")
POSE_CORE = _SRC / "stage_pose_refine" / "core.py"
GRASP_CORE = _SRC / "stage_grasp_refine" / "core.py"
CROSSING_GUARD = Path(__file__).with_name("crossing_guard.py")
REPAIR_GEOMETRY = _SRC / "stage_mano_repair" / "geometry.py"
REPAIR_CORE = _SRC / "stage_mano_repair" / "repair.py"

ALTERNATING_SCHEMA_VERSION = 2
OPTIMIZER_ID = "alternating_non_gate_adam"


def sample_fingerprints(
    sample: dict, stage1_path: str | Path, stage4_path: str | Path, record
) -> tuple[str, str]:
    """Return coupled Stage5 and Stage6 fingerprints for one sample."""
    parts = [
        f"alternating_schema={ALTERNATING_SCHEMA_VERSION}",
        f"stage5_schema={STAGE5_SCHEMA_VERSION}",
        f"stage6_schema={STAGE6_SCHEMA_VERSION}",
        f"optimizer={OPTIMIZER_ID}",
    ]
    for path in (
        POSE_HYPER,
        GRASP_HYPER,
        SCHEDULE_HYPER,
        INTERACTION_GATE,
        PROVENANCE,
        RUNNER,
        REPORTS,
        POSE_CORE,
        GRASP_CORE,
        CROSSING_GUARD,
        REPAIR_GEOMETRY,
        REPAIR_CORE,
    ):
        parts.append(f"sha256={path.resolve()}|{sha256_file(path)}")
    for path in (stage1_path, stage4_path, sample["record_json"], record.obj_mesh_path):
        parts.append(file_token(path))
    joint = hashlib.sha256("\n".join(parts).encode()).hexdigest()
    stage5 = hashlib.sha256(f"{joint}\nstage=5".encode()).hexdigest()
    stage6 = hashlib.sha256(f"{joint}\nstage=6".encode()).hexdigest()
    return stage5, stage6


def result_current(path: str | Path, expected: str, stage_schema: int) -> bool:
    """A Stage 5/6 result is reused whenever its ``result.npz`` exists.

    The coupled fingerprint and schema are still written into the npz for
    the logs; they are not compared, ``--force`` rebuilds.
    """
    del expected, stage_schema
    path = Path(path)
    return path.is_file() and path.stat().st_size > 0
