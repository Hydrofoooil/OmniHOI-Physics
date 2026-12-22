"""Run dense Stage 7 Shadow trajectories through MuJoCo/CMA-ES refinement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import yaml

from omnihoi import layout
from omnihoi.resources import DATA_ROOT
from omnihoi.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolved_frames(out_root: Path, start: int | None, end: int | None) -> tuple[str, list[Path]]:
    resolved = json.loads((out_root / "scene_input_resolved.json").read_text())
    sequence_id = str(resolved["sequence_id"])
    paths = []
    for _, frame_id, result_file in layout.iter_sample_files(
        out_root, layout.STAGE_DEX_RETARGET, "result.npz"
    ):
        path = Path(result_file)
        number = int(frame_id.rsplit("_", 1)[1])
        if start is not None and number < start:
            continue
        if end is not None and number >= end:
            continue
        paths.append(path)
    if len(paths) < 4:
        raise RuntimeError("Stage 9 needs at least four selected Stage 7 frames")
    return sequence_id, paths


def _fingerprint(
    stage7_paths: list[Path],
    hyper_path: Path,
    shadow_config: Path,
    physics_root: Path,
) -> str:
    physics_sources = sorted((physics_root / "src/omnihoi_physics").glob("shadow_*.py"))
    physics_sources += [
        physics_root / "src/omnihoi_physics/omnihoi_shadow.py",
        physics_root / "pyproject.toml",
        physics_root / "uv.lock",
    ]
    source_digest = hashlib.sha256()
    for path in physics_sources:
        source_digest.update(str(path.relative_to(physics_root)).encode())
        source_digest.update(path.read_bytes())
    payload = {
        "schema_version": 1,
        "hyper_sha256": _sha256(hyper_path),
        "shadow_config_sha256": _sha256(shadow_config),
        "stage9_source_sha256": _sha256(__file__),
        "physics_source_sha256": source_digest.hexdigest(),
        "stage7": [(str(path), _sha256(path)) for path in stage7_paths],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _current(marker_path: Path, fingerprint: str) -> bool:
    if not marker_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    del fingerprint  # recorded in the marker, not compared
    return all(
        marker.get(name) and Path(marker[name]).is_file() and Path(marker[name]).stat().st_size > 0
        for name in ("input_shadow", "result_npz", "metrics_json")
    )


def _conda_python(conda_sh: str, environment: str) -> Path:
    root = Path(conda_sh).expanduser().absolute().parents[2]
    path = root / "envs" / environment / "bin" / "python"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--hyper", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hyper_path = Path(args.hyper).expanduser().absolute()
    hyper = yaml.safe_load(hyper_path.read_text())
    if int(hyper.get("schema_version", -1)) != 1:
        raise ValueError("physics refinement hyper schema_version must be 1")
    out_root = Path(cfg.out_root).expanduser().absolute()
    start = hyper.get("start_frame")
    end = hyper.get("end_frame")
    sequence_id, stage7_paths = _resolved_frames(out_root, start, end)
    physics_root = Path(cfg.physics_root).expanduser().absolute()
    shadow_config = Path(hyper["shadow_config"])
    if not shadow_config.is_absolute():
        shadow_config = physics_root / shadow_config
    if not shadow_config.is_file():
        raise FileNotFoundError(shadow_config)
    fingerprint = _fingerprint(
        stage7_paths,
        hyper_path,
        shadow_config,
        physics_root,
    )

    output_dir = Path(layout.physics_sequence_dir(cfg.out_root, sequence_id))
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = output_dir / "input_shadow.npz"
    result_path = output_dir / "result.npz"
    metrics_path = output_dir / "metrics.json"
    marker_path = output_dir / "result.json"
    if not args.force and _current(marker_path, fingerprint):
        print(f"[physics_refine] {sequence_id} current -> {result_path}")
        return

    adapter_python = _conda_python(cfg.conda_sh, cfg.wuji_retarget_env)
    adapter_env = os.environ.copy()
    adapter_env["PYTHONPATH"] = os.pathsep.join(
        [
            str(physics_root / "src"),
            str(PROJECT_ROOT / "src"),
            adapter_env.get("PYTHONPATH", ""),
        ]
    )
    adapter_command = [
        str(adapter_python),
        "-m",
        "omnihoi_physics.omnihoi_shadow",
        "--out-root",
        str(out_root),
        "--output",
        str(input_path),
        "--fps",
        str(float(hyper.get("fps", 30.0))),
        "--object-mass",
        str(float(hyper.get("object_mass", 0.02))),
        "--contact-distance",
        str(float(hyper.get("contact_distance_m", 0.005))),
    ]
    if start is not None:
        adapter_command += ["--start-frame", str(int(start))]
    if end is not None:
        adapter_command += ["--end-frame", str(int(end))]
    print("$ " + " ".join(adapter_command), flush=True)
    subprocess.run(adapter_command, env=adapter_env, check=True)

    uv = shutil.which("uv")
    if uv is None:
        raise FileNotFoundError("uv executable is required for Stage 9")
    right_xml = DATA_ROOT / "mujoco_menagerie/shadow_hand/right_hand.xml"
    left_xml = DATA_ROOT / "mujoco_menagerie/shadow_hand/left_hand.xml"
    refine_command = [
        uv,
        "run",
        "--project",
        str(physics_root),
        "omnihoi-physics",
        "refine-shadow",
        "--input",
        str(input_path),
        "--reference",
        str(input_path),
        "--output",
        str(result_path),
        "--metrics-output",
        str(metrics_path),
        "--right-hand-xml",
        str(right_xml),
        "--left-hand-xml",
        str(left_xml),
        "--collision-cache",
        str(Path(hyper["collision_cache"]).expanduser()),
        "--config",
        str(shadow_config),
    ]
    for assignment in hyper.get("overrides", []):
        refine_command += ["--set", str(assignment)]
    for key, flag in (
        ("seed", "--seed"),
        ("iterations", "--iterations"),
        ("population", "--population"),
    ):
        if key in hyper:
            refine_command += [flag, str(int(hyper[key]))]
    print("$ " + " ".join(refine_command), flush=True)
    subprocess.run(refine_command, check=True)

    marker = {
        "schema_version": 1,
        "sequence_id": sequence_id,
        "input_fingerprint": fingerprint,
        "selected_stage7_results": [str(path) for path in stage7_paths],
        "input_shadow": str(input_path),
        "result_npz": str(result_path),
        "metrics_json": str(metrics_path),
        "hyper": str(hyper_path),
        "shadow_config": str(shadow_config),
    }
    temporary = marker_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(marker, indent=2))
    os.replace(temporary, marker_path)
    print(f"[physics_refine] {sequence_id} -> {result_path}")


if __name__ == "__main__":
    main()
