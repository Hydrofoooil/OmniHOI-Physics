"""Numbered-stage runner: builds each stage's CLI command and runs it inside its conda env (subprocess +
file handoff).  Stages communicate only through files under OUT_ROOT; ``samples.json`` (written by the
Stage 0 entry, ``stage_real_capture.common.write_downstream_manifest``) is the sample source.

  PYTHONPATH=src python -m omnihoi.main --config <env> --stages s1,s2,s3,s4 [--sample real/frame_000013] [--force]
  PYTHONPATH=src python -m omnihoi.main --config <env> --stages s5,s6       # the coupled Stage 5<->6 optimiser
  PYTHONPATH=src python -m omnihoi.main --config <env> --stages s7 [--workers 8]
  PYTHONPATH=src python -m omnihoi.main --config <env> --stages s8 | s9

Stage 5 and Stage 6 run as one coupled alternating optimizer (``stage_alternating_refine.run``).  Stage 7
retargets the final MANO hands onto a robot hand, Stage 8 plans one continuous trajectory through the
ordered Stage 7 keyframes, and Stage 9 refines the trajectory in MuJoCo.
The video driver calls this runner for each selected stage.
"""

from __future__ import annotations

import argparse
import os
import shlex

from omnihoi.config import EstimatorConfig, default_hyper_path, load_config
from omnihoi.utils.runner import run_in_conda

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _stage_cmd(module: str, args: list[str]) -> str:
    parts = ["python", "-m", module] + args
    return " ".join(shlex.quote(p) for p in parts)


def _common_args(cfg_path: str, args) -> list[str]:
    out = ["--config", cfg_path]
    if args.sample:
        out += ["--sample", args.sample]
    return out


def run_alternating_refine(cfg: EstimatorConfig, cfg_path: str, args) -> None:
    """Run the coupled formal Stage 5↔Stage 6 optimizer once."""
    stage_args = _common_args(cfg_path, args) + ["--stages", "s5,s6"]
    if args.force:
        stage_args.append("--force")
    cmd = _stage_cmd("omnihoi.stage_alternating_refine.run", stage_args)
    run_in_conda(
        cfg.conda_sh,
        cfg.foho_env,
        cmd,
        cwd=PROJECT_ROOT,
        extra_env={
            "PYTHONPATH": os.path.join(PROJECT_ROOT, "src"),
            "HF_HOME": cfg.hf_home,
            "CUDA_VISIBLE_DEVICES": os.environ.get(
                "OMNIHOI_CUDA_VISIBLE_DEVICES", cfg.cuda_visible_devices
            ),
        },
    )


def run_stage(stage: str, cfg: EstimatorConfig, cfg_path: str, args) -> None:
    extra_env = {
        "PYTHONPATH": os.path.join(PROJECT_ROOT, "src"),
        "HF_HOME": cfg.hf_home,
        "CUDA_VISIBLE_DEVICES": os.environ.get("OMNIHOI_CUDA_VISIBLE_DEVICES", cfg.cuda_visible_devices),
    }
    hyper = ["--hyper", args.hyper] if args.hyper else []

    if stage == "s1":
        stage_args = _common_args(cfg_path, args)
        if args.force:
            stage_args += ["--force"]
        cmd = _stage_cmd("omnihoi.stage_wilor.run", stage_args)
        run_in_conda(cfg.conda_sh, cfg.wilor_env, cmd, cwd=PROJECT_ROOT, extra_env=extra_env)
        return

    if stage == "s2":
        stage_args = _common_args(cfg_path, args)
        if args.force:
            stage_args += ["--force"]
        cmd = _stage_cmd("omnihoi.stage_detector_keypoints.run", stage_args)
        run_in_conda(cfg.conda_sh, cfg.foho_env, cmd, cwd=PROJECT_ROOT, extra_env=extra_env)
        return

    if stage == "s3":
        stage_args = _common_args(cfg_path, args) + hyper
        if args.force:
            stage_args += ["--force"]
        cmd = _stage_cmd("omnihoi.stage_moge_align.run", stage_args)
        run_in_conda(cfg.conda_sh, cfg.foho_env, cmd, cwd=PROJECT_ROOT, extra_env=extra_env)
        return

    if stage == "s4":
        stage_args = _common_args(cfg_path, args) + hyper
        if args.force:
            stage_args += ["--force"]
        cmd = _stage_cmd("omnihoi.stage_hand_align.run", stage_args)
        run_in_conda(cfg.conda_sh, cfg.foho_env, cmd, cwd=PROJECT_ROOT, extra_env=extra_env)
        return

    if stage in ("s5", "s6"):
        raise ValueError(
            "Stage 5 and Stage 6 must be dispatched together by the formal alternating optimizer"
        )

    if stage == "s7":
        stage_args = _common_args(cfg_path, args)
        stage_args += ["--hyper", os.path.join(PROJECT_ROOT, "configs", "hyper_dex_retarget.yaml")]
        if args.force:
            stage_args += ["--force"]
        if getattr(args, "workers", 1) > 1:
            stage_args += ["--workers", str(args.workers)]
        cmd = _stage_cmd("omnihoi.stage_dex_retarget.run", stage_args)
        run_in_conda(cfg.conda_sh, cfg.wuji_retarget_env, cmd, cwd=PROJECT_ROOT, extra_env=extra_env)
        return

    if stage == "s8":
        if args.sample:
            raise ValueError("Stage 8 is sequence-level; --sample is unsupported")
        stage_args = [
            "--config",
            cfg_path,
            "--hyper",
            os.path.join(PROJECT_ROOT, "configs", "hyper_motion_plan.yaml"),
        ]
        if args.force:
            stage_args += ["--force"]
        cmd = _stage_cmd("omnihoi.stage_motion_plan.run", stage_args)
        run_in_conda(cfg.conda_sh, cfg.foho_env, cmd, cwd=PROJECT_ROOT, extra_env=extra_env)
        return

    if stage == "s9":
        if args.sample:
            raise ValueError("Stage 9 is sequence-level; --sample is unsupported")
        stage_args = [
            "--config",
            cfg_path,
            "--hyper",
            os.path.join(PROJECT_ROOT, "configs", "hyper_physics_refine.yaml"),
        ]
        if args.force:
            stage_args += ["--force"]
        cmd = _stage_cmd("omnihoi.stage_physics_refine.run", stage_args)
        run_in_conda(cfg.conda_sh, cfg.foho_env, cmd, cwd=PROJECT_ROOT, extra_env=extra_env)
        return

    raise ValueError(f"unknown stage {stage!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", required=True, help="comma list of s1..s9 (s5 and s6 together)")
    ap.add_argument("--hyper", default=default_hyper_path())
    ap.add_argument("--sample", default=None, help="category/sample_id")
    ap.add_argument("--workers", type=int, default=1, help="Stage 7 parallel worker processes (default 1)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if ("s5" in stages) != ("s6" in stages):
        raise ValueError("formal alternating refinement requires s5 and s6 together")
    for stage in stages:
        if stage == "s5":
            print("=== stages s5↔s6 ===")
            run_alternating_refine(cfg, args.config, args)
            continue
        if stage == "s6":
            continue
        print(f"=== stage {stage} ===")
        run_stage(stage, cfg, args.config, args)


if __name__ == "__main__":
    main()
