"""Run a stage command inside a conda env (FOHO's verified pattern)."""

from __future__ import annotations

import os
import subprocess
from typing import Dict, Optional


def run_in_conda(
    conda_sh: str,
    env_name: str,
    cmd: str,
    cwd: Optional[str] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> None:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    full_cmd = f"source {conda_sh} && conda activate {env_name} && {cmd}"
    result = subprocess.run(["bash", "-lc", full_cmd], cwd=cwd, env=env)
    if result.returncode < 0 or result.returncode >= 128:
        # Killed by a signal.  The WiLoR stage has died with SIGSEGV during
        # interpreter teardown after printing its "done:" line (054 batch,
        # 2026-09-18, two frames of taco_pour_in_some_plate_bowl_135); one
        # retry separates that flaky teardown from a real crash.
        print(f"[run_in_conda] {env_name}: exit {result.returncode} (signal); retrying once", flush=True)
        result = subprocess.run(["bash", "-lc", full_cmd], cwd=cwd, env=env)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, result.args)
