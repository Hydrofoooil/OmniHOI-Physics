from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from omnihoi.real_video.physics import grasp_command, optimizer_args
from omnihoi.resources import DATA_ROOT, PHYSICS_ROOT, REPO_ROOT


def refine(name, spec, args):
    source = args.inputs / name / "input_kf.npz"
    output = args.output / name
    output.mkdir(parents=True, exist_ok=True)
    commands = []
    if args.initialize:
        prepared = output / "initialization/input_kf.npz"
        commands.append(grasp_command(sys.executable, source, prepared, spec["tool"]))
        source = prepared
    commands.append(
        [
            sys.executable,
            "-u",
            "-m",
            "omnihoi.stage_pd_replay.optimize_keyframes",
            "--input",
            source,
            "--out-dir",
            output,
            "--config",
            PHYSICS_ROOT / "configs/shadow.toml",
            "--collision-cache",
            DATA_ROOT / ".cache/physics/coacd",
            "--tag",
            name,
            *optimizer_args(spec, "xhand", args.workers),
        ]
    )
    log = output / "refine.log"
    print(f"Refining {name}", flush=True)
    with log.open("w") as stream:
        for command in commands:
            status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
            if status:
                break
    if status:
        raise RuntimeError(f"{name} exited with status {status}. See {log}")
    print(f"Finished {name} in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Refine hand keyframes for a collection of reconstructed scenes."
    )
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=REPO_ROOT / "examples/tasks.json")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--initialize", dest="initialize", action="store_true", default=True)
    inputs.add_argument("--prepared", dest="initialize", action="store_false")
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.jobs < 1:
        parser.error("--workers and --jobs must be positive")
    tasks = json.loads(args.tasks.read_text())
    tasks = tasks.get("tasks", tasks)
    names = list(dict.fromkeys(args.clips or tasks))
    for name in names:
        if name not in tasks or Path(name).name != name or name == "..":
            parser.error(f"Unknown clip {name!r}")
        for file in ("input_kf.npz", "input_kf.keyframes.npz"):
            if not (args.inputs / name / file).is_file():
                parser.error(f"Missing {args.inputs / name / file}")
    failed = []
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(refine, name, tasks[name], args) for name in names]
        for job in as_completed(jobs):
            try:
                job.result()
            except RuntimeError as exc:
                failed.append(str(exc))
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
