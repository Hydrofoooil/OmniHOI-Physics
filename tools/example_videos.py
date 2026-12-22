"""Install RGB clips, verify their hashes against examples/videos.csv and prepare video workspaces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "examples/videos.csv"
SOURCE = Path("data/OmniHOI_sim_source/tasks")


def catalog(index: Path = INDEX) -> dict[str, dict[str, str]]:
    with index.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    entries = {row["clip"]: row for row in records}
    if not entries or len(entries) != len(records) or len({r["task"] for r in records}) != len(records):
        raise ValueError("Expected a unique clip ID and task name per video")
    for clip, row in entries.items():
        if not re.fullmatch("[A-Za-z0-9_-]+", clip) or not re.fullmatch("[A-Za-z0-9_-]+", row["task"]):
            raise ValueError("Invalid clip or task name")
        if not re.fullmatch("[a-f0-9]{64}", row["sha256"]) or int(row["bytes"]) <= 0:
            raise ValueError(f"Invalid file metadata for {clip}")
    return entries


def relative_video(row):
    return SOURCE / row["task"] / "combined.mp4"


def verify(path: Path, row):
    if not path.is_file() or path.stat().st_size != int(row["bytes"]):
        raise ValueError(f"Missing video or incorrect file size at {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Checksum mismatch at {path}")


def install(archive: Path, root: Path, entries):
    """Reject unexpected files and validate each clip before writing it."""
    expected = {relative_video(row).as_posix(): row for row in entries.values()}
    with ZipFile(archive) as package:
        if len(package.infolist()) != len(expected) or set(package.namelist()) != set(expected):
            raise ValueError("Archive does not match the video index")
        for name, row in expected.items():
            target = root / name
            if target.exists() or target.is_symlink():
                verify(target, row)
                continue
            if package.getinfo(name).file_size != int(row["bytes"]):
                raise ValueError(f"Unexpected video size for {name}")
            data = package.read(name)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)


def custom_task(prompts, masses):
    if not prompts or len(prompts) != len(masses) or not all(p.strip() for p in prompts):
        raise ValueError("Supply one description and mass per object, with the tool first")
    if not all(math.isfinite(m) and m > 0 for m in masses):
        raise ValueError("All masses must be positive and finite in kilograms")
    objects = []
    for i, (prompt, mass) in enumerate(zip(prompts, masses, strict=True)):
        role = "tool" if i == 0 else "object"
        number = role if i < 2 else f"object_{i}"
        objects.append(dict(number=number, name=prompt, role=role, prompt_text=prompt, mass_kg=mass))
    return dict(tool="tool", objects=objects)


def workspace(path: Path, root: Path, entries, clip=None, prompts=None, masses=None):
    if prompts:
        specs = {clip: custom_task(prompts, masses)}
    else:
        specs = json.loads((root / "examples/tasks.json").read_text())
        if specs.keys() != entries.keys():
            raise ValueError("Example task IDs must match the video index")
        if clip:
            specs = {clip: specs[clip]}
    for key, spec in specs.items():
        spec["clip"] = f"{entries[key]['task']}/combined.mp4"
    document = {"source_dir": str((root / SOURCE).resolve()), "tasks": specs}
    path.mkdir(exist_ok=True, parents=True)
    target = path / "tasks.json"
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except ValueError as error:
            raise SystemExit(f"Invalid task specification in {target}.") from error
        if existing != document:
            raise SystemExit(f"{target} contains a different configuration. Choose a new workspace.")
        return
    with target.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", help="Omit to verify installed videos")
    parser.add_argument("--workspace", type=Path, help="Video workspace for one or more tasks")
    parser.add_argument("--clip", help="Clip ID in examples/videos.csv")
    parser.add_argument("--prompts", nargs="+", metavar="TEXT", help="Object descriptions, tool first")
    parser.add_argument("--masses", nargs="+", type=float, metavar="KG", help="Masses in prompt order")
    args = parser.parse_args()
    entries = catalog()
    if args.clip and not args.workspace:
        parser.error("--clip requires --workspace")
    if args.prompts or args.masses:
        if not (args.clip and args.prompts and args.masses):
            parser.error("Custom prompts require --clip, --prompts and --masses")
        if len(args.prompts) != len(args.masses):
            parser.error("Supply one mass per object description")
    if args.clip and args.clip not in entries:
        parser.error("Unknown clip ID. See examples/videos.csv")
    if args.archive:
        install(args.archive, ROOT, entries)
    for row in entries.values():
        verify(ROOT / relative_video(row), row)
    print(f"Verified {len(entries)} RGB videos in {SOURCE}")
    if args.workspace:
        workspace(args.workspace, ROOT, entries, args.clip, args.prompts, args.masses)
        print(f"Workspace ready at {args.workspace / 'tasks.json'}")


if __name__ == "__main__":
    main()
