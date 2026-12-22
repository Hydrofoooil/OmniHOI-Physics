"""Where a real video's inputs and outputs live (the real-video counterpart of ``omnihoi.layout``).

A workspace is one directory holding

  tasks.json                        the task specs (below)
  tasks/<task>/combined.mp4         the 30 fps video the chain reads (trimmed when the spec has end_frame)
  tasks/<task>/combined_full.mp4    the untrimmed 30 fps video (only for trimmed tasks)
  tasks/<task>/video_prep.json      probe of source and prepared video
  tasks/<task>/objects/<n>.obj      placeholder sphere until SAM 3D, then the SAM 3D mesh
  tasks/<task>/scene_record.json    pseudo scene record: camera (self-estimated K; camera = world), objects
                                    with their prompts, frame ids
  K/<task>.json                     MoGe-3 self-estimated intrinsics
  OmniHOI_outputs_<task>/           the Shadow root: every stage, _world/, _sam3d/, replay/
  OmniHOI_outputs_<task>__<hand>/   another robot hand: symlinks to the Shadow root for everything up to
                                    Stage 6, its own Stage 7 / 8 / replay
  _logs/

tasks.json = {"source_dir": <directory of the source clips>, "tasks": {<task>: spec}}; spec keys:
  clip            source file under source_dir (default <task>.mp4)
  tool            number of the object the replay is aligned by and scored on
  objects         [{number, name, role?, prompt_text, prompt_pick?, prompt_points_xy?, sam3d_frame?, mass_kg}]
                  prompt_points_xy: clicks on the first sampled frame for objects no text finds;
                  sam3d_frame: frame id SAM 3D reconstructs this object from (default: automatic choice)
  end_frame       keep 30 fps frames 0..end_frame (after it the single object leaves the frame)
  frame_indices   optional source frames to use instead of motion-adaptive sampling
  table_prompts   support-surface words for table_mask, "|"-separated
  dropped         reason; the task is refused
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# Keep symlink paths consistent between recorded frame metadata and replay.
REPO = Path(os.path.abspath(__file__)).parents[3]
PHYSICS_PYTHON = Path(os.environ.get("OMNIHOI_PHYSICS_PYTHON", REPO / ".venv-phys" / "bin" / "python"))
# appended to PATH (never prepended: a directory ahead of the active conda env makes `conda activate`
# leave /usr/bin/python first).  A static ffmpeg 7.0.2 with libx264 (see its README.txt): the re-encode
# uses the first ffmpeg with libx264, the system one when the host has it, else this one (the A800-2
# container has none in a non-interactive shell)
FFMPEG_DIR = os.environ.get("OMNIHOI_FFMPEG_DIR", str(REPO / "tools" / "ffmpeg" / "bin"))
DEFAULT_CONFIG = "configs/mine-itw.env"
HYPER = REPO / "configs" / "real_video" / "hyper_v14.yaml"
HYPER_PASS1 = REPO / "configs" / "real_video" / "hyper_pass1.yaml"
HANDS = ("shadow", "sharpa_wave", "xhand")
STAGE7_HYPER = {
    "xhand": REPO / "configs" / "hyper_dex_retarget_xhand.yaml",
    "shadow": REPO / "configs" / "hyper_dex_retarget.yaml",
    "sharpa_wave": REPO / "configs" / "hyper_dex_retarget_sharpa_wave.yaml",
}
SAMPLING_RATIO = 0.2  # motion-adaptive keyframes: 20 % of the video frames
FPS = 30.0  # every prepared video is constant 30 fps (the physics input assumes it)


def reconstruction_ready(root: Path) -> bool:
    try:
        frames = json.loads((root / "scene_input_resolved.json").read_text())["frames"]
        samples = json.loads((root / "samples.json").read_text())
        results = json.loads((root / "alternating_report.json").read_text())["samples"]
        if not samples or [row["sample_id"] for row in samples] != [f["frame_id"] for f in frames]:
            return False
        by_key = {result["key"]: result for result in results}
        if len(samples) != len(by_key) or len(results) != len(by_key):
            return False
        for row in samples:
            result = by_key[row["key"]]
            flags = row["flags"]
            if result["interaction_gate_contact"] != flags["contact"]:
                return False
            if result["authoritative_hands_result"] != flags["retarget_source_result"]:
                return False
            required = ["interaction_gate_result", "authoritative_hands_result"]
            if flags["contact"]:
                required.extend(["stage5_result", "stage6_result"])
            for name in required:
                path = Path(result[name])
                if not path.is_file() or not path.stat().st_size:
                    return False
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False
    return True


class Workspace:
    def __init__(self, directory: str | Path):
        self.dir = Path(os.path.abspath(directory))
        self.tasks_json = self.dir / "tasks.json"
        self.logs = self.dir / "_logs"

    def specs(self) -> dict:
        return json.loads(self.tasks_json.read_text())

    def spec(self, task: str, allow_dropped: bool = False) -> dict:
        tasks = self.specs()["tasks"]
        if task not in tasks:
            raise KeyError(f"{task} is not in {self.tasks_json}")
        spec = tasks[task]
        if spec.get("dropped") and not allow_dropped:
            raise SystemExit(f"{task} dropped: {spec['dropped']}")
        return spec

    def source_video(self, task: str) -> Path:
        spec = self.spec(task, allow_dropped=True)
        return Path(self.specs()["source_dir"]) / (spec.get("clip") or f"{task}.mp4")

    def task_dir(self, task: str) -> Path:
        return self.dir / "tasks" / task

    def video(self, task: str) -> Path:
        return self.task_dir(task) / "combined.mp4"

    def record(self, task: str) -> Path:
        return self.task_dir(task) / "scene_record.json"

    def object_mesh(self, task: str, number: str) -> Path:
        return self.task_dir(task) / "objects" / f"{number}.obj"

    def intrinsics(self, task: str) -> Path:
        return self.dir / "K" / f"{task}.json"

    def root(self, task: str, hand: str = "shadow") -> Path:
        if hand not in HANDS:
            raise ValueError(f"hand must be one of {HANDS}, got {hand!r}")
        return self.dir / (
            f"OmniHOI_outputs_{task}" if hand == "shadow" else f"OmniHOI_outputs_{task}__{hand}"
        )
