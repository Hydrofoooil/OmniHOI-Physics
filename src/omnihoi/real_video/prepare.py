"""Inputs of a real-video task (any env with numpy + trimesh; ffmpeg on PATH or in workspace.FFMPEG_DIR).

  video    tasks/<task>/combined.mp4: the source clip re-encoded to constant 30 fps when it is not already
           (the physics input treats bundle rows as 30 fps; Stage 8 uses the true timestamps, so both must
           agree), then trimmed to frames 0..end_frame when the spec has one (the untrimmed 30 fps video is
           kept as combined_full.mp4).  A copy, not a symlink: the video entry names the output root after
           the video's real parent directory.  Placeholder meshes (3 cm spheres) carry each object's
           identity through the record-driven steps until SAM 3D replaces them.
  record   tasks/<task>/scene_record.json from the spec, the prepared video and K/<task>.json.

Both are skipped when present (the video) or rewritten (the record: a pure function of its inputs).

    python -m omnihoi.real_video.prepare --workspace <dir> [--tasks a,b] [--write-records]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import trimesh

from omnihoi.real_video.workspace import FFMPEG_DIR, FPS, Workspace


def _env() -> dict:
    return {**os.environ, "PATH": os.environ.get("PATH", "") + ":" + FFMPEG_DIR}


_FFMPEG: str | None = None


def _ffmpeg() -> str:
    """The first ffmpeg with the libx264 encoder: the one on PATH, then FFMPEG_DIR's static build."""
    global _FFMPEG
    if _FFMPEG is None:
        tried = []
        for cand in (shutil.which("ffmpeg"), os.path.join(FFMPEG_DIR, "ffmpeg")):
            if not cand or not os.access(cand, os.X_OK) or cand in tried:
                continue
            tried.append(cand)
            enc = subprocess.run([cand, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
            if " libx264 " in enc:
                _FFMPEG = cand
                break
        if _FFMPEG is None:
            raise RuntimeError(f"no ffmpeg with libx264 (tried {tried or 'none'}; FFMPEG_DIR={FFMPEG_DIR})")
    return _FFMPEG


def probe(path: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_env(),
    ).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(v) for v in s["r_frame_rate"].split("/"))
    anum, aden = (int(v) for v in s["avg_frame_rate"].split("/"))
    return {
        "width": int(s["width"]),
        "height": int(s["height"]),
        "r_fps": num / den,
        "avg_fps": anum / max(aden, 1),
        "frames": int(s["nb_read_frames"]),
    }


def _encode(inputs: list[str], output: Path) -> None:
    """ffmpeg <inputs/filters> -c:v libx264 -crf 12 -preset slow -pix_fmt yuv420p -an <output> (options after the
    output file would be ignored)."""
    subprocess.run(
        [
            _ffmpeg(),
            "-v",
            "error",
            "-y",
            *inputs,
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output),
        ],
        check=True,
        env=_env(),
    )


def prepare_video(ws: Workspace, task: str) -> dict:
    spec = ws.spec(task)
    video = ws.video(task)
    full = video.with_name("combined_full.mp4")
    dst = full if full.exists() else video
    src = ws.source_video(task)
    info = probe(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfr30 = abs(info["r_fps"] - FPS) < 1e-6 and abs(info["avg_fps"] - FPS) < 1e-3
    if not dst.exists():
        if cfr30:
            shutil.copy2(src, dst)
        else:
            tmp = dst.with_suffix(".tmp.mp4")
            _encode(["-i", str(src), "-vf", f"fps={FPS:g}"], tmp)
            tmp.replace(dst)
    meta = {
        "source": str(src),
        "source_probe": info,
        "resampled_to_30fps": not cfr30,
        "video": str(dst),
        "probe": probe(dst),
    }
    if spec.get("end_frame") is not None:
        end = int(spec["end_frame"])
        if not full.exists():
            video.rename(full)
        if not video.exists():
            tmp = video.with_suffix(".tmp.mp4")
            _encode(["-i", str(full), "-frames:v", str(end + 1)], tmp)
            tmp.replace(video)
        meta.update({"trimmed_end_frame": end, "untrimmed_video": str(full), "probe": probe(video)})
    (ws.task_dir(task) / "video_prep.json").write_text(json.dumps(meta, indent=1))
    (ws.task_dir(task) / "objects").mkdir(exist_ok=True)
    for o in spec["objects"]:
        path = ws.object_mesh(task, o["number"])
        if not path.exists():
            trimesh.creation.icosphere(subdivisions=2, radius=0.03).export(path)
    print(
        f"[prepare] {task}: {meta['probe']['frames']} frames {meta['probe']['width']}x{meta['probe']['height']} "
        f"@ {meta['probe']['r_fps']:.2f} fps (source {info['frames']} @ {info['avg_fps']:.2f}, resampled {not cfr30}"
        f"{', trimmed to ' + str(spec['end_frame']) if spec.get('end_frame') is not None else ''})",
        flush=True,
    )
    return meta


def write_record(ws: Workspace, task: str) -> Path:
    spec = ws.spec(task)
    meta = json.loads((ws.task_dir(task) / "video_prep.json").read_text())
    k_doc = json.loads(ws.intrinsics(task).read_text())
    n = int(meta["probe"]["frames"])
    if (int(k_doc["width"]), int(k_doc["height"])) != (
        int(meta["probe"]["width"]),
        int(meta["probe"]["height"]),
    ):
        raise ValueError(
            f"{task}: K was estimated at {k_doc['width']}x{k_doc['height']}, the video is "
            f"{meta['probe']['width']}x{meta['probe']['height']}"
        )
    record = {
        "schema_version": 2,
        "record_kind": "real_video_pseudo_record",
        "note": "MoGe-3 estimates the intrinsics. The camera frame defines the initial world frame.",
        "fixed_camera": {
            "width": int(meta["probe"]["width"]),
            "height": int(meta["probe"]["height"]),
            "intrinsics_3x3": k_doc["intrinsics_3x3"],
            "intrinsics_source": k_doc["source"],
            "quat_wxyz_ros": [1.0, 0.0, 0.0, 0.0],
            "position": [0.0, 0.0, 0.0],
        },
        "video": {
            "path": str(ws.video(task)),
            "fps": FPS,
            "frame_count": n,
            "source_frame_ids": list(range(n)),
            "reconstruction_supported": True,
        },
        "placed_objects": [
            {
                "number": o["number"],
                "name": o["name"],
                "role": o.get("role", "object"),
                "geometry_name": o["number"],
                "prompt_text": o["prompt_text"],
                **({"prompt_pick": o["prompt_pick"]} if o.get("prompt_pick") else {}),
                **({"prompt_points_xy": o["prompt_points_xy"]} if o.get("prompt_points_xy") else {}),
                "mesh": str(ws.object_mesh(task, o["number"])),
            }
            for o in spec["objects"]
        ],
        "tool": spec["tool"],
    }
    path = ws.record(task)
    path.write_text(json.dumps(record, indent=1))
    print(
        f"[prepare] {task}: scene_record.json written (fx {k_doc['intrinsics_3x3'][0][0]:.1f}, {n} frames)",
        flush=True,
    )
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument(
        "--tasks", default=None, help="comma-separated subset (default: every task not dropped)"
    )
    ap.add_argument(
        "--write-records", action="store_true", help="write the scene records (needs K/<task>.json)"
    )
    a = ap.parse_args()
    ws = Workspace(a.workspace)
    names = (
        a.tasks.split(",")
        if a.tasks
        else [t for t, s in ws.specs()["tasks"].items() if not s.get("dropped")]
    )
    for task in names:
        write_record(ws, task) if a.write_records else prepare_video(ws, task)


if __name__ == "__main__":
    main()
