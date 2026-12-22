"""Deterministic keyframes extracted from a source video: the motion-adaptive index list chosen by
``adaptive_sampling`` is decoded once into an immutable cache keyed by the video content hash and the
selection.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: str | Path) -> dict:
    video_path = Path(path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"video input does not exist: {video_path}")
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is required for video keyframe sampling")
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams") or []
    if len(streams) != 1:
        raise ValueError(f"expected exactly one primary video stream in {video_path}; got {len(streams)}")
    stream = streams[0]
    width = int(stream["width"])
    height = int(stream["height"])
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    fps = float(Fraction(str(rate))) if rate and rate != "0/0" else 0.0
    frame_count_raw = stream.get("nb_frames")
    frame_count = int(frame_count_raw) if frame_count_raw not in (None, "", "N/A") else None
    duration_raw = stream.get("duration")
    duration_s = float(duration_raw) if duration_raw not in (None, "", "N/A") else None
    if width <= 0 or height <= 0 or fps <= 0.0:
        raise ValueError(
            f"invalid video metadata for {video_path}: width={width}, height={height}, fps={fps}"
        )
    if frame_count is not None and frame_count <= 0:
        raise ValueError(f"video has no frames: {video_path}")
    return {
        "path": str(video_path),
        "sha256": file_sha256(video_path),
        "size": video_path.stat().st_size,
        "mtime_ns": video_path.stat().st_mtime_ns,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
    }


def _selection_marker_current(marker_path: Path, video: dict, selection_sha256: str) -> dict | None:
    if not marker_path.is_file():
        return None
    try:
        marker = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if (
        marker.get("schema_version") != 2
        or marker.get("video_sha256") != video["sha256"]
        or marker.get("selection_sha256") != selection_sha256
    ):
        return None
    frames = marker.get("frames")
    if not isinstance(frames, list) or len(frames) < 1:
        return None
    for row in frames:
        path = Path(str(row.get("image_path", "")))
        if not path.is_file() or path.stat().st_size == 0 or row.get("sha256") != file_sha256(path):
            return None
    return marker


def extract_selected_frames(
    video_path: str | Path, source_indices, sampling: dict, cache_root: str | Path
) -> tuple[list[dict], dict]:
    """Extract an explicit, strictly increasing list of source frame indices.

    Used by motion-adaptive sampling. Frames are decoded sequentially with
    OpenCV so index ``n`` is the n-th decoded frame, the same convention as the
    ffmpeg ``select`` stride path. The cache key covers the video content and
    the selection (mode, parameters, chosen indices), never the run directory.
    """
    indices = [int(value) for value in source_indices]
    if (
        len(indices) < 1
        or any(isinstance(value, bool) for value in source_indices)
        or indices[0] < 0
        or any(b <= a for a, b in zip(indices, indices[1:]))
    ):
        raise ValueError("source_indices must be strictly increasing and non-negative")
    video = probe_video(video_path)
    selection = {
        "mode": str(sampling.get("mode")),
        "sampling_ratio": sampling.get("sampling_ratio"),
        "max_gap_frames": sampling.get("max_gap_frames"),
        "motion_source": sampling.get("motion_source"),
        "selected_source_frame_indices": indices,
    }
    selection_sha256 = hashlib.sha256(
        json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "schema_version": 2,
                "video_sha256": video["sha256"],
                "selection_sha256": selection_sha256,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    root = Path(cache_root).expanduser().resolve()
    cache_dir = root / fingerprint[:20]
    marker_path = cache_dir / "extraction.json"
    current = _selection_marker_current(marker_path, video, selection_sha256)
    if current is not None:
        return list(current["frames"]), dict(current["video"])

    import cv2

    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f".{fingerprint[:20]}.{os.getpid()}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    try:
        capture = cv2.VideoCapture(video["path"])
        if not capture.isOpened():
            raise RuntimeError(f"cannot decode video: {video['path']}")
        wanted = set(indices)
        frames = []
        decoded = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if decoded in wanted:
                frame_id = f"frame_{decoded:06d}"
                destination = temporary / f"{frame_id}.png"
                if not cv2.imwrite(str(destination), image):
                    raise RuntimeError(f"failed to write {destination}")
                frames.append(
                    {
                        "frame_id": frame_id,
                        "source_frame_index": decoded,
                        "timestamp_s": decoded / video["fps"],
                        "image_path": str(cache_dir / destination.name),
                        "sha256": file_sha256(destination),
                    }
                )
            decoded += 1
            if decoded > indices[-1]:
                break
        capture.release()
        if len(frames) != len(indices):
            raise RuntimeError(
                f"selected frame extraction produced {len(frames)} of "
                f"{len(indices)} frames from {video['path']}"
            )
        marker = {
            "schema_version": 2,
            "input_mode": f"video_{selection['mode']}",
            "video_sha256": video["sha256"],
            "selection_sha256": selection_sha256,
            "selection": selection,
            "video": {
                **video,
                "frame_stride": None,
                "sampling_ratio": selection["sampling_ratio"],
                "sample_count": len(frames),
            },
            "frames": frames,
        }
        (temporary / "extraction.json").write_text(json.dumps(marker, indent=2, allow_nan=False) + "\n")
        if cache_dir.exists():
            other = _selection_marker_current(cache_dir / "extraction.json", video, selection_sha256)
            if other is not None:
                shutil.rmtree(temporary)
                return list(other["frames"]), dict(other["video"])
            shutil.rmtree(cache_dir)
        os.replace(temporary, cache_dir)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return frames, dict(marker["video"])
