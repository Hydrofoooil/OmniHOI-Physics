"""Video preprocessing and hand detection helpers.

* video input: ``stage_input_video`` samples the motion-adaptive keyframes of one video (WiLoR motion proxy
  -> interpolation-error arc length, ``adaptive_sampling``) and materialises the per-frame input contract
  (``<REALIMAGE_ROOT>/<frame>/gen.png`` + ``prompt.json``) and ``scene_input_resolved.json``;
* per-frame bookkeeping: hand presence (SAM 3.1 and WiLoR must agree), the request marker, the "frame is
  complete" check;
* the numbered-stage manifest (``samples.json``) and the Stage 1-8 launcher.

Every frame id is the source video frame index (``frame_000013``); the camera is the scene record's.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

from omnihoi import layout
from omnihoi.config import load_hyper
from omnihoi.stage_alternating_refine.interaction_gate import (
    authoritative_hands_current,
    authoritative_hands_path,
    gate_path as interaction_gate_path,
    read_current_gate,
)
from omnihoi.stage_alternating_refine.provenance import (
    SCHEDULE_HYPER,
)
from omnihoi.stage_real_capture.adaptive_sampling import (
    default_max_gap,
    hand_motion_signals,
    observations_from_proxy_frames,
    observed_brackets,
    sampling_record,
    select_frames_by_arc_length,
    stencil_for_ratio,
)
from omnihoi.stage_real_capture.video_input import extract_selected_frames, file_sha256 as video_sha256


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SRC = os.path.join(PROJECT_ROOT, "src")
FRAME_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
# MoGe-3 is the only depth source (moge3.py); Depth Anything V2 and measured RGB-D were removed 2026-09-30
DEPTH_BACKEND = "moge3"
DEPTH_MODULE = "omnihoi.stage_real_capture.moge3"
INTERACTION_GATE_THRESHOLD_M = float(load_hyper(str(SCHEDULE_HYPER))["interaction_gate"]["threshold_m"])


def effective_contact(cfg, sample_id: str, contact_requested: bool) -> tuple[bool, dict | None]:
    """Resolve user contact intent through the current Stage4 surface gate."""
    if not contact_requested:
        return False, None
    gate = read_current_gate(cfg, "real", sample_id, INTERACTION_GATE_THRESHOLD_M)
    return (True, None) if gate is None else (bool(gate["contact"]), gate)


def hand_presence_path(cfg, sample_id: str) -> Path:
    return (
        Path(layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id))
        / "hand_presence.json"
    )


def reconstruction_request_path(cfg, sample_id: str) -> Path:
    return (
        Path(layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id))
        / "reconstruction_request.json"
    )


def frame_request_current(cfg, sample_id: str) -> bool:
    """A frame counts as requested-and-committed once its marker exists.

    The request fingerprint stays in the marker for the logs; it is not
    compared with the staged prompt.  ``--force`` rebuilds a frame.
    """
    prompt_path = Path(cfg.realimage_root) / sample_id / "prompt.json"
    marker_path = reconstruction_request_path(cfg, sample_id)
    return prompt_path.is_file() and marker_path.is_file() and marker_path.stat().st_size > 0


def commit_frame_request(cfg, sample_id: str) -> Path:
    prompt_path = Path(cfg.realimage_root) / sample_id / "prompt.json"
    prompt = json.loads(prompt_path.read_text())
    fingerprint = prompt.get("request_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError(f"{sample_id}: staged prompt lacks request_fingerprint")
    marker_path = reconstruction_request_path(cfg, sample_id)
    temporary = marker_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sample_id": sample_id,
                "request_fingerprint": fingerprint,
                "source_video": prompt.get("source_video"),
                "source_frame_index": prompt.get("source_frame_index"),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    os.replace(temporary, marker_path)
    return marker_path


def load_hand_presence(cfg, sample_id: str) -> dict | None:
    path = hand_presence_path(cfg, sample_id)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if value.get("classification") not in ("hand", "object_only"):
        return None
    return value


def classify_hand_presence(cfg, sample_id: str) -> dict:
    """Require WiLoR and SAM3.1 to agree before entering hand stages."""
    capture = Path(layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id))
    report_path = capture / "mask_text_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"{sample_id}: missing SAM3.1 mask report {report_path}")
    report = json.loads(report_path.read_text())
    sam_count = len(report.get("hands") or [])
    wilor_path = Path(layout.wilor_npz(cfg.out_root, "real", sample_id))
    wilor_count = 0
    if wilor_path.is_file():
        with np.load(wilor_path, allow_pickle=False) as data:
            wilor_count = int(np.asarray(data["n_hands"]).item())
    disagreement = (sam_count == 0) != (wilor_count == 0)
    if sam_count > 0 and wilor_count > 0:
        classification = "hand"
    else:
        # 2026-09-21: a frame where only one detector sees a hand (019 frame 104: SAM3.1=1,
        # WiLoR=0) used to abort the whole sequence; without a WiLoR hand there is nothing to
        # reconstruct, so the frame is treated as object-only (excluded from the hand stages and
        # from Stage 7/8) and the disagreement is recorded instead
        classification = "object_only"
        if disagreement:
            print(
                f"[hand_presence] {sample_id}: hand detector disagreement (SAM3.1={sam_count}, "
                f"WiLoR={wilor_count}); treated as object_only",
                flush=True,
            )
    value = {
        "schema_version": 1,
        "sample_id": sample_id,
        "classification": classification,
        "detector_disagreement": bool(disagreement),
        "sam3_1_hand_count": sam_count,
        "wilor_hand_count": wilor_count,
        "sam3_1_report": str(report_path),
        "wilor_result": str(wilor_path) if wilor_path.is_file() else None,
    }
    path = hand_presence_path(cfg, sample_id)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)
    print(
        f"[hand_presence] {sample_id}: {classification} (SAM3.1={sam_count}, WiLoR={wilor_count})",
        flush=True,
    )
    return value


def depth_output_current(cfg, sample_id: str) -> bool:
    """The anchored depth is reused whenever ``moge3.npz`` exists.

    The backend name and checkpoint identity recorded in the npz stay there
    for the logs; they are not compared with the staged request.
    """
    depth_path = (
        Path(layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id)) / "moge3.npz"
    )
    return depth_path.is_file() and depth_path.stat().st_size > 0


def object_geometry_output_current(cfg, sample_id: str) -> bool:
    """The object record is reused whenever it and its mesh exist.

    Backend, reconstruction and simulation-asset provenance stay in the
    sidecar JSONs for the logs; they are not compared with the request.
    """
    capture = Path(layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id))
    record_path = capture / "record.json"
    if not record_path.is_file() or record_path.stat().st_size == 0:
        return False
    try:
        record = json.loads(record_path.read_text())
        mesh = Path(record["obj_mesh"])
    except (KeyError, OSError, TypeError, json.JSONDecodeError):
        return False
    return mesh.is_file() and mesh.stat().st_size > 0


def frame_reconstruction_complete(cfg, sample_id: str, contact: bool) -> bool:
    """Use the authoritative hand result as the per-frame commit marker."""
    if not frame_request_current(cfg, sample_id):
        return False
    capture_dir = Path(layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id))
    record_path = capture_dir / "record.json"
    if not depth_output_current(cfg, sample_id):
        return False
    if not object_geometry_output_current(cfg, sample_id):
        return False
    presence = load_hand_presence(cfg, sample_id)
    if presence and presence["classification"] == "object_only":
        required = [
            record_path,
            capture_dir / "moge3.npz",
            capture_dir / "pose_fp.json",
            capture_dir / "objects_fp.json",
            capture_dir / "object_masks.json",
            hand_presence_path(cfg, sample_id),
        ]
        if not all(path.is_file() and path.stat().st_size > 0 for path in required):
            return False
        try:
            record = json.loads(record_path.read_text())
            object_mesh = Path(record["obj_mesh"])
        except (KeyError, OSError, json.JSONDecodeError):
            return False
        return object_mesh.is_file() and object_mesh.stat().st_size > 0

    stage4_path = Path(layout.stage4_npz(cfg.out_root, "real", sample_id))
    stage5_path = (
        Path(layout.sample_dir(cfg.out_root, layout.STAGE_POSE_REFINE, "real", sample_id)) / "result.npz"
    )
    contact_effective, interaction_gate = effective_contact(cfg, sample_id, contact)
    if contact and interaction_gate is None:
        return False
    if interaction_gate is not None and not authoritative_hands_current(
        authoritative_hands_path(cfg.out_root, "real", sample_id), interaction_gate
    ):
        return False
    if contact_effective:
        hand_path = (
            Path(layout.sample_dir(cfg.out_root, layout.STAGE_GRASP_REFINE, "real", sample_id))
            / "result.npz"
        )
    else:
        hand_path = stage4_path
    required = [
        record_path,
        capture_dir / "moge3.npz",
        capture_dir / "objects_fp.json",
        capture_dir / "object_masks.json",
        stage4_path,
        hand_path,
    ]
    if contact_effective:
        required.append(stage5_path)
    if not all(path.is_file() and path.stat().st_size > 0 for path in required):
        return False
    try:
        record = json.loads(record_path.read_text())
        object_mesh = Path(record["obj_mesh"])
    except (KeyError, OSError, json.JSONDecodeError):
        return False
    if not object_mesh.is_file() or object_mesh.stat().st_size == 0:
        return False
    if not contact_effective:
        return True

    stage1_path = Path(layout.wilor_npz(cfg.out_root, "real", sample_id))
    if not stage1_path.is_file() or stage1_path.stat().st_size == 0:
        return False
    stage5_dir = stage5_path.parent
    stage6_dir = hand_path.parent
    deliverables = [
        stage5_dir / "summary.json",
        stage5_dir / "config.json",
        stage5_dir / "loss_curve.csv",
        stage5_dir / "loss_curves.png",
        stage5_dir / f"{sample_id}_with_stage4.glb",
        stage6_dir / "summary.json",
        stage6_dir / "config.json",
        stage6_dir / "loss_curve.csv",
        stage6_dir / "loss_curves.png",
        stage6_dir / f"{sample_id}_with_stage5.glb",
    ]
    return all(path.is_file() and path.stat().st_size > 0 for path in deliverables)


def env_python(cfg, env_name: str) -> str:
    conda_root = os.path.dirname(os.path.dirname(os.path.dirname(cfg.conda_sh)))
    python = os.path.realpath(os.path.join(conda_root, "envs", env_name, "bin", "python"))
    if not os.path.exists(python):
        raise FileNotFoundError(f"conda env python not found: {env_name}")
    return python


def _camera_K(camera: dict, frame: dict) -> list[list[float]]:
    K = frame.get("intrinsics_3x3", camera.get("intrinsics_3x3"))
    arr = K if isinstance(K, list) else None
    if arr is None or len(arr) != 3 or any(not isinstance(row, list) or len(row) != 3 for row in arr):
        raise ValueError("camera/frame intrinsics_3x3 must be a 3x3 list")
    K = [[float(value) for value in row] for row in arr]
    if K[0][0] <= 0 or K[1][1] <= 0 or K[2] != [0.0, 0.0, 1.0]:
        raise ValueError(f"invalid intrinsics_3x3: {K}")
    return K


def motion_proxy_json(cfg, video_path: str, cache_root: Path) -> dict:
    """Run (or reuse) the WiLoR per-frame motion proxy for one video."""
    sha = video_sha256(video_path)
    cache_root.mkdir(parents=True, exist_ok=True)
    proxy_path = cache_root / f"motion_proxy_{sha[:20]}.json"
    checkpoint = Path(cfg.wilor_root) / "pretrained_models" / "wilor_final.ckpt"
    detector = Path(cfg.wilor_root) / "pretrained_models" / "detector.pt"
    if proxy_path.is_file():
        try:
            payload = json.loads(proxy_path.read_text())
        except (OSError, json.JSONDecodeError):
            payload = None
        # Schema 1 and 2 hold identical raw observations; only the derived
        # signal stored alongside them changed, and the selector recomputes it.
        if (
            payload
            and payload.get("schema_version") in (1, 2)
            and payload.get("video", {}).get("sha256") == sha
            and payload.get("wilor", {}).get("checkpoint_size") == checkpoint.stat().st_size
            and payload.get("wilor", {}).get("checkpoint_mtime_ns") == checkpoint.stat().st_mtime_ns
            and payload.get("wilor", {}).get("detector_size") == detector.stat().st_size
            and payload.get("wilor", {}).get("detector_mtime_ns") == detector.stat().st_mtime_ns
        ):
            return payload
    cmd = [
        env_python(cfg, cfg.wilor_env),
        "-m",
        "omnihoi.stage_real_capture.motion_proxy",
        "--video",
        video_path,
        "--wilor-root",
        cfg.wilor_root,
        "--out",
        str(proxy_path),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = SRC
    print(f"$ {' '.join(shlex.quote(part) for part in cmd)}", flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True)
    payload = json.loads(proxy_path.read_text())
    if payload.get("video", {}).get("sha256") != sha:
        raise RuntimeError("motion proxy was computed for a different video")
    return payload


def stage_input_video(
    cfg,
    *,
    video_path: str,
    sequence_id: str,
    sampling_ratio: float,
    max_frame_gap: int | None = None,
    object_prompt: str,
    object_candidates: list[str],
    hand_prompt: str,
    scene_record_json: str,
    primary_object_id: str,
    hand_stages: list[str],
    frame_indices: list[int] | None = None,
) -> tuple[list[str], dict]:
    """Sample one video's motion-adaptive keyframes and materialise the per-frame contract.

    The camera (resolution and K) and the object identities come from the task's scene record; the
    record's ``placed_objects`` carry each object's prompt text (or clicks) and mesh.
    """
    video_path = os.path.realpath(os.path.expanduser(video_path))
    sequence_id = str(sequence_id).strip()
    if not FRAME_ID_RE.fullmatch(sequence_id):
        raise ValueError(f"sequence_id must match {FRAME_ID_RE.pattern}: {sequence_id!r}")
    object_prompt = str(object_prompt).strip()
    hand_prompt = str(hand_prompt).strip()
    if not object_prompt:
        raise ValueError("object prompt must not be empty")
    if not hand_prompt:
        raise ValueError("hand prompt must not be empty")
    candidates = [object_prompt]
    for value in object_candidates:
        value = str(value).strip()
        if not value:
            raise ValueError("object candidate prompts must not be empty")
        if value not in candidates:
            candidates.append(value)

    frame_cache = Path(cfg.out_root) / "_sampled_video_frames"
    if frame_indices is not None:
        # An explicit, externally chosen keyframe list:
        # the motion proxy is not needed at all, which is the slow step on long clips.
        selected = np.asarray(sorted({int(v) for v in frame_indices}), int)
        if len(selected) == 0 or selected[0] < 0 or np.any(np.diff(selected) <= 0):
            raise ValueError("frame_indices must be strictly increasing and non-negative")
        sampling = {
            "mode": "reused_keyframes",
            "sampling_ratio": float(sampling_ratio),
            "max_gap_frames": None,
            "motion_source": "external_keyframe_list",
            "selected_source_frame_indices": selected.tolist(),
            "n_frames": int(selected[-1]),
        }
    else:
        proxy = motion_proxy_json(cfg, video_path, frame_cache)
        observations = observations_from_proxy_frames(proxy["frames"])
        brackets = observed_brackets(observations)
        signals, motion_channels = hand_motion_signals(
            observations, stencil=stencil_for_ratio(float(sampling_ratio)), return_channels=True
        )
        max_gap = int(max_frame_gap) if max_frame_gap else default_max_gap(float(sampling_ratio))
        selected = select_frames_by_arc_length(signals, float(sampling_ratio), max_gap, brackets)
        sampling = sampling_record(
            signals,
            selected,
            float(sampling_ratio),
            max_gap,
            "wilor_motion_proxy",
            channels=motion_channels,
            brackets=brackets,
        )
        sampling["motion_proxy_json"] = str(
            frame_cache / f"motion_proxy_{proxy['video']['sha256'][:20]}.json"
        )
        sampling["frames_with_hands"] = int(proxy.get("frames_with_hands", 0))
    extracted, video = extract_selected_frames(video_path, selected, sampling, frame_cache)
    input_mode = f"video_{sampling['mode']}"
    prompt_sampling = {
        key: sampling[key]
        for key in ("mode", "sampling_ratio", "max_gap_frames", "motion_source")
        if key in sampling
    }

    scene_record = str(Path(os.path.expanduser(str(scene_record_json))).resolve())
    scene_data = json.load(open(scene_record))
    source_camera = scene_data["fixed_camera"]
    source_width = int(source_camera["width"])
    source_height = int(source_camera["height"])
    if (source_width, source_height) != (video["width"], video["height"]):
        raise ValueError(
            "scene record camera must exactly match the video; "
            f"record={(source_width, source_height)}, "
            f"video={(video['width'], video['height'])}"
        )
    camera = {
        "width": source_width,
        "height": source_height,
        "intrinsics_3x3": _camera_K(source_camera, {}),
        "intrinsics_source": source_camera.get("intrinsics_source"),
        "simulation_record_json": scene_record,
    }
    valid_ids = set()
    for index, item in enumerate(scene_data.get("placed_objects") or []):
        valid_ids.add(str(index))
        for key in ("number", "geometry_name"):
            if item.get(key):
                valid_ids.add(str(item[key]))
    primary_object_id = str(primary_object_id)
    if primary_object_id not in valid_ids:
        raise ValueError(
            f"primary object {primary_object_id!r} not found in the scene record's placed_objects"
        )

    samples = []
    resolved_frames = []
    for row in extracted:
        frame_id = str(row["frame_id"])
        if not FRAME_ID_RE.fullmatch(frame_id):
            raise ValueError(f"sampled frame id is unsafe: {frame_id!r}")
        image_path = os.path.realpath(row["image_path"])
        sample_dir = os.path.join(cfg.realimage_root, frame_id)
        os.makedirs(sample_dir, exist_ok=True)
        gen_link = os.path.join(sample_dir, "gen.png")
        if os.path.lexists(gen_link):
            if not os.path.islink(gen_link):
                if os.path.realpath(gen_link) != image_path:
                    raise RuntimeError(f"refusing to overwrite existing non-symlink {gen_link}")
            elif os.path.realpath(gen_link) != image_path:
                os.remove(gen_link)
        if not os.path.lexists(gen_link):
            os.symlink(image_path, gen_link)

        prompt = {
            "object_candidates": candidates,
            "hand_prompt": hand_prompt,
            "allow_no_hand": True,
            "depth_backend": DEPTH_BACKEND,
            "object_geometry_backend": "sam3d_objects",
            "simulation_object_id": primary_object_id,
            "object_track_id": primary_object_id,
            "K_3x3": camera["intrinsics_3x3"],
            "contact": True,
            "source_video": video_path,
            "source_video_sha256": video["sha256"],
            "source_frame_index": int(row["source_frame_index"]),
            "source_timestamp_s": float(row["timestamp_s"]),
            "source_image_sha256": str(row["sha256"]),
            "sampling": prompt_sampling,
            "simulation_record_json": scene_record,
        }
        prompt["request_fingerprint"] = hashlib.sha256(
            json.dumps(prompt, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        prompt_tmp = os.path.join(sample_dir, "prompt.json.tmp")
        with open(prompt_tmp, "w") as stream:
            json.dump(prompt, stream, indent=2, allow_nan=False)
        os.replace(prompt_tmp, os.path.join(sample_dir, "prompt.json"))

        samples.append(frame_id)
        resolved_frames.append(
            {
                "frame_id": frame_id,
                "source_frame_index": int(row["source_frame_index"]),
                "timestamp_s": float(row["timestamp_s"]),
                "image_path": image_path,
                "image_sha256": str(row["sha256"]),
                "contact_requested": True,
                "allow_no_hand": True,
                "depth_backend": DEPTH_BACKEND,
                "object_geometry_backend": "sam3d_objects",
                "simulation_object_id": primary_object_id,
                "object_track_id": primary_object_id,
                "prompts": {"object": object_prompt, "object_candidates": candidates, "hand": hand_prompt},
                "intrinsics_3x3": camera["intrinsics_3x3"],
                "simulation_record_json": scene_record,
                "request_fingerprint": prompt["request_fingerprint"],
            }
        )

    if len(samples) < 1:
        raise RuntimeError(f"video sampling produced no frames: {video_path}")
    os.makedirs(cfg.out_root, exist_ok=True)
    resolved = {
        "schema_version": 2,
        "input_mode": input_mode,
        "sampling": sampling,
        "sequence_id": sequence_id,
        "source_video": video_path,
        "video": video,
        "task_output_root": cfg.out_root,
        "input_frame_root": cfg.realimage_root,
        "camera": camera,
        "simulation_record_json": scene_record,
        "simulation_object_id": primary_object_id,
        "object_track_id": primary_object_id,
        "depth_backend": DEPTH_BACKEND,
        "object_geometry_backend": "sam3d_objects",
        "hand_pipeline": {"enabled": True, "stages": hand_stages},
        "frames": resolved_frames,
    }
    resolved_path = os.path.join(cfg.out_root, "scene_input_resolved.json")
    with open(resolved_path + ".tmp", "w") as stream:
        json.dump(resolved, stream, indent=2, allow_nan=False)
    os.replace(resolved_path + ".tmp", resolved_path)
    print(
        f"[video_input] sampled {len(samples)} / {video['frame_count']} frames "
        f"({sampling['mode']}, ratio {sampling_ratio}) from {video_path}",
        flush=True,
    )
    return samples, resolved


def write_downstream_manifest(
    cfg, samples: list[str], require_records: bool = True, hand_present_only: bool = False
) -> str:
    """Write the structured sequence into the numbered hand-stage manifest."""
    rows = []
    object_only = []
    for sample_id in samples:
        presence = load_hand_presence(cfg, sample_id)
        if hand_present_only and presence and presence["classification"] == "object_only":
            object_only.append(sample_id)
            continue
        out_dir = layout.sample_dir(cfg.out_root, layout.STAGE_REAL_CAPTURE, "real", sample_id)
        record = os.path.join(out_dir, "record.json")
        gen = os.path.join(cfg.realimage_root, sample_id, "gen.png")
        prompt_path = os.path.join(cfg.realimage_root, sample_id, "prompt.json")
        prompt = json.load(open(prompt_path))
        contact_requested = bool(prompt["contact"])
        contact, interaction_gate = effective_contact(cfg, sample_id, contact_requested)
        if require_records and not (os.path.exists(record) and os.path.exists(gen)):
            raise FileNotFoundError(f"{sample_id}: object chain did not produce record/gen")
        rows.append(
            {
                "key": f"real/{sample_id}",
                "category": "real",
                "sample_id": sample_id,
                "gen_png": gen,
                "record_json": record,
                "n_hands": 0,
                "hand_indices": [],
                "exclude": False,
                "exclude_reason": "",
                "flags": {
                    "source": "video",
                    "structured_scene": True,
                    "video_input": True,
                    "source_video": prompt.get("source_video"),
                    "source_frame_index": prompt.get("source_frame_index"),
                    "sampling": prompt.get("sampling"),
                    "depth_backend": prompt.get("depth_backend", DEPTH_BACKEND),
                    "object_geometry_backend": prompt.get("object_geometry_backend"),
                    "simulation_object_id": prompt.get("simulation_object_id"),
                    "object_track_id": prompt.get("object_track_id"),
                    "contact": contact,
                    "contact_requested": contact_requested,
                    "interaction_gate_status": (
                        "pending"
                        if contact_requested and interaction_gate is None
                        else ("contact" if contact else "no_contact")
                    ),
                    "interaction_gate_result": (
                        str(interaction_gate_path(cfg.out_root, "real", sample_id))
                        if contact_requested
                        else None
                    ),
                    "retarget_source_mode": (
                        interaction_gate.get("retarget_source_mode")
                        if interaction_gate is not None
                        else None
                    ),
                    "retarget_source_result": (
                        str(
                            interaction_gate_path(cfg.out_root, "real", sample_id).with_name(
                                "authoritative_hands.npz"
                            )
                        )
                        if interaction_gate is not None
                        else None
                    ),
                    "retarget_hand_source_stage": (
                        {
                            str(row["hand_index"]): row["retarget_source_stage"]
                            for row in interaction_gate["per_hand"]
                        }
                        if interaction_gate is not None
                        else None
                    ),
                    "interaction_min_distance_mm": (
                        interaction_gate.get("min_surface_distance_mm")
                        if interaction_gate is not None
                        else None
                    ),
                    "interaction_gate_threshold_mm": (
                        INTERACTION_GATE_THRESHOLD_M * 1000.0 if contact_requested else None
                    ),
                    "retarget_source_stage": 6 if contact else 4,
                    "hand_presence": (presence["classification"] if presence else "unchecked"),
                },
            }
        )
    path = cfg.manifest_path
    with open(path + ".tmp", "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    label = "hand frames" if hand_present_only else "provisional frames"
    print(
        f"[scene_manifest] {path}: {len(rows)} {label}; object_only_skipped={len(object_only)}", flush=True
    )
    return path


def restrict_resolved_to_hand_manifest(cfg) -> list[str]:
    """Keep Stage 7/8 temporal order on frames with a reconstructed hand."""
    manifest = json.loads(Path(cfg.manifest_path).read_text())
    hand_ids = [str(row["sample_id"]) for row in manifest]
    hand_set = set(hand_ids)
    path = Path(cfg.out_root) / "scene_input_resolved.json"
    resolved = json.loads(path.read_text())
    original_ids = [str(frame["frame_id"]) for frame in resolved.get("frames", [])]
    resolved["frames"] = [
        frame for frame in resolved.get("frames", []) if str(frame["frame_id"]) in hand_set
    ]
    previous_object_only = [str(frame_id) for frame_id in resolved.get("object_only_frames", [])]
    newly_object_only = [frame_id for frame_id in original_ids if frame_id not in hand_set]
    resolved["object_only_frames"] = list(dict.fromkeys(previous_object_only + newly_object_only))
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(resolved, indent=2) + "\n")
    os.replace(temporary, path)
    print(
        f"[scene_resolved] hand_frames={len(hand_ids)} object_only={len(resolved['object_only_frames'])}",
        flush=True,
    )
    return hand_ids


def run_numbered_hand_pipeline(
    config_path: str,
    stages: list[str],
    force: bool,
    cuda_visible_devices: str | None = None,
    sample_id: str | None = None,
    contact_only: bool = False,
    workers: int = 1,
) -> None:
    allowed = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"]
    if not stages or any(stage not in allowed for stage in stages):
        raise ValueError(f"hand_pipeline.stages must use {allowed}: {stages}")
    positions = [allowed.index(stage) for stage in stages]
    if positions != sorted(set(positions)):
        raise ValueError(f"hand_pipeline.stages must be ordered and unique: {stages}")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"
    )
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        env["OMNIHOI_CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    project_root = os.path.dirname(env["PYTHONPATH"])

    def execute(module: str, selected: list[str], extra: list[str] = None):
        if not selected:
            return
        cmd = [sys.executable, "-m", module, "--config", config_path]
        cmd += ["--stages", ",".join(selected)]
        if sample_id:
            cmd += ["--sample", sample_id]
        if force:
            cmd.append("--force")
        cmd += list(extra or [])
        print(f"$ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=project_root, env=env, check=True)

    execute("omnihoi.main", [stage for stage in stages if stage in ("s1", "s2", "s3", "s4")])
    alternating_stages = [stage for stage in stages if stage in ("s5", "s6")]
    if alternating_stages and alternating_stages != ["s5", "s6"]:
        raise ValueError("formal alternating refinement requires Stage 5 and Stage 6 together")
    execute(
        "omnihoi.stage_alternating_refine.run",
        alternating_stages,
        extra=(["--contact-only"] if contact_only else None),
    )
    execute(
        "omnihoi.main",
        [stage for stage in stages if stage in ("s7", "s8")],
        extra=(["--workers", str(max(1, int(workers)))] if "s7" in stages and workers > 1 else None),
    )


def parse_gpu_ids(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("parallel inference requires at least one GPU id")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate GPU ids: {values}")
    return values
