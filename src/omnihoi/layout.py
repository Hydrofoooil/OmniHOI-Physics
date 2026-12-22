"""Single source of truth for output paths and file names.

An OUT_ROOT is organised in one of two layouts, chosen per root:

* ``by_stage`` (the legacy default) mirrors v2p: every stage owns one
  directory that holds all samples,
  ``<root>/<stage>/<category>/<sample_id>...``.
* ``by_sample`` gives every sample one directory that holds all of its stage
  outputs, ``<root>/<category>/<sample_id>/<stage>...``; a stage whose
  per-sample deliverable is a single file (Stage 1–4) stores it as
  ``<root>/<category>/<sample_id>/<stage><suffix>``.  Batch-level stage files
  (``report.csv``, ``config_resolved.yaml``, ``align_report.csv``,
  ``report.json``) live under ``<root>/_reports/<stage>/``.

The layout of a root is declared by ``OUT_LAYOUT`` in the .env
(``by_stage`` / ``by_sample`` / ``auto``; ``load_config`` registers it for the
process) and recorded in ``<root>/layout.json`` so a tool that receives only
an output root can resolve it; a root without a marker is ``by_stage``.

Sequence-level outputs (``0_real_capture/sequences``, ``8_motion_plan``,
``9_physics_refine``) are not per-sample and keep the same path in both
layouts.

Category names may contain spaces, ampersands and Unicode characters.
Pass paths as separate arguments or use shlex.quote for shell commands.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os

STAGE_WILOR = "1_wilor_mano_camera"  # rebuilt pipeline, numbered stages
STAGE_DETECTOR_KEYPOINTS = "2_detector keypoints"
STAGE_MOGE_ALIGN = "3_MoGe_obj_align"
STAGE_MOGE_OBJ_HAND_ALIGN = "4_MoGe_obj_hand_align"
STAGE_INTERACTION_GATE = "4b_interaction_gate"
STAGE_POSE_REFINE = "5_pose_refine"
STAGE_GRASP_REFINE = "6_grasp_refine"
STAGE_DEX_RETARGET = "7_dex_retarget"
STAGE_MOTION_PLAN = "8_motion_plan"
STAGE_PHYSICS_REFINE = "9_physics_refine"

# Real-world branch: SAM3 object mask + SAM 3D Objects mesh/pose -> synthetic
# record.json feeding the numbered stages. Sorted before s1 in OUT_ROOT.
STAGE_REAL_CAPTURE = "0_real_capture"


# Shared cache for both Stage 6 implementations. Entries carry their own input
# fingerprint, so the parallel runners can safely reuse the same object grid.
CACHE_OBJECT_SDF = "_cache/object_sdf"

LAYOUT_BY_STAGE = "by_stage"
LAYOUT_BY_SAMPLE = "by_sample"
LAYOUT_AUTO = "auto"
LAYOUTS = (LAYOUT_BY_STAGE, LAYOUT_BY_SAMPLE)
LAYOUT_MARKER = "layout.json"
LAYOUT_MARKER_SCHEMA = 1
STAGE_REPORTS = "_reports"  # by_sample: batch-level stage files

# Per-sample stages whose deliverable is a directory ...
PER_SAMPLE_DIR_STAGES = (
    STAGE_REAL_CAPTURE,
    STAGE_INTERACTION_GATE,
    STAGE_POSE_REFINE,
    STAGE_GRASP_REFINE,
    STAGE_DEX_RETARGET,
    CACHE_OBJECT_SDF,
)
# ... and those whose deliverable is one file per suffix.
PER_SAMPLE_FILE_STAGES = {
    STAGE_WILOR: (".npz",),
    STAGE_DETECTOR_KEYPOINTS: (".png",),
    STAGE_MOGE_ALIGN: (".glb",),
    STAGE_MOGE_OBJ_HAND_ALIGN: (".npz", ".glb"),
}
PER_SAMPLE_STAGES = PER_SAMPLE_DIR_STAGES + tuple(PER_SAMPLE_FILE_STAGES)
SEQUENCE_STAGES = (STAGE_MOTION_PLAN, STAGE_PHYSICS_REFINE)

_registered: dict[str, str] = {}


def _key(out_root: str | os.PathLike) -> str:
    return os.path.realpath(os.fspath(out_root))


def read_layout_marker(out_root: str | os.PathLike) -> str | None:
    """Layout recorded in ``<root>/layout.json``; None when absent."""
    path = os.path.join(os.fspath(out_root), LAYOUT_MARKER)
    if not os.path.isfile(path):
        return None
    with open(path) as stream:
        data = json.load(stream)
    mode = data.get("layout")
    if data.get("schema_version") != LAYOUT_MARKER_SCHEMA or mode not in LAYOUTS:
        raise ValueError(f"{path}: unsupported layout marker {data!r}")
    return mode


def register_layout(out_root: str | os.PathLike, requested: str) -> str:
    """Bind ``out_root`` to the .env ``OUT_LAYOUT`` for this process.

    ``auto`` follows the root's ``layout.json`` (``by_stage`` without one).
    """
    out_root = os.fspath(out_root)
    if requested not in LAYOUTS + (LAYOUT_AUTO,):
        raise ValueError(f"OUT_LAYOUT must be one of {LAYOUTS + (LAYOUT_AUTO,)}, got {requested!r}")
    if requested == LAYOUT_AUTO:
        marker = read_layout_marker(out_root) if os.path.isdir(out_root) else None
        mode = marker or LAYOUT_BY_STAGE
    else:
        mode = requested
    _registered[_key(out_root)] = mode
    return mode


def layout_mode(out_root: str | os.PathLike) -> str:
    """Layout of ``out_root``: registered by load_config, else its marker,
    else ``by_stage``."""
    key = _key(out_root)
    mode = _registered.get(key)
    if mode is None:
        mode = read_layout_marker(out_root) or LAYOUT_BY_STAGE
        _registered[key] = mode
    return mode


def _write_layout_marker(out_root: str, mode: str) -> None:
    path = os.path.join(out_root, LAYOUT_MARKER)
    temporary = path + f".tmp.{os.getpid()}"
    with open(temporary, "w") as stream:
        json.dump({"schema_version": LAYOUT_MARKER_SCHEMA, "layout": mode}, stream, indent=2)
        stream.write("\n")
    os.replace(temporary, path)
    _registered[_key(out_root)] = mode


# --- path functions ---------------------------------------------------------


def _sample_dir(mode: str, out_root: str, stage: str, category: str, sample_id: str) -> str:
    if mode == LAYOUT_BY_SAMPLE:
        return os.path.join(out_root, category, sample_id, stage)
    return os.path.join(out_root, stage, category, sample_id)


def _sample_file(mode: str, out_root: str, stage: str, category: str, sample_id: str, suffix: str) -> str:
    if mode == LAYOUT_BY_SAMPLE:
        return os.path.join(out_root, category, sample_id, stage + suffix)
    return os.path.join(out_root, stage, category, sample_id + suffix)


def _stage_root(mode: str, out_root: str, stage: str) -> str:
    if mode == LAYOUT_BY_SAMPLE:
        return os.path.join(out_root, STAGE_REPORTS, stage)
    return os.path.join(out_root, stage)


def sample_dir(out_root: str, stage: str, category: str, sample_id: str) -> str:
    """Directory for one sample's outputs of a stage."""
    out_root = os.fspath(out_root)
    return _sample_dir(layout_mode(out_root), out_root, stage, category, sample_id)


def sample_file(out_root: str, stage: str, category: str, sample_id: str, suffix: str) -> str:
    """Path of a stage whose per-sample deliverable is one file (Stage 1–4)."""
    out_root = os.fspath(out_root)
    return _sample_file(layout_mode(out_root), out_root, stage, category, sample_id, suffix)


def stage_root(out_root: str, stage: str) -> str:
    """Directory of a stage's batch-level files (reports, resolved configs)."""
    out_root = os.fspath(out_root)
    return _stage_root(layout_mode(out_root), out_root, stage)


def wilor_npz(out_root: str, category: str, sample_id: str) -> str:
    """One npz per sample (all hands stacked), not one per hand."""
    return sample_file(out_root, STAGE_WILOR, category, sample_id, ".npz")


def stage4_npz(out_root: str, category: str, sample_id: str) -> str:
    """Stage 4 registration result (also its commit marker)."""
    return sample_file(out_root, STAGE_MOGE_OBJ_HAND_ALIGN, category, sample_id, ".npz")


def object_sdf_npz(out_root: str, category: str, sample_id: str) -> str:
    """Cached object SDF grid shared by the Stage 5/6 runners."""
    return os.path.join(sample_dir(out_root, CACHE_OBJECT_SDF, category, sample_id), "sdf_grid.npz")


def iter_sample_files(out_root: str, stage: str, name: str) -> list[tuple[str, str, str]]:
    """``(category, sample_id, path)`` of every ``<stage>/<name>`` present.

    Discovery helper for tools that walk a root without a manifest; the
    formal runners iterate ``samples.json`` instead.
    """
    out_root = os.fspath(out_root)
    if layout_mode(out_root) == LAYOUT_BY_SAMPLE:
        pattern = os.path.join(glob.escape(out_root), "*", "*", glob.escape(stage), name)
        found = []
        for path in sorted(glob.glob(pattern)):
            sample_id = os.path.basename(os.path.dirname(os.path.dirname(path)))
            category = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path))))
            if category.startswith("_") or category in SEQUENCE_STAGES:
                continue
            found.append((category, sample_id, path))
        return found
    pattern = os.path.join(glob.escape(out_root), glob.escape(stage), "*", "*", name)
    return [
        (
            os.path.basename(os.path.dirname(os.path.dirname(path))),
            os.path.basename(os.path.dirname(path)),
            path,
        )
        for path in sorted(glob.glob(pattern))
    ]


def sequence_dir(out_root: str, sequence_id: str) -> str:
    """Directory for one structured multi-frame sequence composite."""
    return os.path.join(out_root, STAGE_REAL_CAPTURE, "sequences", sequence_id)


def selection_id(resolved: dict) -> str:
    """Short deterministic name for one keyframe selection of a sequence.

    A sequence can be sampled several ways - a different ratio, a different
    stride, a different selector - and each gives Stage 8 a different set of
    waypoints and so a different trajectory. Naming the Stage 8 output after
    the selection lets those results sit side by side instead of overwriting
    each other, and makes two runs that happen to pick the same frames share
    one result, which is what they are.

    The name is ``<mode><parameter>-<hash>``: readable enough to tell apart in
    a listing, with an 8-hex-digit digest of the picked source frames doing the
    actual disambiguating. Selections that pick identical frames by different
    routes collide on purpose.
    """
    sampling = resolved.get("sampling") or {}
    mode = str(sampling.get("mode") or resolved.get("input_mode") or "unknown")
    if mode.startswith("video_"):
        mode = mode[len("video_") :]
    if mode == "frame_stride":
        label = f"stride{int(sampling.get('frame_stride', 0))}"
    elif "arc_length" in mode:
        label = f"arc{float(sampling.get('sampling_ratio', 0.0)):.3f}"[:8]
    else:
        label = mode[:12]
    frames = sampling.get("selected_source_frame_indices")
    if frames is None:
        frames = [frame.get("source_frame_index") for frame in (resolved.get("frames") or [])]
    payload = f"{mode}|" + ",".join(str(value) for value in frames)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:8]
    return f"{label.replace('.', '')}-{digest}"


def motion_sequence_dir(out_root: str, sequence_id: str, selection: str | None = None) -> str:
    """Directory for one Stage 8 sequence trajectory.

    ``selection`` is the ``selection_id`` of the keyframe set the trajectory
    was planned through; omitting it addresses the pre-2026-09-05 layout, which
    kept one directory per sequence and so could only hold one selection.
    """
    name = sequence_id if selection is None else f"{sequence_id}__{selection}"
    return os.path.join(out_root, STAGE_MOTION_PLAN, name)


def physics_sequence_dir(out_root: str, sequence_id: str) -> str:
    """Directory for one Stage 9 physics-in-the-loop trajectory."""
    return os.path.join(out_root, STAGE_PHYSICS_REFINE, sequence_id)
