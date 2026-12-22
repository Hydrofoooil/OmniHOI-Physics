"""The real-video chain for one task and one robot hand (foho env; heavy steps run in their own envs).

Steps (--from / --until pick a contiguous range; a sharpa_wave run only does clone and later):

  video       30 fps copy of the source clip (+ trim), placeholder meshes            (prepare.py)
  intrinsics  MoGe-3 self-estimated K, moge3 env                                      (intrinsics.py)
  record      pseudo scene record from the spec, the video and K                      (prepare.py)
  input       motion-adaptive sampling of video frames
  pre_a       SAM 3.1 hand masks + MoGe-3 raw maps on every sampled frame
  masks       mask_video_track: every object grounded on the first sampled frame by its text prompt (or
              clicks), propagated through the sequence as one multi-object video; the tracked masks are used
              as they are (an enlarged-box refinement tried on 061 gave object+halo masks, area x1.5-1.8, that
              inflated the SAM 3D meshes by 20-30 %)
  prep        hand_first_prep: raw MoGe unit 1, objects parked 50 m away
  pass1       Stage 1-4 pass 1 (unweighted fixed-pixel Sim3, free scale); keeps only hand-present frames
  align       table_mask (spec table_prompts) + align_frames (fixed camera: every frame's raw map onto the first)
  sam3d       one SAM 3D reconstruction per object on the sequence-unit map (identity frame,
              spec sam3d_frame overrides the frame); the record's placeholder meshes are replaced by them
  objects     pose_sim3_fp: FoundationPose registration of the SAM 3D meshes in the sequence unit
  pass2       Stage 3 + 4 again on the sequence-unit maps (Stage 3 too: Stage 4's GLB is Stage 3's scene plus
              the hands, and Stage 3 still held pass 1's raw cloud and the placeholder object 50 m away)
  world       support_plane + world_assemble (own world frame: table z = 0, hand-defined metric scale)
  s56         coupled Stage 5/6
  clone       (other hands) <root>__<hand>: symlinks to the Shadow root, own Stage 7/8/replay
  s7, s8      Stage 7 with the hand's config, Stage 8
  physics     build replay inputs, optimize keyframes and score the resulting motion

    <foho python> -m omnihoi.real_video.run --workspace <dir> --task <id> --gpu <g>
        [--hand shadow|sharpa_wave|xhand] [--from STEP] [--until STEP] [--config <machine .env>]

Every step's products are reused when present (repo rule: existence, not fingerprints); to redo a step,
remove its products or rerun it and its downstream steps with --from.  Failures print
"REAL CHAIN FAILED at <step>" (and physics "PHYSICS FAILED at <step>"), the markers the batch watchers grep.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

from omnihoi.real_video import physics, prepare
from omnihoi.real_video.workspace import (
    DEFAULT_CONFIG,
    FFMPEG_DIR,
    HANDS,
    HYPER,
    HYPER_PASS1,
    REPO,
    SAMPLING_RATIO,
    STAGE7_HYPER,
    Workspace,
    reconstruction_ready,
)

STEPS = [
    "video",
    "intrinsics",
    "record",
    "input",
    "pre_a",
    "masks",
    "prep",
    "pass1",
    "align",
    "sam3d",
    "objects",
    "pass2",
    "world",
    "s56",
    "clone",
    "s7",
    "s8",
    "physics",
]
# products a Stage 7/8 run of another hand must not share with the Shadow root
CLONE_METADATA = ("samples.json", "scene_input_resolved.json", "layout.json")
CLONE_OWN = {"7_dex_retarget", "8_motion_plan", "replay", "samples.json.lock", *CLONE_METADATA}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--hand", default="shadow", choices=HANDS)
    ap.add_argument("--from", dest="start", default="video", choices=STEPS)
    ap.add_argument("--until", dest="stop", default="physics", choices=STEPS)
    ap.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="machine .env (paths, env names); OUT_ROOT is replaced by the task root",
    )
    ap.add_argument("--hyper", default=str(HYPER))
    ap.add_argument("--hyper-pass1", default=str(HYPER_PASS1))
    ap.add_argument("--s7-workers", type=int, default=8)
    args = ap.parse_args()
    ws = Workspace(args.workspace)
    spec = ws.spec(args.task)
    task, tool = args.task, spec["tool"]
    texts = [o["prompt_text"] for o in spec["objects"]]
    base_root = ws.root(task, "shadow")
    root = ws.root(task, args.hand)
    config = args.config if os.path.isabs(args.config) else str(REPO / args.config)

    if STEPS.index(args.start) > STEPS.index(args.stop):
        ap.error("--from must precede or equal --until")
    if args.hand == "xhand" and STEPS.index(args.start) < STEPS.index("clone"):
        end = min(STEPS.index(args.stop), STEPS.index("s56"))
        if args.start != "video" or end < STEPS.index("s56") or not reconstruction_ready(base_root):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "omnihoi.real_video.run",
                    "--workspace",
                    str(ws.dir),
                    "--task",
                    task,
                    "--gpu",
                    args.gpu,
                    "--hand",
                    "shadow",
                    "--config",
                    config,
                    "--hyper",
                    args.hyper,
                    "--hyper-pass1",
                    args.hyper_pass1,
                    "--from",
                    args.start,
                    "--until",
                    STEPS[end],
                ],
                check=True,
            )
        if STEPS.index(args.stop) < STEPS.index("clone"):
            return
        args.start = "clone"

    os.environ.update(
        {
            "OMNIHOI_OUT_ROOT": str(root),
            "OMNIHOI_REALIMAGE_ROOT": str(root / "_input_frames"),
            "PYTHONPATH": str(REPO / "src"),
            "HF_HUB_OFFLINE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "OMNIHOI_CUDA_VISIBLE_DEVICES": str(args.gpu),
            "OMNIHOI_HYPER_DEFAULT": args.hyper,
            "PATH": os.environ.get("PATH", "") + ":" + FFMPEG_DIR,
        }
    )
    os.chdir(REPO)
    from omnihoi.config import load_config
    from omnihoi.stage_real_capture import common
    from omnihoi.utils.runner import run_in_conda

    start, stop = STEPS.index(args.start), STEPS.index(args.stop)

    def wanted(step: str) -> bool:
        if step == "clone" and args.hand == "shadow":
            return False
        if args.hand != "shadow" and STEPS.index(step) < STEPS.index("clone"):
            return False  # another hand reuses the Shadow root up to s56
        return start <= STEPS.index(step) <= stop

    def run_module(env_name, arguments, env_extra=None):
        cmd = [common.env_python(cfg, env_name), "-m", *arguments]
        env = {**os.environ, **(env_extra or {})}
        print("$ " + " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
        rc = subprocess.run([str(c) for c in cmd], cwd=REPO, env=env).returncode
        if rc != 0:
            raise RuntimeError(f"rc={rc}")

    def frames() -> list[str]:
        resolved = json.loads((root / "scene_input_resolved.json").read_text())
        return [str(f["frame_id"]) for f in resolved["frames"]]

    t_all = time.time()
    print(
        f"=== [{task}/{args.hand}] real chain {args.start}..{args.stop} on GPU {args.gpu} host {os.uname().nodename} "
        f"{time.strftime('%F %T')} root {root}",
        flush=True,
    )
    current = "setup"
    try:
        cfg = load_config(config)
        assert os.path.realpath(cfg.out_root) == os.path.realpath(root), (cfg.out_root, root)
        for current in STEPS:
            if not wanted(current):
                continue
            t0 = time.time()
            print(f"=== [{task}/{args.hand}] step {current} {time.strftime('%T')}", flush=True)
            if current == "video":
                prepare.prepare_video(ws, task)
            elif current == "intrinsics":
                run_module(
                    cfg.moge3_env,
                    [
                        "omnihoi.real_video.intrinsics",
                        "--workspace",
                        ws.dir,
                        "--tasks",
                        task,
                    ],
                    {"MOGE3_CHECKPOINT": cfg.moge3_checkpoint},
                )
            elif current == "record":
                prepare.write_record(ws, task)
            elif current == "input":
                common.stage_input_video(
                    cfg,
                    video_path=str(ws.video(task)),
                    sequence_id=task,
                    sampling_ratio=SAMPLING_RATIO,
                    object_prompt=texts[0],
                    object_candidates=texts[1:],
                    hand_prompt="hand",
                    scene_record_json=str(ws.record(task)),
                    primary_object_id=tool,
                    hand_stages=["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"],
                    frame_indices=spec.get("frame_indices"),
                )
            elif current == "pre_a":
                fs = frames()
                run_module(
                    cfg.foho_env,
                    [
                        "omnihoi.stage_real_capture.mask_text",
                        "--config",
                        config,
                        "--sample",
                        *fs,
                    ],
                )
                run_module(
                    cfg.moge3_env, ["omnihoi.stage_real_capture.moge3", "--config", config, "--sample", *fs]
                )
            elif current == "masks":
                run_module(
                    cfg.foho_env,
                    [
                        "omnihoi.stage_real_capture.mask_video_track",
                        "--config",
                        config,
                        "--hyper",
                        args.hyper,
                    ],
                )
            elif current == "prep":
                run_module(
                    cfg.foho_env,
                    [
                        "omnihoi.stage_real_capture.hand_first_prep",
                        "--config",
                        config,
                        "--unit-object",
                        tool,
                    ],
                )
            elif current == "pass1":
                fs = frames()
                run_module(
                    cfg.foho_env,
                    [
                        "omnihoi.stage_real_capture.record",
                        "--config",
                        config,
                        "--sample",
                        *fs,
                    ],
                )
                common.write_downstream_manifest(cfg, fs, require_records=True, hand_present_only=False)
                common.run_numbered_hand_pipeline(config, ["s1"], True, cuda_visible_devices=str(args.gpu))
                counts: dict[str, int] = {}
                for f in fs:
                    c = common.classify_hand_presence(cfg, f)["classification"]
                    counts[c] = counts.get(c, 0) + 1
                print(f"[real_video] hand presence: {counts}", flush=True)
                common.write_downstream_manifest(cfg, fs, require_records=True, hand_present_only=True)
                os.environ["OMNIHOI_HYPER_DEFAULT"] = args.hyper_pass1
                common.run_numbered_hand_pipeline(
                    config, ["s2", "s3", "s4"], True, cuda_visible_devices=str(args.gpu)
                )
                os.environ["OMNIHOI_HYPER_DEFAULT"] = args.hyper
                common.write_downstream_manifest(cfg, fs, require_records=True, hand_present_only=True)
                common.restrict_resolved_to_hand_manifest(cfg)
                dst = root / "_hand_pass1"
                dst.mkdir(exist_ok=True)
                kept = glob.glob(str(root / "4_MoGe_obj_hand_align" / "real" / "*.npz"))
                for p in kept:
                    shutil.copy2(p, dst / os.path.basename(p))
                print(f"[real_video] {len(kept)} pass-1 hand npz kept in _hand_pass1", flush=True)
            elif current == "align":
                tp = spec.get("table_prompts")
                run_module(
                    cfg.foho_env,
                    ["omnihoi.stage_real_capture.table_mask", "--config", config]
                    + (["--prompts", tp] if tp else []),
                )
                run_module(cfg.foho_env, ["omnihoi.stage_real_capture.align_frames", "--config", config])
            elif current == "sam3d":
                overrides = [
                    f"{o['number']}={o['sam3d_frame']}" for o in spec["objects"] if o.get("sam3d_frame")
                ]
                run_module(
                    cfg.foho_env,
                    [
                        "omnihoi.stage_real_capture.sam3d_sequence",
                        "--config",
                        config,
                        "--hyper",
                        args.hyper,
                        "--gpu",
                        str(args.gpu),
                    ]
                    + (["--frame-override", *overrides] if overrides else []),
                )
                doc = json.loads((root / "_sam3d" / "objects.json").read_text())
                for o in spec["objects"]:
                    entry = doc["objects"].get(o["number"]) or {}
                    if entry.get("status") != "ok":
                        raise RuntimeError(f"SAM 3D failed for {o['number']}: {entry}")
                    shutil.copy2(entry["mesh_path"], ws.object_mesh(task, o["number"]))
                print(
                    f"[real_video] record meshes replaced by the SAM 3D meshes: {[o['number'] for o in spec['objects']]}",
                    flush=True,
                )
            elif current == "objects":
                run_module(
                    cfg.foundationpose_env,
                    [
                        "omnihoi.stage_real_capture.pose_sim3_fp",
                        "--config",
                        config,
                        "--hyper",
                        args.hyper,
                        "--frames",
                        *frames(),
                        "--shard-tag",
                        "_0",
                        "--unit-object",
                        tool,
                    ],
                )
            elif current == "pass2":
                fs = frames()
                run_module(
                    cfg.foho_env,
                    [
                        "omnihoi.stage_real_capture.record",
                        "--config",
                        config,
                        "--sample",
                        *fs,
                    ],
                )
                common.write_downstream_manifest(cfg, fs, require_records=True, hand_present_only=True)
                common.run_numbered_hand_pipeline(
                    config, ["s3", "s4"], True, cuda_visible_devices=str(args.gpu)
                )
                common.write_downstream_manifest(cfg, fs, require_records=True, hand_present_only=True)
                common.restrict_resolved_to_hand_manifest(cfg)
            elif current == "world":
                run_module(cfg.foho_env, ["omnihoi.stage_real_capture.support_plane", "--config", config])
                run_module(
                    cfg.foho_env,
                    [
                        "omnihoi.stage_real_capture.world_assemble",
                        "--config",
                        config,
                        "--tool",
                        tool,
                    ],
                )
            elif current == "s56":
                common.run_numbered_hand_pipeline(
                    config, ["s5", "s6"], True, cuda_visible_devices=str(args.gpu)
                )
                fs = frames()
                common.write_downstream_manifest(cfg, fs, require_records=True, hand_present_only=True)
                common.restrict_resolved_to_hand_manifest(cfg)
            elif current == "clone":
                if not reconstruction_ready(base_root):
                    raise RuntimeError(f"Incomplete reconstruction in {base_root}. Run through s56 first.")
                if root.exists():
                    for name in CLONE_METADATA:
                        source, target = base_root / name, root / name
                        if source.is_file() != target.is_file() or (
                            source.is_file() and source.read_bytes() != target.read_bytes()
                        ):
                            raise RuntimeError(
                                f"{target} differs from the reconstruction. Use a fresh workspace."
                            )
                    print(f"[real_video] {root} exists; reusing", flush=True)
                else:
                    tmp = root.with_name(root.name + ".building")
                    if tmp.exists():
                        shutil.rmtree(tmp)
                    tmp.mkdir()
                    for entry in sorted(os.listdir(base_root)):
                        if entry in CLONE_OWN:
                            if (base_root / entry).is_file():
                                shutil.copy2(base_root / entry, tmp / entry)
                            continue
                        os.symlink(base_root / entry, tmp / entry)
                    os.rename(tmp, root)
                    print(
                        f"[real_video] cloned {base_root.name} -> {root.name} (symlinks; own Stage 7/8/replay)",
                        flush=True,
                    )
            elif current == "s7":
                if args.hand == "shadow":
                    common.run_numbered_hand_pipeline(
                        config, ["s7"], True, cuda_visible_devices=str(args.gpu), workers=args.s7_workers
                    )
                else:
                    cmd = " ".join(
                        shlex.quote(str(p))
                        for p in [
                            "python",
                            "-m",
                            "omnihoi.stage_dex_retarget.run",
                            "--config",
                            config,
                            "--hyper",
                            STAGE7_HYPER[args.hand],
                            "--force",
                            "--workers",
                            str(args.s7_workers),
                        ]
                    )
                    print(f"$ [{cfg.wuji_retarget_env}] {cmd}", flush=True)
                    run_in_conda(
                        cfg.conda_sh,
                        cfg.wuji_retarget_env,
                        cmd,
                        cwd=str(REPO),
                        extra_env={
                            "PYTHONPATH": str(REPO / "src"),
                            "OMNIHOI_OUT_ROOT": str(root),
                            "OMNIHOI_REALIMAGE_ROOT": str(root / "_input_frames"),
                            "CUDA_VISIBLE_DEVICES": str(args.gpu),
                        },
                    )
            elif current == "s8":
                common.run_numbered_hand_pipeline(config, ["s8"], True, cuda_visible_devices=str(args.gpu))
                if not glob.glob(str(root / "8_motion_plan" / "*" / "result.json")):
                    raise RuntimeError("Stage 8 wrote no result.json")
            elif current == "physics":
                physics.run(
                    ws,
                    physics.parser().parse_args(
                        [
                            "--workspace",
                            str(ws.dir),
                            "--task",
                            task,
                            "--hand",
                            args.hand,
                            "--config",
                            config,
                            *(["--rebuild"] if wanted("s8") else []),
                        ]
                    ),
                )
            print(f"=== [{task}/{args.hand}] step {current} done in {time.time() - t0:.0f} s", flush=True)
    except (Exception, SystemExit) as error:  # noqa: BLE001 - every failure prints the marker the watchers grep for
        import traceback

        traceback.print_exc()
        raise SystemExit(
            f"REAL CHAIN FAILED at {current} ({type(error).__name__}: {error}) ({task}/{args.hand}) "
            f"{time.strftime('%F %T')}"
        )
    print(
        f"=== [{task}/{args.hand}] REAL CHAIN DONE {args.start}..{args.stop} in {(time.time() - t_all) / 60:.1f} min "
        f"{time.strftime('%F %T')}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
