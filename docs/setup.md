# Running OmniHOI

Run commands from the repository root in Bash.

```bash
git clone https://github.com/Hydrofoooil/OmniHOI-Physics.git
cd OmniHOI-Physics
bash scripts/setup_physics.sh
source env.sh
```

## CPU installation

Use Linux x86-64 with CPython 3.12, Git, Bash and a C++ compiler. Install the Python development headers if the compiler cannot find `Python.h`. The setup script uses `uv` if available and otherwise uses `python3.12 -m venv` and pip. It downloads the [pinned physics dependencies](../requirements/physics.txt) and builds the native rollout module in `artifacts/lib/`. Rerun with `--no-install` after changing a native source file. Source `env.sh` in each new shell.

Rendering uses EGL by default. To list the solver options, run

```bash
"$PYP" -m omnihoi.stage_pd_replay.optimize_keyframes --help
```

## Example videos

Place `OmniHOI-input-videos-54.zip` in the checkout root. The archive SHA-256 is `15f311aa28bcab088faa94c8922d2c60f4702211d13a8cf43b5416616a8001da`.

```bash
source env.sh
"$PYP" -m tools.example_videos OmniHOI-input-videos-54.zip
```

The installer checks every entry against [videos.csv](../examples/videos.csv) and writes `data/OmniHOI_sim_source/tasks/<task>/combined.mp4`. Existing videos must match. Running `"$PYP" -m tools.example_videos` without an archive verifies installed inputs.

Create a workspace for `v08` using its object descriptions and masses from [tasks.json](../examples/tasks.json). Video preparation requires the CPU installation and `ffprobe` on the path. You can also set `OMNIHOI_FFMPEG_DIR` to a directory containing the FFmpeg tools.

```bash
WORKSPACE="$PWD/results/spatula"
"$PYP" -m tools.example_videos --workspace "$WORKSPACE" --clip v08
"$PYP" -m omnihoi.real_video.prepare --workspace "$WORKSPACE" --tasks v08
```

Expect 140 frames at 2048 × 1500 and 30 fps. Omit `--clip v08` to install all 54 task specifications. Repeating the same command preserves the workspace. To define custom objects, use a fresh workspace and provide `--prompts` and `--masses` together, with the tool first and one mass in kilograms per prompt. Quote multiword prompts such as `"yellow mug"`.

After configuring the [video models](#starting-with-a-video) and [XHand assets](#robot-hands), run the example from the same workspace.

```bash
source env.sh
"$PYR" -m omnihoi.real_video.run --workspace "$WORKSPACE" --task v08 \
  --gpu 0 --config configs/mine-itw.env --hand xhand
```

## Starting with a video

XHand runs reconstruction automatically. For SharpaWave, run Shadow through `--until s56` first. Perception requires an NVIDIA GPU, FFmpeg with libx264, ffprobe and the Python environments for the selected stages.

1. Copy [the machine configuration](../configs/estimator.env.example) to `configs/mine-itw.env`. Set absolute paths and environment names. Use a separate writable output directory. The file is ignored by Git.
2. Supply the external repositories, checkpoints and data needed for the stages you run. These include WiLoR, MANO, FollowMyHold, SAM 3, MoGe-3, SAM 3D Objects, FoundationPose, the hand geometry and the motion planner. Use the paths in the example to identify the expected interfaces. Set `OMNIHOI_PHYSICS_ROOT` to the absolute path of `backends/physics` in this checkout.
3. For a custom video, create a workspace and write `tasks.json` in it. Skip this step for a generated workspace. Use a consistent string ID for each object and for the primary `tool`. Provide mass estimates in kilograms.

```json
{
  "source_dir": "/absolute/path/to/videos",
  "tasks": {
    "pick_cup": {
      "clip": "cup.mp4",
      "tool": "1",
      "objects": [
        {"number": "1", "name": "cup", "prompt_text": "blue cup", "mass_kg": 0.12}
      ]
    }
  }
}
```

4. Launch from a Python environment with the driver dependencies installed. The [workspace schema](../src/omnihoi/real_video/workspace.py) documents optional mask clicks, frame ranges and support plane prompts.

```bash
source env.sh
WORKSPACE=/absolute/path/to/workspace
"$PYR" -m omnihoi.real_video.run --workspace "$WORKSPACE" --task pick_cup \
  --gpu 0 --config configs/mine-itw.env --hand shadow
```

The driver resolves `$PYR` from `OMNI_RECON_PYTHON` or the local `.venv-recon/bin/python`. Set it before sourcing `env.sh`. Pass `--until video` for a video preparation check or use `--from` to resume from a stage with existing inputs. Use a fresh workspace for another configuration.


## Robot hands

Store replay MJCF files under `$OMNIHOI_DATA/replay_assets/`. The Shadow profile uses `shadow_coupled_right_replay.xml` and `shadow_coupled_left_replay.xml`. For XHand, prepare the hand models under `$OMNIHOI_DATA/OmniHOI_assets/xhand/` and generate the replay files with

```bash
"$PYP" -m omnihoi.stage_pd_replay.make_xhand_replay_xml
```

To run XHand on an existing video reconstruction, reuse the workspace through `s56` and start retargeting from `clone`.

```bash
"$PYR" -m omnihoi.real_video.run --workspace "$WORKSPACE" --task pick_cup \
  --gpu 0 --config configs/mine-itw.env --hand xhand --from clone
```
