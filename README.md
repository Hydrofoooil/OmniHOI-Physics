<h1 align="center">OmniHOI: Dexterous Hand-Object Interaction<br>from Monocular Human Video</h1>

<p align="center">
  <a href="https://hydrofoooil.github.io/">Ting Mao</a><sup>1</sup> &nbsp;
  <a href="https://tsunami-kun.github.io/">Yanming Shao</a><sup>2</sup> &nbsp;
  <a href="https://spikew726.github.io/">Ziheng Wang</a><sup>3</sup> &nbsp;
  Haoyu Liu<sup>1</sup> &nbsp;
  <a href="https://22364yiqun.github.io/">Yiqun Wang</a><sup>4</sup> &nbsp;
  <a href="https://cumulusalpha.github.io/about/">Xuanye Wu</a><sup>4</sup> &nbsp;
  <a href="https://yaomarkmu.github.io/">Yao Mu</a><sup>3,4,†</sup>
</p>

<p align="center">
  <sup>1</sup>Zhejiang University &nbsp; <sup>2</sup>The University of Hong Kong<br>
  <sup>3</sup>Shanghai Jiao Tong University &nbsp; <sup>4</sup>Shanghai AI Laboratory<br>
  <sup>†</sup>Corresponding author
</p>

<p align="center">
  <strong><a href="https://hydrofoooil.github.io/OmniHOI/">Project Page</a></strong> &nbsp;·&nbsp;
  <strong><a href="https://arxiv.org/abs/2610.10855v2">arXiv</a></strong> &nbsp;·&nbsp;
  <strong><a href="#citation">BibTeX</a></strong>
</p>

**OmniHOI** turns a single RGB video of a person manipulating objects into a trajectory for a dexterous robot hand, without task-specific policy training. It reconstructs the interaction, transfers finger contacts to the robot and refines the hand motion in simulation.

![Seven human demonstrations above their corresponding executions on a bimanual robot](docs/media/teaser.png)

*Real-world execution on two XHands mounted on UR5e arms. The top row shows the human demonstrations and the bottom row shows the robot performing the same tasks.*

## Demos

Each pair shows the **input video on the left** and the **XHand replay in MuJoCo on the right**, synchronized by timestamp. During replay, the robot receives the optimized hand commands. The manipulated object moves freely under gravity and contact forces.

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/media/demos/v05.webp" alt="A person and a pair of robot hands tip an orange box over a cup"><br>Tip a box over a cup · <code>v05</code></td>
    <td align="center" width="50%"><img src="docs/media/demos/v23.webp" alt="One hand lifts a saucepan while the other scoops with a ladle"><br>Scoop from a saucepan · <code>v23</code></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/media/demos/v01.webp" alt="Two hands lift a ruler and move it across a plate"><br>Move a ruler across a plate · <code>v01</code></td>
    <td align="center"><img src="docs/media/demos/v12.webp" alt="A hand moves a roller back and forth across a board"><br>Roll across a board · <code>v12</code></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/media/demos/v08.webp" alt="A hand moves a spatula over a dish and sets it down"><br>Stir with a spatula · <code>v08</code></td>
    <td align="center"><img src="docs/media/demos/v49.webp" alt="A hand transfers a spoon from a cup to a bowl"><br>Move a spoon from a cup to a bowl · <code>v49</code></td>
  </tr>
</table>

## Method

![The three stages of OmniHOI, from motion-adaptive frame selection to contact transfer and rolling-horizon optimization in simulation](docs/media/pipeline.png)

1. **[Keyframe reconstruction](src/omnihoi/real_video).** We select frames based on hand motion and [alternate image and geometric refinement](src/omnihoi/stage_alternating_refine) to recover hand and object poses and distinguish contact from occlusion.
2. **[Contact-aware retargeting](src/omnihoi/stage_dex_retarget).** We preserve each finger’s contact region on the object and correct penetrations caused by differences between human and robot hand geometry.
3. **[Physics-in-the-loop trajectory refinement](src/omnihoi/stage_pd_replay/optimize_keyframes.py).** We refine one keyframe at a time over a rolling horizon. CMA-ES evaluates candidate hand commands in MuJoCo to reproduce the observed object motion through contact.

## Getting started

Clone the repository and build the physics tools on Linux with Python 3.12 and a C++ compiler.

```bash
git clone https://github.com/Hydrofoooil/OmniHOI-Physics.git
cd OmniHOI-Physics
bash scripts/setup_physics.sh
source env.sh
```

The example archive contains 54 selected input videos.

```bash
"$PYP" -m tools.example_videos OmniHOI-input-videos-54.zip --workspace results/videos
```

Follow [Setup and data](docs/setup.md#starting-with-a-video) to configure the perception models, XHand assets and `configs/mine-itw.env`. Choose a clip from the [video index](examples/videos.csv) and run the pipeline on a GPU.

```bash
"$PYP" -m omnihoi.stage_pd_replay.make_xhand_replay_xml
"$PYR" -m omnihoi.real_video.run --workspace results/videos --task v08 \
  --gpu 0 --config configs/mine-itw.env --hand xhand
```

The workspace stores the object prompts and masses from [tasks.json](examples/tasks.json). All clips use the [same refinement settings](configs/refinement.yaml). The pipeline ranks grasp candidates in MuJoCo, retries unstable grasps and refines the selected motion with CMA-ES.

For `v08`, the replay and optimization report are in `results/videos/OmniHOI_outputs_v08__xhand/replay/kf_refined/`. Use `--from physics` to repeat grasp initialization and physics refinement on an existing reconstruction.

## Citation

```bibtex
@misc{mao2026omnihoidexteroushandobjectinteraction,
  title         = {OmniHOI: Dexterous Hand-Object Interaction from Monocular Human Video},
  author        = {Ting Mao and Yanming Shao and Ziheng Wang and Haoyu Liu and Yiqun Wang and Xuanye Wu and Yao Mu},
  year          = {2026},
  eprint        = {2610.10855},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.10855}
}
```

## Acknowledgments

Our choice of CMA-ES for trajectory refinement was inspired by [Grasp-and-Lift](https://arxiv.org/abs/2601.18121) and [Trajectory Optimization for Physics-Based Reconstruction of 3D Human Pose from Monocular Video](https://arxiv.org/abs/2205.12292). We thank the creators of TACO and OakInk2 for their datasets.
