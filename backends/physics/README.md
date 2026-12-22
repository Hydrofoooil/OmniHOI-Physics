# Physics backend

The physics backend provides scene construction, control interpolation, MuJoCo rollouts and evaluation metrics.

The keyframe solver and contact diagnostics are in `src/omnihoi/stage_pd_replay`. The source setup in `env.sh` includes this backend automatically.
