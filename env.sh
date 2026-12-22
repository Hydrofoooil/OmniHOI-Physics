#!/usr/bin/env bash
# Source from Bash. All Python paths are anchored at this checkout.
export OMNI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OMNIHOI_DATA="${OMNIHOI_DATA:-$OMNI_ROOT/data}"
export OMNIHOI_PHYSICS_ROOT="${OMNIHOI_PHYSICS_ROOT:-$OMNI_ROOT/backends/physics}"
export PYTHONPATH="$OMNI_ROOT/src:$OMNIHOI_PHYSICS_ROOT/src:$OMNI_ROOT"
export IGL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1
export PYP="${OMNIHOI_PHYSICS_PYTHON:-$OMNI_ROOT/.venv-phys/bin/python}"
export PYR="${OMNI_RECON_PYTHON:-$OMNI_ROOT/.venv-recon/bin/python}"
export PYT="${OMNI_RETARGET_PYTHON:-$OMNI_ROOT/.venv-retarget/bin/python}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
