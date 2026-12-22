#!/usr/bin/env bash
# Prepare the Linux CPU physics environment independently of the vision stack.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ "${1:-}" != "--no-install" ]]; then
    if command -v uv >/dev/null; then
        if [[ ! -x .venv-phys/bin/python ]]; then
            uv venv --python 3.12 .venv-phys
        fi
        uv pip install --python .venv-phys/bin/python -r requirements/physics.txt
    else
        python3.12 -m venv .venv-phys
        .venv-phys/bin/python -m pip install -r requirements/physics.txt
    fi
fi
source env.sh
mkdir -p data logs artifacts/lib results
if [[ ! -f "$OMNIHOI_PHYSICS_ROOT/configs/shadow.toml" ]]; then
    echo "Missing $OMNIHOI_PHYSICS_ROOT/configs/shadow.toml" >&2
    exit 1
fi
bash tools/build_steps.sh
"$PYP" -m omnihoi.stage_pd_replay.optimize_keyframes --help >/dev/null
printf '%s\n' 'Physics modules are ready. Run source env.sh in your current shell.'
