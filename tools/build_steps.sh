#!/bin/bash
# Compile against the very same MuJoCo shared library and headers as the Python wheel.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
mj="$("$PYP" -c 'import mujoco,pathlib;print(pathlib.Path(mujoco.__file__).parent)')"
read -r -a incs <<< "$("$PYP" -m pybind11 --includes)"
pyminor="$("$PYP" -c 'import sys;print(f"python{sys.version_info.major}.{sys.version_info.minor}")')"
runpath="\$ORIGIN/../../.venv-phys/lib/$pyminor/site-packages/mujoco"
dir="$OMNI_ROOT/artifacts/lib"
mkdir -p "$dir"
for bridge in candidate_steps execution; do
    g++ -O3 -std=c++17 -shared -fPIC -fvisibility=hidden -ffp-contract=off "${incs[@]}" -I"$mj/include" \
      "src/omnihoi/stage_pd_replay/${bridge}.cpp" "$mj"/libmujoco.so.* -Wl,-rpath,"$runpath" -o "$dir/_${bridge}.so.tmp"
    mv "$dir/_${bridge}.so.tmp" "$dir/_${bridge}.so"
done
