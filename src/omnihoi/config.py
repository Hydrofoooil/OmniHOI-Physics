"""Config loading: machine-level .env file + algorithm hyper YAML.

Keys a .env file sets that no longer exist (V2P_OUTPUTS, IMAGEGEN_ROOT, ISAACLAB_ENV,
DEPTH_ANYTHING_V2_*, MANO_LEFT_PKL: the Wan batch, E5 and the alternative depth backends, removed
2026-09-30) are ignored.

The .env file is a flat KEY="value" file (FOHO style, no interpolation).
Machine paths only; algorithm hyperparameters live in configs/hyper_*.yaml.
"""

from __future__ import annotations

from omnihoi.resources import DATA_ROOT as _DATA_ROOT, PHYSICS_ROOT


import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict


def _parse_env_file(path: str) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        values[key.strip()] = val
    return values


@dataclass(frozen=True)
class EstimatorConfig:
    conda_sh: str
    out_root: str
    out_layout: str
    foho_root: str
    wilor_root: str
    sam3_root: str
    sam3_checkpoint: str
    wilor_env: str
    foho_env: str
    foundationpose_env: str
    foundationpose_repo: str
    sam3d_env: str
    sam3d_repo: str
    sam3d_tag: str
    sam3d_seed: str
    moge3_env: str
    moge3_checkpoint: str
    wuji_retarget_env: str
    wuji_retarget_root: str
    shadow_hand_urdf_root: str
    xhand_asset_root: str
    sharpa_wave_asset_root: str
    wuji_asset_root: str
    inspire_asset_root: str
    omnihoi_motion_root: str
    omnihoi_rl_root: str
    physics_root: str
    curobo_python: str
    realimage_root: str
    hf_home: str
    cuda_visible_devices: str

    def __post_init__(self) -> None:
        # Bind the output root to its on-disk layout for this process, so every
        # layout.* path call resolves the same way in parent and child runners.
        from omnihoi import layout

        layout.register_layout(self.out_root, self.out_layout)

    # derived asset paths
    @property
    def mano_data_dir(self) -> str:
        return os.path.join(self.wilor_root, "mano_data")

    @property
    def yolo_detector(self) -> str:
        return os.path.join(self.wilor_root, "pretrained_models", "detector.pt")

    @property
    def manifest_path(self) -> str:
        return os.path.join(self.out_root, "samples.json")


REQUIRED = ["CONDA_SH", "OUT_ROOT", "FOHO_ROOT", "WILOR_ROOT"]

DEFAULTS = {
    # On-disk organisation of OUT_ROOT: "by_stage" (<stage>/<category>/<id>),
    # "by_sample" (<category>/<id>/<stage>), or "auto" (follow the root's
    # layout.json, by_stage when there is none).  See omnihoi.layout.
    "OUT_LAYOUT": "auto",
    "WILOR_ENV": "wilor",
    "FOHO_ENV": "foho",
    "SAM3_ROOT": f"{_DATA_ROOT}/sam3",
    "SAM3_CHECKPOINT": "",
    "HF_HOME": f"{_DATA_ROOT}/.cache/huggingface",
    "CUDA_VISIBLE_DEVICES": "0",
    # SAM 3D Objects: the object meshes of both entries (one per object of a video,
    # one per single image).
    "SAM3D_ENV": "sam3d-objects-sm80-u2404",
    "SAM3D_REPO": f"{_DATA_ROOT}/sam-3d-objects",
    "SAM3D_TAG": "hf",
    "SAM3D_SEED": "42",
    # FoundationPose: object registration
    "FOUNDATIONPOSE_ENV": "foundationpose-sm80-u2404",
    "FOUNDATIONPOSE_REPO": f"{_DATA_ROOT}/FoundationPose",
    # MoGe-3 host environment (`moge.model.v3` + FlexGEMM on Triton).
    "MOGE3_ENV": "moge3",
    # Pinned MoGe-3 weights.  Empty means download `Ruicheng/moge-3-vitg`
    # through the shared HF cache; set it to a local ``model.pt`` to run from a
    # fixed file instead.
    "MOGE3_CHECKPOINT": "",
    # Formal Stage 7 MANO -> native-size Shadow retargeting.
    "WUJI_RETARGET_ENV": "omnihoi-retarget",
    "WUJI_RETARGET_ROOT": f"{_DATA_ROOT}/wuji-retargeting",
    "SHADOW_HAND_URDF_ROOT": (f"{_DATA_ROOT}/dex-urdf/robots/hands/shadow_hand"),
    "XHAND_ASSET_ROOT": f"{_DATA_ROOT}/OmniHOI_assets/xhand",
    # Built by exp-014-new-embodiments/build_hand_assets.py: URDF transcribed
    # from the vendor MuJoCo model with the side prefix stripped, plus the
    # MJCF and meshes the contact model needs.
    "SHARPA_WAVE_ASSET_ROOT": f"{_DATA_ROOT}/OmniHOI_assets/sharpa_wave",
    "WUJI_ASSET_ROOT": f"{_DATA_ROOT}/OmniHOI_assets/wuji_hand",
    "INSPIRE_ASSET_ROOT": f"{_DATA_ROOT}/OmniHOI_assets/inspire",
    # Stage 8 Stage7-keyframe motion planning (dedicated cuRobo venv)
    "OMNIHOI_MOTION_ROOT": f"{_DATA_ROOT}/OmniHOI-motion",
    "OMNIHOI_RL_ROOT": f"{_DATA_ROOT}/OmniHOI-RL",
    "OMNIHOI_PHYSICS_ROOT": str(PHYSICS_ROOT),
    "CUROBO_PYTHON": (f"{_DATA_ROOT}/OmniHOI-motion/curobo_venv/bin/python"),
    "REALIMAGE_ROOT": f"{_DATA_ROOT}/realworld_images",
}


def load_config(path: str) -> EstimatorConfig:
    values = _parse_env_file(path)
    missing = [k for k in REQUIRED if not values.get(k)]
    if missing:
        raise ValueError(f"{path}: missing required keys: {missing}")
    for k, v in DEFAULTS.items():
        values.setdefault(k, v)
    return EstimatorConfig(
        conda_sh=values["CONDA_SH"],
        out_root=os.environ.get("OMNIHOI_OUT_ROOT", values["OUT_ROOT"]),
        out_layout=os.environ.get("OMNIHOI_OUT_LAYOUT", values["OUT_LAYOUT"]),
        foho_root=values["FOHO_ROOT"],
        wilor_root=values["WILOR_ROOT"],
        sam3_root=values["SAM3_ROOT"],
        sam3_checkpoint=values["SAM3_CHECKPOINT"],
        wilor_env=values["WILOR_ENV"],
        foho_env=values["FOHO_ENV"],
        foundationpose_env=values["FOUNDATIONPOSE_ENV"],
        foundationpose_repo=values["FOUNDATIONPOSE_REPO"],
        sam3d_env=values["SAM3D_ENV"],
        sam3d_repo=values["SAM3D_REPO"],
        sam3d_tag=values["SAM3D_TAG"],
        sam3d_seed=values["SAM3D_SEED"],
        moge3_env=values["MOGE3_ENV"],
        moge3_checkpoint=values["MOGE3_CHECKPOINT"],
        wuji_retarget_env=values["WUJI_RETARGET_ENV"],
        wuji_retarget_root=values["WUJI_RETARGET_ROOT"],
        shadow_hand_urdf_root=values["SHADOW_HAND_URDF_ROOT"],
        xhand_asset_root=values["XHAND_ASSET_ROOT"],
        sharpa_wave_asset_root=values["SHARPA_WAVE_ASSET_ROOT"],
        wuji_asset_root=values["WUJI_ASSET_ROOT"],
        inspire_asset_root=values["INSPIRE_ASSET_ROOT"],
        omnihoi_motion_root=values["OMNIHOI_MOTION_ROOT"],
        omnihoi_rl_root=values["OMNIHOI_RL_ROOT"],
        physics_root=values["OMNIHOI_PHYSICS_ROOT"],
        curobo_python=values["CUROBO_PYTHON"],
        realimage_root=os.environ.get("OMNIHOI_REALIMAGE_ROOT", values["REALIMAGE_ROOT"]),
        hf_home=values["HF_HOME"],
        cuda_visible_devices=values["CUDA_VISIBLE_DEVICES"],
    )


def default_hyper_path() -> str:
    """Resolve the parameter file for the first four stages."""
    override = os.environ.get("OMNIHOI_HYPER_DEFAULT", "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "configs", "hyper_default.yaml")


def load_hyper(path: str) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)
