from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, TypeVar
import numpy as np
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from .config import SimulationConfig
from .shadow_losses import ShadowLossConfig
from .shadow_observation import ShadowObservationConfig
from .shadow_optimizer import ShadowCmaConfig


@dataclass(frozen=True)
class ShadowSceneConfig:
    floor_height_m: float | None = None
    collision_decomposition: str = "coacd"
    coacd_threshold_m: float = 0.0005
    coacd_max_hulls: int = 32
    hand_collision_geometry: str = "visual_mesh_coacd"
    hand_coacd_threshold_m: float = 0.0005
    hand_coacd_max_hulls: int = 32

    def __post_init__(self) -> None:
        if self.collision_decomposition not in {"coacd", "principal"}:
            raise ValueError("Shadow collision decomposition must be coacd or principal")
        if self.coacd_threshold_m <= 0.0 or self.coacd_max_hulls < 1:
            raise ValueError("Shadow collision decomposition settings are invalid")
        if self.hand_collision_geometry not in {
            "visual_mesh_coacd",
            "menagerie_proxy",
        }:
            raise ValueError(
                "Shadow hand collision geometry must be visual_mesh_coacd or "
                "menagerie_proxy"
            )
        if self.hand_coacd_threshold_m <= 0.0 or self.hand_coacd_max_hulls < 1:
            raise ValueError("Shadow hand collision decomposition settings are invalid")
        if self.floor_height_m is not None and not np.isfinite(self.floor_height_m):
            raise ValueError("Shadow floor height override must be finite")


@dataclass(frozen=True)
class ShadowRefinementConfig:
    simulation: SimulationConfig = SimulationConfig()
    scene: ShadowSceneConfig = ShadowSceneConfig()
    observation: ShadowObservationConfig = ShadowObservationConfig()
    loss: ShadowLossConfig = ShadowLossConfig()
    cma: ShadowCmaConfig = ShadowCmaConfig()
    keyframe_interval: int = 5

    def __post_init__(self) -> None:
        if self.keyframe_interval < 1:
            raise ValueError("Shadow keyframe_interval must be positive")

    @classmethod
    def from_toml(cls, path: str | Path) -> ShadowRefinementConfig:
        with Path(path).open("rb") as stream:
            raw = tomllib.load(stream)
        valid = {field.name for field in fields(cls)}
        unknown = set(raw) - valid
        if unknown:
            raise ValueError(f"unknown Shadow config sections: {sorted(unknown)}")
        return cls(
            simulation=_construct_simulation(raw.get("simulation", {})),
            scene=_construct(ShadowSceneConfig, raw.get("scene", {})),
            observation=_construct(
                ShadowObservationConfig, raw.get("observation", {})
            ),
            loss=_construct(ShadowLossConfig, raw.get("loss", {})),
            cma=_construct(ShadowCmaConfig, raw.get("cma", {})),
            keyframe_interval=raw.get("keyframe_interval", cls.keyframe_interval),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T = TypeVar("T")


def _construct(kind: type[T], values: dict[str, Any]) -> T:
    valid = {field.name for field in fields(kind)}
    unknown = set(values) - valid
    if unknown:
        raise ValueError(f"unknown {kind.__name__} settings: {sorted(unknown)}")
    return kind(**values)


def _construct_simulation(values: dict[str, Any]) -> SimulationConfig:
    normalized = dict(values)
    for name in (
        "contact_solimp",
        "contact_solref",
        "friction",
        "weld_solimp",
        "weld_solref",
    ):
        if name in normalized:
            normalized[name] = tuple(normalized[name])
    return _construct(SimulationConfig, normalized)
