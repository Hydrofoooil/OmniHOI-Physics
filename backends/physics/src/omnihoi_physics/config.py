from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SimulationConfig:
    """MuJoCo simulation settings."""

    timestep: float = 1.0 / 240.0
    solver_iterations: int = 10
    noslip_iterations: int = 10
    contact_solimp: tuple[float, float, float] = (0.9, 0.99, 0.001)
    contact_solref: tuple[float, float] = (0.003, 1.0)
    friction: tuple[float, float, float] = (1.0, 0.01, 0.0002)
    friction_impedance_ratio: float = 1.0
    contact_margin: float = 0.0
    table_height_offset: float = 0.0
    object_convex_parts: int = 1
    weld_solimp: tuple[float, float, float] = (0.8, 0.95, 0.01)
    weld_solref: tuple[float, float] = (0.01, 1.0)
    position_kp: float = 500.0
    position_kv: float = 3.0
    joint_armature: float = 0.001
    intermediate_body_mass: float = 1.0e-5
    intermediate_body_inertia: float = 1.0e-7

    def __post_init__(self) -> None:
        if self.timestep <= 0:
            raise ValueError("simulation timestep must be positive")
        if self.solver_iterations < 1 or self.noslip_iterations < 0:
            raise ValueError("solver iterations must be positive and no-slip iterations non-negative")
        expected_lengths = {
            "contact_solimp": 3,
            "contact_solref": 2,
            "friction": 3,
            "weld_solimp": 3,
            "weld_solref": 2,
        }
        for name, expected in expected_lengths.items():
            values = getattr(self, name)
            if len(values) != expected:
                raise ValueError(f"{name} must have {expected} values")
        if any(value < 0 for value in self.friction):
            raise ValueError("friction coefficients must be non-negative")
        if self.friction_impedance_ratio <= 0:
            raise ValueError("friction_impedance_ratio must be positive")
        if self.contact_margin < 0:
            raise ValueError("contact_margin must be non-negative")
        if not math.isfinite(self.table_height_offset):
            raise ValueError("table_height_offset must be finite")
        if not 1 <= self.object_convex_parts <= 32:
            raise ValueError("object_convex_parts must lie in [1, 32]")
        if self.position_kp <= 0 or self.position_kv < 0:
            raise ValueError("position_kp must be positive and position_kv non-negative")
        if self.joint_armature < 0:
            raise ValueError("joint_armature must be non-negative")
        if self.intermediate_body_mass <= 0 or self.intermediate_body_inertia <= 0:
            raise ValueError("intermediate body mass and inertia must be positive")
