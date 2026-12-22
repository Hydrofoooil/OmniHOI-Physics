"""Robot keypoint layouts and contact geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from omnihoi.resources import DATA_ROOT

HAND_LINES = np.array([(i - 1 if (i - 1) % 4 else 0, i) for i in range(1, 21)], dtype=np.int64)


@dataclass(frozen=True)
class HandSpec:
    name: str
    xml_path: str
    palm_body: str
    root_body: str
    fingers: tuple
    side: str
    notes: str = ""
    surface_exclude: tuple = ()
    mimic_joints: tuple = ()


def shadow_spec(side: str, directory: str | Path | None = None) -> HandSpec:
    if side not in {"left", "right"}:
        raise ValueError(f"Unknown hand side {side!r}")
    folder = Path(directory) if directory is not None else DATA_ROOT / "mujoco_menagerie/shadow_hand"
    prefix = side[0] + "h_"

    def chain(links):
        return tuple((prefix + link, None) for link in links) + ((prefix + links[-1], "tip"),)

    return HandSpec(
        name="shadow",
        side=side,
        xml_path=str(folder / f"{side}_hand.xml"),
        palm_body=prefix + "palm",
        root_body=prefix + "forearm",
        surface_exclude=(prefix + "forearm",),
        fingers=(
            ("thumb", chain(("thbase", "thhub", "thdistal"))),
            ("index", chain(("ffknuckle", "ffmiddle", "ffdistal"))),
            ("middle", chain(("mfknuckle", "mfmiddle", "mfdistal"))),
            ("ring", chain(("rfknuckle", "rfmiddle", "rfdistal"))),
            ("pinky", chain(("lfknuckle", "lfmiddle", "lfdistal"))),
        ),
    )
