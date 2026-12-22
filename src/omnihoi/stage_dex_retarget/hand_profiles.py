"""Joint ordering, link names and contact keypoints for each robot hand."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from omnihoi.stage_dex_retarget import xhand_assets

from omnihoi.geometry.hands import HandSpec, shadow_spec
from omnihoi.resources import DATA_ROOT
from omnihoi.robot_hand import (
    INSPIRE_JOINT_ORDER,
    SHADOW_JOINT_ORDER,
    SHARPA_JOINT_ORDER,
    WUJI_JOINT_ORDER,
    XHAND_JOINT_ORDER,
)


@dataclass(frozen=True)
class HandProfile:
    """One robot hand as Stage 7 sees it."""

    name: str
    #: URDF joint names in export order; ``qpos`` is root (3 + 4) then these.
    joint_order: tuple[str, ...]
    #: File name of the URDF under the hand's asset root, per side.
    urdf_template: str
    #: Config attribute naming that asset root.
    asset_root_attribute: str
    #: Prefix that turns a URDF link name into a contact-model body name.
    body_prefix: dict[str, str]
    #: URDF link that plays the palm, i.e. the frame put on the MANO wrist.
    palm_link: str
    #: URDF link-name prefix per finger, thumb..pinky.
    finger_link_prefixes: tuple[str, ...]
    #: ``optimizer.link_naming`` for Wuji; ``None`` keeps its Shadow default.
    wuji_link_naming: dict | None
    #: Capsule radius (m) of each phalanx, thumb..pinky x proximal..distal, for
    #: the Wuji adjacent-finger self-collision penalty.  ``None`` leaves the
    #: library's Shadow table, which is only correct for the Shadow; a hand that
    #: wants the penalty must measure its own (95th percentile of the visual mesh
    #: extent perpendicular to the phalanx).
    phalanx_radii_m: tuple | None = None

    @property
    def num_joints(self) -> int:
        return len(self.joint_order)

    @property
    def nq(self) -> int:
        """Contact-model qpos width: free root (3 + 4) plus the joints."""
        return 7 + self.num_joints

    @property
    def nv(self) -> int:
        return 6 + self.num_joints

    def asset_root(self, cfg) -> Path:
        return Path(getattr(cfg, self.asset_root_attribute)).expanduser().resolve()

    def urdf_path(self, cfg, side: str) -> Path:
        return self.asset_root(cfg) / self.urdf_template.format(side=side)

    def prefixed_joint_names(self, side: str) -> list[str]:
        prefix = self.body_prefix[side]
        return [prefix + name for name in self.joint_order]

    def hand_spec(self, side: str, asset_root: str | Path | None = None) -> HandSpec:
        if self.name == "shadow":
            return shadow_spec(side)
        if asset_root is None:
            raise ValueError(f"{self.name} needs its asset root to build a spec")
        if self.name == "wuji":
            return _wuji_spec(Path(asset_root), side)
        if self.name == "sharpa_wave":
            return _sharpa_wave_spec(Path(asset_root), side)
        if self.name == "inspire":
            return _inspire_spec(Path(asset_root), side)
        return _xhand_spec(Path(asset_root), side)

    def contact_asset_root(self, cfg) -> Path:
        if self.name == "shadow":
            return DATA_ROOT / "mujoco_menagerie/shadow_hand"
        return self.asset_root(cfg)


def _xhand_spec(root: Path, side: str):
    """XHand hand spec built from the extracted assets.

    The keypoint entries come from the same table that wrote the URDF's role
    frames, so a MANO keypoint means one point in both models.
    """

    xml_path = Path(root) / f"xhand_{side}.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"XHand contact model missing: {xml_path}; run "
            "python -m omnihoi.stage_dex_retarget.xhand_assets --out <dir>"
        )
    frames = xhand_assets.role_frames(xhand_assets.measure_tip_offsets(xml_path))
    fingers = tuple(
        (
            human,
            tuple(
                (
                    frames[(finger, role)][0],
                    None if not np.any(frames[(finger, role)][1]) else tuple(frames[(finger, role)][1]),
                )
                for role in xhand_assets.ROLES
            ),
        )
        for finger, human in zip(
            xhand_assets.FINGERS, ("thumb", "index", "middle", "ring", "pinky"), strict=True
        )
    )
    return HandSpec(
        name="xhand",
        xml_path=str(xml_path),
        palm_body=xhand_assets.BASE_LINK,
        root_body=xhand_assets.BASE_LINK,
        fingers=fingers,
        side=side,
        notes="12 DoF, 5 fingers, two phalanges per finger; the DIP keypoint "
        "sits at the midpoint of the distal link.",
    )


def _sharpa_wave_spec(root: Path, side: str):
    """Use the stripped MJCF body names shared by both sides."""

    xml_path = Path(root) / f"sharpa_wave_{side}.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"SharpaWave contact model missing: {xml_path}; run "
            "exp-014-new-embodiments/build_hand_assets.py"
        )

    def chain(finger, parts):
        return tuple((f"{finger}_{part}", None) for part in parts) + ((f"{finger}_{parts[-1]}", "tip"),)

    return HandSpec(
        name="sharpa_wave",
        xml_path=str(xml_path),
        palm_body="hand_C_MC",
        root_body="hand_C_MC",
        fingers=(
            ("thumb", chain("thumb", ("MC", "PP", "DP"))),
            ("index", chain("index", ("PP", "MP", "DP"))),
            ("middle", chain("middle", ("PP", "MP", "DP"))),
            ("ring", chain("ring", ("PP", "MP", "DP"))),
            ("pinky", chain("pinky", ("PP", "MP", "DP"))),
        ),
        side=side,
        notes="22 DoF, 5 fingers, shared body names on both sides.",
    )


def _wuji_spec(root: Path, side: str):
    """Use each finger’s flexion pivot as the MCP and measure its tip on the distal link."""

    xml_path = Path(root) / f"wuji_hand_{side}.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"Wuji contact model missing: {xml_path}; run exp-014-new-embodiments/build_hand_assets.py"
        )
    vendor = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5}
    fingers = tuple(
        (
            human,
            tuple(
                (f"finger{n}_link{k}", None if k != 4 else off)
                for k, off in ((2, None), (3, None), (4, None), (4, "tip"))
            ),
        )
        for human, n in vendor.items()
    )
    return HandSpec(
        name="wuji",
        xml_path=str(xml_path),
        palm_body="palm_link",
        root_body="palm_link",
        fingers=fingers,
        side=side,
        notes="20 DoF, 5 fingers, three phalanges each; all four fingers are "
        "the same length (77.9 mm) and the thumb has no metacarpal body.",
    )


# URDF mimic joints in (dependent, source, multiplier, offset) order.
INSPIRE_MIMIC = (
    ("thumb_intermediate_joint", "thumb_proximal_pitch_joint", 1.334, 0.0),
    ("thumb_distal_joint", "thumb_proximal_pitch_joint", 0.667, 0.0),
    ("index_intermediate_joint", "index_proximal_joint", 1.06399, -0.04545),
    ("middle_intermediate_joint", "middle_proximal_joint", 1.06399, -0.04545),
    ("ring_intermediate_joint", "ring_proximal_joint", 1.06399, -0.04545),
    ("pinky_intermediate_joint", "pinky_proximal_joint", 1.06399, -0.04545),
)


def _inspire_spec(root: Path, side: str):
    """Use the midpoint frames for DIP joints and the URDF fingertip frames."""

    xml_path = Path(root) / f"inspire_hand_{side}.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"Inspire contact model missing: {xml_path}; run "
            "exp-014-new-embodiments/build_inspire_assets.py"
        )
    chains = {
        "thumb": ("thumb_proximal", "thumb_intermediate", "thumb_distal", "thumb_tip"),
        "index": ("index_proximal", "index_intermediate", "index_dip", "index_tip"),
        "middle": ("middle_proximal", "middle_intermediate", "middle_dip", "middle_tip"),
        "ring": ("ring_proximal", "ring_intermediate", "ring_dip", "ring_tip"),
        "pinky": ("pinky_proximal", "pinky_intermediate", "pinky_dip", "pinky_tip"),
    }
    return HandSpec(
        name="inspire",
        xml_path=str(xml_path),
        palm_body="hand_base_link",
        # The model root is the canonical frame build_inspire_assets.py welds
        # above the vendor root, not the vendor root itself: the Wuji objective
        # compares in the model frame, and the vendor frame costs 156 mm of FK
        # error against 22 mm once the hand is canonicalised.
        root_body="inspire_root",
        fingers=tuple(
            (finger, tuple((body, None) for body in bodies)) for finger, bodies in chains.items()
        ),
        side=side,
        mimic_joints=INSPIRE_MIMIC,
        notes="12 revolute joints behind 6 motors; two phalanges per finger, "
        "so the DIP is the synthesised midpoint frame.",
    )


SHADOW = HandProfile(
    name="shadow",
    joint_order=SHADOW_JOINT_ORDER,
    urdf_template="shadow_hand_{side}_glb.urdf",
    asset_root_attribute="shadow_hand_urdf_root",
    body_prefix={"right": "rh_", "left": "lh_"},
    palm_link="palm",
    finger_link_prefixes=("th", "ff", "mf", "rf", "lf"),
    wuji_link_naming=None,
)

XHAND = HandProfile(
    name="xhand",
    joint_order=XHAND_JOINT_ORDER,
    urdf_template="xhand_{side}.urdf",
    asset_root_attribute="xhand_asset_root",
    body_prefix={"right": "", "left": ""},
    palm_link=xhand_assets.BASE_LINK,
    finger_link_prefixes=tuple(f"hand_{finger}" for finger in xhand_assets.FINGERS),
    wuji_link_naming=None,  # filled in below from the Wuji package at import
)

SHARPA_WAVE = HandProfile(
    name="sharpa_wave",
    joint_order=SHARPA_JOINT_ORDER,
    urdf_template="sharpa_wave_{side}.urdf",
    asset_root_attribute="sharpa_wave_asset_root",
    # One naming convention for this hand everywhere: the asset builder strips
    # the vendor's side prefix from the URDF AND the contact model, so nothing
    # has to be added back.  (The Shadow is the other arrangement -- unprefixed
    # URDF, rh_/lh_ contact model -- and pays for it with two URDFs.)
    body_prefix={"right": "", "left": ""},
    palm_link="hand_C_MC",
    finger_link_prefixes=("thumb", "index", "middle", "ring", "pinky"),
    # Explicit per-finger names rather than one template: the Sharpa thumb has
    # one fewer phalanx than the fingers (CMC_VL/MC/MCP_VL/PP/DP against
    # MCP_VL/PP/MP/DP), so no single "{finger}_MP" pattern covers all five, and
    # the little finger carries an extra carpal as its first body.
    wuji_link_naming={
        "prefix": "",
        "palm": "hand_C_MC",
        "fingers": ["thumb", "index", "middle", "ring", "pinky"],
        "tip": ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"],
        "pip": ["thumb_PP", "index_MP", "middle_MP", "ring_MP", "pinky_MP"],
        "dip": ["thumb_DP", "index_DP", "middle_DP", "ring_DP", "pinky_DP"],
        "link1": ["thumb_CMC_VL", "index_MCP_VL", "middle_MCP_VL", "ring_MCP_VL", "pinky_MC"],
    },
)

WUJI = HandProfile(
    name="wuji",
    joint_order=WUJI_JOINT_ORDER,
    urdf_template="wuji_hand_{side}.urdf",
    asset_root_attribute="wuji_asset_root",
    body_prefix={"right": "", "left": ""},
    palm_link="palm_link",
    finger_link_prefixes=tuple(f"finger{n}" for n in (1, 2, 3, 4, 5)),
    # The Wuji library's own default naming IS this hand, but the offline
    # retargeter defaults to the Shadow table instead, so it is stated here.
    wuji_link_naming={
        "prefix": "",
        "palm": "palm_link",
        "fingers": ["finger1", "finger2", "finger3", "finger4", "finger5"],
        "tip": "{finger}_tip",
        "pip": "{finger}_link3",
        "dip": "{finger}_link4",
        "link1": "{finger}_link1",
    },
)

INSPIRE = HandProfile(
    name="inspire",
    joint_order=INSPIRE_JOINT_ORDER,
    urdf_template="inspire_hand_{side}.urdf",
    asset_root_attribute="inspire_asset_root",
    body_prefix={"right": "", "left": ""},
    # The frame put on the MANO wrist is the vendor palm, not the URDF root:
    # `base` sits above it through a fixed joint that only rotates the model.
    palm_link="hand_base_link",
    finger_link_prefixes=("thumb", "index", "middle", "ring", "pinky"),
    # Explicit lists rather than one "{finger}_..." template: the thumb has
    # three phalanges and keeps a vendor body for the DIP, while the four
    # fingers have two and use the synthesised midpoint frame.
    wuji_link_naming={
        "prefix": "",
        "palm": "hand_base_link",
        "fingers": ["thumb", "index", "middle", "ring", "pinky"],
        "tip": ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"],
        "pip": [
            "thumb_intermediate",
            "index_intermediate",
            "middle_intermediate",
            "ring_intermediate",
            "pinky_intermediate",
        ],
        "dip": ["thumb_distal", "index_dip", "middle_dip", "ring_dip", "pinky_dip"],
        "link1": ["thumb_proximal", "index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"],
    },
)

PROFILES = {profile.name: profile for profile in (SHADOW, XHAND, SHARPA_WAVE, WUJI, INSPIRE)}


def get_profile(name: str, wuji_root: str | Path | None = None) -> HandProfile:
    """Profile by ``robot_hand`` name, with the Wuji link naming resolved.

    The XHand naming lives in the Wuji package next to the optimizer that
    consumes it, so it is read from there rather than duplicated here.
    """
    if name not in PROFILES:
        raise ValueError(f"unknown robot_hand {name!r}; known: {sorted(PROFILES)}")
    profile = PROFILES[name]
    if profile.name != "xhand":
        # every other profile states its own link naming in the table above
        return profile
    import sys

    if wuji_root is not None and str(wuji_root) not in sys.path:
        sys.path.insert(0, str(wuji_root))
    from wuji_retargeting import XHAND_LINK_NAMING

    return replace(profile, wuji_link_naming=dict(XHAND_LINK_NAMING))


def finger_ids(link_names, prefixes: tuple[str, ...]) -> np.ndarray:
    """Finger index per link name by prefix, -1 for links on no finger."""
    result = np.full(len(link_names), -1, np.int8)
    for row, link_name in enumerate(link_names):
        for finger, prefix in enumerate(prefixes):
            if str(link_name).startswith(prefix):
                result[row] = finger
                break
    return result


def asset_dir_sha256(directory: Path) -> str:
    """Content hash of a contact-model asset directory."""
    paths = sorted(path for path in Path(directory).rglob("*") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"contact model assets missing under {directory}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
