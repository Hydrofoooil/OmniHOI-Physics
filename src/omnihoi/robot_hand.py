"""Robot-hand table shared by Stage 8 (motion planning) and the PD replay.

Stage 7 describes a hand through :mod:`omnihoi.stage_dex_retarget.hand_profiles`
(which link plays which MANO role).  Stage 8 and the replay ask different
questions: how wide is the qpos, which joints are wrist joints that fold into
the floating root, which URDF/MJCF file describes each side, which body is the
free-joint root, which bodies count as fingertips, palm and contact links, and
how actuators are named.  Both hands answer them here so the stage code stays
hand-agnostic.  The Shadow entries reproduce the constants those modules used
when they only spoke Shadow, so Shadow results are unchanged.

XHand (12 DoF): no wrist joints, so its Stage 7 root pose is already the
planning root and nothing is folded; a genuine left model ships, so the left
side is never mirrored from the right; every finger has two phalanges, so the
contact-link layout is (palm, proximal, distal) per finger.
"""

from __future__ import annotations

from omnihoi.resources import DATA_ROOT as _DATA_ROOT


from dataclasses import dataclass
from pathlib import Path

#: Stage 7 export order (mirrors ``hand_profiles.SHADOW_JOINT_ORDER``).
SHADOW_JOINT_ORDER = (
    "WRJ2",
    "WRJ1",
    "FFJ4",
    "FFJ3",
    "FFJ2",
    "FFJ1",
    "MFJ4",
    "MFJ3",
    "MFJ2",
    "MFJ1",
    "RFJ4",
    "RFJ3",
    "RFJ2",
    "RFJ1",
    "LFJ5",
    "LFJ4",
    "LFJ3",
    "LFJ2",
    "LFJ1",
    "THJ5",
    "THJ4",
    "THJ3",
    "THJ2",
    "THJ1",
)
#: Stage 7 export order (mirrors ``hand_profiles.XHAND_JOINT_ORDER``).
XHAND_JOINT_ORDER = (
    "hand_thumb_bend_joint",
    "hand_thumb_rota_joint1",
    "hand_thumb_rota_joint2",
    "hand_index_bend_joint",
    "hand_index_joint1",
    "hand_index_joint2",
    "hand_mid_joint1",
    "hand_mid_joint2",
    "hand_ring_joint1",
    "hand_ring_joint2",
    "hand_pinky_joint1",
    "hand_pinky_joint2",
)

#: Inspire hand with 12 revolute
#: joints in declaration order.  Only six are independent (thumb yaw/pitch and the
#: four proximals); the rest follow through URDF <mimic> tags, reproduced as MuJoCo
#: equality constraints in the replay MJCF, so the replay hand has the real hand's
#: six DoF and cannot bend a coupled joint on its own.
INSPIRE_JOINT_ORDER = (
    "thumb_proximal_yaw_joint",
    "thumb_proximal_pitch_joint",
    "thumb_intermediate_joint",
    "thumb_distal_joint",
    "index_proximal_joint",
    "index_intermediate_joint",
    "middle_proximal_joint",
    "middle_intermediate_joint",
    "ring_proximal_joint",
    "ring_intermediate_joint",
    "pinky_proximal_joint",
    "pinky_intermediate_joint",
)
#: SharpaWave with side prefixes stripped and 22
#: independent joints, three phalanges per finger like the Shadow.
SHARPA_JOINT_ORDER = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)

#: Wuji Hand, 20 joints: five structurally identical fingers of four joints
#: (knuckle flexion, knuckle abduction, PIP, DIP).  The vendor numbers them
#: 1..5; finger1 is the thumb, finger2..5 index to little, established from the
#: geometry rather than the names (finger1's base sits 29 mm up the palm and its
#: chain crosses it, the rest lie on the knuckle line).  Unlike the Shadow and
#: the Sharpa the thumb has no extra metacarpal body, so one rule covers all five.
WUJI_JOINT_ORDER = tuple(f"finger{f}_joint{k}" for f in (1, 2, 3, 4, 5) for k in (1, 2, 3, 4))

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SIDES = ("right", "left")

_REPLAY_ASSETS = Path(f"{_DATA_ROOT}/replay_assets")
_MENAGERIE = Path(f"{_DATA_ROOT}/mujoco_menagerie/shadow_hand")
_XHAND_ASSETS_DEFAULT = Path(f"{_DATA_ROOT}/OmniHOI_assets/xhand")
_SHARPA_WAVE_ASSETS_DEFAULT = Path(f"{_DATA_ROOT}/OmniHOI_assets/sharpa_wave")
_WUJI_ASSETS_DEFAULT = Path(f"{_DATA_ROOT}/OmniHOI_assets/wuji_hand")
_INSPIRE_ASSETS_DEFAULT = Path(f"{_DATA_ROOT}/OmniHOI_assets/inspire")



@dataclass(frozen=True)
class ReplayHandProfile:
    """One robot hand as Stage 8 and the replay see it."""

    name: str
    #: Stage 7 export order, unprefixed.
    joint_order: tuple[str, ...]
    #: Prefix on joint, link and body names per side ('' when none).
    prefix: dict[str, str]
    #: Joints (unprefixed) that Stage 8 folds into the floating root.
    wrist_joints: tuple[str, ...]
    #: Stage 7 ``kinematic_link_names`` entry that is the palm / planning root.
    stage7_palm_link: str
    #: Link of the local (palm-rooted) planning URDF that the root attaches to.
    local_palm_link: str
    #: Root link of the planning URDF onto which the 6-DoF virtual root is grafted.
    planner_base_link: str
    #: The left side is a mirror image of the right model (no native left model).
    mirror_left: bool
    #: Free-joint root body of the replay MJCF, per side.
    mujoco_root_body: dict[str, str]
    #: Unprefixed body names, per finger: (proximal, [middle,] distal); the palm
    #: is prepended to every finger chain to form the contact-link layout.
    finger_links: tuple[tuple[str, ...], ...]
    #: Unprefixed palm body of the replay MJCF.
    palm_body: str
    #: Joints (unprefixed) per finger, thumb..pinky, in export order.
    finger_joints: tuple[tuple[str, ...], ...]
    #: Flexion joints (unprefixed): the ones the closure bound may only close.
    flexion_joints: frozenset[str]
    #: Actuator name for a (prefixed) joint name.
    actuator_pattern: str
    #: Joints (unprefixed) that no actuator drives because a mechanism ties them
    #: to another joint, as (joint, driver, multiplier, offset).  The Inspire is
    #: the only such hand here: 12 revolute joints, 6 URDF ``<mimic>`` relations,
    #: 6 motors.  The replay MJCF holds the relation with an equality constraint
    #: and gives only the drivers an actuator, so a command written to a coupled
    #: joint has no effect at all -- the keyframe optimiser must therefore leave
    #: those columns out of its search rather than spend half its dimensions on
    #: null directions.  Empty for a fully actuated hand.
    coupled_joints: tuple[tuple[str, str, float, float], ...] = ()
    #: Config attribute holding this hand's asset root, for the callers that
    #: resolve ``planner_urdf``.  Defaults to the XHand key because that was the
    #: only hand whose planner URDF lived in a config-declared root when the
    #: field was added; Shadow ignores it (it reads OMNIHOI_RL_ROOT instead).
    asset_root_attribute: str = "xhand_asset_root"
    #: Replay collision geometry: None follows shadow.toml (CoACD hulls of the
    #: visual meshes); 'menagerie_proxy' keeps the contact geoms of the replay MJCF.
    hand_collision_geometry: str | None = None
    #: CoACD threshold (m) for the hand's visual-mesh hulls; None follows shadow.toml.
    hand_coacd_threshold_m: float | None = None
    #: Self-collision pairing used by the keyframe optimiser at ``--self-collision 1``:
    #: 'tips_palm' (Shadow: fingertip hulls with each other and with the palm),
    #: or 'envelope_tips_palm' (same pairing, but each fingertip link collides through one
    #: convex-hull envelope of its visual meshes instead of its CoACD hulls).
    self_collision_scheme: str = "tips_palm"
    #: Rotor inertia written onto every hand hinge after the scene is built (kg m^2).
    #: build_shadow_scene overwrites the MJCF value with shadow.toml's
    #: joint_armature (0.001, tuned for Shadow) on every joint of every hand, so XHand's
    #: vendor 1.0 never reached the simulator; this field makes the value per hand and
    #: explicit instead of accidental.  None = leave whatever the scene builder set.
    #: Do NOT restore the vendor 1.0: measured 2026-09-09 on real-task XHand takes (same
    #: trajectory, command and initial state), mean joint-limit violation rises monotonically
    #: with armature, 0.001/0.01/0.1/1.0 -> 0.90/1.53/1.71/3.78 deg -- the limit's restoring
    #: acceleration is normalised by constraint-space inertia and the position servo's kp
    #: does not scale with it.
    joint_armature: float | None = None
    #: Joint-limit constraint tuning for every limited hand hinge.  Contact forces push
    #: joints past their limits (XHand up to 76.5 deg, Shadow WRJ1 17.8 deg) because
    #: MuJoCo's default solimp[1] = 0.95 lets 5% of the violation through and a 20 ms
    #: solref is soft.  Order of importance is solimp FIRST, solref second: on the same
    #: take, solimp[1] -> 0.9999 alone took the worst violation 65.3 -> 14.9 deg; adding
    #: solref 20 -> 8.33 ms (= 2 dt) took it to 3.37 deg; solref alone only reached 43 deg
    #: and cost contact retention (1.00 -> 0.74).  Only solimp's max impedance (index 1)
    #: matters: index 0 (d0) 0.90 vs 0.99 changes nothing, and a max of 0.99 is NOT enough
    #: (28.1 deg, retention 0.72) -- it has to be 0.9999.  Set both or neither.  None =
    #: leave the model's value.  The time constant is floored at 2 * timestep when applied.
    #: Under these limits the machine-precision chaos of the rollout also shrinks: two
    #: 1e-9-perturbed replays gave mean violations 0.904 / 1.773 deg on the stock model but
    #: 0.076 / 0.068 with the limits applied.
    joint_limit_solimp_max: float | None = None
    joint_limit_timeconst_ms: float | None = None

    # ---- widths ---------------------------------------------------------
    @property
    def num_joints(self) -> int:
        return len(self.joint_order)

    @property
    def nq(self) -> int:
        """Stage 7 / replay qpos width: root (3 + 4) plus every joint."""
        return 7 + self.num_joints

    @property
    def planner_joint_order(self) -> tuple[str, ...]:
        return tuple(j for j in self.joint_order if j not in self.wrist_joints)

    @property
    def coupled_joint_names(self) -> frozenset[str]:
        return frozenset(entry[0] for entry in self.coupled_joints)

    @property
    def actuated_joint_order(self) -> tuple[str, ...]:
        """Joints an actuator actually drives: the plan order minus the coupled ones."""
        coupled = self.coupled_joint_names
        return tuple(j for j in self.planner_joint_order if j not in coupled)

    @property
    def planner_nq(self) -> int:
        """Stage 8 qpos width: root plus the non-wrist joints."""
        return 7 + len(self.planner_joint_order)

    @property
    def links_per_finger(self) -> int:
        """Contact-link slots per finger including the shared palm slot."""
        counts = {len(chain) for chain in self.finger_links}
        if len(counts) != 1:
            raise ValueError(f"{self.name}: finger chains differ in length")
        return 1 + counts.pop()

    @property
    def contact_link_count(self) -> int:
        return 5 * self.links_per_finger

    # ---- names ------------------------------------------------------------
    def joint_names(self, side: str) -> tuple[str, ...]:
        return tuple(self.prefix[side] + j for j in self.joint_order)

    def wrist_joint_names(self, side: str) -> tuple[str, ...]:
        return tuple(self.prefix[side] + j for j in self.wrist_joints)

    def planner_joint_names(self, side: str) -> tuple[str, ...]:
        """Joint names the planner sees for this side.

        A mirrored hand is planned as the right model, so its planner names are
        the right-side names; a native left model keeps its own names."""
        planner_side = "right" if self.mirror_left else side
        return tuple(self.prefix[planner_side] + j for j in self.planner_joint_order)

    def contact_bodies(self, side: str) -> tuple[str, ...]:
        prefix = self.prefix[side]
        return tuple(prefix + body for chain in self.finger_links for body in (self.palm_body, *chain))

    def tip_links(self, side: str) -> tuple[str, ...]:
        return tuple(self.prefix[side] + chain[-1] for chain in self.finger_links)

    def mid_links(self, side: str) -> tuple[str, ...]:
        """Second-to-last phalanx per finger (middle for Shadow, proximal for XHand)."""
        return tuple(self.prefix[side] + chain[-2] for chain in self.finger_links)

    def palm_link(self, side: str) -> str:
        return self.prefix[side] + self.palm_body

    def finger_of_joint(self, joint: str) -> int:
        """Finger index 0..4 of an unprefixed joint name, -1 for wrist joints."""
        for finger, joints in enumerate(self.finger_joints):
            if joint in joints:
                return finger
        if joint in self.wrist_joints:
            return -1
        raise KeyError(f"{self.name}: joint {joint!r} belongs to no finger")

    def strip_prefix(self, side: str, name: str) -> str:
        prefix = self.prefix[side]
        return name[len(prefix) :] if prefix and name.startswith(prefix) else name

    def actuator_name(self, prefixed_joint: str) -> str:
        return self.actuator_pattern.format(joint=prefixed_joint)

    # ---- files ------------------------------------------------------------
    def replay_mjcf(self, side: str, asset_root: str | Path | None = None) -> Path:
        if self.name == "shadow":
            # Four coupled finger joints share their actuators with the middle joints.
            return _REPLAY_ASSETS / f"shadow_coupled_{side}_replay.xml"
        if self.name == "inspire":
            return _REPLAY_ASSETS / f"{self.name}_{side}_replay.xml"
        if self.name in ("sharpa_wave", "wuji"):
            # Derived by make_new_hand_replay_xml from the vendor model: absolute
            # meshdir, a geometry-free root wrapper so the palm keeps its hulls,
            # and each actuator given the vendor's own joint torque ceiling.
            return _REPLAY_ASSETS / f"{self.name}_{side}_replay.xml"
        # Derived by make_xhand_replay_xml from the vendor model under asset_root:
        # absolute meshdir, vendor collision geoms dropped, +-1.25 N m forcerange.
        # The vendor file itself has unbounded PD torque and must not be replayed.
        return _REPLAY_ASSETS / f"xhand_{side}_replay.xml"

    def planner_urdf(
        self, side: str, *, rl_root: str | Path | None = None, asset_root: str | Path | None = None
    ) -> Path:
        if self.name == "inspire":
            return Path(asset_root or _INSPIRE_ASSETS_DEFAULT) / f"inspire_hand_{side}_planner.urdf"
        if self.name == "sharpa_wave":
            return Path(asset_root or _SHARPA_WAVE_ASSETS_DEFAULT) / f"sharpa_wave_{side}.urdf"
        if self.name == "wuji":
            return Path(asset_root or _WUJI_ASSETS_DEFAULT) / f"wuji_hand_{side}.urdf"
        if self.name == "shadow":
            if rl_root is None:
                raise ValueError("Shadow planner URDF needs OMNIHOI_RL_ROOT")
            return (
                Path(rl_root)
                / "src"
                / "omnihoi_rl"
                / "assets"
                / "urdf"
                / "kuka_shadow_description"
                / "floating_right_shadow_hand.urdf"
            )
        return Path(asset_root or _XHAND_ASSETS_DEFAULT) / f"xhand_{side}.urdf"


SHADOW = ReplayHandProfile(
    name="shadow",
    joint_order=SHADOW_JOINT_ORDER,
    prefix={"right": "rh_", "left": "lh_"},
    wrist_joints=("WRJ2", "WRJ1"),
    stage7_palm_link="palm",
    local_palm_link="rh_palm",
    planner_base_link="hand_root",
    mirror_left=True,
    mujoco_root_body={"right": "rh_forearm", "left": "lh_forearm"},
    finger_links=(
        ("thproximal", "thmiddle", "thdistal"),
        ("ffproximal", "ffmiddle", "ffdistal"),
        ("mfproximal", "mfmiddle", "mfdistal"),
        ("rfproximal", "rfmiddle", "rfdistal"),
        ("lfproximal", "lfmiddle", "lfdistal"),
    ),
    palm_body="palm",
    finger_joints=(
        ("THJ5", "THJ4", "THJ3", "THJ2", "THJ1"),
        ("FFJ4", "FFJ3", "FFJ2", "FFJ1"),
        ("MFJ4", "MFJ3", "MFJ2", "MFJ1"),
        ("RFJ4", "RFJ3", "RFJ2", "RFJ1"),
        ("LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1"),
    ),
    flexion_joints=frozenset(
        {
            "THJ2",
            "THJ1",
            "FFJ3",
            "FFJ2",
            "FFJ1",
            "MFJ3",
            "MFJ2",
            "MFJ1",
            "RFJ3",
            "RFJ2",
            "RFJ1",
            "LFJ3",
            "LFJ2",
            "LFJ1",
        }
    ),
    # menagerie inserts ``A_`` after the side prefix: rh_FFJ3 -> rh_A_FFJ3;
    # resolved by :func:`actuator_for_joint`, not by formatting this pattern.
    actuator_pattern="{prefix}A_{joint}",
    # The four distal joints the hand cannot drive on its own: one tendon spans
    # J1 and J2 of each finger, and the vendor's own driver splits its command
    # equally between them, so J1 = J2 is the position-level relation.  24
    # joints, 20 motors.
    coupled_joints=(
        ("FFJ1", "FFJ2", 1.0, 0.0),
        ("MFJ1", "MFJ2", 1.0, 0.0),
        ("RFJ1", "RFJ2", 1.0, 0.0),
        ("LFJ1", "LFJ2", 1.0, 0.0),
    ),
    joint_armature=0.001,
    joint_limit_solimp_max=0.9999,
    joint_limit_timeconst_ms=8.33,
)

XHAND = ReplayHandProfile(
    name="xhand",
    joint_order=XHAND_JOINT_ORDER,
    prefix={"right": "", "left": ""},
    wrist_joints=(),
    stage7_palm_link="hand_base",
    local_palm_link="hand_link",
    planner_base_link="hand_base",
    mirror_left=False,
    mujoco_root_body={"right": "hand_base", "left": "hand_base"},
    finger_links=(
        ("hand_thumb_rota_link1", "hand_thumb_rota_link2"),
        ("hand_index_rota_link1", "hand_index_rota_link2"),
        ("hand_mid_link1", "hand_mid_link2"),
        ("hand_ring_link1", "hand_ring_link2"),
        ("hand_pinky_link1", "hand_pinky_link2"),
    ),
    palm_body="hand_link",
    finger_joints=(
        ("hand_thumb_bend_joint", "hand_thumb_rota_joint1", "hand_thumb_rota_joint2"),
        ("hand_index_bend_joint", "hand_index_joint1", "hand_index_joint2"),
        ("hand_mid_joint1", "hand_mid_joint2"),
        ("hand_ring_joint1", "hand_ring_joint2"),
        ("hand_pinky_joint1", "hand_pinky_joint2"),
    ),
    flexion_joints=frozenset(
        {
            "hand_thumb_rota_joint1",
            "hand_thumb_rota_joint2",
            "hand_index_joint1",
            "hand_index_joint2",
            "hand_mid_joint1",
            "hand_mid_joint2",
            "hand_ring_joint1",
            "hand_ring_joint2",
            "hand_pinky_joint1",
            "hand_pinky_joint2",
        }
    ),
    # vendor MJCF: the actuator carries the joint's own name
    actuator_pattern="{joint}",
    # Model hand-object contact
    # through 2 mm CoACD hulls of the visual meshes, self-collision through one convex
    # envelope per fingertip link.  SPIDER's primitives stay in the replay MJCF, inert
    # under the CoACD path.
    hand_collision_geometry=None,
    hand_coacd_threshold_m=0.002,
    self_collision_scheme="envelope_tips_palm",
    joint_armature=0.001,
    joint_limit_solimp_max=0.9999,
    joint_limit_timeconst_ms=8.33,
)

INSPIRE = ReplayHandProfile(
    name="inspire",
    joint_order=INSPIRE_JOINT_ORDER,
    # the URDF carries no side prefix; the scene builder prefixes each attached hand
    prefix={"right": "", "left": ""},
    wrist_joints=(),
    # `base` is the URDF root and the body the replay MJCF floats, so it is also
    # what Stage 7 reports as the planning root; `hand_base_link` is its fixed
    # child and the frame that sits on the MANO wrist.  The two are NOT related
    # by the identity (the vendor `base_joint` rotates by rpy 0 -pi -pi/2), which
    # is why both are named rather than one standing in for the other.
    stage7_palm_link="base",
    local_palm_link="hand_base_link",
    # The 6-DoF virtual root is grafted onto the URDF's own root, which since
    # E014 is the canonical frame welded above `base` (see the asset builder):
    # grafting onto `base` instead leaves `inspire_root` parentless and cuRobo
    # refuses to build a chain to it.
    planner_base_link="inspire_root",
    mirror_left=False,  # a native left URDF ships
    # dex-retargeting adds its dummy free joint at the URDF root link `base`, so the
    # 18-wide qpos root pose is `base`'s pose and that is the body to float.
    mujoco_root_body={"right": "base", "left": "base"},
    # Two contacting phalanges per finger -> 15 slots, the XHand layout.  The thumb's
    # proximal_base and the fingers' tip frames carry no geometry.
    finger_links=(
        ("thumb_intermediate", "thumb_distal"),
        ("index_proximal", "index_intermediate"),
        ("middle_proximal", "middle_intermediate"),
        ("ring_proximal", "ring_intermediate"),
        ("pinky_proximal", "pinky_intermediate"),
    ),
    palm_body="hand_base_link",
    finger_joints=(
        (
            "thumb_proximal_yaw_joint",
            "thumb_proximal_pitch_joint",
            "thumb_intermediate_joint",
            "thumb_distal_joint",
        ),
        ("index_proximal_joint", "index_intermediate_joint"),
        ("middle_proximal_joint", "middle_intermediate_joint"),
        ("ring_proximal_joint", "ring_intermediate_joint"),
        ("pinky_proximal_joint", "pinky_intermediate_joint"),
    ),
    flexion_joints=frozenset(
        {
            "thumb_proximal_pitch_joint",
            "thumb_intermediate_joint",
            "thumb_distal_joint",
            "index_proximal_joint",
            "index_intermediate_joint",
            "middle_proximal_joint",
            "middle_intermediate_joint",
            "ring_proximal_joint",
            "ring_intermediate_joint",
            "pinky_proximal_joint",
            "pinky_intermediate_joint",
        }
    ),
    # only the six independent joints carry an actuator (see the MJCF builder)
    actuator_pattern="{joint}_act",
    # Mirror the URDF mimic constraints in the replay model.
    coupled_joints=(
        ("thumb_intermediate_joint", "thumb_proximal_pitch_joint", 1.334, 0.0),
        ("thumb_distal_joint", "thumb_proximal_pitch_joint", 0.667, 0.0),
        ("index_intermediate_joint", "index_proximal_joint", 1.06399, -0.04545),
        ("middle_intermediate_joint", "middle_proximal_joint", 1.06399, -0.04545),
        ("ring_intermediate_joint", "ring_proximal_joint", 1.06399, -0.04545),
        ("pinky_intermediate_joint", "pinky_proximal_joint", 1.06399, -0.04545),
    ),
    asset_root_attribute="inspire_asset_root",
    hand_coacd_threshold_m=0.002,
    self_collision_scheme="envelope_tips_palm",
    joint_armature=0.001,
    joint_limit_solimp_max=0.9999,
    joint_limit_timeconst_ms=8.33,
)

SHARPA_WAVE = ReplayHandProfile(
    name="sharpa_wave",
    joint_order=SHARPA_JOINT_ORDER,
    # No prefix: the planner URDF and the replay MJCF both carry unprefixed
    # names (the vendor's side prefix is stripped when they are generated), the
    # XHand arrangement.  Stage 7's contact model is a DIFFERENT file -- the
    # vendor MJCF, which keeps the prefix -- and that is handled by
    # ``hand_profiles.HandProfile.body_prefix``, not by this field.
    prefix={"right": "", "left": ""},
    wrist_joints=(),
    # hand_base is the geometry-free identity root the asset builder puts above
    # the palm, because Stage 8's converter finds the planning root by asking for
    # the joint whose child is the palm (the XHand carries one for the same reason).
    stage7_palm_link="hand_base",
    local_palm_link="hand_C_MC",
    planner_base_link="hand_base",
    mirror_left=False,  # a native left model ships
    mujoco_root_body={"right": "sharpa_wave_root", "left": "sharpa_wave_root"},
    finger_links=(
        ("thumb_MC", "thumb_PP", "thumb_DP"),
        ("index_PP", "index_MP", "index_DP"),
        ("middle_PP", "middle_MP", "middle_DP"),
        ("ring_PP", "ring_MP", "ring_DP"),
        ("pinky_PP", "pinky_MP", "pinky_DP"),
    ),
    palm_body="hand_C_MC",
    finger_joints=(
        ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP"),
        ("index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP"),
        ("middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP"),
        ("ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP"),
        ("pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"),
    ),
    flexion_joints=frozenset(
        {
            "thumb_MCP_FE",
            "thumb_IP",
            "index_MCP_FE",
            "index_PIP",
            "index_DIP",
            "middle_MCP_FE",
            "middle_PIP",
            "middle_DIP",
            "ring_MCP_FE",
            "ring_PIP",
            "ring_DIP",
            "pinky_MCP_FE",
            "pinky_PIP",
            "pinky_DIP",
        }
    ),
    # menagerie names each actuator after its joint
    actuator_pattern="{joint}",
    asset_root_attribute="sharpa_wave_asset_root",
    hand_coacd_threshold_m=0.002,
    self_collision_scheme="envelope_tips_palm",
    joint_armature=0.001,
    joint_limit_solimp_max=0.9999,
    joint_limit_timeconst_ms=8.33,
)

# Wuji Hand: five structurally identical fingers, four joints each (knuckle
# flexion, knuckle abduction, PIP, DIP), three moving phalanges.  The thumb has
# no extra metacarpal body, so it is described by the same rule as the fingers.
WUJI = ReplayHandProfile(
    name="wuji",
    joint_order=WUJI_JOINT_ORDER,
    prefix={"right": "", "left": ""},  # see the note on SHARPA_WAVE
    wrist_joints=(),
    stage7_palm_link="hand_base",  # see the note on SHARPA_WAVE
    local_palm_link="palm_link",
    planner_base_link="hand_base",
    mirror_left=False,  # a native left model ships
    mujoco_root_body={"right": "wuji_root", "left": "wuji_root"},
    finger_links=tuple(tuple(f"finger{n}_link{k}" for k in (2, 3, 4)) for n in (1, 2, 3, 4, 5)),
    palm_body="palm_link",
    finger_joints=tuple(tuple(f"finger{n}_joint{k}" for k in (1, 2, 3, 4)) for n in (1, 2, 3, 4, 5)),
    # Which joints the closure bound may drive, matched to the convention every
    # other hand here follows rather than to this hand's joint count:
    #  * on the four fingers, knuckle FLEXION plus PIP and DIP; joint2 is the
    #    knuckle's abduction (range +-0.37 rad) and is not a closing direction;
    #  * on the THUMB, only the last two joints (MCP and IP).  Its joint1/joint2
    #    are the CMC, which positions the thumb rather than closing it, and every
    #    other hand excludes its CMC equivalents -- Shadow keeps THJ2/THJ1 out of
    #    five, Sharpa MCP_FE/IP out of five, XHand rota1/rota2 out of three.
    #    Letting the Wuji thumb close at the CMC would give it a degree of freedom
    #    the other three embodiments are not granted.
    flexion_joints=frozenset(
        [f"finger{n}_joint{k}" for n in (2, 3, 4, 5) for k in (1, 3, 4)]
        + ["finger1_joint3", "finger1_joint4"]
    ),
    actuator_pattern="{joint}_actuator",
    asset_root_attribute="wuji_asset_root",
    hand_coacd_threshold_m=0.002,
    self_collision_scheme="envelope_tips_palm",
    joint_armature=0.001,
    joint_limit_solimp_max=0.9999,
    joint_limit_timeconst_ms=8.33,
)

PROFILES = {
    SHADOW.name: SHADOW,
    XHAND.name: XHAND,
    INSPIRE.name: INSPIRE,
    SHARPA_WAVE.name: SHARPA_WAVE,
    WUJI.name: WUJI,
}


def apply_hand_joint_physics(
    model, profile: ReplayHandProfile, *, armature=None, solimp_max=None, timeconst_ms=None
) -> dict:
    """Write the profile's per-hand joint physics onto a built scene's hand hinges.

    Hand hinges are the joints named ``gal_h*`` (per-hand prefix); object
    hinges (``gal_object_*``) are never touched.  Keyword arguments
    override the profile; ``None`` means the profile value; a profile ``None`` means leave
    what the scene builder set.  Every consumer that steps physics (keyframe optimiser,
    standalone replay, renderers) must call this after ``build_shadow_scene`` so that the
    optimiser never optimises for a physics the replay does not have.  Returns what was
    applied, for metadata."""
    import mujoco

    arm = profile.joint_armature if armature is None else armature
    imp = profile.joint_limit_solimp_max if solimp_max is None else solimp_max
    tc = profile.joint_limit_timeconst_ms if timeconst_ms is None else timeconst_ms
    hinges = [
        j
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("gal_h")
    ]
    limited = [j for j in hinges if model.jnt_limited[j]]
    applied = {"hand_hinges": len(hinges), "limited_hand_hinges": len(limited)}
    if arm is not None:
        model.dof_armature[[int(model.jnt_dofadr[j]) for j in hinges]] = float(arm)
        # dof_M0 / dof_invweight0 are derived from the armature and scale the solver
        mujoco.mj_setConst(model, mujoco.MjData(model))
        applied["joint_armature"] = float(arm)
    if imp is not None:
        model.jnt_solimp[limited, 1] = float(imp)
        applied["joint_limit_solimp_max"] = float(imp)
    if tc is not None:
        floor_ms = 2000.0 * float(model.opt.timestep)
        tc_ms = max(float(tc), floor_ms)
        model.jnt_solref[limited, 0] = tc_ms / 1000.0
        applied["joint_limit_timeconst_ms"] = tc_ms
    return applied


def get_profile(name: str) -> ReplayHandProfile:
    if name not in PROFILES:
        raise ValueError(f"unknown robot_hand {name!r}; known: {sorted(PROFILES)}")
    return PROFILES[name]


def project_to_coupled(profile: ReplayHandProfile, joints, joint_names=None, limits=None):
    """Nearest pose the hand can actually hold, for a hand with coupled joints.

    A hand like the Inspire has twelve revolute joints but six motors: each
    finger's second phalanx is geared to its first.  Every planner in this
    comparison treats the twelve as independent -- IsaacGym and MuJoCo both drop
    the URDF ``<mimic>`` tag on import, and Pinocchio (the Wuji retargeter's
    kinematics) does the same -- so all three methods propose poses the hardware
    cannot hold; measured on our own Stage 7 output, the six relations are
    violated by a median 44 degrees.  Replaying such a pose on the real hand is
    only defined once it is projected, so the projection is applied uniformly,
    to every method, at the one gate between planning and physics.

    Each motor's value is the least-squares fit to its whole geared group:
    minimising ``(x - q_driver)^2 + sum_i (m_i x + o_i - q_i)^2`` gives
    ``x = (q_driver + sum_i m_i (q_i - o_i)) / (1 + sum_i m_i^2)``, which uses
    what the planner asked of the coupled joints instead of discarding it.

    ``joints`` is an array whose last axis runs over ``joint_names`` (default:
    the profile's export order).  ``limits`` is an optional (lower, upper) pair
    of arrays in the same layout: the motor value is clamped to the intersection
    of its own range with the preimage of every geared joint's range, so the
    result is in range AND on the manifold.  Clamping the geared joints
    afterwards instead would break the gearing, and clamping the motor to its
    own range alone is not enough: the Inspire's thumb is declared with
    1.334 x 0.6 = 0.80040 against a stated limit of 0.80000, so the last
    0.023 degrees of its travel would put the middle phalanx out of range.
    Returns (projected array, residual array of the same shape) where the
    residual is what the hand could not honour.
    """
    import numpy as np

    names = list(joint_names) if joint_names is not None else list(profile.joint_order)
    values = np.array(joints, dtype=np.float64, copy=True)
    if not profile.coupled_joints:
        return values, np.zeros_like(values)
    index = {name: i for i, name in enumerate(names)}

    def column_of(joint: str) -> int:
        """Column of one unprefixed joint, whatever naming the caller uses.

        Stage 7 and the replay input write the Shadow's joints side-prefixed
        (``rh_FFJ1``) and the Inspire's bare, so a table keyed on bare names has
        to resolve both."""
        if joint in index:
            return index[joint]
        for prefix in profile.prefix.values():
            if prefix and prefix + joint in index:
                return index[prefix + joint]
        raise KeyError(f"{profile.name}: coupled joint {joint!r} is not in {names[:4]}...")

    groups: dict[int, list[tuple[int, float, float]]] = {}
    for dependent, driver, multiplier, offset in profile.coupled_joints:
        groups.setdefault(column_of(driver), []).append(
            (column_of(dependent), float(multiplier), float(offset))
        )
    before = values.copy()
    for column, members in groups.items():
        numerator = values[..., column].copy()
        denominator = 1.0
        for row, multiplier, offset in members:
            numerator = numerator + multiplier * (values[..., row] - offset)
            denominator += multiplier * multiplier
        solved = numerator / denominator
        if limits is not None:
            lower, upper = limits
            lo, hi = float(lower[column]), float(upper[column])
            for row, multiplier, offset in members:
                if multiplier == 0.0:
                    continue
                a = (float(lower[row]) - offset) / multiplier
                b = (float(upper[row]) - offset) / multiplier
                lo = max(lo, min(a, b))
                hi = min(hi, max(a, b))
            if lo > hi:  # ranges that cannot both be met
                lo = hi = 0.5 * (lo + hi)
            solved = np.clip(solved, lo, hi)
        values[..., column] = solved
        for row, multiplier, offset in members:
            values[..., row] = multiplier * solved + offset
    return values, values - before


def actuator_for_joint(profile: ReplayHandProfile, side: str, prefixed_joint: str) -> str:
    """Actuator name that drives ``prefixed_joint`` in the replay MJCF."""
    if profile.name == "shadow":
        prefix = profile.prefix[side]
        return f"{prefix}A_{profile.strip_prefix(side, prefixed_joint)}"
    return profile.actuator_name(prefixed_joint)


def collapse_contact_links(contact_index, profile: ReplayHandProfile):
    """Map the 4-slot-per-finger contact layout (palm, proximal, middle, distal)
    to this profile's contact-link layout.

    ``contact_index`` is ``[T, H, 20]`` with object index or -1.  For a
    three-phalanx hand it is returned unchanged.  For a two-phalanx hand the
    distal slot inherits the middle-phalanx contact when the distal slot itself
    is free: the second XHand phalanx spans the human middle and distal ones."""
    import numpy as np

    values = np.asarray(contact_index)
    if values.shape[-1] != 20:
        raise ValueError(f"expected 20 contact slots per hand, got {values.shape}")
    if profile.links_per_finger == 4:
        return values
    if profile.links_per_finger != 3:
        raise ValueError(f"{profile.name}: unsupported contact layout")
    grouped = values.reshape(*values.shape[:-1], 5, 4)
    out = np.empty((*values.shape[:-1], 5, 3), dtype=values.dtype)
    out[..., 0] = grouped[..., 0]
    out[..., 1] = grouped[..., 1]
    out[..., 2] = np.where(grouped[..., 3] >= 0, grouped[..., 3], grouped[..., 2])
    return out.reshape(*values.shape[:-1], 15)
