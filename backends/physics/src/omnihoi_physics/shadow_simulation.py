from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from .geometry import (
    finite_difference_velocity,
    quaternion_angular_velocity,
    quaternion_to_matrix,
)
from .shadow_data import ShadowTrajectory
from .shadow_scene import ShadowSceneLayout
from .shadow_splines import DenseShadowControl, ShadowControl, ShadowControlSample


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class ShadowSimulatorState:
    qpos: FloatArray
    qvel: FloatArray
    act: FloatArray
    mocap_pos: FloatArray
    mocap_quat: FloatArray
    ctrl: FloatArray
    eq_active: NDArray[np.bool_]
    time: float


@dataclass(frozen=True)
class ShadowSimulationTrace:
    frame_indices: IntArray
    root_position: FloatArray
    root_quaternion: FloatArray
    joint_position: FloatArray
    actuator_control: FloatArray
    actuator_force: FloatArray
    object_position: FloatArray
    object_quaternion: FloatArray
    object_linear_velocity: FloatArray
    object_angular_velocity: FloatArray
    contact_distance: FloatArray
    hand_object_contact_count: IntArray
    assigned_object_distance: FloatArray
    maximum_penetration: FloatArray
    object_supported: BoolArray
    hand_velocity_energy: FloatArray


def _forward_actuator_lengths(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_tendon(model, data)
    mujoco.mj_transmission(model, data)


class ShadowMujocoSimulator:
    """Deterministic multi-hand, multi-object MuJoCo rollout backend."""

    def __init__(self, model: mujoco.MjModel, layout: ShadowSceneLayout) -> None:
        self.model = model
        self.layout = layout
        self.data = mujoco.MjData(model)
        self._hand_root_ids = np.asarray(
            [self._name_id(mujoco.mjtObj.mjOBJ_BODY, hand.root_body) for hand in layout.hands],
            dtype=np.int64,
        )
        self._hand_free_ids = np.asarray(
            [self._name_id(mujoco.mjtObj.mjOBJ_JOINT, hand.free_joint) for hand in layout.hands],
            dtype=np.int64,
        )
        self._hand_free_qpos = self.model.jnt_qposadr[self._hand_free_ids].astype(
            np.int64, copy=True
        )
        self._hand_free_dof = self.model.jnt_dofadr[self._hand_free_ids].astype(
            np.int64, copy=True
        )
        self._mocap_ids = np.asarray(
            [
                int(
                    self.model.body_mocapid[
                        self._name_id(mujoco.mjtObj.mjOBJ_BODY, hand.mocap_body)
                    ]
                )
                for hand in layout.hands
            ],
            dtype=np.int64,
        )
        if np.any(self._mocap_ids < 0):
            raise ValueError("every Shadow wrist target must be a mocap body")
        self._actuator_ids = tuple(
            np.asarray(
                [
                    self._name_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                    for name in hand.actuator_names
                ],
                dtype=np.int64,
            )
            for hand in layout.hands
        )
        actuator_counts = {len(value) for value in self._actuator_ids}
        if len(actuator_counts) != 1:
            raise ValueError("all Shadow hands must expose the same actuator count")
        self.actuator_count = actuator_counts.pop()
        self._joint_ids = tuple(
            np.asarray(
                [
                    self._name_id(mujoco.mjtObj.mjOBJ_JOINT, name)
                    for name in hand.joint_names
                ],
                dtype=np.int64,
            )
            for hand in layout.hands
        )
        joint_counts = {len(value) for value in self._joint_ids}
        if len(joint_counts) != 1:
            raise ValueError("all hands must expose the same articulation joint count")
        self.joint_count = joint_counts.pop()
        # 31 for the Shadow (24 joints), 19 for the XHand (12 joints)
        self.qpos_size = 7 + self.joint_count
        self._joint_qpos = tuple(
            self.model.jnt_qposadr[value].astype(np.int64, copy=True)
            for value in self._joint_ids
        )
        self._joint_dof = tuple(
            self.model.jnt_dofadr[value].astype(np.int64, copy=True)
            for value in self._joint_ids
        )
        self._joint_lower = tuple(
            np.where(
                self.model.jnt_limited[value],
                self.model.jnt_range[value, 0],
                -np.inf,
            )
            for value in self._joint_ids
        )
        self._joint_upper = tuple(
            np.where(
                self.model.jnt_limited[value],
                self.model.jnt_range[value, 1],
                np.inf,
            )
            for value in self._joint_ids
        )
        self._contact_body_ids = np.asarray(
            [
                [self._name_id(mujoco.mjtObj.mjOBJ_BODY, name) for name in hand.contact_bodies]
                for hand in layout.hands
            ],
            dtype=np.int64,
        )
        self._contact_body_geoms = tuple(
            tuple(
                np.flatnonzero(
                    (self.model.geom_bodyid == body_id)
                    & (
                        (self.model.geom_contype != 0)
                        | (self.model.geom_conaffinity != 0)
                    )
                ).astype(np.int64)
                for body_id in row
            )
            for row in self._contact_body_ids
        )
        if any(
            len(geoms) == 0
            for hand in self._contact_body_geoms
            for geoms in hand
        ):
            raise ValueError("every Shadow contact body must carry collision geometry")

        self._object_body_ids = np.asarray(
            [self._name_id(mujoco.mjtObj.mjOBJ_BODY, obj.body) for obj in layout.objects],
            dtype=np.int64,
        )
        self._object_geom_ids = tuple(
            np.asarray(
                [self._name_id(mujoco.mjtObj.mjOBJ_GEOM, name) for name in obj.geom_names],
                dtype=np.int64,
            )
            for obj in layout.objects
        )
        self._object_free_ids = np.asarray(
            [
                -1
                if obj.free_joint is None
                else self._name_id(mujoco.mjtObj.mjOBJ_JOINT, obj.free_joint)
                for obj in layout.objects
            ],
            dtype=np.int64,
        )
        self._object_free_qpos = np.asarray(
            [
                -1 if identifier < 0 else int(self.model.jnt_qposadr[identifier])
                for identifier in self._object_free_ids
            ],
            dtype=np.int64,
        )
        self._object_free_dof = np.asarray(
            [
                -1 if identifier < 0 else int(self.model.jnt_dofadr[identifier])
                for identifier in self._object_free_ids
            ],
            dtype=np.int64,
        )
        hinge_ids = [
            -1
            if getattr(obj, "hinge_joint", None) is None
            else self._name_id(mujoco.mjtObj.mjOBJ_JOINT, obj.hinge_joint)
            for obj in layout.objects
        ]
        self._object_hinge_qpos = np.asarray(
            [-1 if identifier < 0 else int(self.model.jnt_qposadr[identifier]) for identifier in hinge_ids],
            dtype=np.int64,
        )
        self._object_hinge_dof = np.asarray(
            [-1 if identifier < 0 else int(self.model.jnt_dofadr[identifier]) for identifier in hinge_ids],
            dtype=np.int64,
        )
        self._hand_geom_owner = np.full(self.model.ngeom, -1, dtype=np.int64)
        for hand_index, root_id in enumerate(self._hand_root_ids):
            self._hand_geom_owner[self._descendant_geom_mask(int(root_id))] = hand_index
        self._hand_geom_ids = tuple(
            np.flatnonzero(
                (self._hand_geom_owner == hand)
                & (
                    (self.model.geom_contype != 0)
                    | (self.model.geom_conaffinity != 0)
                )
            ).astype(np.int64)
            for hand in range(self.hand_count)
        )
        self._object_geom_owner = np.full(self.model.ngeom, -1, dtype=np.int64)
        for object_index, geom_ids in enumerate(self._object_geom_ids):
            self._object_geom_owner[geom_ids] = object_index
        self._hand_body_ids = tuple(
            np.flatnonzero(self._descendant_body_mask(int(root_id))).astype(np.int64)
            for root_id in self._hand_root_ids
        )
        self._table_geom_id = self._name_id(
            mujoco.mjtObj.mjOBJ_GEOM,
            layout.table_geom,
        )

    @property
    def hand_count(self) -> int:
        return len(self.layout.hands)

    @property
    def object_count(self) -> int:
        return len(self.layout.objects)

    def actuator_control_from_hand_qpos(
        self,
        hand_qpos: FloatArray,
    ) -> FloatArray:
        values = np.asarray(hand_qpos, dtype=np.float64)
        if values.shape != (self.hand_count, self.qpos_size):
            raise ValueError(f"initial hand qpos must have shape [H, {self.qpos_size}]")
        scratch = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, scratch)
        for hand in range(self.hand_count):
            self._set_hand_qpos(scratch, hand, values[hand])
        _forward_actuator_lengths(self.model, scratch)
        controls = np.empty(
            (self.hand_count, self.actuator_count),
            dtype=np.float64,
        )
        for hand, actuator_ids in enumerate(self._actuator_ids):
            actuator = scratch.actuator_length[actuator_ids]
            limited = self.model.actuator_ctrllimited[actuator_ids]
            lower = self.model.actuator_ctrlrange[actuator_ids, 0]
            upper = self.model.actuator_ctrlrange[actuator_ids, 1]
            controls[hand] = np.where(
                limited,
                np.clip(actuator, lower, upper),
                actuator,
            )
        return controls

    def control_from_trajectory(self, trajectory: ShadowTrajectory) -> DenseShadowControl:
        if trajectory.hand_count != self.hand_count:
            raise ValueError("trajectory hand count does not match the MuJoCo scene")
        controls = np.empty(
            (trajectory.frame_count, self.hand_count, self.actuator_count),
            dtype=np.float64,
        )
        scratch = mujoco.MjData(self.model)
        for frame in range(trajectory.frame_count):
            mujoco.mj_resetData(self.model, scratch)
            for hand in range(self.hand_count):
                self._set_hand_qpos(scratch, hand, trajectory.hand_qpos[frame, hand])
            _forward_actuator_lengths(self.model, scratch)
            for hand, actuator_ids in enumerate(self._actuator_ids):
                values = scratch.actuator_length[actuator_ids]
                limited = self.model.actuator_ctrllimited[actuator_ids]
                lower = self.model.actuator_ctrlrange[actuator_ids, 0]
                upper = self.model.actuator_ctrlrange[actuator_ids, 1]
                controls[frame, hand] = np.where(
                    limited,
                    np.clip(values, lower, upper),
                    values,
                )
        return DenseShadowControl(
            trajectory.hand_qpos[:, :, :3],
            trajectory.hand_qpos[:, :, 3:7],
            controls,
        )

    def rollout(
        self,
        trajectory: ShadowTrajectory,
        control: ShadowControl,
        start_frame: int,
        end_frame: int,
        *,
        initial_state: ShadowSimulatorState | None = None,
        initial_settle_steps: int = 0,
    ) -> ShadowSimulationTrace:
        if not 0 <= start_frame < end_frame < trajectory.frame_count:
            raise ValueError("invalid Shadow rollout frame range")
        if trajectory.hand_count != self.hand_count or trajectory.object_count != self.object_count:
            raise ValueError("trajectory dimensions do not match the MuJoCo scene")
        ratio = trajectory.timestep / float(self.model.opt.timestep)
        substeps = int(round(ratio))
        if substeps < 1 or not np.isclose(substeps, ratio, atol=1.0e-8):
            raise ValueError("MuJoCo timestep must divide the observation timestep")
        if initial_settle_steps < 0:
            raise ValueError("initial_settle_steps must be non-negative")
        if initial_state is not None and initial_settle_steps:
            raise ValueError("settling is only valid at the beginning of a rollout")

        if initial_state is None:
            mujoco.mj_resetData(self.model, self.data)
            initial_hand_qpos = (
                trajectory.initial_hand_qpos
                if start_frame == 0
                else trajectory.hand_qpos[start_frame]
            )
            for hand in range(self.hand_count):
                self._set_hand_qpos(
                    self.data,
                    hand,
                    initial_hand_qpos[hand],
                )
            self._set_initial_hand_velocities(trajectory, start_frame)
            self._set_initial_objects(trajectory, start_frame)
        else:
            self.restore_state(initial_state)

        sample = control.evaluate(float(start_frame))
        self._set_control(sample)
        mujoco.mj_forward(self.model, self.data)
        if initial_settle_steps:
            start_time = float(self.data.time)
            for _ in range(initial_settle_steps):
                self._set_control(sample)
                mujoco.mj_step(self.model, self.data)
                self._set_initial_objects(trajectory, start_frame)
                mujoco.mj_forward(self.model, self.data)
            self._set_initial_objects(trajectory, start_frame)
            self._set_initial_hand_velocities(trajectory, start_frame)
            self.data.time = start_time
            self._set_control(sample)
            mujoco.mj_forward(self.model, self.data)
        records = [self._record(trajectory, start_frame, sample)]
        for frame in range(start_frame + 1, end_frame + 1):
            for substep in range(1, substeps + 1):
                query = (frame - 1) + substep / substeps
                sample = control.evaluate(query)
                self._set_control(sample)
                mujoco.mj_step(self.model, self.data)
            records.append(self._record(trajectory, frame, sample))

        return ShadowSimulationTrace(
            frame_indices=np.arange(start_frame, end_frame + 1, dtype=np.int64),
            root_position=np.stack([record[0] for record in records]),
            root_quaternion=np.stack([record[1] for record in records]),
            joint_position=np.stack([record[2] for record in records]),
            actuator_control=np.stack([record[3] for record in records]),
            actuator_force=np.stack([record[4] for record in records]),
            object_position=np.stack([record[5] for record in records]),
            object_quaternion=np.stack([record[6] for record in records]),
            object_linear_velocity=np.stack([record[7] for record in records]),
            object_angular_velocity=np.stack([record[8] for record in records]),
            contact_distance=np.stack([record[9] for record in records]),
            hand_object_contact_count=np.stack([record[10] for record in records]),
            assigned_object_distance=np.stack([record[11] for record in records]),
            maximum_penetration=np.asarray([record[12] for record in records]),
            object_supported=np.stack([record[13] for record in records]),
            hand_velocity_energy=np.stack([record[14] for record in records]),
        )

    def capture_state(self) -> ShadowSimulatorState:
        return ShadowSimulatorState(
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            act=self.data.act.copy(),
            mocap_pos=self.data.mocap_pos.copy(),
            mocap_quat=self.data.mocap_quat.copy(),
            ctrl=self.data.ctrl.copy(),
            eq_active=self.data.eq_active.copy(),
            time=float(self.data.time),
        )

    def restore_state(self, state: ShadowSimulatorState) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for name in (
            "qpos",
            "qvel",
            "act",
            "mocap_pos",
            "mocap_quat",
            "ctrl",
            "eq_active",
        ):
            target = getattr(self.data, name)
            value = getattr(state, name)
            if target.shape != value.shape:
                raise ValueError(f"Shadow checkpoint {name} shape mismatch")
            target[:] = value
        self.data.time = state.time
        mujoco.mj_forward(self.model, self.data)

    def _set_hand_qpos(
        self,
        data: mujoco.MjData,
        hand: int,
        qpos: FloatArray,
    ) -> None:
        value = np.asarray(qpos, dtype=np.float64)
        if value.shape != (self.qpos_size,):
            raise ValueError(f"hand qpos must have {self.qpos_size} values")
        address = int(self._hand_free_qpos[hand])
        data.qpos[address : address + 7] = value[:7]
        joint = np.clip(value[7:], self._joint_lower[hand], self._joint_upper[hand])
        data.qpos[self._joint_qpos[hand]] = joint
        data.qvel[self._hand_free_dof[hand] : self._hand_free_dof[hand] + 6] = 0.0
        data.qvel[self._joint_dof[hand]] = 0.0

    def _set_initial_hand_velocities(
        self,
        trajectory: ShadowTrajectory,
        frame: int,
    ) -> None:
        linear = finite_difference_velocity(
            trajectory.hand_qpos[:, :, :3],
            trajectory.timestep,
        )
        joint = finite_difference_velocity(
            trajectory.hand_qpos[:, :, 7:],
            trajectory.timestep,
        )
        angular = np.stack(
            [
                quaternion_angular_velocity(
                    trajectory.hand_qpos[:, hand, 3:7],
                    trajectory.timestep,
                )
                for hand in range(trajectory.hand_count)
            ],
            axis=1,
        )
        for hand in range(self.hand_count):
            root_dof = int(self._hand_free_dof[hand])
            self.data.qvel[root_dof : root_dof + 3] = linear[frame, hand]
            self.data.qvel[root_dof + 3 : root_dof + 6] = (
                quaternion_to_matrix(
                    trajectory.hand_qpos[frame, hand, 3:7]
                ).T
                @ angular[frame, hand]
            )
            self.data.qvel[self._joint_dof[hand]] = joint[frame, hand]

    def _set_initial_objects(self, trajectory: ShadowTrajectory, frame: int) -> None:
        linear = finite_difference_velocity(trajectory.object_position, trajectory.timestep)
        angular = np.stack(
            [
                quaternion_angular_velocity(
                    trajectory.object_quaternion[:, index],
                    trajectory.timestep,
                )
                for index in range(trajectory.object_count)
            ],
            axis=1,
        )
        for object_index, address in enumerate(self._object_free_qpos):
            if address < 0:
                continue
            self.data.qpos[address : address + 3] = trajectory.object_position[
                frame, object_index
            ]
            self.data.qpos[address + 3 : address + 7] = trajectory.object_quaternion[
                frame, object_index
            ]
            dof = int(self._object_free_dof[object_index])
            self.data.qvel[dof : dof + 3] = linear[frame, object_index]
            self.data.qvel[dof + 3 : dof + 6] = (
                quaternion_to_matrix(
                    trajectory.object_quaternion[frame, object_index]
                ).T
                @ angular[frame, object_index]
            )
        if trajectory.articulated and np.any(self._object_hinge_qpos >= 0):
            angle = np.asarray(trajectory.object_joint_angle, dtype=np.float64)
            rate = (
                np.gradient(angle, trajectory.timestep, axis=0)
                if angle.shape[0] > 1
                else np.zeros_like(angle)
            )
            for object_index, address in enumerate(self._object_hinge_qpos):
                if address < 0:
                    continue
                self.data.qpos[address] = angle[frame, object_index]
                self.data.qvel[int(self._object_hinge_dof[object_index])] = rate[frame, object_index]

    def _set_control(self, sample: ShadowControlSample) -> None:
        if sample.root_position.shape != (self.hand_count, 3):
            raise ValueError("root control shape does not match hand count")
        if sample.root_quaternion.shape != (self.hand_count, 4):
            raise ValueError("root quaternion control shape does not match hand count")
        if sample.actuator_control.shape != (
            self.hand_count,
            self.actuator_count,
        ):
            raise ValueError("actuator control shape does not match the scene")
        for hand, (mocap, actuator_ids) in enumerate(
            zip(self._mocap_ids, self._actuator_ids, strict=True)
        ):
            self.data.mocap_pos[mocap] = sample.root_position[hand]
            self.data.mocap_quat[mocap] = sample.root_quaternion[hand]
            values = sample.actuator_control[hand]
            limited = self.model.actuator_ctrllimited[actuator_ids]
            lower = self.model.actuator_ctrlrange[actuator_ids, 0]
            upper = self.model.actuator_ctrlrange[actuator_ids, 1]
            self.data.ctrl[actuator_ids] = np.where(
                limited,
                np.clip(values, lower, upper),
                values,
            )

    def _record(
        self,
        trajectory: ShadowTrajectory,
        frame: int,
        sample: ShadowControlSample,
    ) -> tuple[object, ...]:
        root_position = self.data.xpos[self._hand_root_ids].copy()
        root_quaternion = self.data.xquat[self._hand_root_ids].copy()
        joint_position = np.stack(
            [self.data.qpos[address].copy() for address in self._joint_qpos]
        )
        actuator_control = np.stack(
            [self.data.ctrl[ids].copy() for ids in self._actuator_ids]
        )
        actuator_force = np.stack(
            [self.data.actuator_force[ids].copy() for ids in self._actuator_ids]
        )
        object_position = self.data.xpos[self._object_body_ids].copy()
        object_quaternion = self.data.xquat[self._object_body_ids].copy()
        object_linear = np.empty((self.object_count, 3), dtype=np.float64)
        object_angular = np.empty((self.object_count, 3), dtype=np.float64)
        for object_index, body_id in enumerate(self._object_body_ids):
            velocity = np.empty(6, dtype=np.float64)
            mujoco.mj_objectVelocity(
                self.model,
                self.data,
                mujoco.mjtObj.mjOBJ_BODY,
                int(body_id),
                velocity,
                0,
            )
            object_angular[object_index] = velocity[:3]
            object_linear[object_index] = velocity[3:]

        contact_count = np.zeros(
            (self.hand_count, self.object_count), dtype=np.int64
        )
        object_supported = np.zeros(self.object_count, dtype=np.bool_)
        maximum_penetration = 0.0
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            if contact.efc_address < 0:
                continue
            first = int(contact.geom1)
            second = int(contact.geom2)
            maximum_penetration = max(maximum_penetration, -float(contact.dist), 0.0)
            first_hand = int(self._hand_geom_owner[first])
            second_hand = int(self._hand_geom_owner[second])
            first_object = int(self._object_geom_owner[first])
            second_object = int(self._object_geom_owner[second])
            if first == self._table_geom_id and second_object >= 0:
                object_supported[second_object] = True
            elif second == self._table_geom_id and first_object >= 0:
                object_supported[first_object] = True
            if first_hand >= 0 and second_object >= 0:
                contact_count[first_hand, second_object] += 1
            elif second_hand >= 0 and first_object >= 0:
                contact_count[second_hand, first_object] += 1

        expected_distance = np.zeros(
            (self.hand_count, trajectory.hand_link_count), dtype=np.float64
        )
        expected = trajectory.contact_object_index[frame]
        for hand in range(self.hand_count):
            for link in np.flatnonzero(expected[hand] >= 0):
                object_index = int(expected[hand, link])
                expected_distance[hand, link] = self._min_geom_distance(
                    self._contact_body_geoms[hand][int(link)],
                    self._object_geom_ids[object_index],
                )

        assigned_object_distance = np.full(
            self.hand_count,
            0.1,
            dtype=np.float64,
        )
        for hand in range(self.hand_count):
            object_index = int(trajectory.hand_object_assignment[hand])
            assigned_object_distance[hand] = self._min_geom_distance(
                self._hand_geom_ids[hand],
                self._object_geom_ids[object_index],
            )

        velocity_energy = np.empty(self.hand_count, dtype=np.float64)
        for hand, body_ids in enumerate(self._hand_body_ids):
            energy = 0.0
            velocity = np.empty(6, dtype=np.float64)
            for body_id in body_ids:
                mujoco.mj_objectVelocity(
                    self.model,
                    self.data,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(body_id),
                    velocity,
                    0,
                )
                energy += float(np.sum(velocity[3:] ** 2) + 0.01 * np.sum(velocity[:3] ** 2))
            velocity_energy[hand] = energy

        return (
            root_position,
            root_quaternion,
            joint_position,
            actuator_control,
            actuator_force,
            object_position,
            object_quaternion,
            object_linear,
            object_angular,
            expected_distance,
            contact_count,
            assigned_object_distance,
            maximum_penetration,
            object_supported,
            velocity_energy,
        )

    def _min_geom_distance(
        self,
        first_geoms,
        second_geoms,
        cutoff: float = 0.1,
    ) -> float:
        """Clamped minimum distance between two geom sets, identical to the
        exhaustive ``min(mj_geomDistance)`` scan but pruned with bounding
        spheres: pairs are visited in order of the lower bound
        ``|c1 - c2| - r1 - r2`` and the scan stops once that bound reaches
        the best distance found (or the best distance is already <= 0, which
        the caller clamps to 0)."""
        first = np.asarray(first_geoms, dtype=np.int64)
        second = np.asarray(second_geoms, dtype=np.int64)
        if first.size == 0 or second.size == 0:
            return cutoff
        centres_first = self.data.geom_xpos[first]
        centres_second = self.data.geom_xpos[second]
        lower = (
            np.linalg.norm(
                centres_first[:, None, :] - centres_second[None, :, :], axis=-1
            )
            - self.model.geom_rbound[first][:, None]
            - self.model.geom_rbound[second][None, :]
        )
        order = np.argsort(lower, axis=None, kind="stable")
        flat_lower = lower.ravel()
        best = float(cutoff)
        segment = np.empty(6, dtype=np.float64)
        width = int(second.size)
        for flat in order:
            if flat_lower[flat] >= best or best <= 0.0:
                break
            row, column = divmod(int(flat), width)
            value = float(
                mujoco.mj_geomDistance(
                    self.model,
                    self.data,
                    int(first[row]),
                    int(second[column]),
                    best,
                    segment,
                )
            )
            if value < best:
                best = value
        return max(best, 0.0)

    def _descendant_body_mask(self, root_body_id: int) -> NDArray[np.bool_]:
        mask = np.zeros(self.model.nbody, dtype=np.bool_)
        for body_id in range(self.model.nbody):
            current = body_id
            while current > 0 and current != root_body_id:
                current = int(self.model.body_parentid[current])
            mask[body_id] = current == root_body_id
        return mask

    def _descendant_geom_mask(self, root_body_id: int) -> NDArray[np.bool_]:
        return self._descendant_body_mask(root_body_id)[self.model.geom_bodyid]

    def _name_id(self, object_type: mujoco.mjtObj, name: str) -> int:
        identifier = int(mujoco.mj_name2id(self.model, object_type, name))
        if identifier < 0:
            raise ValueError(f"MuJoCo model has no {object_type.name} named {name!r}")
        return identifier
