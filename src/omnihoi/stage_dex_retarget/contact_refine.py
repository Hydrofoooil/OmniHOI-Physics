"""MANO-guided contact refinement on the robot hand and reconstructed object."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from omnihoi.stage_dex_retarget.contact_guidance import (
    FINGER_NAMES,
    PALM_ID,
    validate_guidance_config,
)
from omnihoi.stage_dex_retarget.hand_profiles import finger_ids
from omnihoi.stage_dex_retarget.mesh_solid import MeshSolid


CONTACT_REFINER_SCHEMA_VERSION = 4
CONTACT_OPTIMIZER_ID = "chain_projection_mano_band_gauss_newton"


def validate_contact_config(config: dict) -> None:
    if not isinstance(config, dict) or config.get("enabled") is not True:
        raise ValueError("formal Stage 7 contact_refine.enabled must be true")
    if config.get("optimizer") != CONTACT_OPTIMIZER_ID:
        raise ValueError(
            f"contact_refine.optimizer must be {CONTACT_OPTIMIZER_ID!r}, got {config.get('optimizer')!r}"
        )
    positive = [
        "surface_points",
        "contact_target_m",
        "contact_near_m",
        "contact_scale_m",
        "penetration_scale_m",
        "contact_weight",
        "penetration_weight",
        "prior_weight",
        "translation_scale_m",
        "rotation_scale_rad",
        "joint_scale_rad",
    ]
    for name in positive:
        value = float(config.get(name, 0.0))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"contact_refine.{name} must be finite and positive")
    from omnihoi.stage_dex_retarget.chain_repair import validate_chain_repair_config

    validate_chain_repair_config(config)
    validate_guidance_config(config)


class ContactRefiner:
    """Bounded static refinement on the sampled visual geometry of one hand."""

    def __init__(
        self,
        side: str,
        profile,
        config: dict,
        asset_root: str | Path | None = None,
    ):
        validate_contact_config(config)
        import mujoco
        from omnihoi.geometry.kinematics import RobotHand
        from omnihoi.geometry.sdf import IndexedObjectSDF

        spec = profile.hand_spec(side, asset_root)
        self.robot = RobotHand(
            spec,
            n_surface_points=0,  # The visual surface comes from the registered URDF links.
            surface_seed=int(config.get("surface_seed", 0)),
        )
        self.mujoco = mujoco

        if config.get("repair_object_bvh", False):
            from .object_field import TriangleObjectSDF

            self.object_sdf_class = TriangleObjectSDF
        else:
            self.object_sdf_class = IndexedObjectSDF
        self.side = side
        self.profile = profile
        self.body_prefix = profile.body_prefix[side]
        self.config = dict(config)
        names = tuple(str(self.robot.model.joint(index).name) for index in range(1, self.robot.model.njnt))
        expected = tuple(profile.prefixed_joint_names(side))
        if names != expected or self.robot.model.nq != profile.nq or self.robot.nv != profile.nv:
            raise ValueError(f"{side} {profile.name} contact model joint contract mismatch: {names}")
        self.model_joint_names = names

    def refine(
        self,
        initial_qpos: np.ndarray,
        object_mesh: trimesh.Trimesh,
        assets: dict,
        link_names: list[str],
        initial_link_poses: np.ndarray,
        guidance: dict,
        joint_limits: np.ndarray | None = None,
    ) -> dict:
        qpos0 = np.asarray(initial_qpos, np.float64)
        if qpos0.shape != (self.profile.nq,) or not np.isfinite(qpos0).all():
            raise ValueError(f"contact refinement requires one finite {self.profile.nq}D qpos")
        if not isinstance(object_mesh, trimesh.Trimesh) or object_mesh.is_empty:
            raise ValueError("contact refinement requires a non-empty object mesh")
        self.robot.set_qpos(qpos0)
        alignment_mm = self._install_visual_surface(assets, link_names, initial_link_poses)
        field = self._object_field(object_mesh)
        anchors, anchor_fingers, anchor_audit = self._guided_anchors(guidance)

        scales = self._scales()
        initial = self._exact_metrics(
            field, qpos0, np.zeros(self.robot.nv, np.float64), scales, anchors, anchor_fingers
        )
        from omnihoi.stage_dex_retarget.chain_repair import repair_chain

        qpos, chain = repair_chain(
            self, qpos0, object_mesh, field, anchors, anchor_fingers, guidance, joint_limits
        )
        velocity = np.zeros(self.robot.nv, np.float64)
        self.mujoco.mj_differentiatePos(self.robot.model, velocity, 1.0, qpos0, qpos)
        final = self._exact_metrics(field, qpos, velocity, scales, anchors, anchor_fingers)
        counts = (
            np.bincount(anchor_fingers, minlength=len(FINGER_NAMES)).astype(int).tolist()
            if len(anchors)
            else [0] * len(FINGER_NAMES)
        )
        return {
            "qpos": np.asarray(qpos, np.float64),
            "changed": bool(chain["changed"]),
            "reason": chain["status"],
            "surface_sample_count": int(len(self.robot.surface_local)),
            "visual_vertex_count": int(len(self.dense_surface_local)),
            "contact_anchor_count": int(len(anchors)),
            "contact_anchor_count_per_finger": counts,
            "model_alignment_max_mm": alignment_mm,
            "object_watertight": bool(object_mesh.is_watertight),
            "guidance": guidance["audit"],
            "anchor_selection": anchor_audit,
            "chain_repair": chain,
            "initial": initial,
            "final": final,
            "root_translation_delta_mm": float(np.linalg.norm(velocity[:3]) * 1000.0),
            "root_rotation_delta_deg": float(np.linalg.norm(velocity[3:6]) * 180.0 / np.pi),
            "joint_max_delta_deg": float(np.max(np.abs(velocity[6:])) * 180.0 / np.pi),
        }

    def _object_field(self, object_mesh: trimesh.Trimesh):
        """ObjectSDF cached per mesh object (both hands of a frame share it)."""
        key = (id(object_mesh), int(len(object_mesh.vertices)))
        cached = getattr(self, "_field_cache", None)
        if cached is not None and cached[0] == key and cached[1] is object_mesh:
            return cached[2]
        field = self.object_sdf_class(object_mesh)
        self._field_cache = (key, object_mesh, field)
        return field

    def link_alignment_max_mm(
        self, qpos: np.ndarray, link_names: list[str], link_poses: np.ndarray
    ) -> float:
        self.robot.set_qpos(np.asarray(qpos, np.float64))
        prefix = self.body_prefix
        pose_by_name = dict(zip(list(link_names), np.asarray(link_poses, np.float64), strict=True))
        errors = []
        for link_name in self.robot.spec.surface_exclude:
            pose_by_name.pop(link_name.removeprefix(prefix), None)
        for link_name in pose_by_name:
            body_id = self.mujoco.mj_name2id(
                self.robot.model, self.mujoco.mjtObj.mjOBJ_BODY, prefix + link_name
            )
            if body_id < 0:
                continue
            errors.append(np.linalg.norm(self.robot.data.xpos[body_id] - pose_by_name[link_name][:3, 3]))
        if not errors:
            raise RuntimeError("no common Wuji/contact-model links")
        value = float(max(errors) * 1000.0)
        if value > 0.2:
            raise RuntimeError(f"Wuji/contact-model final link mismatch {value:.6f} mm")
        return value

    def _install_visual_surface(self, assets: dict, link_names: list[str], link_poses: np.ndarray) -> float:
        link_names = list(link_names)
        poses = np.asarray(link_poses, np.float64)
        if poses.shape != (len(link_names), 4, 4):
            raise ValueError("invalid initial hand link poses")
        pose_by_name = dict(zip(link_names, poses, strict=True))
        prefix = self.body_prefix
        entries = []
        for link_name, meshes in assets["visuals"].items():
            if link_name not in pose_by_name:
                raise ValueError(f"missing Stage 7 link pose for {link_name}")
            body_name = prefix + link_name
            body_id = self.mujoco.mj_name2id(self.robot.model, self.mujoco.mjtObj.mjOBJ_BODY, body_name)
            if body_id < 0:
                raise ValueError(f"contact model has no body {body_name}")
            for mesh in meshes:
                if mesh.area > 0.0:
                    entries.append((link_name, body_id, mesh))
        if not entries:
            raise RuntimeError("contact model has no visual surface")
        areas = np.asarray([mesh.area for _, _, mesh in entries], np.float64)
        counts = np.maximum(
            1, np.rint(int(self.config["surface_points"]) * areas / areas.sum()).astype(int)
        )
        rng = np.random.default_rng(int(self.config.get("surface_seed", 0)))
        local_points, body_ids, sample_links = [], [], []
        dense_local_points, dense_body_ids = [], []
        dense_local_normals = []
        position_errors = []
        for link_name, body_id, mesh in entries:
            target = pose_by_name[link_name]
            body_pose = np.eye(4, dtype=np.float64)
            body_pose[:3, :3] = self.robot.data.xmat[body_id].reshape(3, 3)
            body_pose[:3, 3] = self.robot.data.xpos[body_id]
            position_errors.append(np.linalg.norm(body_pose[:3, 3] - target[:3, 3]))
            count = int(counts[len(local_points)])
            points, _ = trimesh.sample.sample_surface(mesh, count, seed=int(rng.integers(1 << 31)))
            camera = np.asarray(points) @ target[:3, :3].T + target[:3, 3]
            body_local = (camera - body_pose[:3, 3]) @ body_pose[:3, :3]
            dense_camera = np.asarray(mesh.vertices) @ target[:3, :3].T + target[:3, 3]
            dense_body_local = (dense_camera - body_pose[:3, 3]) @ body_pose[:3, :3]
            local_points.append(body_local)
            body_ids.append(np.full(count, body_id, np.int32))
            sample_links.extend([link_name] * count)
            dense_local_points.append(dense_body_local)
            # Outward vertex normals of the visual mesh, in the body frame.
            dense_local_normals.append(
                (np.asarray(mesh.vertex_normals, np.float64) @ target[:3, :3].T) @ body_pose[:3, :3]
            )
            dense_body_ids.append(np.full(len(dense_body_local), body_id, np.int32))
        self.robot.surface_local = np.concatenate(local_points)
        self.robot.surface_body = np.concatenate(body_ids)
        self.dense_surface_local = np.concatenate(dense_local_points)
        self.dense_surface_normal_local = np.concatenate(dense_local_normals)
        self.dense_surface_body = np.concatenate(dense_body_ids)
        self.surface_link_names = tuple(sample_links)
        # Link-local visual meshes, kept for the object-inside-hand test.
        self.link_visuals = [(link_name, int(body_id), mesh) for link_name, body_id, mesh in entries]
        alignment_mm = float(max(position_errors) * 1000.0)
        if alignment_mm > 0.2:
            raise RuntimeError(f"Wuji/contact-model link position mismatch {alignment_mm:.6f} mm")
        return alignment_mm

    @staticmethod
    def _farthest_subset(indices: np.ndarray, points: np.ndarray, count: int) -> np.ndarray:
        values = np.asarray(indices, np.int64)
        if len(values) <= count:
            return values
        coordinates = np.asarray(points, np.float64)[values]
        centroid = coordinates.mean(axis=0)
        selected = [int(np.argmin(np.linalg.norm(coordinates - centroid, axis=1)))]
        minimum = np.linalg.norm(coordinates - coordinates[selected[0]], axis=1)
        while len(selected) < count:
            candidate = int(np.argmax(minimum))
            selected.append(candidate)
            minimum = np.minimum(minimum, np.linalg.norm(coordinates - coordinates[candidate], axis=1))
        return values[np.asarray(selected, np.int64)]

    def _guided_anchors(self, guidance: dict):
        active = np.asarray(guidance.get("active_fingers"), bool)
        targets_raw = guidance.get("target_points_by_finger") or ()
        normals_raw = guidance.get("target_normals_by_finger") or ()
        if (
            active.shape != (len(FINGER_NAMES),)
            or len(targets_raw) != len(FINGER_NAMES)
            or len(normals_raw) != len(FINGER_NAMES)
        ):
            raise ValueError("invalid MANO contact guidance contract")
        target_gap = float(self.config["contact_target_m"])
        self.guidance_target_points = []
        self.guidance_target_trees = []
        for points, normals in zip(targets_raw, normals_raw, strict=True):
            points = np.asarray(points, np.float64)
            normals = np.asarray(normals, np.float64)
            if points.shape != normals.shape or points.ndim != 2 or points.shape[1:] != (3,):
                raise ValueError("invalid per-finger object guidance region")
            targets = points + target_gap * normals
            self.guidance_target_points.append(targets)
            self.guidance_target_trees.append(cKDTree(targets) if len(targets) else None)
        # Palm region targets as the sixth entry (part id PALM_ID).
        palm_points = np.asarray(guidance.get("palm_target_points", np.empty((0, 3))), np.float64).reshape(
            -1, 3
        )
        palm_normals = np.asarray(
            guidance.get("palm_target_normals", np.empty((0, 3))), np.float64
        ).reshape(-1, 3)
        palm_targets = palm_points + target_gap * palm_normals
        self.guidance_target_points.append(palm_targets)
        self.guidance_target_trees.append(cKDTree(palm_targets) if len(palm_targets) else None)

        surface = self.robot.surface_points()
        surface_fingers = finger_ids(self.surface_link_names, self.profile.finger_link_prefixes)
        surface_fingers[
            np.asarray([name == self.profile.palm_link for name in self.surface_link_names])
        ] = PALM_ID
        desired = int(self.config["anchors_per_finger"])
        band = float(self.config["anchor_candidate_band_m"])
        anchor_rows, anchor_fingers = [], []
        per_finger = []
        parts = list(enumerate(FINGER_NAMES)) + [(PALM_ID, "palm")]
        part_active = list(active) + [bool(guidance.get("palm_active", False))]
        for finger, name in parts:
            candidates = np.flatnonzero(surface_fingers == finger)
            targets = self.guidance_target_points[finger]
            if not part_active[finger] or not len(candidates) or not len(targets):
                per_finger.append(
                    {
                        "finger": name,
                        "active": False,
                        "candidate_surface_points": int(len(candidates)),
                        "target_region_points": int(len(targets)),
                        "anchors": 0,
                    }
                )
                continue
            target_tree = self.guidance_target_trees[finger]
            distance = target_tree.query(surface[candidates], k=1)[0]
            count = min(desired, len(candidates))
            pool = candidates[distance <= distance.min() + band]
            if len(pool) < count:
                pool = candidates[np.argsort(distance)[:count]]
            selected = self._farthest_subset(pool, surface, count)
            anchor_rows.extend(map(int, selected))
            anchor_fingers.extend([finger] * len(selected))
            per_finger.append(
                {
                    "finger": name,
                    "active": True,
                    "candidate_surface_points": int(len(candidates)),
                    "target_region_points": int(len(targets)),
                    "candidate_band_mm": band * 1000.0,
                    "candidate_pool": int(len(pool)),
                    "anchors": int(len(selected)),
                }
            )
        return (
            np.asarray(anchor_rows, np.int64),
            np.asarray(anchor_fingers, np.int8),
            {"per_finger": per_finger},
        )

    def _guidance_distances(self, points: np.ndarray, anchor_fingers: np.ndarray) -> np.ndarray:
        points = np.asarray(points, np.float64)
        result = np.empty(len(points), np.float64)
        for finger in np.unique(anchor_fingers):
            rows = np.flatnonzero(anchor_fingers == finger)
            tree = self.guidance_target_trees[int(finger)]
            if tree is None:
                raise RuntimeError("active guidance finger has no target region")
            result[rows] = tree.query(points[rows], k=1)[0]
        return result

    def _scales(self) -> np.ndarray:
        """Tangent-space scale of the prior term: root translation, root rotation, joints."""
        config = self.config
        scales = np.full(self.robot.nv, float(config["joint_scale_rad"]), np.float64)
        scales[:3] = float(config["translation_scale_m"])
        scales[3:6] = float(config["rotation_scale_rad"])
        return scales

    def _dense_surface_points(self) -> np.ndarray:
        rotations = self.robot.data.xmat[self.dense_surface_body].reshape(-1, 3, 3)
        return self.robot.data.xpos[self.dense_surface_body] + np.einsum(
            "nij,nj->ni", rotations, self.dense_surface_local
        )

    def link_sdfs(self) -> list:
        """Signed-distance fields of the visual link meshes (link-local frame).

        Returns ``[(link_name, body_id, solid, lower, upper)]`` with the mesh
        bounds; meshes below 100 faces (mounting stubs) are skipped.  Built
        once per mesh object and cached on the refiner.  ``solid`` is a
        ``MeshSolid`` (positive inside): it merges the duplicate vertices of
        the URDF visual meshes first (pysdf checks only the faces adjacent to
        the nearest vertex, so an unindexed mesh gave distances wrong by up to
        14 mm) and decides inside/outside deterministically -- exact parity
        per watertight body, a filled 1 mm voxel grid for the palm whose
        visual mesh carries an open cover plate.  ``link_solid_report``
        records the mode chosen per link.
        """
        cache = getattr(self, "_link_sdf_cache", None)
        if cache is None:
            cache = {}
            self._link_sdf_cache = cache
        result = []
        report = {}
        for link_name, body_id, mesh in self.link_visuals:
            if len(mesh.faces) < 100:
                continue
            entry = cache.get(id(mesh))
            if entry is None or entry[0] is not mesh:
                solid = MeshSolid(
                    mesh,
                    pitch=float(self.config.get("link_solid_voxel_pitch_m", 0.001)),
                    exact_depth=self.config.get("repair_link_triangles", False),
                )
                entry = (
                    mesh,
                    solid,
                    np.asarray(mesh.bounds[0], np.float64),
                    np.asarray(mesh.bounds[1], np.float64),
                )
                cache[id(mesh)] = entry
            report[link_name] = entry[1].describe()
            result.append((link_name, int(body_id), entry[1], entry[2], entry[3]))
        self.link_solid_report = report
        return result

    def _dense_surface_jacobians(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, np.int64)
        return self._point_jacobians(
            self._dense_surface_points()[indices], self.dense_surface_body[indices]
        )

    def _point_jacobians(self, world: np.ndarray, bodies: np.ndarray) -> np.ndarray:
        """Position Jacobians (k,3,nv) of world points rigidly attached to bodies."""
        world = np.asarray(world, np.float64).reshape(-1, 3)
        bodies = np.asarray(bodies, np.int64).reshape(-1)
        body_jacobians = {}
        position = np.zeros((3, self.robot.nv), np.float64)
        rotation = np.zeros((3, self.robot.nv), np.float64)
        for body in np.unique(bodies):
            position.fill(0.0)
            rotation.fill(0.0)
            self.mujoco.mj_jacBody(self.robot.model, self.robot.data, position, rotation, int(body))
            body_jacobians[int(body)] = (position.copy(), rotation.copy())
        result = np.empty((len(world), 3, self.robot.nv), np.float64)
        for row, (point, body) in enumerate(zip(world, bodies, strict=True)):
            position, rotation = body_jacobians[int(body)]
            offset = point - self.robot.data.xpos[body]
            skew = np.asarray(
                [
                    [0.0, -offset[2], offset[1]],
                    [offset[2], 0.0, -offset[0]],
                    [-offset[1], offset[0], 0.0],
                ]
            )
            result[row] = position - skew @ rotation
        return result

    def _exact_metrics(
        self,
        field,
        qpos: np.ndarray,
        correction: np.ndarray,
        scales: np.ndarray,
        anchors: np.ndarray,
        anchor_fingers: np.ndarray,
    ) -> dict:
        config = self.config
        contact_weight = float(config["contact_weight"])
        penetration_weight = float(config["penetration_weight"])
        self.robot.set_qpos(qpos)
        surface_points = self.robot.surface_points()
        phi = field.phi(surface_points)
        dense_phi = field.phi(self._dense_surface_points())
        anchor_points = surface_points[anchors]
        anchor_phi = phi[anchors]
        guidance_distance = (
            self._guidance_distances(anchor_points, anchor_fingers) if len(anchors) else np.empty(0)
        )
        # Five fingers plus the palm (part id PALM_ID = 5).
        contact_per_finger = np.full(len(FINGER_NAMES) + 1, np.nan, np.float64)
        near_per_finger = np.full(len(FINGER_NAMES) + 1, -1, np.int64)
        for finger in np.unique(anchor_fingers):
            rows = anchor_fingers == finger
            residual = guidance_distance[rows] / float(config["contact_scale_m"])
            contact_per_finger[int(finger)] = float(np.mean(residual**2))
            near_per_finger[int(finger)] = int(
                np.sum(guidance_distance[rows] <= float(config["contact_near_m"]))
            )
        active_contact = np.isfinite(contact_per_finger)
        contact = float(contact_per_finger[active_contact].mean()) if active_contact.any() else 0.0
        penetration_residual = np.maximum(-phi, 0.0) / float(config["penetration_scale_m"])
        dense_penetration_residual = np.maximum(-dense_phi, 0.0) / float(config["penetration_scale_m"])
        prior = float(np.mean((correction / scales) ** 2))
        penetration = float(
            np.mean(penetration_residual**2)
            + np.max(penetration_residual) ** 2
            + np.mean(dense_penetration_residual**2)
            + np.max(dense_penetration_residual) ** 2
        )
        total = (
            float(config["prior_weight"]) * prior
            + float(contact_weight) * contact
            + float(penetration_weight) * penetration
        )
        near_count = int(np.sum(near_per_finger[near_per_finger >= 0]))
        return {
            "total": total,
            "prior_loss": prior,
            "contact_loss": contact,
            "contact_loss_per_finger": [
                float(value) if np.isfinite(value) else None for value in contact_per_finger
            ],
            "penetration_loss": penetration,
            "guidance_distance_mean_mm": (
                float(guidance_distance.mean() * 1000.0) if len(guidance_distance) else None
            ),
            "anchor_signed_distance_mean_mm": (
                float(anchor_phi.mean() * 1000.0) if len(anchor_phi) else None
            ),
            "anchor_absolute_distance_mean_mm": (
                float(np.abs(anchor_phi).mean() * 1000.0) if len(anchor_phi) else None
            ),
            "anchor_near_count": near_count,
            "anchor_near_count_per_finger": near_per_finger.tolist(),
            "anchor_near_fraction": (float(near_count / len(anchors)) if len(anchors) else 0.0),
            "surface_inside_count": int((phi < 0.0).sum()),
            "visual_inside_vertex_count": int((dense_phi < 0.0).sum()),
            "surface_near_fraction": float(
                np.mean((phi >= 0.0) & (phi <= float(config["contact_near_m"])))
            ),
            "visual_near_vertex_fraction": float(
                np.mean((dense_phi >= 0.0) & (dense_phi <= float(config["contact_near_m"])))
            ),
            "minimum_signed_distance_mm": float(phi.min() * 1000.0),
            "max_penetration_mm": float(max(0.0, -phi.min()) * 1000.0),
            "visual_minimum_signed_distance_mm": float(dense_phi.min() * 1000.0),
            "visual_max_penetration_mm": float(max(0.0, -dense_phi.min()) * 1000.0),
        }
