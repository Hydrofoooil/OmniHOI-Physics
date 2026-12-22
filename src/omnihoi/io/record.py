"""Read the camera and object pose from a frame record."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from omnihoi.camera import CameraParameters, quat_wxyz_to_R


@dataclass(frozen=True)
class CaptureRecord:
    sample_id: str
    category: str
    obj_mesh_path: str
    T_obj_world: np.ndarray  # (4,4) object pose in world (from position + quat wxyz)
    bbox_world_min: np.ndarray
    bbox_world_max: np.ndarray
    camera: CameraParameters

    @property
    def T_obj_cam(self) -> np.ndarray:
        """Object pose expressed in the OpenCV camera frame (the working frame)."""
        return self.camera.T_camera_from_world @ self.T_obj_world


def load_record(record_json: str) -> CaptureRecord:
    with open(record_json) as f:
        rec = json.load(f)

    cam = rec["camera"]
    camera = CameraParameters(
        R_wc=quat_wxyz_to_R(cam["quat_wxyz_ros"]),
        p_cam=np.asarray(cam["position"], dtype=np.float64),
        K=np.asarray(cam["intrinsics_3x3"], dtype=np.float64),
        width=int(cam["width"]),
        height=int(cam["height"]),
    )

    T_obj = np.eye(4)
    T_obj[:3, :3] = quat_wxyz_to_R(rec["object_pose"]["quaternion_wxyz"])
    T_obj[:3, 3] = np.asarray(rec["object_pose"]["position"], dtype=np.float64)

    return CaptureRecord(
        sample_id=rec["sample_id"],
        category=rec["category"],
        obj_mesh_path=rec["obj_mesh"],
        T_obj_world=T_obj,
        bbox_world_min=np.asarray(rec["bbox_world"]["min"], dtype=np.float64),
        bbox_world_max=np.asarray(rec["bbox_world"]["max"], dtype=np.float64),
        camera=camera,
    )
