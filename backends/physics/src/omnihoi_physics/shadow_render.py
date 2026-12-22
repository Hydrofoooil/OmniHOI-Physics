from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from .geometry import wxyz_to_xyzw, xyzw_to_wxyz
from .shadow_config import ShadowRefinementConfig
from .shadow_data import ShadowTrajectory
from .shadow_scene import build_shadow_scene
from .shadow_simulation import ShadowMujocoSimulator


def _resample_shadow_qpos(
    qpos: np.ndarray,
    source_fps: float,
    requested_display_fps: float,
) -> np.ndarray:
    values = np.asarray(qpos, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 8 or values.shape[0] < 2:
        raise ValueError("hand display qpos must have shape [T>=2, 7 + joints]")
    joint_count = values.shape[1] - 7
    duration = (values.shape[0] - 1) / source_fps
    display_count = int(round(duration * requested_display_fps)) + 1
    source_times = np.arange(values.shape[0], dtype=np.float64) / source_fps
    display_times = np.linspace(0.0, duration, display_count)
    root = _resample_transforms(
        values[:, None, :7],
        source_times,
        display_times,
    )[:, 0]
    joints = np.empty((display_count, joint_count), dtype=np.float64)
    for joint in range(joint_count):
        joints[:, joint] = np.interp(
            display_times,
            source_times,
            values[:, 7 + joint],
        )
    return np.concatenate([root, joints], axis=-1)


def _resample_transforms(
    transforms: np.ndarray,
    source_times: np.ndarray,
    display_times: np.ndarray,
) -> np.ndarray:
    values = np.asarray(transforms, dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] != 7:
        raise ValueError("transforms must have shape [T, N, 7]")
    output = np.empty((len(display_times), values.shape[1], 7), dtype=np.float64)
    for item in range(values.shape[1]):
        for axis in range(3):
            output[:, item, axis] = np.interp(
                display_times,
                source_times,
                values[:, item, axis],
            )
        rotation = Rotation.from_quat(
            wxyz_to_xyzw(values[:, item, 3:7])
        )
        output[:, item, 3:7] = xyzw_to_wxyz(
            Slerp(source_times, rotation)(display_times).as_quat()
        )
    return output


def render_shadow_retarget_video(
    trajectory_path: str | Path,
    output_path: str | Path,
    right_hand_xml: str | Path,
    left_hand_xml: str | Path,
    config_path: str | Path,
    *,
    display_fps: float = 30.0,
    width: int = 640,
    height: int = 480,
    track_camera: bool = False,
) -> None:
    """Render the retargeted reference poses to MP4 without simulating dynamics."""

    trajectory = ShadowTrajectory.from_npz(trajectory_path)
    config = ShadowRefinementConfig.from_toml(config_path)
    if display_fps <= 0.0:
        raise ValueError("display FPS must be positive")

    scene = build_shadow_scene(
        trajectory,
        right_hand_xml,
        left_hand_xml,
        simulation=config.simulation,
        floor_height_m=config.scene.floor_height_m,
        collision_decomposition="principal",
        coacd_max_hulls=1,
        hand_collision_geometry="menagerie_proxy",
        collision_cache_dir=None,
    )
    simulator = ShadowMujocoSimulator(scene.model, scene.layout)
    model = simulator.model
    data = simulator.data
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    for hand in scene.layout.hands:
        root_body_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand.root_body)
        )
        root_geoms = np.flatnonzero(model.geom_bodyid == root_body_id)
        model.geom_rgba[root_geoms, 3] = 0.0

    observation_fps = float(trajectory.source_fps or trajectory.fps)
    duration = (trajectory.frame_count - 1) / observation_fps
    display_count = int(round(duration * display_fps)) + 1
    display_times = np.linspace(0.0, duration, display_count)
    source_times = np.arange(trajectory.frame_count, dtype=np.float64) / observation_fps

    hand_qpos = np.stack(
        [
            _resample_shadow_qpos(
                trajectory.hand_qpos[:, hand], observation_fps, display_fps
            )
            for hand in range(trajectory.hand_count)
        ],
        axis=1,
    )
    object_pose = np.concatenate(
        [trajectory.object_position, trajectory.object_quaternion],
        axis=-1,
    )
    object_display = _resample_transforms(
        object_pose,
        source_times,
        display_times,
    )
    nearest_source = np.clip(
        np.rint(display_times * observation_fps).astype(np.int64),
        0,
        trajectory.frame_count - 1,
    )

    hand_center = trajectory.hand_keypoints.mean(axis=2)
    tracking_points = np.concatenate(
        [hand_center, trajectory.object_position],
        axis=1,
    )
    tracking_center_raw = tracking_points.mean(axis=1)
    tracking_center = np.empty((display_count, 3), dtype=np.float64)
    for axis in range(3):
        tracking_center[:, axis] = np.interp(
            display_times,
            source_times,
            tracking_center_raw[:, axis],
        )
        tracking_center[:, axis] = gaussian_filter1d(
            tracking_center[:, axis],
            sigma=max(display_fps / 6.0, 1.0),
            mode="nearest",
        )
    local_radius = np.linalg.norm(
        tracking_points - tracking_center_raw[:, None],
        axis=-1,
    ).max(axis=1)

    combined = np.concatenate(
        [
            trajectory.hand_keypoints.reshape(-1, 3),
            trajectory.object_position.reshape(-1, 3),
        ],
        axis=0,
    )
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (
        tracking_center[0]
        if track_camera
        else (combined.min(axis=0) + combined.max(axis=0)) / 2.0
    )
    span = float(np.linalg.norm(combined.max(axis=0) - combined.min(axis=0)))
    camera.distance = (
        min(0.75, max(0.45, float(np.quantile(local_radius, 0.95)) * 3.0))
        if track_camera
        else max(0.45, span * 1.8)
    )
    camera.azimuth = 135.0
    camera.elevation = -25.0

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{display_fps:.12g}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        context = _offscreen_gl_context(width, height)
        context.make_current()
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for display_index in range(display_count):
                mujoco.mj_resetData(model, data)
                for hand in range(trajectory.hand_count):
                    simulator._set_hand_qpos(data, hand, hand_qpos[display_index, hand])
                for object_index, address in enumerate(simulator._object_free_qpos):
                    if address < 0:
                        continue
                    data.qpos[address : address + 3] = object_display[
                        display_index, object_index, :3
                    ]
                    data.qpos[address + 3 : address + 7] = object_display[
                        display_index, object_index, 3:7
                    ]
                mujoco.mj_kinematics(model, data)
                if track_camera:
                    camera.lookat[:] = tracking_center[display_index]
                renderer.update_scene(data, camera=camera)
                frame = renderer.render()
                source = int(nearest_source[display_index])
                window_id = Path(trajectory_path).parent.name[:8]
                text = (
                    f"{window_id} | src {trajectory.source_frame_indices[source]}"
                )
                _stamp_text(frame, text)
                process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    return_code = process.wait()
    if return_code:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}: {stderr}")


def _offscreen_gl_context(width: int, height: int):
    try:
        import mujoco.egl as egl

        return egl.GLContext(max_width=width + 32, max_height=height + 32)
    except (ImportError, mujoco.FatalError):
        raise RuntimeError("no headless EGL context is available") from None


def _stamp_text(image: np.ndarray, text: str) -> None:
    try:
        from PIL import Image, ImageDraw
    except ModuleNotFoundError:
        return
    rendered = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(rendered)
    draw.rectangle((4, 4, 8 + 7 * len(text) + 4, 26), fill=(20, 20, 20))
    draw.text((8, 6), text, fill=(235, 235, 235))
    image[:] = np.asarray(rendered)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a dense Shadow retarget trajectory to MP4"
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--right-hand-xml", required=True, type=Path)
    parser.add_argument("--left-hand-xml", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--display-fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--track-camera", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    render_shadow_retarget_video(
        args.input,
        args.output,
        args.right_hand_xml,
        args.left_hand_xml,
        args.config,
        display_fps=args.display_fps,
        width=args.width,
        height=args.height,
        track_camera=args.track_camera,
    )
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
