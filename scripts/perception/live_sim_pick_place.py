"""Capture live physical AprilTag poses and replay the resulting pick-and-place in MuJoCo.

This script never connects to or energizes the physical robot arm.
For software GLX rendering inside Docker, prefix with:
    LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa python3 -m scripts.perception.live_sim_pick_place --viewer
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from rbe_501_so101.config import PhysicalEnvironmentConfig, SimConfig
from rbe_501_so101.legacy.control.carry_place import TransferConfig
from rbe_501_so101.legacy.envs.pick_place_config import PickPlaceConfig
from rbe_501_so101.legacy.envs.pick_place_env import SO101PickPlaceEnv
from rbe_501_so101.perception.detection import TagDetector
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import SceneEstimate
from rbe_501_so101.perception.physical_setup import PhysicalSetup
from rbe_501_so101.perception.planar import PlanarLocalizer
from rbe_501_so101.legacy.perception.scene import SceneConfig
from rbe_501_so101.perception.usb_camera import UsbCamera
from rbe_501_so101.legacy.perception.vision_control import InitialPoseFeedback

DEFAULT_PHYS_ENV = PhysicalEnvironmentConfig()
DEFAULT_SETUP_PATH = DEFAULT_PHYS_ENV.setup_path
DEFAULT_WARMUP_FRAMES = DEFAULT_PHYS_ENV.camera_warmup_frames
DEFAULT_CARRY_TOLERANCE_M = 0.005
DEFAULT_SEED = 93000
VIEWER_LOOKAT = (-0.04, -0.01, 0.54)
VIEWER_DISTANCE = 0.72
VIEWER_AZIMUTH_DEG = 125.0
VIEWER_ELEVATION_DEG = -24.0
MARKER_RADIUS_M = 0.014
MARKER_HALF_HEIGHT_M = 0.001
MARKER_TABLE_OFFSET_M = 0.001
END_PAUSE_S = 1.0


@dataclass(frozen=True)
class LiveSimConfig:
    """Parameters for a live-pose-driven MuJoCo pick-and-place run."""

    carry_tolerance_m: float = DEFAULT_CARRY_TOLERANCE_M
    seed: int = DEFAULT_SEED
    playback_speed: float = 1.0

    def __post_init__(self) -> None:
        """Validate positive tolerances and playback speed."""
        if self.carry_tolerance_m <= 0.0 or not np.isfinite(self.carry_tolerance_m):
            raise ValueError("carry_tolerance_m must be finite and positive")
        if self.playback_speed <= 0.0 or not np.isfinite(self.playback_speed):
            raise ValueError("playback_speed must be finite and positive")


@dataclass(frozen=True)
class LiveSimResult:
    """Recorded physics outcome and joint trajectory for interactive 3D replay."""

    success: bool
    phase: str
    failure_reason: str
    steps: int
    true_xy_error_mm: float
    table_contact_steps: int
    warning: bool
    control_dt: float
    pickup_world_m: tuple[float, float, float]
    destination_world_m: tuple[float, float, float]
    qpos_trajectory: tuple[tuple[float, ...], ...]


def capture_live_estimate(
    setup_path: Path,
    device: int,
    focus: int | None,
    fourcc: str | None,
    anchor_fit: str,
    warmup_frames: int = DEFAULT_WARMUP_FRAMES,
) -> SceneEstimate:
    """Capture one live webcam frame after focus warmup and run planar localization."""
    setup = PhysicalSetup.load(setup_path, anchor_fit)
    cam = UsbCamera(device, setup.calibration, setup.fps, backend=cv2.CAP_V4L2, focus=focus, fourcc=fourcc)
    try:
        for _ in range(warmup_frames):
            cam.read_rgb()
        frame = cam.capture()
    finally:
        cam.close()
    detections = TagDetector().detect(frame, setup.sizes)
    return PlanarLocalizer(setup.localization, setup.plane).estimate_frame(frame, detections)


def _install_scene(env: SO101PickPlaceEnv, cube_world: Pose, dest_world: Pose) -> None:
    """Place the simulated cube and inject the initial vision pose without leaking truth."""
    seq = env.sequence
    raw = env.inner.unwrapped
    ctrl = env.inner._controller
    z_rest = seq.backend.rest_z
    cube_pos = np.array([cube_world.position[0], cube_world.position[1], z_rest])
    seq.physical.place_object(cube_pos, cube_world.yaw, seq.physical.object_mass_kg)
    fb = InitialPoseFeedback(seq.backend, cube_pos, z_rest, lambda q: ctrl._solver.tcp_pose(q)[1])
    seq.backend = seq.physical = raw.backend = fb
    ctrl._solver.cube_yaw = lambda: cube_world.yaw
    ctrl.reset()
    env.set_destination(dest_world.position[:2])
    raw._state = raw.backend.grasp_state()
    env.inner._obs, env.inner._base = raw._observation(), None


def run_live_pose_simulation(
    base_from_cube: Pose,
    base_from_destination: Pose,
    cfg: LiveSimConfig = LiveSimConfig(),
) -> LiveSimResult:
    """Run physics-only MuJoCo pick-and-place from localized robot-base poses."""
    world_from_base = SceneConfig().surveyed_world_from_base
    cube_world = world_from_base @ base_from_cube
    dest_world = world_from_base @ base_from_destination
    env_cfg = PickPlaceConfig(transfer=replace(TransferConfig(), carry_tolerance_m=cfg.carry_tolerance_m))
    env = SO101PickPlaceEnv(env_cfg)
    try:
        env.reset(seed=cfg.seed, options={"yaw_offset_deg": 0.0})
        _install_scene(env, cube_world, dest_world)
        info: dict = {}
        for _ in range(env.config.max_episode_steps):
            _, _, done, timeout, info = env.step(np.zeros(3))
            if done or timeout:
                break
        return _build_result(env, cube_world, dest_world, info)
    finally:
        env.close()


def _build_result(env: SO101PickPlaceEnv, cube_world: Pose, dest_world: Pose, info: dict) -> LiveSimResult:
    """Extract final placement metrics and recorded qpos frames from the episode."""
    seq = env.sequence
    z_rest = float(seq.backend.rest_z)
    true_final = seq.backend.data.xpos[seq.cube].copy()
    err_mm = float(np.linalg.norm(true_final[:2] - dest_world.position[:2]) * 1000.0)
    return LiveSimResult(
        success=bool(info.get("is_success")),
        phase=str(info.get("phase", "")),
        failure_reason=str(info.get("failure_reason", "")),
        steps=int(info.get("episode_steps", len(seq.frames))),
        true_xy_error_mm=err_mm,
        table_contact_steps=int(info.get("robot_table_contact_steps", 0)),
        warning=bool(info.get("mujoco_warning", False)),
        control_dt=float(seq.raw.control_dt),
        pickup_world_m=(float(cube_world.position[0]), float(cube_world.position[1]), z_rest),
        destination_world_m=(float(dest_world.position[0]), float(dest_world.position[1]), z_rest),
        qpos_trajectory=tuple(tuple(float(v) for v in f.qpos) for f in seq.frames),
    )


def _add_table_markers(viewer, pickup_m: tuple[float, float, float], dest_m: tuple[float, float, float]) -> None:
    """Draw non-colliding green pickup and magenta destination disks on the table."""
    scene = viewer.user_scn
    scene.ngeom = 0
    table_z = SceneConfig().table_z + MARKER_TABLE_OFFSET_M
    markers = (
        (np.array([pickup_m[0], pickup_m[1], table_z]), np.array([0.1, 0.85, 0.3, 0.7])),
        (np.array([dest_m[0], dest_m[1], table_z]), np.array([0.95, 0.15, 0.9, 0.75])),
    )
    for pos, rgba in markers:
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([MARKER_RADIUS_M, MARKER_HALF_HEIGHT_M, 0.0]),
            pos,
            np.eye(3).ravel(),
            rgba,
        )
        scene.ngeom += 1


def play_in_viewer(result: LiveSimResult, playback_speed: float = 1.0, loop: bool = True) -> None:
    """Open the interactive MuJoCo 3D viewer and play back the recorded qpos trajectory."""
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(SimConfig().model_path))
    data = mujoco.MjData(model)
    step_dt = result.control_dt / playback_speed
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = VIEWER_LOOKAT
        viewer.cam.distance = VIEWER_DISTANCE
        viewer.cam.azimuth = VIEWER_AZIMUTH_DEG
        viewer.cam.elevation = VIEWER_ELEVATION_DEG
        _add_table_markers(viewer, result.pickup_world_m, result.destination_world_m)
        while viewer.is_running():
            for qpos in result.qpos_trajectory:
                if not viewer.is_running():
                    return
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(step_dt)
            if not loop:
                break
            time.sleep(END_PAUSE_S)


def _load_replay(path: Path) -> LiveSimResult:
    """Load a previously saved trajectory JSON for offline interactive replay."""
    raw = json.loads(path.read_text())
    return LiveSimResult(
        success=True,
        phase="replay",
        failure_reason="",
        steps=len(raw["qpos"]),
        true_xy_error_mm=0.0,
        table_contact_steps=0,
        warning=False,
        control_dt=float(raw["control_dt"]),
        pickup_world_m=tuple(float(v) for v in raw["pickup"]),
        destination_world_m=tuple(float(v) for v in raw["target"]),
        qpos_trajectory=tuple(tuple(float(v) for v in q) for q in raw["qpos"]),
    )


def _save_replay(path: Path, result: LiveSimResult) -> None:
    """Persist a trajectory JSON so it can be replayed without re-capturing."""
    payload = {
        "qpos": [list(q) for q in result.qpos_trajectory],
        "target": list(result.destination_world_m),
        "pickup": list(result.pickup_world_m),
        "control_dt": result.control_dt,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _build_parser() -> argparse.ArgumentParser:
    """Define CLI arguments for live capture or saved-trajectory 3D MuJoCo replay."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--setup", type=Path, default=DEFAULT_SETUP_PATH)
    cli.add_argument("--device", type=int, default=DEFAULT_PHYS_ENV.camera_device)
    cli.add_argument("--focus", type=int, default=DEFAULT_PHYS_ENV.camera_focus)
    cli.add_argument("--fourcc", default=DEFAULT_PHYS_ENV.camera_fourcc)
    cli.add_argument("--anchor-fit", choices=("primary", "joint"), default="joint")
    cli.add_argument("--carry-tolerance-m", type=float, default=DEFAULT_CARRY_TOLERANCE_M)
    cli.add_argument("--speed", type=float, default=1.0, help="Viewer playback speed multiplier")
    cli.add_argument("--viewer", action="store_true", help="Open interactive 3D MuJoCo viewer")
    cli.add_argument("--no-loop", action="store_true", help="Play once in viewer instead of looping")
    cli.add_argument("--replay", type=Path, help="Replay an existing trajectory JSON instead of capturing live")
    cli.add_argument("--save-traj", type=Path, help="Optional path to save recorded trajectory JSON")
    return cli


def main() -> None:
    """Run live-camera simulation (or load a saved replay) and optionally launch the 3D viewer."""
    args = _build_parser().parse_args()
    if args.replay:
        result = _load_replay(args.replay)
    else:
        estimate = capture_live_estimate(args.setup, args.device, args.focus, args.fourcc, args.anchor_fit)
        result = run_live_pose_simulation(
            estimate.base_from_cube,
            estimate.base_from_destination,
            LiveSimConfig(carry_tolerance_m=args.carry_tolerance_m, playback_speed=args.speed),
        )
        print(json.dumps({
            "success": result.success, "phase": result.phase, "steps": result.steps,
            "true_xy_error_mm": round(result.true_xy_error_mm, 2),
            "failure_reason": result.failure_reason,
            "table_contact_steps": result.table_contact_steps,
        }, indent=2))
        if args.save_traj:
            _save_replay(args.save_traj, result)
    if args.viewer:
        play_in_viewer(result, playback_speed=args.speed, loop=not args.no_loop)


if __name__ == "__main__":
    main()
