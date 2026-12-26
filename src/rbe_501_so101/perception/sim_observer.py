"""Physics-backed `SimSceneObserver` emitting `FrameId.WORLD` poses and calibrated camera extrinsics."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from rbe_501_so101.core.calibration_models import load_physical_setup_file
from rbe_501_so101.core.config import DEFAULT_PHYSICAL_SETUP_FILE, resolve_project_path
from rbe_501_so101.core.enums import LocalizationSource
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose, look_at_camera_pose_world
from rbe_501_so101.core.protocols import SimWorldBackend
from rbe_501_so101.core.types import DetectedObject, ObjectSpec, SceneObservation, WorldModel

SIM_OBSERVER_SOURCE = LocalizationSource.SIM_GROUND_TRUTH
DEFAULT_ANCHOR_IDS: tuple[int, ...] = (0, 6)
_DEFAULT_CAM_BASE_M = (0.340, -0.415, 0.345)
_WORKSPACE_LOOKAT_XY_WORLD_M = (0.02, 0.0)


def _default_world_from_camera(
    converter: FrameConverter,
    table_z_world_m: float,
    setup_path: Path | None,
) -> Pose:
    """Build calibrated oblique `world_from_camera` from `physical_setup.json`."""
    cam_pos_base = np.asarray(_DEFAULT_CAM_BASE_M, dtype=float)
    candidate = resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE) if setup_path is None else setup_path
    if candidate.is_file():
        setup = load_physical_setup_file(candidate)
        if setup.base_from_camera is not None:
            return converter.to_world(FramePose(FrameId.ROBOT_MOUNT, setup.base_from_camera)).pose
        if setup.approximate_camera_position_in_robot_base_m is not None:
            cam_pos_base = np.asarray(setup.approximate_camera_position_in_robot_base_m, dtype=float)
    cam_pos_world = converter.to_world(FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.0, cam_pos_base))).position
    target_world = np.array([*_WORKSPACE_LOOKAT_XY_WORLD_M, float(table_z_world_m)], dtype=float)
    return look_at_camera_pose_world(cam_pos_world, target_world)


class SimSceneObserver:
    """`SceneObserver` reading live poses from `SimWorldBackend` strictly in `FrameId.WORLD`."""

    def __init__(
        self,
        sim_world: SimWorldBackend,
        converter: FrameConverter,
        object_specs: tuple[ObjectSpec, ...],
        table_z_world_m: float,
        *,
        zones_world: Mapping[str, FramePose] | None = None,
        world_from_camera: Pose | None = None,
        setup_path: Path | None = None,
        position_noise_std_m: float = 0.0,
        yaw_noise_std_rad: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self._sim_world = sim_world
        self._converter = converter
        self._specs = object_specs
        self._table_z_world_m = float(table_z_world_m)
        self._zones_world = {
            name: converter.to_world(pose) for name, pose in (zones_world or {}).items()
        }
        self._world_from_camera = (
            world_from_camera
            if world_from_camera is not None
            else _default_world_from_camera(converter, self._table_z_world_m, setup_path)
        )
        self._pos_noise = float(position_noise_std_m)
        self._yaw_noise = float(yaw_noise_std_rad)
        self._rng = rng if rng is not None else np.random.default_rng(0)
        self._capture_count = 0

    @property
    def sim_world(self) -> SimWorldBackend:
        """Underlying simulated world backend observed by this capture adapter."""
        return self._sim_world

    def capture(self, prior: WorldModel | None = None) -> SceneObservation:
        """Read current simulated object poses and return a `WORLD`-frame `SceneObservation`."""
        del prior
        self._capture_count += 1
        objects: list[DetectedObject] = []
        for spec in self._specs:
            world_pose = self._converter.to_world(self._sim_world.object_pose(spec.object_id))
            noisy_pose = self._apply_noise(world_pose)
            level = _infer_stack_level(float(world_pose.position[2]), self._table_z_world_m, spec.side_m)
            objects.append(
                DetectedObject(
                    object_id=spec.object_id,
                    pose=noisy_pose,
                    side_m=spec.side_m,
                    source=SIM_OBSERVER_SOURCE,
                    confidence=1.0,
                    yaw_mod90=False,
                    stack_level=level,
                    extents_m=spec.extents_m,
                )
            )
        return SceneObservation(
            objects=tuple(objects),
            zones=dict(self._zones_world),
            base_from_camera=FramePose(FrameId.WORLD, self._world_from_camera),
            anchor_ids=DEFAULT_ANCHOR_IDS,
            timestamp_s=float(self._capture_count),
        )

    def _apply_noise(self, frame_pose: FramePose) -> FramePose:
        """Optionally perturb XY and yaw with Gaussian observation noise."""
        if self._pos_noise <= 0.0 and self._yaw_noise <= 0.0:
            return frame_pose
        pos = frame_pose.position.copy()
        if self._pos_noise > 0.0:
            pos[:2] += self._rng.normal(0.0, self._pos_noise, size=2)
        yaw = frame_pose.yaw + (float(self._rng.normal(0.0, self._yaw_noise)) if self._yaw_noise > 0.0 else 0.0)
        return FramePose(frame_pose.frame, Pose.euler_z(yaw, pos))


def _infer_stack_level(z_world_m: float, table_z_world_m: float, side_m: float) -> int:
    """Estimate discrete stack layer (`0` = tabletop, `1` = on one cube, ...) from world Z."""
    raw = (z_world_m - (table_z_world_m + side_m / 2.0)) / max(side_m, 1e-6)
    return max(0, int(round(raw)))
