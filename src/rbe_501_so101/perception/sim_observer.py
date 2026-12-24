"""Physics-backed `SimSceneObserver` reading live object poses from `SimWorldBackend` (Layer 2)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from rbe_501_so101.core.enums import LocalizationSource
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.protocols import SimWorldBackend
from rbe_501_so101.core.types import DetectedObject, ObjectSpec, SceneObservation, WorldModel

SIM_OBSERVER_SOURCE = LocalizationSource.SIM_GROUND_TRUTH
DEFAULT_ANCHOR_IDS: tuple[int, ...] = (0, 6)


class SimSceneObserver:
    """`SceneObserver` reading live poses from `SimWorldBackend` for closed-loop `--sim` SIL."""

    def __init__(
        self,
        sim_world: SimWorldBackend,
        converter: FrameConverter,
        object_specs: tuple[ObjectSpec, ...],
        table_z_world_m: float,
        *,
        zones_world: Mapping[str, FramePose] | None = None,
        position_noise_std_m: float = 0.0,
        yaw_noise_std_rad: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self._sim_world = sim_world
        self._converter = converter
        self._specs = object_specs
        self._table_z_world_m = float(table_z_world_m)
        self._zones_world = dict(zones_world) if zones_world is not None else {}
        self._pos_noise = float(position_noise_std_m)
        self._yaw_noise = float(yaw_noise_std_rad)
        self._rng = rng if rng is not None else np.random.default_rng(0)
        self._capture_count = 0

    @property
    def sim_world(self) -> SimWorldBackend:
        """Underlying simulated world backend observed by this capture adapter."""
        return self._sim_world

    def capture(self, prior: WorldModel | None = None) -> SceneObservation:
        """Read current simulated object poses, convert to `ROBOT_MOUNT`, and return `SceneObservation`."""
        del prior
        self._capture_count += 1
        objects: list[DetectedObject] = []
        for spec in self._specs:
            world_pose = self._sim_world.object_pose(spec.object_id)
            mount_pose = self._converter.to_mount(world_pose)
            noisy_pose = self._apply_noise(mount_pose)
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
                )
            )
        zones_mount = {name: self._converter.to_mount(pose) for name, pose in self._zones_world.items()}
        return SceneObservation(
            objects=tuple(objects),
            zones=zones_mount,
            base_from_camera=FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.0, [0.34, -0.41, 0.35])),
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
