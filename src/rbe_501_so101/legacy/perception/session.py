"""Opt-in scene construction and image localization, separate from frozen task factories."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from rbe_501_so101.legacy.envs.pick_place_config import PickPlaceConfig
from rbe_501_so101.legacy.envs.pick_place_env import SO101PickPlaceEnv
from rbe_501_so101.perception.camera import CameraFrame, MujocoCamera
from rbe_501_so101.perception.detection import Detection, TagDetector
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import Localizer, SceneEstimate
from rbe_501_so101.legacy.perception.scene import SceneConfig, body_pose, write_scene
from rbe_501_so101.legacy.rl.cartesian_zero_training import CartesianZeroPreset


@dataclass(frozen=True)
class ScenePreset(CartesianZeroPreset):
    """Select an independently decorated scene without changing original presets."""

    scene_path: Path | None = None
    observation_deg: tuple[float, ...] | None = None

    def environment(self):
        """Override only the MJCF path; preserve calibrated physical/control settings."""
        cfg = super().environment()
        initial = cfg.sim.initial_deg if self.observation_deg is None else self.observation_deg
        return replace(cfg, sim=replace(cfg.sim, model_path=self.scene_path, initial_deg=initial))


class VisionSession:
    """Own an optional full-task scene and its independent camera/localizer resources."""

    def __init__(self, folder: Path, cfg: SceneConfig = SceneConfig(), seed: int = 93000,
                 observation_deg: tuple[float, ...] | None = None) -> None:
        """Generate textures in the output folder and initialize a stationary scene."""
        self.cfg = cfg
        path = write_scene(folder / "scene", cfg)
        task = PickPlaceConfig(preset=ScenePreset(scene_path=path, observation_deg=observation_deg))
        self.env = SO101PickPlaceEnv(task)
        self.env.reset(seed=seed, options={"yaw_offset_deg": 0.})
        self.backend = self.env.sequence.backend
        self.physical = self.env.sequence.physical
        self.world_from_base = cfg.surveyed_world_from_base
        self.camera = MujocoCamera(self.backend.model, self.backend.data, cfg.camera)
        self.detector = TagDetector()
        self.localizer = Localizer(cfg.localization(self.world_from_base))
        self.sizes = {**{i: .020 for i in range(1, 6)}, 0: .050, 6: .050, 7: .050}
        if cfg.top_tag_only:
            self.sizes = {i: size for i, size in self.sizes.items() if i not in (2, 3, 4, 5)}

    def measure(self) -> tuple[CameraFrame, list[Detection], SceneEstimate]:
        """Capture pixels and localize; fail explicitly when essentials are absent."""
        frame = self.camera.capture()
        detections = self.detector.detect(frame, self.sizes)
        return frame, detections, self.localizer.estimate(detections, frame.timestamp_s)

    def estimate(self, frame: CameraFrame, detections: list[Detection], mode: str = "3d",
                 anchor_mode: str = "primary") -> SceneEstimate:
        """Select stationary planar estimation explicitly, leaving old 3D behavior available."""
        if mode == "3d":
            return self.localizer.estimate_frame(frame, detections, anchor_mode)
        if mode != "planar":
            raise ValueError("Localization mode must be 3d or planar")
        from rbe_501_so101.perception.planar import PlanarLocalizer, PlaneConfig
        height = self.cfg.table_z - self.cfg.base_position_m[2]
        plane = PlaneConfig(table_z_base_m=height, anchor_mode=anchor_mode)
        return PlanarLocalizer(self.localizer.cfg, plane).estimate_frame(frame, detections)

    def place(self, position: np.ndarray, yaw: float) -> None:
        """Evaluation scene setup only; this is not a perception measurement."""
        self.physical.place_object(position, yaw, self.physical.object_mass_kg)

    def truth(self) -> Pose:
        """Evaluation only: cube truth must never feed image-localized control."""
        return body_pose(self.backend.model, self.backend.data, "cube")

    def close(self) -> None:
        """Close graphics and environment even after a localization failure."""
        self.camera.close()
        self.env.close()
