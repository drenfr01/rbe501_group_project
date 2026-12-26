"""Pluggable `CubeLocalizer` protocol, planar AprilTag detector, fallback chain, and factory."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from rbe_501_so101.config import CubeCvConfig, CubeDetectorMode, PhysicalEnvironmentConfig
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationError

if TYPE_CHECKING:
    import numpy as np

    from rbe_501_so101.perception.planar import PlaneConfig


@dataclass(frozen=True)
class CubeLocalizationContext:
    """Calibrated frame and registered desk geometry supplied to any `CubeLocalizer`."""

    frame: CameraFrame
    base_from_camera: Pose
    detections: Mapping[int, Detection]
    table_z_base_m: float
    cube_side_m: float


@dataclass(frozen=True)
class CubePoseEstimate:
    """Localized 3D cube center pose in `robot_mount` coordinates with provenance."""

    base_from_cube: Pose
    source: str
    confidence: float
    tag_ids: tuple[int, ...]
    yaw_mod90: bool = False


@runtime_checkable
class CubeLocalizer(Protocol):
    """Protocol for any stationary on-table cube pose detector."""

    name: str

    def localize(self, ctx: CubeLocalizationContext) -> CubePoseEstimate | None:
        """Estimate the 3D cube center pose from `ctx`, or return `None` if unavailable."""
        ...


class AprilTagCubeLocalizer:
    """Planar ray-plane localizer for the top cube AprilTag (default Tag ID 1)."""

    name: str = "apriltag_planar"

    def __init__(self, plane: PlaneConfig, tag_id: int = 1) -> None:
        """Bind surveyed plane geometry and expected cube top tag ID."""
        self._plane = plane
        self._tag_id = tag_id

    def localize(self, ctx: CubeLocalizationContext) -> CubePoseEstimate | None:
        """Intersect top-tag corner rays with the cube-top plane and shift to cube center."""
        detection = ctx.detections.get(self._tag_id)
        if detection is None:
            return None
        from rbe_501_so101.perception.planar import plane_tag

        top_z = ctx.table_z_base_m + ctx.cube_side_m
        try:
            top_pose = plane_tag(
                ctx.frame, detection, ctx.base_from_camera, top_z, self._plane.tag_black_m, self._plane
            )
        except LocalizationError:
            return None
        center_pose = top_pose @ Pose.euler_z(0.0, [0.0, 0.0, -ctx.cube_side_m / 2.0])
        return CubePoseEstimate(
            base_from_cube=center_pose,
            source=self.name,
            confidence=1.0,
            tag_ids=(self._tag_id,),
            yaw_mod90=False,
        )


class FallbackCubeLocalizer:
    """Run an ordered chain of `CubeLocalizer` stages and return the first valid hit."""

    def __init__(self, stages: tuple[CubeLocalizer, ...]) -> None:
        """Require at least one localization stage."""
        if len(stages) < 1:
            raise ValueError("FallbackCubeLocalizer requires at least one stage")
        self.stages = stages
        self.name = "fallback(" + ",".join(stage.name for stage in stages) + ")"

    def localize(self, ctx: CubeLocalizationContext) -> CubePoseEstimate | None:
        """Return the first non-`None` estimate across `self.stages`, else `None`."""
        for stage in self.stages:
            estimate = stage.localize(ctx)
            if estimate is not None:
                return estimate
        return None


def build_cube_localizer(
    mode: CubeDetectorMode,
    plane_cfg: PlaneConfig,
    cv_cfg: CubeCvConfig = CubeCvConfig(),
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    *,
    pan_base_xy: np.ndarray | None = None,
) -> CubeLocalizer:
    """Construct the configured `CubeLocalizer` graph for `apriltag_only`, `cv_only`, or `hybrid`."""
    if mode is CubeDetectorMode.APRILTAG_ONLY:
        return AprilTagCubeLocalizer(plane_cfg)
    from rbe_501_so101.perception.cube_cv import BlueCubeLocalizer

    if mode is CubeDetectorMode.CV_ONLY:
        return BlueCubeLocalizer(cv_cfg, env_cfg, pan_base_xy=pan_base_xy)
    if mode is CubeDetectorMode.HYBRID:
        return FallbackCubeLocalizer(
            (AprilTagCubeLocalizer(plane_cfg), BlueCubeLocalizer(cv_cfg, env_cfg, pan_base_xy=pan_base_xy))
        )
    raise ValueError(f"Unsupported CubeDetectorMode: {mode!r}")
