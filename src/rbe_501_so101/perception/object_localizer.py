"""Multi-object stationary localizers (AprilTag + Multi-Color CV) with `WorldModel` stack-level priors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from rbe_501_so101.config import PhysicalEnvironmentConfig
from rbe_501_so101.core.config import CubeCvConfig
from rbe_501_so101.core.geometry import FrameId, FramePose, Pose
from rbe_501_so101.core.types import DetectedObject, ObjectSpec, ObjectStatus, WorldModel
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection
from rbe_501_so101.perception.localization import LocalizationError

if TYPE_CHECKING:
    from rbe_501_so101.perception.planar import PlaneConfig

DEFAULT_MAX_STACK_HEIGHT = 3
SUPPORT_MATCH_RADIUS_FACTOR = 0.75


@dataclass(frozen=True)
class MultiObjectLocalizationContext:
    """Calibrated frame, `WORLD`-frame camera pose, object specs, and optional `WORLD` `WorldModel` prior."""

    frame: CameraFrame
    world_from_camera: Pose
    detections: Mapping[int, Detection]
    table_z_world_m: float
    object_specs: tuple[ObjectSpec, ...]
    prior: WorldModel | None = None
    max_stack_height: int = DEFAULT_MAX_STACK_HEIGHT

    def __post_init__(self) -> None:
        """Fail fast if any object in `prior` is not expressed in `FrameId.WORLD`."""
        if self.prior is None:
            return
        for oid, obj in self.prior.objects.items():
            if obj.pose.frame is not FrameId.WORLD:
                raise ValueError(
                    f"MultiObjectLocalizationContext prior must be FrameId.WORLD; '{oid}' is {obj.pose.frame}"
                )


@runtime_checkable
class MultiObjectStage(Protocol):
    """One localization stage returning `DetectedObject`s keyed by `object_id`."""

    name: str

    def localize_all(
        self,
        ctx: MultiObjectLocalizationContext,
        remaining_ids: frozenset[str],
    ) -> dict[str, DetectedObject]:
        """Attempt to localize any object in `remaining_ids`."""
        ...


class AprilTagMultiObjectLocalizer:
    """Ray-plane AprilTag localizer supporting multiple cubes across tabletop and elevated stack levels."""

    name: str = "apriltag_planar"

    def __init__(self, plane: PlaneConfig) -> None:
        self._plane = plane

    def localize_all(
        self,
        ctx: MultiObjectLocalizationContext,
        remaining_ids: frozenset[str],
    ) -> dict[str, DetectedObject]:
        """Localize every remaining `ObjectSpec` that carries a detected `top_tag_id`."""
        found: dict[str, DetectedObject] = {}
        for spec in ctx.object_specs:
            if spec.object_id not in remaining_ids or spec.top_tag_id is None:
                continue
            det = ctx.detections.get(spec.top_tag_id)
            if det is None:
                continue
            localized = self._localize_one(spec, det, ctx)
            if localized is not None:
                found[spec.object_id] = localized
        return found

    def _localize_one(
        self,
        spec: ObjectSpec,
        detection: Detection,
        ctx: MultiObjectLocalizationContext,
    ) -> DetectedObject | None:
        """Evaluate candidate stack levels (guided by `ctx.prior`) and select the consistent plane fit."""
        from rbe_501_so101.perception.planar import plane_tag

        candidates = _candidate_stack_levels(spec, ctx.prior, ctx.max_stack_height)
        for level, support_xy in candidates:
            top_z = ctx.table_z_world_m + (level + 1) * spec.side_m
            try:
                top_pose = plane_tag(
                    ctx.frame,
                    detection,
                    ctx.world_from_camera,
                    top_z,
                    self._plane.tag_black_m,
                    self._plane,
                )
            except LocalizationError:
                continue
            center = top_pose @ Pose.euler_z(0.0, [0.0, 0.0, -spec.side_m / 2.0])
            if support_xy is not None:
                dist_xy = float(np.linalg.norm(center.position[:2] - support_xy))
                if dist_xy > spec.side_m * SUPPORT_MATCH_RADIUS_FACTOR:
                    continue
            return DetectedObject(
                object_id=spec.object_id,
                pose=FramePose(FrameId.WORLD, center),
                side_m=spec.side_m,
                source=self.name,
                confidence=1.0,
                yaw_mod90=False,
                stack_level=level,
            )
        return None


class MultiColorCubeLocalizer:
    """Multi-object HSV + 3D visible-face silhouette localizer supporting tabletop and elevated layers."""

    name: str = "cv_cube_3d"

    def __init__(
        self,
        base_cv_cfg: CubeCvConfig = CubeCvConfig(),
        env_cfg: PhysicalEnvironmentConfig | None = None,
        *,
        pan_world_xy: np.ndarray | None = None,
    ) -> None:
        self._base_cv_cfg = base_cv_cfg
        self._env_cfg = env_cfg
        self._pan_world_xy = None if pan_world_xy is None else np.asarray(pan_world_xy, dtype=float).copy()

    def localize_all(
        self,
        ctx: MultiObjectLocalizationContext,
        remaining_ids: frozenset[str],
    ) -> dict[str, DetectedObject]:
        """Localize every remaining `ObjectSpec` defining `color_hsv`."""
        env_cfg = self._env_cfg if self._env_cfg is not None else PhysicalEnvironmentConfig()
        found: dict[str, DetectedObject] = {}
        for spec in ctx.object_specs:
            if spec.object_id not in remaining_ids or spec.color_hsv is None:
                continue
            detected = self._localize_spec(spec, ctx, env_cfg)
            if detected is not None:
                found[spec.object_id] = detected
        return found

    def _localize_spec(
        self,
        spec: ObjectSpec,
        ctx: MultiObjectLocalizationContext,
        env_cfg: PhysicalEnvironmentConfig,
    ) -> DetectedObject | None:
        """Try candidate stack levels for one color-tagged cube and return the first valid fit."""
        assert spec.color_hsv is not None
        hsv_lo, hsv_hi = spec.color_hsv
        cv_cfg = replace(self._base_cv_cfg, hsv_lower=hsv_lo, hsv_upper=hsv_hi)
        for level, support_xy in _candidate_stack_levels(spec, ctx.prior, ctx.max_stack_height):
            detected = self._try_localize_at_level(spec, ctx, env_cfg, cv_cfg, level, support_xy)
            if detected is not None:
                return detected
        return None

    def _try_localize_at_level(
        self,
        spec: ObjectSpec,
        ctx: MultiObjectLocalizationContext,
        env_cfg: PhysicalEnvironmentConfig,
        cv_cfg: CubeCvConfig,
        level: int,
        support_xy: np.ndarray | None,
    ) -> DetectedObject | None:
        """Segment and fit one candidate cube at stack `level`, enforcing support XY consistency."""
        from rbe_501_so101.core.config import SIM_PAN_AXIS_XY
        from rbe_501_so101.perception.cube_cv import (
            fit_cube_pose_iou,
            initial_cube_xy_from_mask,
            project_workspace_mask,
            segment_blue_cube_mask,
        )

        base_z = ctx.table_z_world_m + level * spec.side_m
        pan_xy = self._pan_world_xy if self._pan_world_xy is not None else np.asarray(SIM_PAN_AXIS_XY, dtype=float)
        ws_mask = project_workspace_mask(
            ctx.frame,
            ctx.world_from_camera,
            ctx.table_z_world_m,
            spec.side_m,
            cv_cfg,
            env_cfg,
            pan_xy=pan_xy,
            max_stack_height=ctx.max_stack_height,
        )
        cube_mask = segment_blue_cube_mask(ctx.frame.image, ws_mask, cv_cfg)
        if cube_mask is None:
            return None
        init_xy = _initial_xy_for_level(cube_mask, ctx, base_z, spec.side_m, cv_cfg, support_xy, initial_cube_xy_from_mask)
        if init_xy is None:
            return None
        fitted = fit_cube_pose_iou(cube_mask, init_xy, ctx.frame, ctx.world_from_camera, base_z, spec.side_m, cv_cfg)
        if fitted is None:
            return None
        cx, cy, yaw, best_iou = fitted
        if not _within_support_radius(cx, cy, support_xy, spec.side_m):
            return None
        pose = Pose.euler_z(yaw, [cx, cy, base_z + spec.side_m / 2.0])
        return DetectedObject(
            object_id=spec.object_id,
            pose=FramePose(FrameId.WORLD, pose),
            side_m=spec.side_m,
            source=self.name,
            confidence=float(best_iou),
            yaw_mod90=True,
            stack_level=level,
        )


def _initial_xy_for_level(
    cube_mask: np.ndarray,
    ctx: MultiObjectLocalizationContext,
    base_z: float,
    side_m: float,
    cv_cfg: CubeCvConfig,
    support_xy: np.ndarray | None,
    ray_fn: Any,
) -> np.ndarray | None:
    """Compute initial `(x, y)` seed from support prior or mask raycast, returning None on error."""
    if support_xy is not None:
        return support_xy.copy()
    try:
        return ray_fn(
            cube_mask,
            ctx.frame,
            ctx.world_from_camera,
            base_z,
            side_m,
            cv_cfg.initial_ray_offset_fraction,
            cv_cfg.initial_ray_height_fraction,
        )
    except LocalizationError:
        return None


def _within_support_radius(cx: float, cy: float, support_xy: np.ndarray | None, side_m: float) -> bool:
    """Return True when no support constraint exists or `(cx, cy)` lies within support radius."""
    if support_xy is None:
        return True
    return float(np.linalg.norm(np.array([cx, cy]) - support_xy)) <= side_m * SUPPORT_MATCH_RADIUS_FACTOR


class MultiObjectLocalizer:
    """Runs ordered multi-object localization stages with per-object fallback."""

    def __init__(self, stages: tuple[MultiObjectStage, ...]) -> None:
        if not stages:
            raise ValueError("MultiObjectLocalizer requires at least one stage")
        self._stages = stages

    def localize(self, ctx: MultiObjectLocalizationContext) -> tuple[DetectedObject, ...]:
        """Run stages in order until all requested `ObjectSpec`s are localized or stages exhaust."""
        found: dict[str, DetectedObject] = {}
        remaining = {spec.object_id for spec in ctx.object_specs}
        for stage in self._stages:
            if not remaining:
                break
            hits = stage.localize_all(ctx, frozenset(remaining))
            for obj_id, det in hits.items():
                if obj_id in remaining:
                    found[obj_id] = det
                    remaining.remove(obj_id)
        return tuple(found[s.object_id] for s in ctx.object_specs if s.object_id in found)


def _candidate_stack_levels(
    spec: ObjectSpec,
    prior: WorldModel | None,
    max_stack_height: int,
) -> list[tuple[int, np.ndarray | None]]:
    """Order candidate `(stack_level, support_xy_or_None)` preferring known elevated supports first."""
    candidates: list[tuple[int, np.ndarray | None]] = []
    if prior is not None:
        # Check highest known support layers first so a cube resting on a tower matches its support plane cleanly.
        supports = [
            obj
            for obj in prior.objects.values()
            if obj.object_id != spec.object_id
            and obj.status in (ObjectStatus.ON_TABLE, ObjectStatus.STACKED)
            and obj.stack_level + 1 < max_stack_height
        ]
        supports.sort(key=lambda obj: obj.stack_level, reverse=True)
        for sup in supports:
            candidates.append((sup.stack_level + 1, sup.pose.position[:2].copy()))
    candidates.append((0, None))
    for level in range(1, max_stack_height):
        candidates.append((level, None))
    return candidates
