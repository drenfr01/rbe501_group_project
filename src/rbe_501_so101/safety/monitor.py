"""Geometric, telemetry, and live collision-scene safety monitor (Layer 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Self

import mujoco
import numpy as np

from rbe_501_so101.core.config import SimConfig
from rbe_501_so101.core.types import (
    CollisionScene,
    MotorStatus,
    ObstacleBox,
    SafetyAbort,
    SafetyAbortSeverity,
)
from rbe_501_so101.kinematics.geometry import GripperFrameSpec, RobotGeometry
from rbe_501_so101.kinematics.model_indices import ModelIndices, descendant_body_ids, table_clearance_z
from rbe_501_so101.safety.config import SafetyConfig

__all__ = ["SafetyAbort", "SafetyAbortSeverity", "SafetyMonitor"]

_EPS = 1e-9


@dataclass(frozen=True)
class _GeomLocalBox:
    """Precomputed local oriented bounding box for one collidable MuJoCo geom."""

    geom_id: int
    local_center: np.ndarray
    half_extents: np.ndarray


class SafetyMonitor:
    """Stateful geometric, obstacle-scene, and motor-telemetry safety checks for one session.

    Implements both `core.protocols.SafetyChecker` and `core.protocols.CollisionScenePort`.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        ids: ModelIndices,
        sim_cfg: SimConfig,
        cfg: SafetyConfig,
        *,
        geometry: RobotGeometry | None = None,
    ) -> None:
        self._model = model
        self._ids = ids
        self._cfg = cfg
        self._geom = geometry or RobotGeometry.from_model(
            model,
            sim_cfg,
            gripper=GripperFrameSpec(site_name=sim_cfg.tcp_site, pinch_clearance_m=cfg.pinch_clearance_m),
        )
        self._data = mujoco.MjData(model)
        body_ids = descendant_body_ids(model, cfg.clearance_root_body)
        self._bodies = np.array(sorted(body_ids))
        self._table_geom = model.geom(sim_cfg.table_top_geom).id
        self._geoms = tuple(
            g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in body_ids and self._collides_with_table(g)
        )
        self._geom_boxes = tuple(_build_geom_local_box(model, g) for g in self._geoms)
        self._z_min = table_clearance_z(model, sim_cfg.table_top_geom, cfg.table_clearance_m)
        self._consecutive_overruns = 0
        self._collision_scene = CollisionScene()

    @classmethod
    def from_model(
        cls,
        model: mujoco.MjModel,
        sim_cfg: SimConfig,
        cfg: SafetyConfig = SafetyConfig(),
        *,
        geometry: RobotGeometry | None = None,
    ) -> Self:
        """Build a monitor sharing an existing model while keeping its own `MjData`."""
        return cls(model, ModelIndices.from_model(model, sim_cfg), sim_cfg, cfg, geometry=geometry)

    @property
    def geometry(self) -> RobotGeometry:
        """Authoritative robot-intrinsic CAD geometry queried from `MjModel`."""
        return self._geom

    @property
    def status_check_every_steps(self) -> int:
        """Control steps between motor status reads."""
        return self._cfg.status_check_every_steps

    @property
    def collision_scene(self) -> CollisionScene:
        """Currently active `CollisionScene` snapshot."""
        return self._collision_scene

    def set_collision_scene(self, scene: CollisionScene) -> None:
        """Replace active static obstacles, held object geometry, and exempted object IDs."""
        self._collision_scene = scene

    def _collides_with_table(self, geom: int) -> bool:
        """True when `geom` has active collision masks against `table_top_geom`."""
        m, t = self._model, self._table_geom
        return bool((m.geom_contype[geom] & m.geom_conaffinity[t]) or (m.geom_contype[t] & m.geom_conaffinity[geom]))

    def _update_kinematics(self, q: np.ndarray) -> None:
        """Write `q` into private `MjData` and run forward kinematics."""
        self._data.qpos[self._ids.qpos_adr] = q
        mujoco.mj_kinematics(self._model, self._data)

    def lowest_point_z(self, q: np.ndarray) -> float:
        """Lowest monitored world Z (m) for a full joint vector."""
        self._update_kinematics(q)
        body_z = self._data.xpos[self._bodies, 2]
        return float(min(body_z.min(), self._data.site_xpos[self._ids.tcp_site, 2]))

    def geom_clearance_m(self, q: np.ndarray) -> float:
        """Minimum distance (m) from collidable monitored arm/finger geoms to the table."""
        self._update_kinematics(q)
        return self._table_geom_distance()

    def _table_geom_distance(self) -> float:
        """Minimum table distance (m) assuming `_data` kinematics are already up to date."""
        search = self._cfg.distance_search_m
        return float(
            min(
                (mujoco.mj_geomDistance(self._model, self._data, g, self._table_geom, search, None) for g in self._geoms),
                default=search,
            )
        )

    def obstacle_clearance_m(self, q: np.ndarray) -> float:
        """Minimum signed separation (m) between arm/held-object OBBs and active `ObstacleBox`es."""
        active = self._collision_scene.active_obstacles()
        if not active:
            return float("inf")
        self._update_kinematics(q)
        return self._obstacle_distance(active)

    def _obstacle_distance(self, active: tuple[ObstacleBox, ...]) -> float:
        """Compute minimum OBB separation (m) assuming `_data` kinematics are up to date."""
        held_obb = self._held_object_obb()
        return min(self._distance_to_obstacle(obs, held_obb) for obs in active)

    def _distance_to_obstacle(
        self,
        obs: ObstacleBox,
        held_obb: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> float:
        """Minimum separation (m) between all arm/held OBBs and a single `ObstacleBox`."""
        obs_rot = _rot_z(obs.yaw_rad)
        min_dist = min(
            _obb_separation_m(
                self._data.geom_xpos[box.geom_id] + self._data.geom_xmat[box.geom_id].reshape(3, 3) @ box.local_center,
                self._data.geom_xmat[box.geom_id].reshape(3, 3),
                box.half_extents,
                obs.center_world_m,
                obs_rot,
                obs.half_extents_m,
            )
            for box in self._geom_boxes
        )
        if held_obb is None:
            return float(min_dist)
        h_center, h_rot, h_half = held_obb
        return float(min(min_dist, _obb_separation_m(h_center, h_rot, h_half, obs.center_world_m, obs_rot, obs.half_extents_m)))

    def _held_object_obb(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """World-frame `(center, rot_3x3, half_extents)` of the currently grasped object, if any."""
        held = self._collision_scene.held_object
        if held is None:
            return None
        site = self._ids.tcp_site
        rot = self._data.site_xmat[site].reshape(3, 3)
        pinch_b = self._geom.gripper.held_pinch_point_b(2.0 * float(held.half_extents_m[0]))
        center = self._data.site_xpos[site] + rot @ pinch_b
        return center, rot, np.asarray(held.half_extents_m, dtype=float)

    def clearance_margin(self, q: np.ndarray) -> float:
        """Meters above the tighter of table clearance and active obstacle clearance (negative = violation)."""
        self._update_kinematics(q)
        if self._cfg.use_geom_clearance:
            table_margin = self._table_geom_distance() - self._cfg.table_clearance_m
        else:
            body_z = self._data.xpos[self._bodies, 2]
            lowest = float(min(body_z.min(), self._data.site_xpos[self._ids.tcp_site, 2]))
            table_margin = lowest - self._z_min
        active = self._collision_scene.active_obstacles()
        if not active:
            return table_margin
        obs_margin = self._obstacle_distance(active) - self._cfg.obstacle_clearance_m
        return float(min(table_margin, obs_margin))

    def check_command(self, q: np.ndarray) -> None:
        """Reject a commanded pose that violates table or active obstacle clearance."""
        self._update_kinematics(q)
        if self._cfg.use_geom_clearance:
            dist = self._table_geom_distance()
            if dist < self._cfg.table_clearance_m:
                raise SafetyAbort(
                    f"command geom clearance {dist:.4f} m below table clearance {self._cfg.table_clearance_m:.4f} m"
                )
        else:
            body_z = self._data.xpos[self._bodies, 2]
            z = float(min(body_z.min(), self._data.site_xpos[self._ids.tcp_site, 2]))
            if z < self._z_min:
                raise SafetyAbort(f"command reaches z={z:.3f} m, below table clearance {self._z_min:.3f} m")
        active = self._collision_scene.active_obstacles()
        if active:
            obs_dist = self._obstacle_distance(active)
            if obs_dist < self._cfg.obstacle_clearance_m:
                raise SafetyAbort(
                    f"command obstacle clearance {obs_dist:.4f} m below limit {self._cfg.obstacle_clearance_m:.4f} m"
                )

    def check_status(self, status: tuple[MotorStatus, ...]) -> None:
        """Abort (HARD) on an overheating or overloaded motor (NaN readings are ignored)."""
        for motor in status:
            if motor.temperature_c > self._cfg.max_temperature_c:
                raise SafetyAbort(
                    f"{motor.name} temperature {motor.temperature_c:.0f} C over limit",
                    severity=SafetyAbortSeverity.HARD,
                )
            if motor.load_fraction > self._cfg.max_load_fraction:
                raise SafetyAbort(
                    f"{motor.name} load {motor.load_fraction:.0%} over limit",
                    severity=SafetyAbortSeverity.HARD,
                )

    def record_timing(self, overran: bool) -> None:
        """Count consecutive control-loop overruns and abort at the configured limit."""
        self._consecutive_overruns = self._consecutive_overruns + 1 if overran else 0
        if self._consecutive_overruns >= self._cfg.max_consecutive_overruns:
            raise SafetyAbort(f"{self._consecutive_overruns} consecutive control-loop overruns")

    def reset_timing(self) -> None:
        """Clear consecutive control-loop overrun counter after an intentional pause."""
        self._consecutive_overruns = 0


def _build_geom_local_box(model: mujoco.MjModel, geom_id: int) -> _GeomLocalBox:
    """Compute tight local AABB `(center, half_extents)` for one MuJoCo geom."""
    if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh_id = int(model.geom_dataid[geom_id])
        start = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])
        verts = model.mesh_vert[start : start + count]
        lo = verts.min(axis=0)
        hi = verts.max(axis=0)
        return _GeomLocalBox(geom_id=geom_id, local_center=0.5 * (lo + hi), half_extents=0.5 * (hi - lo))
    return _GeomLocalBox(
        geom_id=geom_id,
        local_center=np.zeros(3, dtype=float),
        half_extents=np.asarray(model.geom_size[geom_id], dtype=float).copy(),
    )


def _rot_z(yaw_rad: float) -> np.ndarray:
    """3x3 rotation matrix around world +Z by `yaw_rad`."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _obb_separation_m(
    c1: np.ndarray,
    r1: np.ndarray,
    h1: np.ndarray,
    c2: np.ndarray,
    r2: np.ndarray,
    h2: np.ndarray,
) -> float:
    """Exact 15-axis SAT separation between two 3D OBBs (>0 separated, <=0 penetrating)."""
    d = c2 - c1
    axes1 = (r1[:, 0], r1[:, 1], r1[:, 2])
    axes2 = (r2[:, 0], r2[:, 1], r2[:, 2])
    face_gap = max(_axis_gap(axis, d, r1, h1, r2, h2) for axis in (*axes1, *axes2))
    cross_gap = _max_cross_axis_gap(axes1, axes2, d, r1, h1, r2, h2)
    return float(max(face_gap, cross_gap))


def _max_cross_axis_gap(
    axes1: tuple[np.ndarray, np.ndarray, np.ndarray],
    axes2: tuple[np.ndarray, np.ndarray, np.ndarray],
    d: np.ndarray,
    r1: np.ndarray,
    h1: np.ndarray,
    r2: np.ndarray,
    h2: np.ndarray,
) -> float:
    """Maximum separating gap over the 9 edge cross-product axes between two OBBs."""
    max_gap = -float("inf")
    for a1 in axes1:
        for a2 in axes2:
            cross = np.cross(a1, a2)
            norm = float(np.linalg.norm(cross))
            if norm > _EPS:
                max_gap = max(max_gap, _axis_gap(cross / norm, d, r1, h1, r2, h2))
    return max_gap


def _axis_gap(
    axis: np.ndarray,
    delta: np.ndarray,
    r1: np.ndarray,
    h1: np.ndarray,
    r2: np.ndarray,
    h2: np.ndarray,
) -> float:
    """Signed separation along unit `axis` between two OBBs."""
    dist = abs(float(np.dot(delta, axis)))
    proj1 = float(np.dot(np.abs(r1.T @ axis), h1))
    proj2 = float(np.dot(np.abs(r2.T @ axis), h2))
    return dist - (proj1 + proj2)
