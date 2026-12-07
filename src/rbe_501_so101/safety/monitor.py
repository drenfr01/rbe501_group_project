"""Geometric, telemetry, and live collision-scene safety monitor (Layer 2)."""

from __future__ import annotations

from typing import Self

import mujoco
import numpy as np

from rbe_501_so101.core.config import SimConfig
from rbe_501_so101.core.types import (
    CollisionScene,
    MotorStatus,
    SafetyAbort,
    SafetyAbortSeverity,
)
from rbe_501_so101.kinematics.model_indices import ModelIndices, descendant_body_ids, table_clearance_z
from rbe_501_so101.safety.config import SafetyConfig

__all__ = ["SafetyAbort", "SafetyAbortSeverity", "SafetyMonitor"]


class SafetyMonitor:
    """Stateful geometric and motor-telemetry safety checks for one session.

    Implements both `core.protocols.SafetyChecker` and `core.protocols.CollisionScenePort`.
    """

    def __init__(self, model: mujoco.MjModel, ids: ModelIndices, sim_cfg: SimConfig, cfg: SafetyConfig) -> None:
        self._model = model
        self._ids = ids
        self._cfg = cfg
        self._data = mujoco.MjData(model)
        body_ids = descendant_body_ids(model, cfg.clearance_root_body)
        self._bodies = np.array(sorted(body_ids))
        self._table_geom = model.geom(sim_cfg.table_top_geom).id
        self._geoms = tuple(
            g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in body_ids and self._collides_with_table(g)
        )
        self._z_min = table_clearance_z(model, sim_cfg.table_top_geom, cfg.table_clearance_m)
        self._consecutive_overruns = 0
        self._collision_scene = CollisionScene()

    @classmethod
    def from_model(cls, model: mujoco.MjModel, sim_cfg: SimConfig, cfg: SafetyConfig = SafetyConfig()) -> Self:
        """Build a monitor sharing an existing model while keeping its own `MjData`."""
        return cls(model, ModelIndices.from_model(model, sim_cfg), sim_cfg, cfg)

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

    def lowest_point_z(self, q: np.ndarray) -> float:
        """Lowest monitored world Z (m) for a full joint vector."""
        self._data.qpos[self._ids.qpos_adr] = q
        mujoco.mj_kinematics(self._model, self._data)
        body_z = self._data.xpos[self._bodies, 2]
        return float(min(body_z.min(), self._data.site_xpos[self._ids.tcp_site, 2]))

    def geom_clearance_m(self, q: np.ndarray) -> float:
        """Minimum distance (m) from collidable monitored arm/finger geoms to the table."""
        self._data.qpos[self._ids.qpos_adr] = q
        mujoco.mj_kinematics(self._model, self._data)
        search = self._cfg.distance_search_m
        return float(
            min(
                (mujoco.mj_geomDistance(self._model, self._data, g, self._table_geom, search, None) for g in self._geoms),
                default=search,
            )
        )

    def clearance_margin(self, q: np.ndarray) -> float:
        """Meters above the configured table clearance (negative means violation)."""
        if self._cfg.use_geom_clearance:
            return self.geom_clearance_m(q) - self._cfg.table_clearance_m
        return self.lowest_point_z(q) - self._z_min

    def check_command(self, q: np.ndarray) -> None:
        """Reject a commanded pose that violates table clearance."""
        if self._cfg.use_geom_clearance:
            dist = self.geom_clearance_m(q)
            if dist < self._cfg.table_clearance_m:
                raise SafetyAbort(
                    f"command geom clearance {dist:.4f} m below table clearance {self._cfg.table_clearance_m:.4f} m"
                )
            return
        z = self.lowest_point_z(q)
        if z < self._z_min:
            raise SafetyAbort(f"command reaches z={z:.3f} m, below table clearance {self._z_min:.3f} m")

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
