"""TDD tests for global physical-environment configuration and shifted-table safety."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rbe_501_so101.config import (
    CONFIGS_DIR,
    DEFAULT_PHYSICAL_SETUP_FILE,
    SIM_CUBE_SIDE_M,
    SIM_TABLE_Z_WORLD_M,
    GripperConfig,
    HardwareConfig,
    PhysicalEnvironmentConfig,
    PinchIKConfig,
    SimConfig,
    resolve_project_path,
)
from rbe_501_so101.envs.grasp_model import build_grasp_model
from rbe_501_so101.envs.pick_lift_backend import MujocoPickLiftBackend
from rbe_501_so101.hardware.bus import FakeJointBus
from rbe_501_so101.hardware.clock import FakeClock
from rbe_501_so101.hardware.environment_config import (
    PhysicalEnvironmentRepository,
    PhysicalEnvironmentSource,
)
from rbe_501_so101.hardware.session import build_real_backend
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model, table_clearance_z
from rbe_501_so101.kinematics.pinch_ik import PinchIKSolver
from rbe_501_so101.safety.monitor import SafetyAbort, SafetyMonitor


def test_default_physical_env_config_matches_measured_setup_json() -> None:
    """Global defaults stay synchronized with configs/vision/physical_setup.json."""
    repo = PhysicalEnvironmentRepository(resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE))
    loaded = repo.load()
    default = PhysicalEnvironmentConfig()

    assert loaded.table_z_base_m == pytest.approx(default.table_z_base_m)
    assert loaded.cube_side_m == pytest.approx(default.cube_side_m)
    assert loaded.table_z_world_m == pytest.approx(0.48241)
    assert loaded.cube_rest_z_world_m == pytest.approx(0.49511)
    assert loaded.table_z_offset_m == pytest.approx(0.48241 - SIM_TABLE_Z_WORLD_M)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"table_z_base_m": float("nan")},
        {"cube_side_m": 0.0},
        {"manipulation_table_clearance_m": -0.001},
        {"reach_table_clearance_m": -0.01},
        {"abort_retreat_z_m": 0.0},
        {"camera_warmup_frames": 0},
    ],
)
def test_physical_env_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    """Invalid geometry or clearance bounds raise ValueError immediately."""
    with pytest.raises(ValueError):
        PhysicalEnvironmentConfig(**kwargs)


def test_physical_env_repository_implements_protocol_and_rejects_template() -> None:
    """Repository conforms to protocol and refuses unmeasured template files."""
    template = CONFIGS_DIR / "vision" / "physical_setup.template.json"
    repo = PhysicalEnvironmentRepository(template)
    assert isinstance(repo, PhysicalEnvironmentSource)
    with pytest.raises(ValueError):
        repo.load()


def test_physical_env_repository_loads_custom_survey(tmp_path: Path) -> None:
    """Custom verified setup JSON drives table height and cube dimensions."""
    record = json.loads((CONFIGS_DIR / "vision" / "physical_setup.json").read_text(encoding="utf-8"))
    record["table_z_base_m"] = 0.012
    record["cube_dimensions_m"] = [0.030, 0.030, 0.030]
    custom_path = tmp_path / "custom_setup.json"
    custom_path.write_text(json.dumps(record), encoding="utf-8")

    cfg = PhysicalEnvironmentRepository(custom_path).load()
    assert cfg.table_z_base_m == pytest.approx(0.012)
    assert cfg.table_z_world_m == pytest.approx(0.4775 + 0.012)
    assert cfg.cube_side_m == pytest.approx(0.030)
    assert cfg.cube_rest_z_world_m == pytest.approx(0.4775 + 0.012 + 0.015)


def test_load_sim_model_shifts_table_top_to_physical_height() -> None:
    """Optional SimConfig.table_z_world_m shifts table_top without altering default sim."""
    default_model = load_sim_model(SimConfig())
    assert table_clearance_z(default_model, SimConfig().table_top_geom, 0.0) == pytest.approx(SIM_TABLE_Z_WORLD_M)

    phys = PhysicalEnvironmentConfig()
    shifted_sim = phys.sim_config()
    shifted_model = load_sim_model(shifted_sim)
    assert table_clearance_z(shifted_model, shifted_sim.table_top_geom, 0.0) == pytest.approx(phys.table_z_world_m)


def test_grasp_model_and_backend_use_physical_table_and_cube_size() -> None:
    """Grasp backend propagates physical table height and 1-inch cube size into rest_z."""
    phys = PhysicalEnvironmentConfig()
    backend = MujocoPickLiftBackend(
        sim_cfg=phys.sim_config(parked_bodies=()),
        object_cfg=phys.object_config(),
    )
    assert backend.rest_z == pytest.approx(phys.cube_rest_z_world_m)
    cube_geom_id = backend.model.geom(phys.object_config().geom).id
    np.testing.assert_allclose(backend.model.geom_size[cube_geom_id], [phys.cube_side_m / 2] * 3)
    assert phys.cube_side_m != pytest.approx(SIM_CUBE_SIDE_M)


def test_safety_monitor_reach_blocks_grasp_but_manipulation_mode_permits_safe_grasp() -> None:
    """Geom-clearance manipulation mode allows valid physical grasps while rejecting desk hits."""
    phys = PhysicalEnvironmentConfig()
    sim_cfg = phys.sim_config(parked_bodies=())
    gripper_cfg = GripperConfig()
    obj_cfg = phys.object_config()
    model = build_grasp_model(sim_cfg, gripper_cfg, obj_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    solver = PinchIKSolver(model, ids, PinchIKConfig(), np.asarray(gripper_cfg.pinch_point_b(obj_cfg.side_m)))

    q_init = np.deg2rad((*sim_cfg.initial_deg[:-1], gripper_cfg.open_deg))
    grasp_goal = np.array([0.02, 0.0, phys.cube_rest_z_world_m])
    grasp_res = solver.solve(grasp_goal, q_init, top_down=True)
    assert grasp_res.converged()

    reach_safety = SafetyMonitor(model, ids, sim_cfg, phys.safety_config(manipulation=False))
    with pytest.raises(SafetyAbort, match="table"):
        reach_safety.check_command(grasp_res.q)

    manip_safety = SafetyMonitor(model, ids, sim_cfg, phys.safety_config(manipulation=True))
    manip_safety.check_command(grasp_res.q)
    assert manip_safety.clearance_margin(grasp_res.q) >= 0.0

    too_low_goal = np.array([0.02, 0.0, phys.table_z_world_m + 0.002])
    low_res = solver.solve(too_low_goal, grasp_res.q, top_down=True)
    assert low_res.converged()
    with pytest.raises(SafetyAbort, match="table"):
        manip_safety.check_command(low_res.q)


def test_build_real_backend_applies_physical_table_height_to_safety_monitor() -> None:
    """Real backend factory passes shifted physical table Z into SafetyMonitor."""
    phys = PhysicalEnvironmentConfig()
    sim_cfg = phys.sim_config()
    safety_cfg = phys.safety_config(manipulation=False)
    bus = FakeJointBus(sim_cfg.joints)
    backend = build_real_backend(bus, FakeClock(), HardwareConfig(), sim_cfg, safety_cfg)

    expected_floor = phys.table_z_world_m + phys.reach_table_clearance_m
    assert backend._safety.lowest_point_z(np.deg2rad(sim_cfg.initial_deg)) - backend._safety.clearance_margin(
        np.deg2rad(sim_cfg.initial_deg)
    ) == pytest.approx(expected_floor)
