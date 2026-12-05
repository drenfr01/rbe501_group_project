"""TDD tests for `rbe_501_so101.planning` (paths, time-scaling, and PhysicalTrajectoryPlanner)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rbe_501_so101.config import (
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    SIM_PAN_AXIS_XY,
)
from rbe_501_so101.envs.types import JointLimits
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.planning import (
    LinearTimeScaler,
    MinimumJerkTimeScaler,
    PhysicalTrajectoryPlanner,
    PlanningError,
    TimeScaler,
    TrapezoidalTimeScaler,
    base_to_world_rest,
    cylindrical_arc_points,
    resample_joint_trajectory,
    validate_workspace_point,
)


def test_minimum_jerk_time_scaler_has_zero_endpoint_velocity_and_is_monotone() -> None:
    """Quintic minimum-jerk `s(tau)` starts at 0, ends at 1, is monotone, and eases in/out smoothly."""
    scaler = MinimumJerkTimeScaler()
    assert isinstance(scaler, TimeScaler)
    assert math.isclose(scaler.scale(0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(scaler.scale(0.5), 0.5, abs_tol=1e-12)
    assert math.isclose(scaler.scale(1.0), 1.0, abs_tol=1e-12)
    assert math.isclose(scaler.speed_factor(0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(scaler.speed_factor(1.0), 0.0, abs_tol=1e-12)
    assert scaler.peak_speed_factor == pytest.approx(1.875)

    taus = np.linspace(0.0, 1.0, 51)
    vals = [scaler.scale(float(t)) for t in taus]
    assert all(b >= a - 1e-12 for a, b in zip(vals[:-1], vals[1:], strict=True))


def test_trapezoidal_time_scaler_ramps_cruises_and_decelerates() -> None:
    """Trapezoidal profile accelerates cleanly, holds constant cruise speed, and stops at 0."""
    scaler = TrapezoidalTimeScaler(accel_fraction=0.25)
    assert isinstance(scaler, TimeScaler)
    assert math.isclose(scaler.scale(0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(scaler.scale(0.5), 0.5, abs_tol=1e-12)
    assert math.isclose(scaler.scale(1.0), 1.0, abs_tol=1e-12)
    assert math.isclose(scaler.speed_factor(0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(scaler.speed_factor(1.0), 0.0, abs_tol=1e-12)
    assert math.isclose(scaler.speed_factor(0.5), scaler.peak_speed_factor, abs_tol=1e-9)

    with pytest.raises(ValueError):
        TrapezoidalTimeScaler(accel_fraction=0.6)


def test_resample_joint_trajectory_respects_max_step_and_eases_endpoints() -> None:
    """Time-scaled resampling keeps every joint step `<= max_joint_step_rad` and eases start/end."""
    raw = (
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5]),
        np.array([0.3, -0.1, 0.1, 0.0, 0.0, 0.5]),
        np.array([0.6, -0.2, 0.2, 0.0, 0.0, 0.5]),
    )
    max_step = 0.02
    scaled = resample_joint_trajectory(raw, max_joint_step_rad=max_step, scaler=MinimumJerkTimeScaler())
    assert np.allclose(scaled[0], raw[0], atol=1e-9)
    assert np.allclose(scaled[-1], raw[-1], atol=1e-9)

    steps = [float(np.max(np.abs(b[:5] - a[:5]))) for a, b in zip(scaled[:-1], scaled[1:], strict=True)]
    assert max(steps) <= max_step + 1e-6
    # Minimum-jerk easing: first and last steps are strictly smaller than peak mid-trajectory step.
    assert steps[0] < 0.25 * max(steps)
    assert steps[-1] < 0.25 * max(steps)

    # Linear scaler produces uniform step sizes.
    lin = resample_joint_trajectory(raw, max_joint_step_rad=max_step, scaler=LinearTimeScaler())
    lin_steps = [float(np.max(np.abs(b[:5] - a[:5]))) for a, b in zip(lin[:-1], lin[1:], strict=True)]
    assert max(lin_steps) - min(lin_steps) < 1e-6


def test_base_to_world_rest_uses_measured_physical_table_height() -> None:
    """Converted world Z must use physical `cube_rest_z_world_m` (0.49511 m), never sim 0.4875 m."""
    env_cfg = PhysicalEnvironmentConfig()
    base_pose = Pose.euler_z(0.25, [0.22618, -0.10467, 0.01761])
    world_xyz = base_to_world_rest(base_pose, env_cfg)
    assert math.isclose(world_xyz[0], env_cfg.robot_mount_pos_m[0] + 0.22618, abs_tol=1e-6)
    assert math.isclose(world_xyz[1], env_cfg.robot_mount_pos_m[1] - 0.10467, abs_tol=1e-6)
    assert math.isclose(world_xyz[2], env_cfg.cube_rest_z_world_m, abs_tol=1e-6)
    assert world_xyz[2] > 0.494


def test_validate_workspace_point_accepts_widened_desk_and_rejects_out_of_bounds() -> None:
    """Enforce `r in [120, 300] mm` and `|azimuth| <= 60 deg` around `shoulder_pan`."""
    cfg = PhysicalPickPlaceConfig()
    env_cfg = PhysicalEnvironmentConfig()
    pan = np.array(SIM_PAN_AXIS_XY)

    valid_pickup = base_to_world_rest(Pose.euler_z(0.0, [0.22618, -0.10467, 0.01761]), env_cfg)
    valid_dest = base_to_world_rest(Pose.euler_z(0.0, [0.20212, 0.07857, 0.01761]), env_cfg)
    near_inner = np.array([pan[0] + 0.122, pan[1], env_cfg.cube_rest_z_world_m])
    near_outer = np.array([pan[0] + 0.295, pan[1], env_cfg.cube_rest_z_world_m])
    wide_az = np.array(
        [pan[0] + 0.18 * math.cos(math.radians(55.0)), pan[1] + 0.18 * math.sin(math.radians(55.0)), env_cfg.cube_rest_z_world_m]
    )
    for pt in (valid_pickup, valid_dest, near_inner, near_outer, wide_az):
        validate_workspace_point(pt, pan, cfg)

    too_close = np.array([pan[0] + 0.110, pan[1], env_cfg.cube_rest_z_world_m])
    with pytest.raises(PlanningError, match="radius"):
        validate_workspace_point(too_close, pan, cfg)

    too_far = np.array([pan[0] + 0.315, pan[1], env_cfg.cube_rest_z_world_m])
    with pytest.raises(PlanningError, match="radius"):
        validate_workspace_point(too_far, pan, cfg)

    az = math.radians(65.0)
    too_wide = np.array([pan[0] + 0.18 * math.cos(az), pan[1] + 0.18 * math.sin(az), env_cfg.cube_rest_z_world_m])
    with pytest.raises(PlanningError, match="azimuth"):
        validate_workspace_point(too_wide, pan, cfg)


def test_planner_reaches_widened_inner_outer_and_azimuth_workspace() -> None:
    """Default config reaches r=120..295 mm (including rotated cubes) and azimuth=+/-55 deg safely."""
    env_cfg = PhysicalEnvironmentConfig()
    cfg = PhysicalPickPlaceConfig()
    planner = PhysicalTrajectoryPlanner.from_environment(env_cfg, cfg)
    pan_base_x = SIM_PAN_AXIS_XY[0] - env_cfg.robot_mount_pos_m[0]
    dest_base = Pose.euler_z(0.0, [0.20212, 0.07857, 0.01761])
    q_start = np.deg2rad(cfg.observation_deg)

    for radius_m, az_deg, yaw_deg in ((0.120, 0.0, 0.0), (0.273, -15.0, 35.0), (0.295, -55.0, 45.0), (0.180, 55.0, 0.0)):
        az = math.radians(az_deg)
        cube_base = Pose.euler_z(
            math.radians(yaw_deg), [pan_base_x + radius_m * math.cos(az), radius_m * math.sin(az), 0.01761]
        )
        plan = planner.plan_full(cube_base, dest_base, q_start, open_rad=math.radians(30.0), grasp_rad=math.radians(0.0))
        assert plan.min_clearance_m >= env_cfg.manipulation_table_clearance_m


def test_cylindrical_arc_stays_inside_radial_bounds_on_wide_sweep() -> None:
    """A 75 deg carry at r = 148 mm dips below 140 mm on a chord, but stays >= 148 mm on an arc."""
    pan = np.array(SIM_PAN_AXIS_XY)
    z = 0.55
    r = 0.148
    start = np.array([pan[0] + r * math.cos(math.radians(-37.5)), pan[1] + r * math.sin(math.radians(-37.5)), z])
    end = np.array([pan[0] + r * math.cos(math.radians(37.5)), pan[1] + r * math.sin(math.radians(37.5)), z])

    chord_mid_r = float(np.linalg.norm(0.5 * (start[:2] + end[:2]) - pan))
    assert chord_mid_r < 0.140

    arc = cylindrical_arc_points(start, end, pan, step_m=0.005)
    assert len(arc) >= 10
    radii = [float(np.linalg.norm(pt[:2] - pan)) for pt in arc]
    assert min(radii) >= r - 1e-6
    assert np.allclose(arc[0], start, atol=1e-9)
    assert np.allclose(arc[-1], end, atol=1e-9)


def test_planner_builds_time_scaled_safe_wide_sweep_plan_for_real_desk_poses() -> None:
    """Planner solves real 2026-11-29 55-deg transfer with minimum-jerk time-scaling and clearance."""
    env_cfg = PhysicalEnvironmentConfig()
    cfg = PhysicalPickPlaceConfig()
    planner = PhysicalTrajectoryPlanner.from_environment(env_cfg, cfg)

    cube_base = Pose.euler_z(math.radians(-91.5), [0.22618, -0.10467, 0.01761])
    dest_base = Pose.euler_z(0.0, [0.20212, 0.07857, 0.01761])
    q_start = np.deg2rad(cfg.observation_deg)

    plan = planner.plan_full(cube_base, dest_base, q_start, open_rad=math.radians(45.0), grasp_rad=math.radians(10.0))

    assert plan.min_clearance_m >= env_cfg.manipulation_table_clearance_m
    assert len(plan.carry.waypoints_q) >= 10

    # Time-scaled carry steps obey `arm_rate_rad` and ease smoothly at start/end.
    carry_steps = [
        float(np.max(np.abs(b[:5] - a[:5])))
        for a, b in zip(plan.carry.waypoints_q[:-1], plan.carry.waypoints_q[1:], strict=True)
    ]
    assert max(carry_steps) <= cfg.arm_rate_rad + 1e-4
    assert carry_steps[0] < 0.5 * max(carry_steps)
    assert carry_steps[-1] < 0.5 * max(carry_steps)

    # Descend FK ends within IK tolerance (1 mm) of physical cube rest Z, and hover is +6 cm above it.
    assert math.isclose(plan.hover_cube.waypoints_xyz[-1][2], env_cfg.cube_rest_z_world_m + cfg.hover_height_m, abs_tol=1e-3)
    assert math.isclose(plan.descend.waypoints_xyz[-1][2], env_cfg.cube_rest_z_world_m + cfg.grasp_z_offset_m, abs_tol=1e-3)


def test_planner_rejects_pose_below_shifted_physical_table() -> None:
    """Asking the planner to descend below the physical tabletop must fail up-front clearance verification."""
    env_cfg = PhysicalEnvironmentConfig()
    cfg = PhysicalPickPlaceConfig(grasp_z_offset_m=-0.040)
    planner = PhysicalTrajectoryPlanner.from_environment(env_cfg, cfg)

    cube_base = Pose.euler_z(0.0, [0.20, -0.05, 0.01761])
    dest_base = Pose.euler_z(0.0, [0.20, 0.05, 0.01761])
    with pytest.raises(PlanningError):
        planner.plan_full(cube_base, dest_base, np.deg2rad(cfg.observation_deg), open_rad=0.7, grasp_rad=0.2)


def test_planner_respects_backend_joint_limits_and_fails_fast_when_clipped() -> None:
    """Planner must honor supplied `joint_limits` rather than planning unreachable waypoints."""
    env_cfg = PhysicalEnvironmentConfig()
    cfg = PhysicalPickPlaceConfig()
    tight_limits = JointLimits(
        lower=np.deg2rad([-90.0, -90.0, -90.0, -45.0, -140.0]),
        upper=np.deg2rad([90.0, 80.0, 80.0, 45.0, 140.0]),
    )
    planner = PhysicalTrajectoryPlanner.from_environment(
        env_cfg, cfg, calibration_path=None, joint_limits=tight_limits
    )
    cube_base = Pose.euler_z(0.0, [0.22618, -0.10467, 0.01761])
    dest_base = Pose.euler_z(0.0, [0.20212, 0.07857, 0.01761])
    with pytest.raises(PlanningError, match="IK failed"):
        planner.plan_full(cube_base, dest_base, np.deg2rad(cfg.observation_deg), open_rad=0.7, grasp_rad=0.2)
