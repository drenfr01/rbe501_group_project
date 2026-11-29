"""Tests for live-camera-driven MuJoCo pick-and-place runner."""

from __future__ import annotations

import numpy as np
import pytest

from rbe_501_so101.perception.geometry import Pose
from scripts.perception.live_sim_pick_place import LiveSimConfig, LiveSimResult, run_live_pose_simulation


def test_live_sim_config_validates_positive_carry_tolerance() -> None:
    """Carry tolerance must be positive."""
    with pytest.raises(ValueError, match="carry_tolerance_m"):
        LiveSimConfig(carry_tolerance_m=0.0)


def test_run_live_pose_simulation_completes_wide_sweep_transfer() -> None:
    """Wide-sweep transfer from right-of-ID7 to left-of-ID7 succeeds within 10 mm."""
    base_from_cube = Pose.euler_z(np.deg2rad(-91.5), np.array([0.2262, -0.1047, 0.0176]))
    base_from_dest = Pose.euler_z(np.deg2rad(-88.2), np.array([0.2021, 0.0786, 0.0176]))

    result = run_live_pose_simulation(base_from_cube, base_from_dest, LiveSimConfig(carry_tolerance_m=0.005))

    assert isinstance(result, LiveSimResult)
    assert result.success is True
    assert result.true_xy_error_mm < 10.0
    assert result.table_contact_steps == 0
    assert result.warning is False
    assert len(result.qpos_trajectory) == result.steps
