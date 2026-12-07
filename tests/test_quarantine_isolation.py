"""TDD tests verifying PR 1 quarantine isolation and extracted active utilities."""

from __future__ import annotations

import ast
from collections import deque
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = PROJECT_ROOT / "src" / "rbe_501_so101"

ACTIVE_ENTRYPOINTS: tuple[Path, ...] = (
    PROJECT_ROOT / "scripts" / "train_real_pick_place.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "collect" / "run_physical_pick_place.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "collect" / "calibrate_gripper.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "collect" / "calibrate_camera.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "collect" / "sag_check.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "analyze" / "analyze_sag.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "collect" / "jog.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "collect" / "mirror_arm.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "collect" / "pose_check.py",
    PROJECT_ROOT / "scripts" / "sim2real" / "collect" / "generate_tags.py",
    PROJECT_ROOT / "scripts" / "perception" / "usb_camera.py",
    SRC_PKG / "envs" / "sim2real_replay.py",
)

QUARANTINED_OLD_PATHS: tuple[str, ...] = (
    "pick_place/env.py",
    "pick_place/torque.py",
    "envs/pick_place_env.py",
    "envs/pick_place_config.py",
    "envs/grasp_servo_backend.py",
    "control/aligned_pick_lift.py",
    "control/carry_place.py",
    "control/cartesian_descent.py",
    "control/contact_tracked_place.py",
    "control/gripper_closing.py",
    "control/guarded_pick_lift.py",
    "control/oracle_acquisition.py",
    "control/pick_place_stepper.py",
    "control/raised_approach.py",
    "control/scripted_pick_lift.py",
    "control/supported_place.py",
    "control/timed_oracle_acquisition.py",
    "control/tracked_place.py",
    "perception/vision_control.py",
    "perception/scene.py",
    "perception/session.py",
    "perception/workspace.py",
    "perception/observation.py",
    "perception/visualization.py",
    "rl/pick_place_training.py",
    "rl/cartesian_zero_training.py",
    "rl/calibrated_pick_lift.py",
    "rl/limited_lift_training.py",
    "rl/lift_residual_limits.py",
    "rl/pick_lift.py",
    "rl/pick_lift_cli.py",
    "rl/pick_lift_plots.py",
    "rl/residual.py",
    "rl/acceptance.py",
    "rl/robustness_report.py",
    "rl/cli.py",
    "rl/real_pick_place_obs.py",
    "hardware/sim_gate.py",
    "hardware/direction_errors.py",
    "hardware/figures.py",
    "hardware/trials.py",
)


def _parse_pkg_imports(path: Path) -> set[str]:
    """Return every `rbe_501_so101.*` module name imported by `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("rbe_501_so101"):
                    imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("rbe_501_so101"):
            imports.add(node.module)
            for alias in node.names:
                imports.add(f"{node.module}.{alias.name}")
    return imports


def _build_module_index() -> dict[str, Path]:
    """Map dotted module names under `src/rbe_501_so101` to their source files."""
    index: dict[str, Path] = {}
    for file_path in SRC_PKG.rglob("*.py"):
        rel = file_path.relative_to(PROJECT_ROOT / "src").with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        index[".".join(parts)] = file_path
    return index


def _resolve_imported_modules(path: Path, index: dict[str, Path]) -> set[str]:
    """Resolve raw import strings from `path` to concrete package module names."""
    resolved: set[str] = set()
    for candidate in _parse_pkg_imports(path):
        cur = candidate
        while cur:
            if cur in index:
                resolved.add(cur)
                break
            if "." not in cur:
                break
            cur = cur.rsplit(".", 1)[0]
    return resolved


def test_quarantined_modules_moved_under_legacy() -> None:
    """Quarantined legacy modules must live under `legacy/`, not active packages."""
    missing_in_legacy = [rel for rel in QUARANTINED_OLD_PATHS if not (SRC_PKG / "legacy" / rel).exists()]
    still_in_active = [rel for rel in QUARANTINED_OLD_PATHS if (SRC_PKG / rel).exists()]
    assert not missing_in_legacy, f"Expected in legacy/: {missing_in_legacy}"
    assert not still_in_active, f"Still present in active src/: {still_in_active}"


def test_active_entrypoints_never_import_legacy() -> None:
    """No module transitively reachable from active entrypoints may import `legacy`."""
    index = _build_module_index()
    visited: set[str] = set()
    queue: deque[tuple[str, list[str]]] = deque()
    for entry in ACTIVE_ENTRYPOINTS:
        assert entry.exists(), f"Missing active entrypoint: {entry}"
        for mod in _resolve_imported_modules(entry, index):
            if mod not in visited:
                visited.add(mod)
                queue.append((mod, [str(entry.relative_to(PROJECT_ROOT)), mod]))

    violations: list[str] = []
    while queue:
        mod, chain = queue.popleft()
        if mod == "rbe_501_so101.legacy" or mod.startswith("rbe_501_so101.legacy."):
            violations.append(" -> ".join(chain))
            continue
        for nxt in _resolve_imported_modules(index[mod], index):
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, [*chain, nxt]))

    assert not violations, "Active entrypoints reach quarantined legacy:\n" + "\n".join(violations)


def test_compensate_in_kinematics_gravity_bounds_and_clamps() -> None:
    """Extracted `compensate()` bounds gravity feedforward by both `maximum` and joint limits."""
    from rbe_501_so101.kinematics.gravity import compensate

    q = np.array([0.0, 0.5, -0.5, 0.95, 0.0])
    gravity = np.array([0.0, 2.0, -5.0, 1.0, 0.0])
    kp = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    limits = np.array([[-1.0, 1.0]] * 5)

    out = compensate(q, gravity, kp, limits, maximum=0.15)
    assert out == pytest.approx([0.0, 0.65, -0.65, 1.0, 0.0])


def test_plot_real_sag_in_hardware_sag_plots(tmp_path: Path) -> None:
    """Extracted `plot_real_sag()` writes a non-empty PNG for `analyze_sag.py`."""
    from rbe_501_so101.hardware.sag import JointComplianceFit
    from rbe_501_so101.hardware.sag_analysis import JointSagSummary, SagAnalysis
    from rbe_501_so101.hardware.sag_plots import plot_real_sag

    summary = JointSagSummary(
        joint="shoulder_lift",
        mean_sag_deg=1.2,
        max_abs_sag_deg=2.5,
        mean_abs_hysteresis_deg=0.8,
        mjcf_kp=17.8,
        fit=JointComplianceFit(
            joint="shoulder_lift",
            identifiable=True,
            n_samples=6,
            torque_span_nm=0.5,
            compliance_rad_per_nm=0.095,
            kp_nm_per_rad=10.5,
        ),
        friction_nm=None,
    )
    analysis = SagAnalysis(
        robot_id="test_bot",
        n_poses=3,
        joints=(summary,),
        headroom_warnings=(),
        residual_max_rad=0.1,
        warning_fraction=0.5,
        min_hysteresis_deg=0.5,
    )
    out_png = tmp_path / "sag.png"
    plot_real_sag(analysis, out_png)
    assert out_png.exists() and out_png.stat().st_size > 0


def test_perception_overlay_helpers_draw_without_legacy_import() -> None:
    """Extracted active overlay helpers draw text panels, tags, and cube markers cleanly."""
    from rbe_501_so101.perception.camera import CameraFrame
    from rbe_501_so101.perception.detection import Detection
    from rbe_501_so101.perception.geometry import Pose
    from rbe_501_so101.perception.localization import SceneEstimate
    from rbe_501_so101.perception.overlay import draw_cube_center, draw_tag, text_panel

    canvas = np.zeros((240, 320, 3), dtype=np.uint8)
    text_panel(canvas, ["Camera OK", "Tags: [0, 6]"], (10, 10))
    assert int(canvas.sum()) > 0

    k_mat = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    frame = CameraFrame(image=canvas, timestamp_s=0.0, intrinsic=k_mat, distortion=np.zeros(5))
    corners = np.array([[140.0, 100.0], [180.0, 100.0], [180.0, 140.0], [140.0, 140.0]])
    det = Detection(
        tag_id=1,
        corners=corners,
        camera_from_tag=Pose.of(np.eye(3), [0.0, 0.0, 0.5]),
        reprojection_px=0.4,
        timestamp_s=0.0,
        ambiguity_gap_px=10.0,
    )
    draw_tag(canvas, frame, det, size_m=0.02)

    est_front = SceneEstimate(
        base_from_cube=Pose.of(np.eye(3), [0.0, 0.0, 0.5]),
        base_from_destination=Pose.of(np.eye(3), [0.1, 0.0, 0.5]),
        base_from_camera=Pose.of(np.eye(3), [0.0, 0.0, 0.0]),
        cube_tag_ids=(1,),
        anchor_ids=(0, 6),
        timestamp_s=0.0,
    )
    draw_cube_center(canvas, frame, est_front)

    # Behind camera: safely ignored without error
    est_behind = SceneEstimate(
        base_from_cube=Pose.of(np.eye(3), [0.0, 0.0, -0.5]),
        base_from_destination=Pose.of(np.eye(3), [0.1, 0.0, 0.5]),
        base_from_camera=Pose.of(np.eye(3), [0.0, 0.0, 0.0]),
        cube_tag_ids=(1,),
        anchor_ids=(0, 6),
        timestamp_s=0.0,
    )
    before = canvas.copy()
    draw_cube_center(canvas, frame, est_behind)
    np.testing.assert_array_equal(canvas, before)
