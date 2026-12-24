"""TDD unit tests for Phase 0A 1-frame 3D visual sanity overlay helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.types import CollisionScene, HeldObjectSpec, ObstacleBox

cv2 = pytest.importorskip("cv2")

from rbe_501_so101.perception.overlay import (  # noqa: E402
    CameraProjection,
    draw_collision_scene,
    draw_frame_axes,
    render_geometry_sanity_overlay,
)


def _synthetic_projection() -> CameraProjection:
    """Downward-looking pinhole camera at world `[0, 0, 1.0]` observing the `z = 0.5` plane."""
    world_from_camera = Pose.of(np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, 1.0])
    intrinsic = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    distortion = np.zeros(5, dtype=float)
    return CameraProjection(world_from_camera=world_from_camera, intrinsic=intrinsic, distortion=distortion)


def test_draw_frame_axes_modifies_roi_and_handles_out_of_frame_points() -> None:
    """`draw_frame_axes` draws RGB triad pixels inside the projected ROI and never raises out-of-frame."""
    proj = _synthetic_projection()
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    origin = np.array([0.0, 0.0, 0.5], dtype=float)
    draw_frame_axes(canvas, proj, origin, np.eye(3, dtype=float), length_m=0.05)

    roi = canvas[150:330, 230:410]
    assert int(np.count_nonzero(roi)) > 50
    # Outside the projected ROI around image center, background stays untouched.
    assert int(np.count_nonzero(canvas[0:60, 0:60])) == 0

    # Behind-camera and far-offscreen origins must not raise.
    draw_frame_axes(canvas, proj, np.array([0.0, 0.0, 1.5]), np.eye(3, dtype=float), length_m=0.05)
    draw_frame_axes(canvas, proj, np.array([5.0, -5.0, 0.5]), np.eye(3, dtype=float), length_m=0.05)


def test_draw_collision_scene_draws_obstacles_and_held_box_and_respects_exemptions() -> None:
    """`draw_collision_scene` renders active obstacles + held object and skips exempted boxes."""
    proj = _synthetic_projection()
    half = np.full(3, 0.015, dtype=float)
    scene = CollisionScene(
        static_obstacles=(
            ObstacleBox("cube_0", np.array([0.0, 0.0, 0.5]), half, yaw_rad=0.2),
            ObstacleBox("cube_exempt", np.array([-0.15, 0.0, 0.5]), half, yaw_rad=0.0),
            ObstacleBox("cube_behind", np.array([0.0, 0.0, 2.0]), half, yaw_rad=0.0),
        ),
        held_object=HeldObjectSpec("cube_held", half),
        exempt_ids=frozenset({"cube_exempt"}),
    )
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_collision_scene(
        canvas,
        proj,
        scene,
        held_pose_world=(np.array([0.12, 0.0, 0.5]), np.eye(3, dtype=float)),
    )

    # Active obstacle near image center `(320, 240)` was drawn.
    assert int(np.count_nonzero(canvas[200:280, 280:360])) > 30
    # Held box projected near `(320 + 120, 240) = (440, 240)` was drawn.
    assert int(np.count_nonzero(canvas[200:280, 400:480])) > 30
    # Exempted box projected near `(320 - 150, 240) = (170, 240)` was NOT drawn.
    assert int(np.count_nonzero(canvas[200:280, 130:210])) == 0


def test_render_geometry_sanity_overlay_is_pure_and_writes_png(tmp_path: Path) -> None:
    """`render_geometry_sanity_overlay` leaves input RGB untouched, draws all elements, and saves PNG."""
    proj = _synthetic_projection()
    base_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    half = np.full(3, 0.0127, dtype=float)
    scene = CollisionScene(
        static_obstacles=(ObstacleBox("cube_0", np.array([-0.08, 0.0, 0.5]), half, yaw_rad=0.0),),
        held_object=HeldObjectSpec("cube_1", half),
    )
    tcp_origin = np.array([0.05, 0.0, 0.5], dtype=float)
    tcp_rot = np.eye(3, dtype=float)
    pick_pinch = tcp_origin + np.array([-0.0167, 0.0, 0.0], dtype=float)
    held_pinch = tcp_origin + np.array([-0.0147, 0.0, 0.0], dtype=float)
    out_png = tmp_path / "sanity_overlay.png"

    rendered = render_geometry_sanity_overlay(
        base_rgb,
        proj,
        tcp_origin,
        tcp_rot,
        pick_pinch_world=pick_pinch,
        held_pinch_world=held_pinch,
        scene=scene,
        out_path=out_png,
    )

    assert int(np.count_nonzero(base_rgb)) == 0
    assert rendered.shape == base_rgb.shape
    assert int(np.count_nonzero(rendered)) > 100
    assert out_png.is_file()
    loaded = cv2.imread(str(out_png))
    assert loaded is not None and loaded.shape == base_rgb.shape
