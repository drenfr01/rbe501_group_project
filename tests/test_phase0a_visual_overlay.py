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


def _synthetic_projection(*, distortion: np.ndarray | None = None) -> CameraProjection:
    """Downward-looking pinhole camera at world `[0, 0, 1.0]` observing the `z = 0.5` plane."""
    world_from_camera = Pose.of(np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, 1.0])
    intrinsic = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    dist = np.zeros(5, dtype=float) if distortion is None else distortion
    return CameraProjection(world_from_camera=world_from_camera, intrinsic=intrinsic, distortion=dist)


def test_camera_projection_handles_empty_behind_camera_and_distortion() -> None:
    """`project_world` handles empty arrays, rejects behind/z=0/NaN points, and avoids distortion fold-back."""
    proj = _synthetic_projection(distortion=np.array([-0.25, 0.08, 0.0, 0.0, 0.0], dtype=float))

    empty_px, empty_valid = proj.project_world(np.empty((0, 3), dtype=float))
    assert empty_px.shape == (0, 2)
    assert empty_valid.shape == (0,)

    # Valid center point, behind camera, exactly at camera z=0, NaN, and extreme off-axis near camera plane.
    pts = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 1.5],
            [0.0, 0.0, 1.0],
            [np.nan, 0.0, 0.5],
            [10.0, 0.0, 0.999],
        ],
        dtype=float,
    )
    pixels, valid = proj.project_world(pts)
    assert pixels.shape == (5, 2)
    assert valid.tolist() == [True, False, False, False, False]
    np.testing.assert_allclose(pixels[0], [320.0, 240.0], atol=1e-6)


def test_draw_frame_axes_uses_rgb_channel_colors_and_handles_out_of_frame() -> None:
    """`draw_frame_axes` renders +X red, +Y green, +Z blue in RGB and never raises out-of-frame."""
    proj = _synthetic_projection()
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    # Tilt frame slightly so +Z projects visibly downward-left (+X -> right, +Y -> up, +Z -> down-left).
    rot = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 0.707]], dtype=float)
    origin = np.array([0.0, 0.0, 0.5], dtype=float)
    draw_frame_axes(canvas, proj, origin, rot, length_m=0.08)

    # +X axis lies to the right of (320, 240) at y=240: red dominates (R > G, B).
    x_patch = canvas[236:244, 345:375]
    assert int(x_patch[:, :, 0].max()) > 200
    assert int(x_patch[:, :, 0].max()) > int(x_patch[:, :, 2].max()) + 150

    # +Y axis lies above (320, 240) at x=320 (since camera Y = -world Y): green dominates (G > R, B).
    y_patch = canvas[185:215, 316:324]
    assert int(y_patch[:, :, 1].max()) > 200
    assert int(y_patch[:, :, 1].max()) > int(y_patch[:, :, 0].max()) + 150

    # +Z axis extends down-left from (320, 240): blue dominates (B > R, G).
    z_patch = canvas[255:295, 265:305]
    assert int(z_patch[:, :, 2].max()) > 200
    assert int(z_patch[:, :, 2].max()) > int(z_patch[:, :, 0].max()) + 150

    # Outside the projected ROI, background stays untouched.
    assert int(np.count_nonzero(canvas[0:60, 0:60])) == 0

    # Behind-camera and far-offscreen origins must not raise.
    draw_frame_axes(canvas, proj, np.array([0.0, 0.0, 1.5]), np.eye(3, dtype=float), length_m=0.05)
    draw_frame_axes(canvas, proj, np.array([5.0, -5.0, 0.5]), np.eye(3, dtype=float), length_m=0.05)


def test_offscreen_axis_segment_clipping_preserves_slope() -> None:
    """Clipping a steep offscreen segment preserves its exact 2D slope without axis-clamp bending."""
    proj = _synthetic_projection()
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    # Origin `(320, 240)`, +X along `[1.0, 0.2, 0.0]` at `length_m=500.0` -> `dx=+500_000, dy=-100_000` (slope -0.2).
    # True line at `x=620` (`dx=300`) crosses `y = 240 - 60 = 180`.
    rot = np.array([[1.0, 0.0, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    draw_frame_axes(canvas, proj, np.array([0.0, 0.0, 0.5]), rot, length_m=500.0)
    col_x = 620
    ys = np.nonzero(canvas[:, col_x, 0] > 200)[0]
    assert ys.size > 0
    assert np.all(np.abs(ys - 180) <= 2)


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

    assert int(np.count_nonzero(canvas[200:280, 280:360])) > 30
    assert int(np.count_nonzero(canvas[200:280, 400:480])) > 30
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
