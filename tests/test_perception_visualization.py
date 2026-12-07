"""Overlay changes must never alter image measurements or scene geometry."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from scripts.perception import camera_demo
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import SceneEstimate
from rbe_501_so101.legacy.perception import visualization as viz


def setup_overlay():
    """Simple downward camera with a visible, known cube center."""
    camera = Pose.of(np.diag([1., -1., -1.]), [0, 0, 1.])
    estimate = SceneEstimate(Pose.euler_z(0, [0, 0, .5]), Pose.euler_z(0, [.1, 0, .5]), camera, (1,), (0,), 0.)
    frame = CameraFrame(np.zeros((480, 640, 3), np.uint8), 0.,
                        np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]]), np.zeros(5))
    return frame, estimate


def test_cli_workspace_overlay_is_opt_in():
    """Restricted sampling does not implicitly enable the workspace drawing."""
    cli = camera_demo.viewer_parser()
    args = cli.parse_args(["--out", "unused", "--restricted-workspace"])
    assert not args.show_workspace
    assert cli.parse_args(["--out", "unused", "--show-workspace"]).show_workspace


def test_default_overlay_marks_center_without_workspace(monkeypatch):
    """Project estimated center into a yellow crosshair and leave input pixels untouched."""
    frame, estimate = setup_overlay()
    monkeypatch.setattr(viz, "draw_workspace", lambda *a, **kw: pytest.fail("Workspace should be hidden"))
    output = viz.annotate(frame, [], estimate, {}, Pose.euler_z(0, [0, 0, 0]), .01)
    np.testing.assert_array_equal(output[240, 320], viz.CUBE_CENTER_COLOR)
    assert not np.any(frame.image)


@pytest.mark.parametrize("center_height", [.4875, .8])
def test_workspace_uses_explicit_table_height(monkeypatch, center_height):
    """Changing cube-center height must not move the table-region projection."""
    frame, estimate = setup_overlay()
    captured = []
    original = cv2.projectPoints
    def capture(points, *args, **kwargs):
        """Observe only the 64 workspace perimeter vertices."""
        captured.append(np.asarray(points).copy())
        return original(points, *args, **kwargs)
    monkeypatch.setattr(viz.cv2, "projectPoints", capture)
    from rbe_501_so101.legacy.perception.workspace import WorkspaceConfig
    cfg = WorkspaceConfig(center_z_m=center_height)
    viz.draw_workspace(frame.image.copy(), frame, estimate, Pose.euler_z(0, [0, 0, 0]),
                       table_z_m=.42, workspace=cfg)
    np.testing.assert_allclose(captured[0][:, 2], .42)
