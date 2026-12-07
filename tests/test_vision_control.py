"""Initial camera pose must replace the simulator object pose before any motion."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from rbe_501_so101.envs.types import GraspState, ObjectState
from rbe_501_so101.legacy.perception.vision_control import InitialPoseFeedback


def test_feedback_never_uses_hidden_cube_position():
    """Poison hidden cube coordinates; only initial vision and hand displacement may propagate."""
    physical = GraspState(SimpleNamespace(qpos=np.zeros(6)), np.array([0., 0., .55]),
                          ObjectState(np.full(3, np.nan), .4875, .01), False)
    source = SimpleNamespace(grasp_state=lambda: physical)
    feedback = InitialPoseFeedback(source, np.array([.02, -.05, .4875]), .4875, lambda q: np.eye(3))
    np.testing.assert_allclose(feedback.grasp_state().obj.p_s, [.02, -.05, .4875])
    physical = replace(physical, grasped=True)
    feedback.grasp_state()
    physical = replace(physical, p_pinch=physical.p_pinch + [0, 0, .05])
    np.testing.assert_allclose(feedback.grasp_state().obj.p_s, [.02, -.05, .5375])
    physical = replace(physical, grasped=False, p_pinch=physical.p_pinch + [0, 0, .05])
    np.testing.assert_allclose(feedback.grasp_state().obj.p_s, [.02, -.05, .5375])


def test_missing_initial_tags_cannot_start_motion():
    """The measurement function fails before there is any control setup or robot command."""
    from rbe_501_so101.perception.localization import LocalizationError
    from scripts.perception.vision_sequence import stationary_estimate
    session = SimpleNamespace(camera=SimpleNamespace(capture=lambda: None),
                              detector=SimpleNamespace(detect=lambda frame, sizes: []), sizes={})
    with pytest.raises(LocalizationError, match="Missing essential"):
        stationary_estimate(session)
