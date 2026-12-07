"""Rendered-image and physics-preservation regressions for explicitly enabled vision."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

pytest.importorskip("cv2")

from rbe_501_so101.config import SimConfig
from rbe_501_so101.envs.pick_lift_backend import MujocoPickLiftBackend
from rbe_501_so101.legacy.perception.scene import SceneConfig, write_scene
from rbe_501_so101.perception.camera import CameraConfig, MujocoCamera
from rbe_501_so101.perception.detection import TagDetector


def test_camera_convention_maps_forward_to_look_at(tmp_path):
    """Camera CV +Z must aim at look-at and CV +Y point opposite image-up."""
    from rbe_501_so101.legacy.perception.scene import opencv_camera_pose
    cfg = SceneConfig()
    model = mujoco.MjModel.from_xml_path(str(write_scene(tmp_path, cfg)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pose = opencv_camera_pose(model, data, cfg.camera.name)
    target = pose.inverse().matrix @ np.array([*cfg.look_at_m, 1.])
    np.testing.assert_allclose(target[:2], 0., atol=1e-12)
    assert target[2] > 0
    assert np.linalg.det(pose.matrix[:3, :3]) == pytest.approx(1.)


@pytest.mark.parametrize("top_only", [False, True])
def test_stickers_do_not_change_physics(tmp_path, top_only):
    """No new mass, inertia, friction, contacts, generalized coordinates or actuator gains."""
    cfg = SimConfig(parked_bodies=())
    path = write_scene(tmp_path, SceneConfig(top_tag_only=top_only))
    original = MujocoPickLiftBackend(cfg)
    decorated = MujocoPickLiftBackend(replace(cfg, model_path=path))
    try:
        for key in ("body_mass", "body_inertia", "jnt_range", "actuator_gainprm", "actuator_biasprm"):
            np.testing.assert_array_equal(getattr(original.model, key), getattr(decorated.model, key))
        for geom in ("cube_geom", "fixed_finger_pad", "moving_finger_pad"):
            a, b = original.model.geom(geom).id, decorated.model.geom(geom).id
            np.testing.assert_array_equal(original.model.geom_friction[a], decorated.model.geom_friction[b])
        assert original.model.nq == decorated.model.nq
        ids_present = {decorated.model.geom(g).name for g in range(decorated.model.ngeom)}
        assert ("vision_tag_2" not in ids_present) == top_only
        for geom in range(decorated.model.ngeom):
            if (decorated.model.geom(geom).name or "").startswith("vision_tag"):
                assert decorated.model.geom_contype[geom] == decorated.model.geom_conaffinity[geom] == 0
        for _ in range(100):
            mujoco.mj_step(original.model, original.data)
            mujoco.mj_step(decorated.model, decorated.data)
        np.testing.assert_array_equal(original.data.qpos, decorated.data.qpos)
    finally:
        original.close()
        decorated.close()


def test_rendered_pixels_detect_anchors_cube_destination(tmp_path):
    """Actual rendered RGB reaches the detector; no injected synthetic detections."""
    cfg = SceneConfig(camera=CameraConfig(width=1920, height=1080))
    path = write_scene(tmp_path, cfg)
    backend = MujocoPickLiftBackend(replace(SimConfig(), model_path=path, parked_bodies=()))
    camera = MujocoCamera(backend.model, backend.data, cfg.camera)
    try:
        backend.place_object(np.array([.02, -.04, backend.rest_z]), 0., .01)
        frame = camera.capture()
        detections = TagDetector().detect(frame, {0: .05, 7: .05, **{i: .02 for i in range(1, 6)}})
        assert {0, 1, 7} <= {d.tag_id for d in detections}
        assert frame.resolution == (1920, 1080)
        assert frame.image.dtype == np.uint8
    finally:
        camera.close()
        backend.close()
