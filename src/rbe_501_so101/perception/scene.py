"""Opt-in visual-only scene decoration; source MJCF and physical parameters stay intact."""

from dataclasses import dataclass, field
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from rbe_501_so101.config import SIM_CUBE_SIDE_M, SIM_ROBOT_MOUNT_POS_M, SIM_TABLE_Z_WORLD_M, SimConfig
from rbe_501_so101.perception.camera import CameraConfig, look_at
from rbe_501_so101.perception.detection import WHITE_BORDER_RATIO, tag_image
from rbe_501_so101.perception.geometry import Pose, TagSpec, cube_tags
from rbe_501_so101.perception.localization import LocalizationConfig

STICKER_OFFSET_M = .00001


def numbers(value) -> str:
    """Serialize numeric vectors without Python-specific formatting."""
    return " ".join(str(float(v)) for v in np.asarray(value).ravel())


@dataclass(frozen=True)
class SceneConfig:
    """Known placeholder installation geometry in MuJoCo world coordinates."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    look_at_m: tuple[float, float, float] = (.02, 0., .475)
    camera_position_m: tuple[float, float, float] | None = None
    anchor_a_xy: tuple[float, float] = (-.08, -.15)
    anchor_b_xy: tuple[float, float] = (.14, .13)
    second_anchor: bool = False
    destination_xy: tuple[float, float] = (.04, -.02)
    destination_offset_m: tuple[float, float, float] = (0., .100, SIM_CUBE_SIDE_M / 2)
    table_z: float = SIM_TABLE_Z_WORLD_M
    cube_side_m: float = SIM_CUBE_SIDE_M
    gripper_tag: bool = False
    top_tag_only: bool = False
    base_position_m: tuple[float, float, float] = SIM_ROBOT_MOUNT_POS_M

    @property
    def surveyed_world_from_base(self) -> Pose:
        """Configured mounting survey, not a live simulator pose measurement."""
        return Pose.euler_z(0., self.base_position_m)

    @property
    def camera_position(self) -> np.ndarray:
        """Place the camera robot-right, preserving the requested horizontal distance."""
        if self.camera_position_m is not None:
            return np.array(self.camera_position_m)
        cfg = self.camera
        dy = -np.sqrt(cfg.horizontal_distance_m**2 - cfg.offset_x_m**2)
        return np.array(self.look_at_m) + [cfg.offset_x_m, dy, cfg.height_m]

    def table_tags(self) -> tuple[TagSpec, ...]:
        """Destination marker sits beside the target; sticker thickness is negligible."""
        offset = np.array(self.destination_offset_m)
        marker = np.array([*self.destination_xy, self.table_z + self.cube_side_m / 2]) - offset
        tags = [TagSpec(0, .050, Pose.euler_z(0, [*self.anchor_a_xy, self.table_z])),
                TagSpec(7, .050, Pose.euler_z(0, marker))]
        if self.second_anchor:
            tags.append(TagSpec(6, .050, Pose.euler_z(0, [*self.anchor_b_xy, self.table_z])))
        return tuple(tags)

    def localization(self, world_from_base: Pose) -> LocalizationConfig:
        """Use surveyed anchor mounts, not the simulated camera pose, for calibration."""
        anchors = {tag.tag_id: world_from_base.inverse() @ tag.parent_from_tag
                   for tag in self.table_tags() if tag.tag_id in (0, 6)}
        return LocalizationConfig(anchors, self.cube_side_m, destination_offset_m=self.destination_offset_m)


def add_tag(parent: ET.Element, assets: ET.Element, tag: TagSpec, folder: Path) -> None:
    """Attach a finite, massless, noncolliding thin sticker box to its rigid parent."""
    name = f"vision_tag_{tag.tag_id}"
    path = folder / f"tag_{tag.tag_id}.png"
    if not cv2.imwrite(str(path), tag_image(tag.tag_id)):
        raise OSError(f"Cannot write {path}")
    ET.SubElement(assets, "texture", name=name, type="2d", file=str(path))
    ET.SubElement(assets, "material", name=name, texture=name, texrepeat="1 1",
                  texuniform="false", emission="1", specular="0", reflectance="0")
    rotation = tag.parent_from_tag.matrix[:3, :3]
    position = tag.parent_from_tag.position + rotation[:, 2] * STICKER_OFFSET_M
    half = tag.black_size_m * WHITE_BORDER_RATIO / 2
    ET.SubElement(parent, "geom", name=name, type="box", pos=numbers(position),
                  xyaxes=numbers(rotation[:, :2].T), size=numbers([half, half, .000001]),
                  material=name, contype="0", conaffinity="0", mass="0", group="2")


def write_scene(folder: Path, cfg: SceneConfig = SceneConfig(), source: Path | None = None) -> Path:
    """Generate an independent scene file; collision cube resizing remains in the original factory."""
    source = source or SimConfig().model_path
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    root = ET.parse(source).getroot()
    assets, world = root.find("asset"), root.find("worldbody")
    for element in assets:
        if "file" in element.attrib:
            element.set("file", str((source.parent / element.get("file")).resolve()))
    for tag in cfg.table_tags():
        add_tag(world, assets, tag, folder)
    cube = root.find(".//body[@name='cube']")
    for tag in cube_tags(cfg.cube_side_m)[:1] if cfg.top_tag_only else cube_tags(cfg.cube_side_m):
        add_tag(cube, assets, tag, folder)
    if cfg.gripper_tag:
        raise ValueError("Gripper tag mount is unmeasured; leave disabled")
    add_camera(root, cfg)
    path = folder / "vision_scene.xml"
    ET.ElementTree(root).write(path, encoding="unicode")
    return path


def add_camera(root: ET.Element, cfg: SceneConfig) -> None:
    """Derive orientation from look-at; raise the offscreen framebuffer explicitly."""
    position = cfg.camera_position
    rotation = look_at(position, np.array(cfg.look_at_m))
    ET.SubElement(root.find("worldbody"), "camera", name=cfg.camera.name, mode="fixed",
                  pos=numbers(position), xyaxes=numbers(rotation[:, :2].T), fovy=str(cfg.camera.fovy_deg),
                  resolution=f"{cfg.camera.width} {cfg.camera.height}")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    settings = visual.find("global")
    if settings is None:
        settings = ET.SubElement(visual, "global")
    settings.set("offwidth", str(cfg.camera.width))
    settings.set("offheight", str(cfg.camera.height))


def body_pose(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> Pose:
    """Validation/installation utility; never called by the image localizer."""
    body = model.body(name).id
    return Pose.of(data.xmat[body].reshape(3, 3), data.xpos[body])


def opencv_camera_pose(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> Pose:
    """Validation only: W_T_CV from MuJoCo +X right,+Y up,-Z forward."""
    camera = model.camera(name).id
    rotation = data.cam_xmat[camera].reshape(3, 3) @ np.diag([1., -1., -1.])
    return Pose.of(rotation, data.cam_xpos[camera])
