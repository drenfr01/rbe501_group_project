"""Shared command-line scene configuration and result serialization."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from rbe_501_so101.perception.camera import CameraConfig
from rbe_501_so101.legacy.perception.scene import SceneConfig


def parser(description: str) -> argparse.ArgumentParser:
    """Expose provisional camera placement without modifying perception internals."""
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--out", type=Path, required=True)
    result.add_argument("--height", type=float, default=.55)
    result.add_argument("--distance", type=float, default=.40)
    result.add_argument("--fovy", type=float, default=45.)
    result.add_argument("--resolution", type=int, nargs=2, default=(1920, 1080))
    result.add_argument("--fps", type=float, default=30.)
    result.add_argument("--camera-position", type=float, nargs=3)
    result.add_argument("--look-at", type=float, nargs=3, default=(.02, 0., .475))
    result.add_argument("--second-anchor", action="store_true")
    result.add_argument("--top-tag-only", action="store_true")
    result.add_argument("--observation-pose", action="store_true")
    result.add_argument("--observation-deg", type=float, nargs=6, default=(-60., -45., 60., 20., 0., 45.))
    result.add_argument("--localization", choices=("3d", "planar"), default="3d")
    result.add_argument("--anchor-fit", choices=("primary", "joint"), default="primary")
    result.add_argument("--restricted-workspace", action="store_true")
    result.add_argument("--anchor-a", type=float, nargs=2, default=(-.08, -.15))
    result.add_argument("--anchor-b", type=float, nargs=2, default=(.14, .13))
    result.add_argument("--destination", type=float, nargs=2, default=(.04, -.02))
    result.add_argument("--destination-offset", type=float, nargs=3, default=(0., .100, .0125))
    result.add_argument("--cube", type=float, nargs=3, default=(.02, -.04, .4875))
    result.add_argument("--yaw-deg", type=float, default=0.)
    return result


def scene_config(args) -> SceneConfig:
    """Build one serializable installation configuration from CLI values."""
    camera = CameraConfig(width=args.resolution[0], height=args.resolution[1], fps=args.fps,
                          height_m=args.height, horizontal_distance_m=args.distance, fovy_deg=args.fovy)
    return SceneConfig(camera=camera, second_anchor=args.second_anchor, top_tag_only=args.top_tag_only,
                       look_at_m=tuple(args.look_at),
                       anchor_a_xy=tuple(args.anchor_a), anchor_b_xy=tuple(args.anchor_b),
                       destination_xy=tuple(args.destination), destination_offset_m=tuple(args.destination_offset),
                       camera_position_m=None if args.camera_position is None else tuple(args.camera_position))


def save_json(path: Path, value) -> None:
    """Write finite JSON; arrays and typed configs become portable values."""
    def encode(item):
        """Convert dataclasses and array values without stringifying numerical data."""
        return item.tolist() if hasattr(item, "tolist") else asdict(item)
    path.write_text(json.dumps(value, default=encode, indent=2, allow_nan=False), encoding="utf-8")


def create_output(path: Path, cfg: SceneConfig) -> None:
    """Refuse output replacement and record all provisional parameters."""
    path.mkdir(parents=True, exist_ok=False)
    save_json(path / "scene_config.json", cfg)
