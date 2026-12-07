"""Display independent MuJoCo viewer and image-based AprilTag camera diagnostics."""

import time

import cv2
import mujoco.viewer
import numpy as np

from scripts.perception.common import create_output, parser, scene_config
from rbe_501_so101.perception.localization import LocalizationError
from rbe_501_so101.legacy.perception.session import VisionSession
from rbe_501_so101.legacy.perception.visualization import annotate


def capture_debug(session: VisionSession, mode: str = "3d", anchor_mode: str = "primary", show_workspace: bool = False) -> np.ndarray:
    """Detect pixels first; add ground truth only to the independent validation overlay."""
    start = time.perf_counter()
    frame = session.camera.capture()
    detections = session.detector.detect(frame, session.sizes)
    estimate, failure = None, ""
    try:
        estimate = session.estimate(frame, detections, mode, anchor_mode)
    except LocalizationError as error:
        failure = str(error)
    return annotate(frame, detections, estimate, session.sizes, session.world_from_base,
                    time.perf_counter() - start, session.truth(), failure,
                    show_workspace=show_workspace, table_z_m=session.cfg.table_z)


def run(args) -> None:
    """Render stationary scene; optional viewer motion does not command or train the robot."""
    cfg = scene_config(args)
    if args.restricted_workspace:
        from dataclasses import replace
        from rbe_501_so101.legacy.perception.workspace import WorkspaceConfig, sample_transfer
        sample = sample_transfer(np.random.default_rng(0), WorkspaceConfig(), "fixed")
        cfg = replace(cfg, destination_xy=tuple(sample.destination[:2]))
        args.cube = sample.pickup
    create_output(args.out, cfg)
    observation = tuple(args.observation_deg) if args.observation_pose else None
    session = VisionSession(args.out, cfg, observation_deg=observation)
    try:
        session.place(np.array(args.cube), np.deg2rad(args.yaw_deg))
        if args.observation_pose:
            from rbe_501_so101.legacy.perception.observation import ObservationConfig, validate_observation
            validate_observation(session, ObservationConfig(tuple(args.observation_deg)))
        image = capture_debug(session, args.localization, args.anchor_fit, args.show_workspace)
        cv2.imwrite(str(args.out / "annotated.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not args.headless:
            live(session, args.localization, args.anchor_fit, args.show_workspace)
    finally:
        session.close()


def live(session: VisionSession, mode: str = "3d", anchor_mode: str = "primary", show_workspace: bool = False) -> None:
    """Schedule RGB capture at the configured rate, without extra physics steps."""
    with mujoco.viewer.launch_passive(session.backend.model, session.backend.data) as viewer:
        while viewer.is_running():
            start = time.perf_counter()
            image = capture_debug(session, mode, anchor_mode, show_workspace)
            cv2.imshow("SO101 workspace camera - Q to quit", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            viewer.sync()
            if cv2.waitKey(1) & 0xff in (ord("q"), 27):
                break
            time.sleep(max(0., 1 / session.cfg.camera.fps - (time.perf_counter() - start)))
    cv2.destroyAllWindows()


def viewer_parser():
    """Keep workspace drawing independent of the temporary restricted scene sampler."""
    cli = parser(__doc__)
    cli.add_argument("--headless", action="store_true")
    cli.add_argument("--show-workspace", action="store_true", help="Draw labeled cyan workspace outline (display only)")
    return cli


if __name__ == "__main__":
    run(viewer_parser().parse_args())
