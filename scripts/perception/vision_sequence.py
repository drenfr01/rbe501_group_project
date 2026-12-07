"""Gated initial-vision reaching then scripted pick/place; no learned policy or truth pose correction."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.perception.common import create_output, parser, save_json, scene_config
from scripts.perception.stationary_benchmark import set_destination, provenance
from rbe_501_so101.legacy.control.scripted_pick_lift import Phase
from rbe_501_so101.perception.localization import LocalizationError
from rbe_501_so101.legacy.perception.observation import ObservationConfig, validate_observation
from rbe_501_so101.legacy.perception.session import VisionSession
from rbe_501_so101.legacy.perception.vision_control import move_configuration, prepare_acquisition
from rbe_501_so101.legacy.perception.workspace import WorkspaceConfig, sample_transfer


def require_validation(path: Path) -> None:
    """Refuse any motion unless the independent held-out stationary gate passed."""
    gate = json.loads((path / "heldout_gate.json").read_text())
    selected = json.loads((path / "selection.json").read_text())["selected"]
    if (not gate.get("passed") or not gate.get("essential_tag_rejection_passed") or not selected
            or selected["experiment"] != "E" or selected["anchors"] != "joint"):
        raise ValueError("This runner requires the validated baseline-mount planar/two-anchor configuration")
    provenance = json.loads((path / "provenance.json").read_text())["source_sha256"]
    for name in ("camera", "geometry", "detection", "anchors", "planar", "scene", "observation", "workspace", "session"):
        source = Path("src/rbe_501_so101/perception") / f"{name}.py"
        if hashlib.sha256(source.read_bytes()).hexdigest() != provenance.get(source.as_posix()):
            raise ValueError(f"Perception source changed since validation: {source}")


def require_matching_setup(cfg, validation: Path) -> None:
    """Do not reuse a successful gate after changing the tested camera or installation survey."""
    original = json.loads((validation / "scene_config.json").read_text())
    actual = json.loads(json.dumps(asdict(cfg)))
    keys = ("camera", "look_at_m", "camera_position_m", "anchor_a_xy", "anchor_b_xy",
            "destination_offset_m", "table_z", "cube_side_m", "base_position_m")
    if any(actual[key] != original[key] for key in keys):
        raise ValueError("Camera/installation differs from the independently validated setup")


def stationary_estimate(session):
    """Require all selected tags before motion or final verification; no single-anchor downgrade."""
    frame = session.camera.capture()
    detections = session.detector.detect(frame, session.sizes)
    if not {0, 6, 1, 7} <= {d.tag_id for d in detections}:
        raise LocalizationError("Missing essential tags for validated two-anchor stationary mode")
    return session.estimate(frame, detections, "planar", "joint")


def reach(session) -> dict:
    """Execute only the original above-cube approach, stopping before descent/closing."""
    controller = session.env.inner._controller
    for _ in range(controller._cfg.approach_steps):
        session.env.inner.step(np.zeros(6))
        if not session.env.sequence.contacts()[1] and not session.backend.has_warnings():
            continue
        return {"success": False, "failure": "reach_contact_or_warning"}
    target = session.env.inner._obs[controller._layout.object_pos].astype(float) + [0, 0, controller._cfg.pregrasp_height_m]
    actual = session.physical.grasp_state().p_pinch
    error = float(np.linalg.norm(actual - target))
    return {"success": error <= .005 and not controller.aborted, "failure": controller.abort_reason or "",
            "above_cube_error_mm": error * 1000, "controller_stage": controller.stage}


def manipulate(session) -> dict:
    """Run zero residual actions; true cube pose is used only after motion for outcome evaluation."""
    info = {}
    for _ in range(session.env.config.max_episode_steps):
        _, _, done, timeout, info = session.env.step(np.zeros(3))
        if done or timeout:
            break
    return {"success": bool(info.get("is_success")), "failure": info.get("failure_reason", ""),
            "phase": info.get("phase"), "steps": info.get("episode_steps"),
            "robot_table_contact_steps": info.get("robot_table_contact_steps"),
            "mujoco_warning": info.get("mujoco_warning")}


def trial(args, cfg, index: int) -> dict:
    """Initial detection failure returns before prepare_acquisition or any stepping."""
    seed = args.seed + index
    sample = sample_transfer(np.random.default_rng(seed), WorkspaceConfig(), args.stage)
    cfg = replace(cfg, destination_xy=tuple(sample.destination[:2]))
    session = VisionSession(args.out / f"trial_{index:03d}", cfg, seed, ObservationConfig().joint_deg)
    row = {"seed": seed, "stage": args.stage, "pickup": sample.pickup.tolist(),
           "destination": sample.destination.tolist(), "mode": args.mode,
           "feedback": "initial vision poses + hand-relative propagation + simulated contact/velocity guards"}
    try:
        validate_observation(session)
        session.place(sample.pickup, sample.yaw_rad)
        estimate = stationary_estimate(session)
        row["initial_cube_estimate"] = (session.world_from_base @ estimate.base_from_cube).position.tolist()
        row["initial_destination_estimate"] = (session.world_from_base @ estimate.base_from_destination).position.tolist()
        if not prepare_acquisition(session, estimate):
            return dict(row, success=False, failure="observation_to_home_failed")
        row.update(reach(session) if args.mode == "reach" else manipulate(session))
        row["true_final_cube"] = session.truth().position.tolist()
        row["true_final_xy_error_mm"] = float(1000 * np.linalg.norm(session.truth().position[:2] - sample.destination[:2]))
        if row["success"] and args.mode == "pick-place":
            verify_final(session, row)
        return row
    except (LocalizationError, ValueError) as error:
        return dict(row, success=False, failure=str(error))
    finally:
        session.close()


def verify_final(session, row: dict) -> None:
    """Return through checked open-hand motion, then measure final stationary cube afresh."""
    row["return_to_observation"] = move_configuration(session, ObservationConfig().joint_deg)
    if not row["return_to_observation"]:
        row["success"], row["failure"] = False, "return_to_observation_failed"
        return
    estimate = stationary_estimate(session)
    final = session.world_from_base @ estimate.base_from_cube
    row["final_camera_cube"] = final.position.tolist()
    row["final_camera_error_mm"] = float(1000 * np.linalg.norm(final.position - session.truth().position))
    target = session.world_from_base @ estimate.base_from_destination
    row["verified_destination_xy_mm"] = float(1000 * np.linalg.norm(final.position[:2] - target.position[:2]))
    row["vision_placement_verified"] = row["verified_destination_xy_mm"] <= 10.
    row["true_supported_ungrasped"] = bool(session.env.sequence.contacts()[0] and not session.physical.grasp_state().grasped)
    row["success"] = (row["success"] and row["true_final_xy_error_mm"] <= 10.
                       and row["vision_placement_verified"] and row["true_supported_ungrasped"])
    if not row["success"]:
        row["failure"] = "final_independent_verification_failed"


def run(args) -> None:
    """Keep reaching and full manipulation separate, gated short experiments."""
    require_validation(args.validation)
    cfg = replace(scene_config(args), top_tag_only=True, second_anchor=True)
    require_matching_setup(cfg, args.validation)
    create_output(args.out, cfg)
    rows = [trial(args, cfg, index) for index in range(args.count)]
    save_json(args.out / "episodes.json", rows)
    save_json(args.out / "summary.json", {"attempted": len(rows), "successful": sum(r["success"] for r in rows),
              "failures": [r["failure"] for r in rows if not r["success"]]})
    provenance(args.out)
    print(json.dumps({"attempted": len(rows), "successful": sum(r["success"] for r in rows),
                      "failures": [r["failure"] for r in rows if not r["success"]]}, indent=2))


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--validation", type=Path, required=True)
    cli.add_argument("--mode", choices=("reach", "pick-place"), default="reach")
    cli.add_argument("--stage", choices=("fixed", "random_pickup", "random_both"), default="fixed")
    cli.add_argument("--seed", type=int, default=329000)
    cli.add_argument("--count", type=int, default=1)
    run(cli.parse_args())
