"""Paired A-F stationary perception ablations, with truth isolated to diagnostics."""

from dataclasses import asdict, replace
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import time

import cv2
import mujoco
import numpy as np

from scripts.perception.common import create_output, parser, save_json, scene_config
from rbe_501_so101.perception.detection import square_corners
from rbe_501_so101.perception.geometry import Pose, rotation_error
from rbe_501_so101.perception.localization import LocalizationError
from rbe_501_so101.legacy.perception.observation import ObservationConfig, validate_observation
from rbe_501_so101.legacy.perception.scene import STICKER_OFFSET_M, body_pose, opencv_camera_pose
from rbe_501_so101.legacy.perception.session import VisionSession
from rbe_501_so101.legacy.perception.visualization import annotate
from rbe_501_so101.legacy.perception.workspace import TransferSample, WorkspaceConfig, sample_transfer


def set_destination(session: VisionSession, target: np.ndarray) -> None:
    """Move only the visual scene marker; measurements still come from rendered pixels."""
    session.cfg = replace(session.cfg, destination_xy=tuple(target[:2]))
    marker = session.backend.model.geom("vision_tag_7").id
    session.backend.model.geom_pos[marker] = target - np.array(session.cfg.destination_offset_m) + [0, 0, STICKER_OFFSET_M]
    mujoco.mj_forward(session.backend.model, session.backend.data)


def setups(count: int, seed_start: int, restricted: bool) -> list[tuple[str, int, TransferSample]]:
    """Freeze paired scene inputs before comparing any estimator or camera."""
    if not restricted:
        return [("original", i, TransferSample(np.array([x, y, .4875]), np.array([.04, -.02, .4875]), np.deg2rad(yaw)))
                for i, (x, y, yaw) in enumerate(itertools.product((-.02, .02, .06), (-.05, .04), (-30, 0, 30)))]
    return [(stage, seed_start + index + k * count,
             sample_transfer(np.random.default_rng(seed_start + index + k * count), WorkspaceConfig(), stage))
            for k, stage in enumerate(("fixed", "random_pickup", "random_both", "expanded")) for index in range(count)]


def truth_diagnostics(session: VisionSession, frame, detections) -> dict:
    """Project true tag corners and segmentation only to classify visibility failures."""
    camera = opencv_camera_pose(session.backend.model, session.backend.data, session.cfg.camera.name)
    tag = session.truth() @ Pose.euler_z(0, [0, 0, session.cfg.cube_side_m / 2])
    relative = camera.inverse() @ tag
    points = cv2.projectPoints(square_corners(.025), cv2.Rodrigues(relative.matrix[:3, :3])[0],
        relative.position, frame.intrinsic, frame.distortion)[0].reshape(4, 2)
    in_view = bool(np.all(relative.position[2] > 0) and np.all(points >= 0)
                   and np.all(points[:, 0] < frame.resolution[0]) and np.all(points[:, 1] < frame.resolution[1]))
    renderer = session.camera.renderer
    renderer.enable_segmentation_rendering()
    try:
        segmentation = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    geom = session.backend.model.geom("vision_tag_1").id
    visible = int(np.sum((segmentation[:, :, 0] == geom) & (segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))))
    fraction = visible / max(1., abs(cv2.contourArea(points.astype(np.float32))))
    ids = {d.tag_id for d in detections}
    return {"top_in_fov": in_view, "top_visible_fraction": float(fraction),
            "top_detected": 1 in ids, "anchor_a_detected": 0 in ids,
            "anchor_b_detected": 6 in ids, "destination_detected": 7 in ids}


def failure_category(reason: str, diag: dict) -> str:
    """Keep failed estimates separate from diagnostic visibility labels."""
    if "anchor" in reason.lower():
        return "anchor_missing_or_inconsistent"
    if "destination" in reason.lower():
        return "destination_missing"
    if "cube" in reason.lower() and "Missing" in reason:
        if not diag["top_in_fov"]:
            return "outside_camera_fov"
        return "occlusion_by_robot" if diag["top_visible_fraction"] < .80 else "visible_but_not_detected"
    if "Inconsistent cube" in reason:
        return "conflicting_pose_estimates"
    return "invalid_pose_estimate"


def estimate_result(session: VisionSession, frame, selected, mode: str, anchor_mode: str,
                    cube: Pose, target: np.ndarray) -> tuple[dict, object]:
    """Truth is supplied only to the error calculation, after estimator returns."""
    try:
        if anchor_mode == "joint" and not {0, 6} <= {d.tag_id for d in selected}:
            raise LocalizationError("Missing table anchor for two-anchor comparison")
        estimate = session.estimate(frame, selected, mode, anchor_mode)
    except (LocalizationError, cv2.error) as error:
        return {"success": False, "failure": str(error)}, None
    measured = session.world_from_base @ estimate.base_from_cube
    destination = session.world_from_base @ estimate.base_from_destination
    error = (measured.position - cube.position) * 1000
    yaw = abs(float(np.rad2deg((measured.yaw - cube.yaw + np.pi) % (2 * np.pi) - np.pi)))
    actual_camera = session.world_from_base.inverse() @ opencv_camera_pose(session.backend.model, session.backend.data, session.cfg.camera.name)
    return {"success": True, "failure": "", "error_xyz_mm": error.tolist(),
            "position_mm": float(np.linalg.norm(error)), "xy_mm": float(np.linalg.norm(error[:2])),
            "yaw_deg": yaw, "destination_xy_mm": float(np.linalg.norm(destination.position[:2] - target[:2]) * 1000),
            "camera_translation_mm": float(np.linalg.norm(estimate.base_from_camera.position - actual_camera.position) * 1000),
            "camera_rotation_deg": float(np.rad2deg(rotation_error(estimate.base_from_camera, actual_camera))),
            "anchor_ids_used": estimate.anchor_ids}, estimate


def measure_scene(session: VisionSession, sample: TransferSample, label: str, stage: str,
                  seed: int, mode: str, out: Path) -> list[dict]:
    """Capture one image per paired scene; compare single/joint anchors on identical pixels."""
    set_destination(session, sample.destination)
    session.place(sample.pickup, sample.yaw_rad)
    start = time.perf_counter()
    frame = session.camera.capture()
    detections = session.detector.detect(frame, session.sizes)
    capture_ms = 1000 * (time.perf_counter() - start)
    diag = truth_diagnostics(session, frame, detections)
    truth, result = session.truth(), []
    for anchor in ("primary", "joint"):
        selected = [d for d in detections if anchor == "joint" or d.tag_id != 6]
        start = time.perf_counter()
        row, estimate = estimate_result(session, frame, selected, mode, anchor, truth, sample.destination)
        row.update(diag, experiment=label, stage=stage, seed=seed, method=mode, anchors=anchor,
                   pickup=sample.pickup.tolist(), destination=sample.destination.tolist(), yaw_rad=sample.yaw_rad,
                   processing_ms=capture_ms + 1000 * (time.perf_counter() - start),
                   rejection_category="" if row["success"] else failure_category(row["failure"], diag))
        enrich_measurements(row, session, detections)
        result.append(row)
        if seed % 16 == 0 and anchor == "primary":
            image = annotate(frame, selected, estimate, session.sizes, session.world_from_base,
                             row["processing_ms"] / 1000, truth, row["failure"])
            cv2.imwrite(str(out / f"{stage}_{seed}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return result


def enrich_measurements(row: dict, session: VisionSession, detections) -> None:
    """Record pixel size, per-anchor reprojection/consistency and individual extrinsic errors."""
    by_id = {d.tag_id: d for d in detections}
    row["reprojection_px"] = {str(d.tag_id): d.reprojection_px for d in detections}
    if 1 in by_id:
        points = by_id[1].corners
        row["top_edge_px"] = float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).mean())
    cameras = {i: session.localizer.cfg.base_from_anchor[i] @ by_id[i].camera_from_tag.inverse()
               for i in (0, 6) if i in by_id}
    actual = session.world_from_base.inverse() @ opencv_camera_pose(session.backend.model, session.backend.data, session.cfg.camera.name)
    row["individual_camera_errors"] = {str(i): {"translation_mm": float(1000 * np.linalg.norm(p.position - actual.position)),
        "rotation_deg": float(np.rad2deg(rotation_error(p, actual)))} for i, p in cameras.items()}
    if len(cameras) == 2:
        row["anchor_consistency_mm"] = float(1000 * np.linalg.norm(cameras[0].position - cameras[6].position))
        row["anchor_consistency_deg"] = float(np.rad2deg(rotation_error(cameras[0], cameras[6])))


def distribution(values: list[float]) -> dict:
    """Finite descriptive statistics, with absent estimates kept absent."""
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))} if values else {}


def summary(rows: list[dict]) -> dict:
    """Aggregate stage/method/anchor strata, never treating failed poses as zero error."""
    result = {}
    for key in sorted({(r["experiment"], r["stage"], r["anchors"]) for r in rows}):
        group = [r for r in rows if (r["experiment"], r["stage"], r["anchors"]) == key]
        good = [r for r in group if r["success"]]
        data = {"attempted": len(group), "localized": len(good), "rate": len(good) / len(group)}
        for metric in ("position_mm", "xy_mm", "yaw_deg", "destination_xy_mm", "camera_translation_mm", "camera_rotation_deg"):
            data[metric] = distribution([r[metric] for r in good])
        data["signed_xyz_bias_mm"] = np.mean([r["error_xyz_mm"] for r in good], axis=0).tolist() if good else None
        for metric in ("top_detected", "anchor_a_detected", "anchor_b_detected", "destination_detected"):
            data[metric + "_rate"] = sum(r[metric] for r in group) / len(group)
        data["top_edge_px"] = distribution([r["top_edge_px"] for r in group if "top_edge_px" in r])
        data["processing_ms"] = distribution([r["processing_ms"] for r in group])
        data["failures"] = {reason: sum(r["rejection_category"] == reason for r in group) for reason in sorted({r["rejection_category"] for r in group if r["rejection_category"]})}
        result["/".join(key)] = data
    return result


def acceptance(rows: list[dict]) -> dict:
    """Apply the user's unchanged stationary criteria; missing data cannot pass."""
    good = [r for r in rows if r["success"]]
    xy = distribution([r["xy_mm"] for r in good])
    yaw = distribution([r["yaw_deg"] for r in good])
    checks = {"localization_rate": len(good) / max(1, len(rows)) >= .95,
              "mean_xy_le_2mm": xy.get("mean", float("inf")) <= 2.,
              "p95_xy_le_3mm": xy.get("p95", float("inf")) <= 3.,
              "mean_yaw_le_2deg": yaw.get("mean", float("inf")) <= 2.}
    return {"passed": all(checks.values()), "checks": checks, "attempted": len(rows), "localized": len(good)}


def evaluate_group(root: Path, cfg, label: str, samples, observation: bool, mode: str) -> list[dict]:
    """Build one immutable camera/robot setup per ablation and retain its configuration."""
    folder = root / label
    folder.mkdir()
    save_json(folder / "config.json", {"scene": asdict(cfg), "mode": mode,
              "observation_deg": ObservationConfig().joint_deg if observation else None})
    session = VisionSession(folder, cfg, observation_deg=ObservationConfig().joint_deg if observation else None)
    try:
        if observation:
            save_json(folder / "clearance.json", {"clearance_m": validate_observation(session)})
        return [row for stage, seed, sample in samples for row in measure_scene(session, sample, label, stage, seed, mode, folder)]
    finally:
        session.close()


def run(args) -> None:
    """Run paired ablations, camera candidates and a separately seeded held-out set."""
    cfg = replace(scene_config(args), second_anchor=True)
    create_output(args.out, cfg)
    save_json(args.out / "protocol.json", {"count_per_stage": args.count, "development_seed": args.seed,
              "fresh_seed": args.fresh_seed, "fresh_count": args.fresh_count,
              "workspace": asdict(WorkspaceConfig()), "observation": asdict(ObservationConfig()),
              "acceptance": {"rate_min": .95, "mean_xy_mm_max": 2., "p95_xy_mm_max": 3., "mean_yaw_deg_max": 2.}})
    full, restricted = setups(args.count, args.seed, False), setups(args.count, args.seed, True)
    rows = []
    stages = [("A", False, full, False, "3d"), ("B", True, full, False, "3d"),
              ("C", True, restricted, False, "3d"), ("D", True, restricted, True, "3d"),
              ("E", True, restricted, True, "planar")]
    for label, top, samples, pose, mode in stages:
        rows += evaluate_group(args.out, replace(cfg, top_tag_only=top), label, samples, pose, mode)
    for label, height, distance, fovy in (("F1", .50, .35, 45.), ("F2", .55, .40, 40.)):
        camera = replace(cfg.camera, height_m=height, horizontal_distance_m=distance, fovy_deg=fovy)
        rows += evaluate_group(args.out, replace(cfg, camera=camera, top_tag_only=True), label, restricted, True, "planar")
    save_json(args.out / "episodes.json", rows)
    save_json(args.out / "summary.json", summary(rows))
    selection = select(rows)
    save_json(args.out / "selection.json", selection)
    validate_selected(args, cfg, selection)
    workspace_plot(rows, cfg, args.out)
    provenance(args.out)
    print(json.dumps(selection, indent=2))


def select(rows: list[dict]) -> dict:
    """Prefer the original practical mount if E passes; otherwise select only from development data."""
    candidates = []
    for label in ("E", "F1", "F2"):
        for anchor in ("primary", "joint"):
            group = [r for r in rows if r["experiment"] == label and r["anchors"] == anchor and r["stage"] != "expanded"]
            gate = acceptance(group)
            mean = distribution([r["xy_mm"] for r in group if r["success"]]).get("mean", 1e9)
            candidates.append({"experiment": label, "anchors": anchor, "gate": gate, "mean_xy_mm": mean})
    passing = [c for c in candidates if c["gate"]["passed"]]
    ordered = sorted(passing, key=lambda c: (c["experiment"] != "E", c["mean_xy_mm"]))
    return {"selected": ordered[0] if ordered else None, "candidates": candidates}


def validate_selected(args, cfg, selection: dict) -> None:
    """Fresh seeds are never used to choose the camera or anchor strategy."""
    selected = selection["selected"]
    if selected is None:
        save_json(args.out / "heldout_gate.json", {"passed": False, "reason": "No development candidate passed"})
        return
    camera = cfg.camera
    if selected["experiment"] == "F1":
        camera = replace(camera, height_m=.50, horizontal_distance_m=.35)
    if selected["experiment"] == "F2":
        camera = replace(camera, fovy_deg=40.)
    fresh = [("heldout", args.fresh_seed + i, sample_transfer(np.random.default_rng(args.fresh_seed + i), WorkspaceConfig(), "random_both")) for i in range(args.fresh_count)]
    rows = evaluate_group(args.out, replace(cfg, camera=camera, top_tag_only=True), "heldout", fresh, True, "planar")
    save_json(args.out / "heldout_episodes.json", rows)
    save_json(args.out / "heldout_summary.json", summary(rows))
    group = [r for r in rows if r["anchors"] == selected["anchors"]]
    gate = acceptance(group)
    negatives = negative_controls(args.out, replace(cfg, camera=camera, top_tag_only=True))
    gate["essential_tag_rejection_passed"] = all(negatives.values())
    gate["passed"] = gate["passed"] and gate["essential_tag_rejection_passed"]
    save_json(args.out / "heldout_gate.json", gate)


def negative_controls(out: Path, cfg) -> dict:
    """Erase essential tags in real rendered pixels; accepted poses are always a failed control."""
    sample = sample_transfer(np.random.default_rng(0), WorkspaceConfig(), "fixed")
    cfg = replace(cfg, destination_xy=tuple(sample.destination[:2]))
    session = VisionSession(out / "negative_controls", cfg, observation_deg=ObservationConfig().joint_deg)
    result = {}
    try:
        session.place(sample.pickup, 0.)
        frame = session.camera.capture()
        detections = session.detector.detect(frame, session.sizes)
        session.estimate(frame, detections, "planar", "joint")
        for label, absent in (("cube", {1}), ("anchors", {0, 6}), ("destination", {7})):
            image = frame.image.copy()
            for detection in detections:
                if detection.tag_id in absent:
                    low, high = detection.corners.min(axis=0) - 8, detection.corners.max(axis=0) + 8
                    cv2.rectangle(image, tuple(low.astype(int)), tuple(high.astype(int)), (120, 120, 120), -1)
            altered = replace(frame, image=image)
            try:
                session.estimate(altered, session.detector.detect(altered, session.sizes), "planar", "joint")
                result[label] = False
            except LocalizationError:
                result[label] = True
            cv2.imwrite(str(out / "negative_controls" / f"missing_{label}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        save_json(out / "negative_controls.json", result)
        return result
    finally:
        session.close()


def workspace_plot(rows, cfg, out: Path, shadow: np.ndarray | None = None) -> None:
    """Top-down surveyed layout, reach band and diagnostic occlusion locations."""
    import os
    os.environ.setdefault("MPLCONFIGDIR", str((out / "plot_cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge, Rectangle, Polygon
    fig, ax = plt.subplots(figsize=(9, 8))
    workspace = WorkspaceConfig()
    ax.add_patch(Rectangle((-.4, -.3), .8, .6, fill=False, label="Table"))
    ax.add_patch(Wedge(workspace.axis_xy, .22, -40, 40, width=.08, alpha=.12, label="Baseline reach band"))
    ax.add_patch(Wedge(workspace.axis_xy, .205, -32, -12, width=.03, color="green", alpha=.25, label="Restricted region"))
    if shadow is not None:
        ax.add_patch(Polygon(shadow, color="red", alpha=.10, label="Conservative home-arm view occlusion"))
    for tag in cfg.table_tags():
        ax.scatter(*tag.parent_from_tag.position[:2], marker="s", label=f"Table tag {tag.tag_id} (initial layout)")
    ax.scatter(*cfg.base_position_m[:2], marker="^", color="black", label="Robot mount")
    camera = cfg.camera_position[:2]
    direction = np.array(cfg.look_at_m[:2]) - camera
    ax.arrow(*camera, *(direction * .6), width=.002, color="purple", length_includes_head=True)
    ax.scatter(*camera, color="purple", label="Camera / viewing direction")
    sample = [r for r in rows if r["experiment"] == "E" and r["anchors"] == "primary" and r["stage"] == "random_both"]
    ax.scatter(*np.array([r["pickup"][:2] for r in sample]).T, s=12, label="Pickup samples")
    ax.scatter(*np.array([r["destination"][:2] for r in sample]).T, s=12, label="Destination samples")
    blocked = [r["pickup"][:2] for r in rows if r["experiment"] == "B" and r["anchors"] == "primary" and r["top_visible_fraction"] < .8]
    if blocked:
        ax.scatter(*np.array(blocked).T, marker="x", color="red", label="Observed home-pose occlusions")
        if len(set(map(tuple, blocked))) >= 3:
            hull = cv2.convexHull(np.array(blocked, np.float32)).reshape(-1, 2)
            ax.add_patch(Polygon(hull, color="red", alpha=.10, label="Potential home-pose occlusion area"))
    ax.set(xlabel="World X (m)", ylabel="World Y (m)", aspect="equal", xlim=(-.42, .42), ylim=(-.44, .32))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "workspace.png", dpi=170)
    plt.close(fig)


def provenance(out: Path) -> None:
    """Hash source files and record versions without exposing credentials or user environment."""
    files = list(Path("src/rbe_501_so101/perception").glob("*.py")) + list(Path("scripts/perception").glob("*.py"))
    record = {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "working_tree_changes_present": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()),
              "opencv": cv2.__version__, "mujoco": mujoco.__version__,
              "numpy": np.__version__, "source_sha256": {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    save_json(out / "provenance.json", record)


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--count", type=int, default=16)
    cli.add_argument("--seed", type=int, default=129000)
    cli.add_argument("--fresh-seed", type=int, default=229000)
    cli.add_argument("--fresh-count", type=int, default=40)
    run(cli.parse_args())
