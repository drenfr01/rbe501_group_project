"""Quantify rendered-image localization, occlusion and face/anchor fallback independently."""

from dataclasses import asdict, dataclass, replace
import itertools
import json
import time
import os

import cv2
import numpy as np

from scripts.perception.common import create_output, parser, save_json, scene_config
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationError
from rbe_501_so101.legacy.perception.session import VisionSession
from rbe_501_so101.legacy.perception.visualization import annotate


@dataclass(frozen=True)
class Trial:
    """One stationary ground-truth setup, never given to the detector/localizer."""

    x: float
    y: float
    lift_m: float
    yaw_deg: float


def image_variants(frame: CameraFrame, detections):
    """Face/anchor masking tests routing separately from physical image occlusion."""
    yield "all", frame, detections
    yield "top_only", frame, [d for d in detections if d.tag_id not in (2, 3, 4, 5)]
    yield "side_only", frame, [d for d in detections if d.tag_id != 1]
    yield "anchor_a_only", frame, [d for d in detections if d.tag_id != 6]
    yield "anchor_b_only", frame, [d for d in detections if d.tag_id != 0]
    yield "no_anchor", frame, [d for d in detections if d.tag_id not in (0, 6)]
    yield "no_cube", frame, [d for d in detections if d.tag_id not in range(1, 6)]


def result(session: VisionSession, frame, detections, truth: Pose) -> dict:
    """Compute errors outside the localizer and keep failed estimates explicit."""
    row = {"success": False, "failure": "", "tag_ids": [d.tag_id for d in detections]}
    try:
        estimate = session.localizer.estimate(detections, frame.timestamp_s)
    except LocalizationError as error:
        row["failure"] = str(error)
        return row
    cube = session.world_from_base @ estimate.base_from_cube
    error = cube.position - truth.position
    yaw = (cube.yaw - truth.yaw + np.pi) % (2 * np.pi) - np.pi
    target = session.world_from_base @ estimate.base_from_destination
    target_true = [*session.cfg.destination_xy, session.cfg.table_z + session.cfg.cube_side_m / 2]
    row.update(success=True, error_xyz_mm=(1000 * error).tolist(), position_error_mm=1000 * float(np.linalg.norm(error)),
               yaw_error_deg=abs(float(np.rad2deg(yaw))), cube_tag_ids=estimate.cube_tag_ids,
               destination_error_mm=1000 * float(np.linalg.norm(target.position - target_true)))
    return row


def evaluate_frame(session: VisionSession, trial: Trial, index: int, out) -> list[dict]:
    """Render once, then evaluate image-derived measurements and explicit failure variants."""
    session.place(np.array([trial.x, trial.y, session.physical.rest_z + trial.lift_m]), np.deg2rad(trial.yaw_deg))
    start = time.perf_counter()
    frame = session.camera.capture()
    detections = session.detector.detect(frame, session.sizes)
    elapsed = time.perf_counter() - start
    rows = []
    for variant, image, selected in image_variants(frame, detections):
        row = result(session, image, selected, session.truth())
        row.update(asdict(trial), variant=variant, processing_ms=1000 * elapsed,
                   reprojection_px=[d.reprojection_px for d in selected],
                   ambiguity_gap_px=[d.ambiguity_gap_px if np.isfinite(d.ambiguity_gap_px) else None for d in selected])
        rows.append(row)
    if index % 12 == 0:
        try:
            estimate = session.localizer.estimate(detections, frame.timestamp_s)
        except LocalizationError:
            estimate = None
        image = annotate(frame, detections, estimate, session.sizes, session.world_from_base, elapsed,
                         session.truth(), rows[0]["failure"])
        cv2.imwrite(str(out / f"example_{index:03d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    rows += occlusion_trials(session, frame, detections, trial)
    return rows


def occlusion_trials(session, frame, detections, trial: Trial) -> list[dict]:
    """Actually alter rendered pixels; no pose is constructed for disappeared tags."""
    rows = []
    for label, fraction in (("partial_image_occlusion", .5), ("complete_image_occlusion", 1.)):
        image = frame.image.copy()
        for detection in detections:
            if detection.tag_id not in range(1, 6):
                continue
            low = np.floor(detection.corners.min(axis=0) - 5).astype(int)
            high = np.ceil(detection.corners.max(axis=0) + 5).astype(int)
            high[0] = int(low[0] + fraction * (high[0] - low[0]))
            cv2.rectangle(image, tuple(low), tuple(high), (120, 120, 120), -1)
        altered = replace(frame, image=image)
        selected = session.detector.detect(altered, session.sizes)
        row = result(session, altered, selected, session.truth())
        row.update(asdict(trial), variant=label)
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Separate rates from conditional pose accuracy; failures are never zero-error samples."""
    result = {}
    for variant in sorted({r["variant"] for r in rows}):
        group = [r for r in rows if r["variant"] == variant]
        good = [r for r in group if r["success"]]
        metrics = {"trials": len(group), "localized": len(good), "success_rate": len(good) / len(group)}
        if good:
            errors = np.array([r["error_xyz_mm"] for r in good])
            for key in ("position_error_mm", "yaw_error_deg", "destination_error_mm"):
                values = [r[key] for r in good]
                metrics[key] = {"mean": float(np.mean(values)), "max": float(np.max(values)), "p95": float(np.percentile(values, 95))}
            metrics["abs_xyz_mm"] = {"mean": np.abs(errors).mean(axis=0).tolist(), "max": np.abs(errors).max(axis=0).tolist()}
        metrics["failures"] = {reason: sum(r["failure"] == reason for r in group) for reason in sorted({r["failure"] for r in group if r["failure"]})}
        times = [r["processing_ms"] for r in group if "processing_ms" in r]
        residuals = [v for r in group for v in r.get("reprojection_px", [])]
        if times:
            metrics["capture_and_detection_ms"] = {"mean": float(np.mean(times)), "max": float(np.max(times))}
        if residuals:
            metrics["reprojection_px"] = {"mean": float(np.mean(residuals)), "max": float(np.max(residuals))}
        result[variant] = metrics
    return result


def run(args) -> None:
    """Evaluate three mount geometries and retain per-case records plus example images."""
    cfg = replace(scene_config(args), second_anchor=True)
    create_output(args.out, cfg)
    rows = []
    mounts = [(args.height, args.distance), (.45, .50), (.65, .30)]
    trials = [Trial(*p) for p in itertools.product((-.02, .02, .06), (-.05, .04), (0., .05), (-30., 0., 30.))]
    for mount, (height, distance) in enumerate(mounts):
        camera = replace(cfg.camera, height_m=height, horizontal_distance_m=distance)
        session = VisionSession(args.out / f"mount_{mount}", replace(cfg, camera=camera))
        try:
            for index, trial in enumerate(trials):
                batch = evaluate_frame(session, trial, index, args.out / f"mount_{mount}")
                rows.extend(dict(row, mount=mount, height_m=height, distance_m=distance) for row in batch)
        finally:
            session.close()
    save_json(args.out / "episodes.json", rows)
    summary = summarize(rows)
    save_json(args.out / "summary.json", summary)
    gate = control_gate(summary["all"])
    save_json(args.out / "control_gate.json", gate)
    plot(rows, args.out)
    print(json.dumps(summary["all"], indent=2))
    print(json.dumps(gate, indent=2))


def control_gate(metrics: dict) -> dict:
    """Engineering gate for this development sweep, not a pre-registered paper claim."""
    rate_ok = metrics["success_rate"] >= .90
    position_ok = metrics.get("position_error_mm", {}).get("p95", float("inf")) <= 3.
    yaw_ok = metrics.get("yaw_error_deg", {}).get("p95", float("inf")) <= 3.
    return {"control_integration_allowed": rate_ok and position_ok and yaw_ok,
            "criteria": {"localization_rate_min": .90, "position_p95_mm_max": 3., "yaw_p95_deg_max": 3.},
            "rate_passed": rate_ok, "position_passed": position_ok, "yaw_passed": yaw_ok,
            "note": "Development criteria set after the initial sweep; not hardware acceptance limits."}


def plot(rows, out) -> None:
    """Save a static scientific figure separating conditional errors and detection failures."""
    os.environ.setdefault("MPLCONFIGDIR", str((out / "plot_cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for mount in range(3):
        group = [r for r in rows if r["variant"] == "all" and r["mount"] == mount]
        good = [r["position_error_mm"] for r in group if r["success"]]
        axes[0].scatter([mount] * len(good), good, alpha=.6)
        axes[1].bar(mount, sum(r["success"] for r in group) / len(group))
    axes[0].set(xlabel="Camera mount", ylabel="Position error (mm)")
    axes[1].set(xlabel="Camera mount", ylabel="Localization rate", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
