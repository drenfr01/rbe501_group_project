"""Render review figures from frozen experiment rows without rerunning or replacing evidence."""

import argparse
import itertools
import json
import os
from pathlib import Path

import cv2
import mujoco
import numpy as np

from scripts.perception.stationary_benchmark import workspace_plot
from rbe_501_so101.config import SimConfig
from rbe_501_so101.kinematics.model_indices import descendant_body_ids
from rbe_501_so101.perception.camera import CameraConfig
from rbe_501_so101.legacy.perception.scene import SceneConfig


def arm_shadow(cfg: SceneConfig) -> np.ndarray:
    """Conservative world/table projection of home-pose geom bounds, for visualization only."""
    sim = SimConfig()
    model = mujoco.MjModel.from_xml_path(str(sim.model_path))
    data = mujoco.MjData(model)
    for name, value in zip(sim.joints, sim.initial_deg):
        data.qpos[model.joint(name).qposadr[0]] = np.deg2rad(value)
    mujoco.mj_forward(model, data)
    bodies = descendant_body_ids(model, sim.robot_root_body)
    projected = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in bodies:
            continue
        center, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        local = center + np.array(list(itertools.product((-1, 1), repeat=3))) * half
        world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        rays = world - cfg.camera_position
        valid = np.abs(rays[:, 2]) > 1e-8
        distances = (cfg.table_z - cfg.camera_position[2]) / rays[valid, 2]
        points = cfg.camera_position + distances[:, None] * rays[valid]
        projected.extend(points[distances > 0, :2])
    return cv2.convexHull(np.array(projected, np.float32)).reshape(-1, 2)


def comparison(rows, out: Path) -> None:
    """Keep original-grid and restricted-scene bars explicitly labeled as different populations."""
    import matplotlib.pyplot as plt
    labels = ("A", "B", "C", "D", "E", "F1", "F2")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for offset, anchor in ((-.18, "primary"), (.18, "joint")):
        rates, errors = [], []
        for label in labels:
            group = [r for r in rows if r["experiment"] == label and r["anchors"] == anchor and r["stage"] != "expanded"]
            good = [r for r in group if r["success"]]
            rates.append(len(good) / len(group))
            errors.append(float(np.percentile([r["xy_mm"] for r in good], 95)) if good else np.nan)
        positions = np.arange(len(labels)) + offset
        axes[0].bar(positions, rates, width=.35, label=anchor)
        axes[1].bar(positions, errors, width=.35, label=anchor)
    for ax in axes:
        ax.set_xticks(np.arange(len(labels)), ["A grid", "B grid", "C region", "D pose", "E plane", "F1 mount", "F2 FOV"], rotation=25)
        ax.legend()
    axes[0].set(ylabel="Localization rate", ylim=(0, 1.05))
    axes[1].set(ylabel="Conditional XY error p95 (mm)")
    fig.suptitle("A/B: original stationary grid (18); C-F: restricted paired scenes (48). Missing error bars = no valid estimates.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=170)
    plt.close(fig)


def run(args) -> None:
    """Create new plots and save their source experiment path."""
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str((args.out / "plot_cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    record = json.loads((args.experiment / "scene_config.json").read_text())
    record["camera"] = CameraConfig(**record["camera"])
    cfg = SceneConfig(**record)
    rows = json.loads((args.experiment / "episodes.json").read_text())
    workspace_plot(rows, cfg, args.out, shadow=arm_shadow(cfg))
    # The original figure is preserved; the additional plot explains potential shadow bounds.
    fig, ax = plt.subplots(figsize=(8, 6))
    hull = arm_shadow(cfg)
    ax.add_patch(Polygon(hull, color="red", alpha=.18, label="Conservative projected home-arm bounds"))
    ax.scatter(*cfg.base_position_m[:2], marker="^", color="black", label="Robot mount")
    ax.scatter(*cfg.camera_position[:2], color="purple", label="Camera")
    ax.set(xlim=(-.4, .4), ylim=(-.44, .3), xlabel="World X (m)", ylabel="World Y (m)", aspect="equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "potential_occlusion.png", dpi=170)
    plt.close(fig)
    comparison(rows, args.out)
    (args.out / "source.txt").write_text(str(args.experiment.resolve()), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--experiment", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
