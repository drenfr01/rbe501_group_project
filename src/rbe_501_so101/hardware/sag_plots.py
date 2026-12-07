"""Sag-analysis plotting utility shared by Phase 0 calibration scripts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from rbe_501_so101.hardware.sag_analysis import SagAnalysis

DPI = 150
FIG_SIZE = (7.2, 4.2)


def plot_real_sag(analysis: SagAnalysis, path: Path) -> None:
    """Plot mean sag, worst |sag|, and mean |hysteresis| per arm joint."""
    joints = analysis.joints
    xs = range(len(joints))
    width = 0.27
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.bar([x - width for x in xs], [j.mean_sag_deg for j in joints], width, label="mean sag")
    ax.bar(list(xs), [j.max_abs_sag_deg for j in joints], width, label="max |sag|")
    ax.bar([x + width for x in xs], [j.mean_abs_hysteresis_deg for j in joints], width, label="mean |hysteresis|")
    cap = float(np.rad2deg(analysis.warning_fraction * analysis.residual_max_rad))
    ax.axhline(cap, color="red", linestyle="--", label="early-warning limit")
    ax.set_xticks(list(xs), [j.joint for j in joints], rotation=15)
    ax.set_ylabel("degrees (LeRobot units)")
    ax.set_title(f"Real-arm sag and hysteresis ({analysis.n_poses} poses, both approach directions)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
