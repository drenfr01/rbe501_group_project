"""Protocols for swappable camera sources (real V4L2, MuJoCo renderer, mock frames)."""

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class FrameSource(Protocol):
    """Supplies BGR uint8 frames from a camera or synthetic source."""

    def read(self) -> np.ndarray:
        """Capture and return one BGR uint8 image frame."""
        ...

    def close(self) -> None:
        """Release underlying capture resources."""
        ...
