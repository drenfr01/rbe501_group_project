#!/usr/bin/env python3
"""Operational tool: live USB camera preview and stationary localization check."""

from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    """Launch the USB camera stationary localization inspector."""
    target = Path(__file__).resolve().parents[1] / "perception" / "usb_camera.py"
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
