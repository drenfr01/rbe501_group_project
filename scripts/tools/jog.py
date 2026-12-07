#!/usr/bin/env python3
"""Operational tool: manual keyboard jogging wrapper (delegates to legacy jogger)."""

from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    """Run the interactive SO-101 keyboard jogger."""
    target = Path(__file__).resolve().parents[1] / "sim2real" / "collect" / "jog.py"
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
