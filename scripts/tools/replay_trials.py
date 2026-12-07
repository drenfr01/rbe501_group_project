#!/usr/bin/env python3
"""Operational tool: inspect recorded task-partitioned `trial.json` artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    """Summarize one or more recorded trial JSON artifacts."""
    parser = argparse.ArgumentParser(description="Inspect and summarize recorded SO-101 trial JSON files.")
    parser.add_argument("paths", nargs="+", type=Path, help="Trial JSON files or directories to scan.")
    args = parser.parse_args()
    files: list[Path] = []
    for p in args.paths:
        files.extend(sorted(p.rglob("trial.json")) if p.is_dir() else [p])
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        print(
            f"{path}: task={data.get('task', 'pick_place')} rung={data.get('rung')} "
            f"success={data.get('success')} xy_err_mm={data.get('final_xy_error_mm')} "
            f"steps={len(data.get('steps', []))} anomalies={len(data.get('anomalies', []))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
