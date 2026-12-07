"""Task-partitioned JSON artifact repository for `TaskTrialResult` records."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rbe_501_so101.core.types import TaskTrialResult


class TaskTrialRepository:
    """Persist `TaskTrialResult` logs under `<base_dir>/<task>/<timestamp>_<rung>/trial.json`."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir)

    def save(self, result: TaskTrialResult, tag: str = "") -> Path:
        """Write `result` as formatted JSON in a task-partitioned timestamped folder."""
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        suffix = f"_{tag}" if tag else ""
        folder = self.base_dir / result.task / f"{stamp}_{result.rung}{suffix}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "trial.json"
        path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    def load(self, path: Path) -> dict[str, Any]:
        """Load a previously persisted trial artifact JSON file."""
        return dict(json.loads(Path(path).read_text(encoding="utf-8")))
