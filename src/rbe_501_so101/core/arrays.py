"""Read-only NumPy array helpers enforcing immutability and finiteness on Layer 0 DTOs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def freeze_array(
    values: np.ndarray | Sequence[Any],
    *,
    shape: tuple[int, ...] | None = None,
    finite: bool = True,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Return a read-only NumPy array matching `dtype`, optional `shape`, and optional finiteness.

    Avoids an extra allocation when `values` is already a read-only `np.ndarray` of `dtype`.
    """
    target_dtype = np.dtype(dtype)
    if isinstance(values, np.ndarray) and values.dtype == target_dtype and not values.flags.writeable:
        arr = values
    else:
        arr = np.array(values, dtype=target_dtype, copy=True)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"Expected array shape {shape}, got {arr.shape}")
    if finite and not np.all(np.isfinite(arr)):
        raise ValueError(f"Array values must be finite, got {arr!r}")
    if arr.flags.writeable:
        arr.setflags(write=False)
    return arr
