"""Validated, JSON-compatible Layer 0 value primitives (`Vec3M`, `FloatRange`, `HSVBounds`, `RGBA`, etc.)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class Vec3M:
    """3D Cartesian vector or point in meters."""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        """Validate that all three coordinates are finite floats."""
        if not (math.isfinite(self.x) and math.isfinite(self.y) and math.isfinite(self.z)):
            raise ValueError(f"Vec3M coordinates must be finite, got ({self.x}, {self.y}, {self.z})")

    def as_array(self) -> np.ndarray:
        """Return a float64 NumPy `(3,)` vector."""
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def as_tuple(self) -> tuple[float, float, float]:
        """Return `(x, y, z)` as a plain 3-tuple."""
        return (self.x, self.y, self.z)

    @classmethod
    def from_raw(cls, raw: Sequence[float] | Mapping[str, float] | Vec3M) -> Vec3M:
        """Parse a `Vec3M`, 3-element sequence, or `{x, y, z}` mapping."""
        if isinstance(raw, Vec3M):
            return raw
        if isinstance(raw, Mapping):
            return cls(float(raw["x"]), float(raw["y"]), float(raw["z"]))
        x, y, z = raw
        return cls(float(x), float(y), float(z))


@dataclass(frozen=True, slots=True)
class Vec2M:
    """2D planar point or offset in meters."""

    x: float
    y: float

    def __post_init__(self) -> None:
        """Validate that both coordinates are finite floats."""
        if not (math.isfinite(self.x) and math.isfinite(self.y)):
            raise ValueError(f"Vec2M coordinates must be finite, got ({self.x}, {self.y})")

    def as_array(self) -> np.ndarray:
        """Return a float64 NumPy `(2,)` vector."""
        return np.array([self.x, self.y], dtype=np.float64)

    def as_tuple(self) -> tuple[float, float]:
        """Return `(x, y)` as a plain 2-tuple."""
        return (self.x, self.y)

    @classmethod
    def from_raw(cls, raw: Sequence[float] | Mapping[str, float] | Vec2M) -> Vec2M:
        """Parse a `Vec2M`, 2-element sequence, or `{x, y}` mapping."""
        if isinstance(raw, Vec2M):
            return raw
        if isinstance(raw, Mapping):
            return cls(float(raw["x"]), float(raw["y"]))
        x, y = raw
        return cls(float(x), float(y))


@dataclass(frozen=True, slots=True)
class FloatRange:
    """Validated finite closed scalar interval `[lower, upper]`."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        """Reject non-finite bounds or inverted intervals (`lower > upper`)."""
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError(f"FloatRange bounds must be finite, got ({self.lower}, {self.upper})")
        if self.lower > self.upper:
            raise ValueError(f"FloatRange lower ({self.lower}) > upper ({self.upper})")

    def contains(self, value: float) -> bool:
        """Return True iff `lower <= value <= upper`."""
        return self.lower <= value <= self.upper

    def clip(self, value: float) -> float:
        """Clamp `value` into `[lower, upper]`."""
        return float(np.clip(value, self.lower, self.upper))

    def as_tuple(self) -> tuple[float, float]:
        """Return `(lower, upper)` as a plain 2-tuple."""
        return (self.lower, self.upper)

    @classmethod
    def from_raw(cls, raw: Sequence[float] | Mapping[str, float] | FloatRange) -> FloatRange:
        """Parse a `FloatRange`, 2-element sequence, or `{lower, upper}` mapping."""
        if isinstance(raw, FloatRange):
            return raw
        if isinstance(raw, Mapping):
            return cls(float(raw["lower"]), float(raw["upper"]))
        lo, hi = raw
        return cls(float(lo), float(hi))


@dataclass(frozen=True, slots=True)
class IntRange:
    """Validated closed integer interval `[lower, upper]`."""

    lower: int
    upper: int

    def __post_init__(self) -> None:
        """Reject inverted integer intervals (`lower > upper`)."""
        if self.lower > self.upper:
            raise ValueError(f"IntRange lower ({self.lower}) > upper ({self.upper})")

    def as_tuple(self) -> tuple[int, int]:
        """Return `(lower, upper)` as a plain 2-tuple."""
        return (self.lower, self.upper)

    @classmethod
    def from_raw(cls, raw: Sequence[int] | Mapping[str, int] | IntRange) -> IntRange:
        """Parse an `IntRange`, 2-element sequence, or `{lower, upper}` mapping."""
        if isinstance(raw, IntRange):
            return raw
        if isinstance(raw, Mapping):
            return cls(int(raw["lower"]), int(raw["upper"]))
        lo, hi = raw
        return cls(int(lo), int(hi))


@dataclass(frozen=True, slots=True)
class HsvColor:
    """OpenCV 8-bit HSV triple (`H in [0, 179]`, `S/V in [0, 255]`)."""

    h: int
    s: int
    v: int

    def __post_init__(self) -> None:
        """Validate OpenCV 8-bit HSV channel bounds."""
        if not (0 <= self.h <= 179 and 0 <= self.s <= 255 and 0 <= self.v <= 255):
            raise ValueError(
                f"OpenCV HSV out of range (H in [0, 179], S/V in [0, 255]): ({self.h}, {self.s}, {self.v})"
            )

    def as_tuple(self) -> tuple[int, int, int]:
        """Return `(h, s, v)` as a plain 3-tuple."""
        return (self.h, self.s, self.v)

    @classmethod
    def from_raw(cls, raw: Sequence[int] | Mapping[str, int] | HsvColor) -> HsvColor:
        """Parse an `HsvColor`, 3-element sequence, or `{h, s, v}` mapping."""
        if isinstance(raw, HsvColor):
            return raw
        if isinstance(raw, Mapping):
            return cls(int(raw["h"]), int(raw["s"]), int(raw["v"]))
        h, s, v = raw
        return cls(int(h), int(s), int(v))


@dataclass(frozen=True, slots=True)
class HSVBounds:
    """Validated OpenCV HSV thresholding box (`lower <= upper` per channel)."""

    lower: HsvColor
    upper: HsvColor

    def __post_init__(self) -> None:
        """Require every lower HSV channel to be `<=` its corresponding upper channel."""
        if self.lower.h > self.upper.h or self.lower.s > self.upper.s or self.lower.v > self.upper.v:
            raise ValueError(f"HSVBounds lower {self.lower} exceeds upper {self.upper}")

    def as_tuple(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Return `((h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))`."""
        return (self.lower.as_tuple(), self.upper.as_tuple())

    @classmethod
    def from_raw(
        cls, raw: Sequence[Sequence[int] | HsvColor] | Mapping[str, Any] | HSVBounds
    ) -> HSVBounds:
        """Parse an `HSVBounds`, `(lower, upper)` pair, or `{lower, upper}` mapping."""
        if isinstance(raw, HSVBounds):
            return raw
        if isinstance(raw, Mapping):
            return cls(HsvColor.from_raw(raw["lower"]), HsvColor.from_raw(raw["upper"]))
        lo, hi = raw
        return cls(HsvColor.from_raw(lo), HsvColor.from_raw(hi))


@dataclass(frozen=True, slots=True)
class RGBA:
    """Normalized RGBA color with channels in `[0.0, 1.0]`."""

    r: float
    g: float
    b: float
    a: float = 1.0

    def __post_init__(self) -> None:
        """Require all four channels to be finite and within `[0.0, 1.0]`."""
        vals = (self.r, self.g, self.b, self.a)
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
            raise ValueError(f"RGBA channels must be finite and in [0, 1], got {vals}")

    def as_tuple(self) -> tuple[float, float, float, float]:
        """Return `(r, g, b, a)` as a plain 4-tuple."""
        return (self.r, self.g, self.b, self.a)

    @classmethod
    def from_raw(cls, raw: Sequence[float] | Mapping[str, float] | RGBA) -> RGBA:
        """Parse an `RGBA`, 3-or-4-element sequence, or `{r, g, b[, a]}` mapping."""
        if isinstance(raw, RGBA):
            return raw
        if isinstance(raw, Mapping):
            return cls(float(raw["r"]), float(raw["g"]), float(raw["b"]), float(raw.get("a", 1.0)))
        vals = list(raw)
        if len(vals) == 3:
            return cls(float(vals[0]), float(vals[1]), float(vals[2]), 1.0)
        r, g, b, a = vals
        return cls(float(r), float(g), float(b), float(a))


@dataclass(frozen=True, slots=True)
class ImageSize:
    """Positive camera or ROI dimensions in pixels."""

    width: int
    height: int

    def __post_init__(self) -> None:
        """Require strictly positive integer width and height."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"ImageSize must be positive, got ({self.width}, {self.height})")

    def as_tuple(self) -> tuple[int, int]:
        """Return `(width, height)` as a plain 2-tuple."""
        return (self.width, self.height)

    @classmethod
    def from_raw(cls, raw: Sequence[int] | Mapping[str, int] | ImageSize) -> ImageSize:
        """Parse an `ImageSize`, 2-element sequence, or `{width, height}` mapping."""
        if isinstance(raw, ImageSize):
            return raw
        if isinstance(raw, Mapping):
            return cls(int(raw["width"]), int(raw["height"]))
        w, h = raw
        return cls(int(w), int(h))


_LIST_PRIMITIVES = (Vec3M, Vec2M, FloatRange, IntRange, HsvColor, RGBA, ImageSize)


def to_json_value(obj: Any) -> Any:
    """Recursively convert Layer-0 primitives, dataclasses, StrEnums, Paths, and ndarrays to JSON values.

    Preserves backward-compatible list schemas (`[x, y, z]`, `[lo, hi]`, `[w, h]`, etc.) instead of
    `dataclasses.asdict()`'s nested dicts.
    """
    if isinstance(obj, _LIST_PRIMITIVES):
        return list(obj.as_tuple())
    if isinstance(obj, HSVBounds):
        return [list(obj.lower.as_tuple()), list(obj.upper.as_tuple())]
    if isinstance(obj, (StrEnum, Path)):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return _convert_container(obj)


def _convert_container(obj: Any) -> Any:
    """Recursively serialize dataclasses, mappings, and sequences for `to_json_value()`."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_json_value(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): to_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_value(v) for v in obj]
    return obj
