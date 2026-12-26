"""Pure-NumPy exact 3D bipartite matching and default `WORLD`-frame `ObjectAssociator` (Layer 0)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from rbe_501_so101.core.geometry import FrameId
from rbe_501_so101.core.types import AssociationOutcome, DetectedObject, TrackedObject

_EXACT_MATCH_LIMIT = 8
DEFAULT_ASSOCIATION_MAX_DISTANCE_M = 0.045
DEFAULT_SINGLE_NUDGE_MAX_DISTANCE_M = 0.10


@dataclass(frozen=True, slots=True)
class AssignmentResult:
    """Optimal distance-gated bipartite assignment between prior and detected 3D points."""

    matched: tuple[tuple[int, int], ...]
    unmatched_prior: tuple[int, ...]
    unmatched_det: tuple[int, ...]
    total_cost_m: float


def _greedy_match(dist: np.ndarray, max_distance_m: float) -> AssignmentResult:
    """Deterministic min-distance greedy fallback when `max(M, K) > 8`."""
    n_prior, n_det = dist.shape
    pairs = sorted(
        (float(dist[i, j]), i, j)
        for i in range(n_prior)
        for j in range(n_det)
        if float(dist[i, j]) <= max_distance_m
    )
    used_p: set[int] = set()
    used_d: set[int] = set()
    matched: list[tuple[int, int]] = []
    cost = 0.0
    for d, i, j in pairs:
        if i in used_p or j in used_d:
            continue
        used_p.add(i)
        used_d.add(j)
        matched.append((i, j))
        cost += d
    matched.sort()
    return AssignmentResult(
        matched=tuple(matched),
        unmatched_prior=tuple(i for i in range(n_prior) if i not in used_p),
        unmatched_det=tuple(j for j in range(n_det) if j not in used_d),
        total_cost_m=cost,
    )


def _score_permutation(
    cost_mat: np.ndarray,
    perm: tuple[int, ...],
    max_distance_m: float,
    transpose: bool,
) -> tuple[tuple[tuple[int, int], ...], float]:
    """Score one candidate bijection, keeping only edges within `max_distance_m`."""
    pairs: list[tuple[int, int]] = []
    total = 0.0
    for r, c in enumerate(perm):
        d = float(cost_mat[r, c])
        if d <= max_distance_m:
            pairs.append((c, r) if transpose else (r, c))
            total += d
    pairs.sort()
    return tuple(pairs), total


def _exact_match(dist: np.ndarray, max_distance_m: float) -> AssignmentResult:
    """Exact minimum-cost maximum-cardinality matching via permutations for small sets."""
    n_prior, n_det = dist.shape
    transpose = n_prior > n_det
    cost_mat = dist.T if transpose else dist
    n_rows, n_cols = cost_mat.shape
    best_card = -1
    best_cost = float("inf")
    best_pairs: tuple[tuple[int, int], ...] = ()
    for perm in itertools.permutations(range(n_cols), n_rows):
        pairs, total = _score_permutation(cost_mat, perm, max_distance_m, transpose)
        card = len(pairs)
        if card > best_card or (card == best_card and total < best_cost - 1e-12):
            best_card = card
            best_cost = total
            best_pairs = pairs
    used_p = {i for i, _ in best_pairs}
    used_d = {j for _, j in best_pairs}
    return AssignmentResult(
        matched=best_pairs,
        unmatched_prior=tuple(i for i in range(n_prior) if i not in used_p),
        unmatched_det=tuple(j for j in range(n_det) if j not in used_d),
        total_cost_m=0.0 if best_card <= 0 else best_cost,
    )


def match_positions_3d(
    prior_xyz: np.ndarray,
    det_xyz: np.ndarray,
    *,
    max_distance_m: float,
) -> AssignmentResult:
    """Match two `(N, 3)` position arrays under `max_distance_m` gating with deterministic tie-breaks."""
    if max_distance_m <= 0.0 or not np.isfinite(max_distance_m):
        raise ValueError(f"max_distance_m must be finite and positive, got {max_distance_m}")
    prior = np.asarray(prior_xyz, dtype=float).reshape(-1, 3)
    det = np.asarray(det_xyz, dtype=float).reshape(-1, 3)
    n_prior, n_det = len(prior), len(det)
    if n_prior == 0 or n_det == 0:
        return AssignmentResult(
            matched=(),
            unmatched_prior=tuple(range(n_prior)),
            unmatched_det=tuple(range(n_det)),
            total_cost_m=0.0,
        )
    diff = prior[:, None, :] - det[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    if max(n_prior, n_det) <= _EXACT_MATCH_LIMIT:
        return _exact_match(dist, float(max_distance_m))
    return _greedy_match(dist, float(max_distance_m))


def _require_world_frame(frame: FrameId, label: str) -> None:
    """Fail fast if an associator receives a pose outside `FrameId.WORLD`."""
    if frame is not FrameId.WORLD:
        raise ValueError(f"Hungarian3DAssociator requires FrameId.WORLD, got {frame} for {label}")


class Hungarian3DAssociator:
    """Default Layer-0 `ObjectAssociator` matching `WORLD`-frame detections to prior tracks."""

    def __init__(
        self,
        max_distance_m: float = DEFAULT_ASSOCIATION_MAX_DISTANCE_M,
        *,
        single_nudge_max_distance_m: float | None = DEFAULT_SINGLE_NUDGE_MAX_DISTANCE_M,
    ) -> None:
        if max_distance_m <= 0.0 or not np.isfinite(max_distance_m):
            raise ValueError(f"max_distance_m must be finite and positive, got {max_distance_m}")
        if single_nudge_max_distance_m is not None and (
            single_nudge_max_distance_m <= 0.0 or not np.isfinite(single_nudge_max_distance_m)
        ):
            raise ValueError(
                f"single_nudge_max_distance_m must be finite and positive, got {single_nudge_max_distance_m}"
            )
        self._max_distance_m = float(max_distance_m)
        self._single_nudge_max_distance_m = (
            None if single_nudge_max_distance_m is None else float(single_nudge_max_distance_m)
        )

    def associate(
        self,
        prior: Mapping[str, TrackedObject],
        detections: tuple[DetectedObject, ...],
    ) -> AssociationOutcome:
        """Associate `detections` against `prior` objects strictly in `FrameId.WORLD`."""
        prior_ids = list(prior.keys())
        for pid in prior_ids:
            _require_world_frame(prior[pid].pose.frame, f"prior['{pid}']")
        for det in detections:
            _require_world_frame(det.pose.frame, f"detection('{det.object_id}')")
        if not prior_ids or not detections:
            return AssociationOutcome(
                matched=(),
                unmatched_prior_ids=tuple(prior_ids),
                unmatched_detections=tuple(detections),
            )
        prior_xyz = np.array([prior[pid].pose.position for pid in prior_ids], dtype=float)
        det_xyz = np.array([det.pose.position for det in detections], dtype=float)
        res = match_positions_3d(prior_xyz, det_xyz, max_distance_m=self._max_distance_m)
        matched = [(prior_ids[i], detections[j]) for i, j in res.matched]
        unmatched_prior = [prior_ids[i] for i in res.unmatched_prior]
        unmatched_det = [detections[j] for j in res.unmatched_det]
        if (
            self._single_nudge_max_distance_m is not None
            and len(unmatched_prior) == 1
            and len(unmatched_det) == 1
        ):
            pid = unmatched_prior[0]
            det = unmatched_det[0]
            dist = float(np.linalg.norm(prior[pid].pose.position - det.pose.position))
            if dist <= self._single_nudge_max_distance_m:
                matched.append((pid, det))
                unmatched_prior.pop()
                unmatched_det.pop()
        return AssociationOutcome(
            matched=tuple(matched),
            unmatched_prior_ids=tuple(unmatched_prior),
            unmatched_detections=tuple(unmatched_det),
        )
