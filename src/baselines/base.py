"""Shared mask construction and alignment helpers for engineering baselines."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.common.depgraph import DepGraphGroupMap
from src.common.pruning import PruningMask


def round_channel_count(
    keep: int,
    max_channels: int,
    align_to: int = 1,
    min_channels: int = 1,
) -> int:
    """Clamp and optionally round a surviving channel count to a multiple of `align_to`.

    Uses nearest multiple of `align_to` (clamped to `[min_channels, max_channels]`).
    When `align_to > 1` and `max_channels >= align_to`, ensures the returned width is
    at least `max(min_channels, align_to)` so tiny groups do not become misaligned.
    """
    if align_to < 1:
        raise ValueError(f"align_to must be >= 1, got {align_to}.")
    if min_channels < 1:
        raise ValueError(f"min_channels must be >= 1, got {min_channels}.")

    lo = min(max_channels, min_channels)
    if align_to == 1 or max_channels < align_to:
        return int(max(lo, min(max_channels, int(round(keep)))))

    rounded = int(round(keep / align_to)) * align_to
    min_aligned = ((lo + align_to - 1) // align_to) * align_to
    max_aligned = (max_channels // align_to) * align_to
    if min_aligned > max_aligned:
        return int(max_channels)
    return int(max(min_aligned, min(max_aligned, rounded)))


def mask_from_uniform_scores(
    group_map: DepGraphGroupMap,
    scores: Mapping[str, np.ndarray],
    prune_ratio: float,
    align_to: int = 1,
    min_channels: int = 1,
    metadata: dict[str, Any] | None = None,
) -> PruningMask:
    """Keep the top `(1 - prune_ratio)` channels independently inside each group.

    Higher score = more important = kept. Ties break deterministically by index.
    """
    if not 0.0 <= prune_ratio < 1.0:
        raise ValueError(f"prune_ratio must be in [0, 1), got {prune_ratio}.")

    masks: dict[str, np.ndarray] = {}
    for g in group_map.groups:
        if g.group_id not in scores:
            raise KeyError(f"Missing scores for group '{g.group_id}'.")
        s = np.asarray(scores[g.group_id], dtype=np.float64)
        if s.shape != (g.num_channels,):
            raise ValueError(f"Score shape {s.shape} != ({g.num_channels},) for '{g.group_id}'.")
        target_keep = int(round(g.num_channels * (1.0 - prune_ratio)))
        keep = round_channel_count(target_keep, g.num_channels, align_to=align_to, min_channels=min_channels)
        # Stable descending sort so highest scores are kept
        order = np.argsort(-s, kind="mergesort")
        m = np.zeros(g.num_channels, dtype=bool)
        m[order[:keep]] = True
        masks[g.group_id] = m

    meta = dict(metadata or {})
    meta.update({"prune_ratio": float(prune_ratio), "align_to": int(align_to)})
    mask = PruningMask(masks=masks, metadata=meta)
    mask.validate(group_map, min_channels=min_channels)
    return mask


def mask_from_global_scores(
    group_map: DepGraphGroupMap,
    scores: Mapping[str, np.ndarray],
    prune_ratio: float,
    align_to: int = 1,
    min_channels: int = 1,
    metadata: dict[str, Any] | None = None,
) -> PruningMask:
    """Rank all channels globally across groups and prune the lowest `prune_ratio` fraction.

    Enforces `min_channels` per group and optionally rounds each group's surviving
    count to a multiple of `align_to` (re-selecting top-k channels within each group).
    """
    if not 0.0 <= prune_ratio < 1.0:
        raise ValueError(f"prune_ratio must be in [0, 1), got {prune_ratio}.")

    all_scores: list[np.ndarray] = []
    group_scores: dict[str, np.ndarray] = {}
    for g in group_map.groups:
        if g.group_id not in scores:
            raise KeyError(f"Missing scores for group '{g.group_id}'.")
        s = np.asarray(scores[g.group_id], dtype=np.float64)
        if s.shape != (g.num_channels,):
            raise ValueError(f"Score shape {s.shape} != ({g.num_channels},) for '{g.group_id}'.")
        group_scores[g.group_id] = s
        all_scores.append(s)

    flat = np.concatenate(all_scores)
    n_prune = int(round(flat.size * prune_ratio))
    if n_prune == 0:
        threshold = -np.inf
    else:
        sorted_flat = np.sort(flat)
        threshold = float(sorted_flat[min(n_prune - 1, flat.size - 1)])

    masks: dict[str, np.ndarray] = {}
    for g in group_map.groups:
        s = group_scores[g.group_id]
        raw_keep = int(np.sum(s > threshold))
        keep = round_channel_count(raw_keep, g.num_channels, align_to=align_to, min_channels=min_channels)
        order = np.argsort(-s, kind="mergesort")
        m = np.zeros(g.num_channels, dtype=bool)
        m[order[:keep]] = True
        masks[g.group_id] = m

    meta = dict(metadata or {})
    meta.update({"prune_ratio": float(prune_ratio), "align_to": int(align_to), "global_ranking": True})
    mask = PruningMask(masks=masks, metadata=meta)
    mask.validate(group_map, min_channels=min_channels)
    return mask
