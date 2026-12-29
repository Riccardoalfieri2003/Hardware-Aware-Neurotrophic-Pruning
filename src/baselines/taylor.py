"""Uniform Taylor pruning baseline (Molchanov et al., NVIDIA).

Prunes the same channel fraction uniformly from every DepGraph group using the
exact same first-order Taylor importance signal as the trophic dynamics
(`SignalCollector` in `src/dynamics/signals.py`).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from src.common.depgraph import DepGraphGroupMap
from src.common.pruning import PruningMask

from .base import mask_from_uniform_scores


def uniform_taylor_mask(
    group_map: DepGraphGroupMap,
    importance: Mapping[str, np.ndarray],
    prune_ratio: float,
    align_to: int = 1,
    min_channels: int = 1,
) -> PruningMask:
    """Build a uniform-ratio Taylor pruning mask.

    Args:
        group_map: DepGraphGroupMap of the prepared dense model.
        importance: Mapping `group_id -> 1D importance array` (higher = more useful).
        prune_ratio: Fraction of channels to remove in every group (in [0, 1)).
        align_to: Optional channel alignment multiple (e.g., 8 for CPU ONNX Runtime, 1 for unrounded).
        min_channels: Minimum alive channels enforced per group.
    """
    return mask_from_uniform_scores(
        group_map=group_map,
        scores=importance,
        prune_ratio=prune_ratio,
        align_to=align_to,
        min_channels=min_channels,
        metadata={"baseline": "uniform_taylor"},
    )
