"""Dense YOLO reference baseline (unpruned)."""

from __future__ import annotations

from src.common.depgraph import DepGraphGroupMap
from src.common.pruning import PruningMask


def dense_baseline_mask(group_map: DepGraphGroupMap) -> PruningMask:
    """Return an all-alive PruningMask representing the unpruned dense reference model."""
    return PruningMask.all_alive(group_map, metadata={"baseline": "dense"})
